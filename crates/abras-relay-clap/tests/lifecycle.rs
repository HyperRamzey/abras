//! Teardown and tail lifecycle through the exported CLAP ABI.
//!
//! Three contracts, against the loopback daemon's own view:
//!
//! 1. `clap.tail` is the PDC delay-line length: after the host's input stops,
//!    the dry output still carries the last `pdc_frames` samples, so a host
//!    that honours the tail does not truncate them. An inactive plugin has no
//!    tail (clack reports the extension default).
//! 2. `deactivate` drains audio the host already rendered into the ring before
//!    the worker stops; the daemon must consume every accepted frame.
//! 3. Destroying an active plugin without `deactivate` still closes the daemon
//!    session (the CLAP destroy path deactivates, and the core has its own
//!    `Drop`).
//!
//! Sabotage legs (read once, before the first activation; the `dev_flag`
//! reader is compiled out of a release build):
//!
//! * `ABRAS_SABOTAGE_CLAP_ZERO_TAIL=1` restores the pre-fix `Finite(0)` tail.
//! * `ABRAS_SABOTAGE_CLAP_NO_DRAIN=1` restores the pre-fix stop-with-a-full
//!   ring, so contract 2 goes red.
//!
//! One test function: `clap_entry` init and `ABRAS_DAEMON_SOCKET` are
//! process-global, and the phases must run in order against one mock.

// The shared mock relay is a Unix-socket server, so this target is Unix-only.
#![cfg(unix)]

mod support;

#[path = "../../abras-relay-plugin/tests/common/mod.rs"]
mod common;

use std::sync::Once;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use common::{MockConfig, MockRelay};
use support::{
    EventQueue, Harness, PROCESS_CONTINUE, Ports, entry_deinit, entry_init, host_params,
};

/// The mock's own timeout for a teardown observation; generous because the
/// worker thread is scheduled against the test thread.
const TIMEOUT: Duration = Duration::from_secs(2);

const RATE: f64 = 48_000.0;
const BLOCK: u32 = 64;
const QUEUED_BLOCKS: usize = 32;
const PRIME_FRAMES: u64 = BLOCK as u64;
const DRAINED_FRAMES: u64 = ((QUEUED_BLOCKS as u64) + 1) * PRIME_FRAMES;

fn init() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        assert!(entry_init(), "clap_entry.init returned false");
    });
}

/// Wait for `frames` consumed by the daemon, polling fast enough to catch the
/// worker just after a send (the drain handshake below relies on it).
fn wait_for_frames(mock: &MockRelay, frames: u64) -> bool {
    let deadline = Instant::now() + TIMEOUT;
    while Instant::now() < deadline {
        if mock.frames() >= frames {
            return true;
        }
        std::thread::sleep(Duration::from_micros(100));
    }
    mock.frames() >= frames
}

/// Wait until the mock has no live PCM session.
fn wait_for_session_closed(mock: &MockRelay) -> bool {
    let deadline = Instant::now() + TIMEOUT;
    while Instant::now() < deadline {
        if !mock.stats.session_live.load(Ordering::SeqCst) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    !mock.stats.session_live.load(Ordering::SeqCst)
}

fn live_config() -> MockConfig {
    MockConfig {
        // A short PDC so the delay line primes inside one block.
        latency_samples: 4,
        pre_roll_frames: 0,
        quantum: 512,
        queue_frames: 4_800,
        ..MockConfig::default()
    }
}

fn fill(ports: &mut Ports, base: usize) {
    let left: Vec<f32> = (0..BLOCK as usize)
        .map(|frame| (base + frame) as f32 * 1e-4)
        .collect();
    let right: Vec<f32> = (0..BLOCK as usize)
        .map(|frame| -((base + frame) as f32) * 1e-4)
        .collect();
    ports.set_input(&left, &right);
}

#[test]
fn the_clap_shell_reports_its_tail_and_drains_audio_before_teardown() {
    init();
    let mock = MockRelay::start(live_config());
    // SAFETY: single-threaded test setup, no concurrent env access.
    unsafe {
        std::env::set_var("ABRAS_DAEMON_SOCKET", mock.control_path());
    }

    let harness = Harness::new(Some(host_params()));
    let silent = EventQueue::new(&[]);
    let mut ports = Ports::new(BLOCK as usize);

    // ---- 1. The tail is the PDC delay line ------------------------------
    assert!(harness.activate(RATE, 1, BLOCK), "activate failed");
    let pdc = mock.config.pdc_frames();
    assert_eq!(pdc, 4);
    assert_eq!(
        harness.tail_frames(),
        pdc,
        "clap.tail must be the PDC delay-line length: the dry output keeps \
         sounding for pdc_frames after the host's input stops"
    );
    assert!(harness.start_processing());
    assert_eq!(
        harness.process(&mut ports, BLOCK, &silent),
        PROCESS_CONTINUE
    );
    harness.stop_processing();
    harness.deactivate();
    assert_eq!(
        harness.tail_frames(),
        0,
        "an inactive plugin advertises no tail"
    );

    // ---- 2. Deactivation drains audio already rendered ------------------
    assert!(harness.activate(RATE, 1, BLOCK), "activate failed");
    assert!(harness.start_processing());
    let before = mock.frames();

    // Prime one block and wait until the daemon consumed it. That observation
    // pins the worker just after a send, i.e. about to sleep for its 2 ms tick
    // with an empty ring.
    fill(&mut ports, 0);
    assert_eq!(
        harness.process(&mut ports, BLOCK, &silent),
        PROCESS_CONTINUE
    );
    assert!(
        wait_for_frames(&mock, before + PRIME_FRAMES),
        "the priming block never reached the daemon"
    );

    // Queue more audio and immediately deactivate. The worker is in its
    // inter-tick sleep, so deactivation must drain the ring itself before it
    // stops the worker; the pre-fix path discards these frames.
    for block in 0..QUEUED_BLOCKS {
        fill(&mut ports, (block + 1) * BLOCK as usize);
        assert_eq!(
            harness.process(&mut ports, BLOCK, &silent),
            PROCESS_CONTINUE
        );
    }
    harness.stop_processing();
    harness.deactivate();
    assert!(
        wait_for_session_closed(&mock),
        "deactivation must close the daemon session"
    );
    assert!(
        wait_for_frames(&mock, before + DRAINED_FRAMES),
        "deactivation dropped queued audio: the daemon consumed {} of {} frames",
        mock.frames() - before,
        DRAINED_FRAMES
    );
    assert_eq!(
        mock.frames(),
        before + DRAINED_FRAMES,
        "every frame the host rendered while active must reach the daemon"
    );

    // ---- 3. Destroy without deactivate closes the session ---------------
    {
        let doomed = Harness::new(Some(host_params()));
        assert!(doomed.activate(RATE, 1, BLOCK), "activate failed");
        assert!(doomed.start_processing());
        assert_eq!(doomed.process(&mut ports, BLOCK, &silent), PROCESS_CONTINUE);
        assert!(
            mock.stats.session_live.load(Ordering::SeqCst),
            "the doomed plugin never opened a daemon session"
        );
        // No stop_processing, no deactivate: dropping the harness calls the
        // CLAP destroy entry point on an active plugin.
    }
    assert!(
        wait_for_session_closed(&mock),
        "destroying an active plugin leaked the daemon session"
    );

    drop(harness);
    entry_deinit();
    drop(mock);
}
