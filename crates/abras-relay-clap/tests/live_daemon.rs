//! The shell against a live relay daemon (the loopback mock the
//! `abras-relay-plugin` contract tests use).
//!
//! A separate test binary from `null_host.rs` because `ABRAS_DAEMON_SOCKET` is
//! process-global: this one points at the mock, that one at a nonexistent path,
//! and neither can see the other.
//!
//! What only a live session can prove:
//! * the daemon's `list_sources` reaches `clap.params` (step ranges, labels) and
//!   the host is asked for a rescan;
//! * the daemon's `pdc_frames` reaches `clap.latency`, and the dry path is
//!   delayed by exactly that many samples;
//! * parameter events are applied at their sample offset: a bypass at frame 128
//!   of a 512-frame block sends exactly the first 128 frames to the daemon, not
//!   the whole block and not none of it;
//! * a state blob queued between activations wins over the parameter bank at
//!   the next activation.

// The shared mock relay is a Unix-socket server, so this target is Unix-only.
#![cfg(unix)]

mod support;

#[path = "../../abras-relay-plugin/tests/common/mod.rs"]
mod common;

use std::sync::atomic::Ordering;
use std::time::Duration;

use abras_alloc_gate::CountingAllocator;
use clap_sys::ext::params::CLAP_PARAM_RESCAN_ALL;

use common::{MockConfig, MockRelay, wait_until};
use support::{
    EventQueue, Harness, PROCESS_CONTINUE, Ports, RESCAN_FLAGS, entry_deinit, entry_init,
    host_params,
};

#[global_allocator]
static ALLOCATOR: CountingAllocator = abras_alloc_gate::GLOBAL;

const ROOM: u32 = 0;
const HEAD: u32 = 1;
const BYPASS: u32 = 3;

fn ramp(frames: usize) -> (Vec<f32>, Vec<f32>) {
    let left = (0..frames).map(|frame| frame as f32 * 0.001).collect();
    let right = (0..frames)
        .map(|frame| 0.5 + frame as f32 * 0.001)
        .collect();
    (left, right)
}

#[test]
fn a_live_session_reaches_the_host_through_the_clap_shell() {
    let config = MockConfig {
        // A short PDC so the delay line primes inside one test block.
        latency_samples: 4,
        pre_roll_frames: 0,
        quantum: 512,
        queue_frames: 4_800,
        rooms: vec![
            ("anechoic".into(), "Anechoic".into()),
            ("studio".into(), "Studio".into()),
        ],
        heads: vec![
            ("synth".into(), "synth".into()),
            ("hutubs-0001".into(), "measured".into()),
        ],
        ..MockConfig::default()
    };
    let mock = MockRelay::start(config);
    // SAFETY: single-threaded test setup, no concurrent env access.
    unsafe {
        std::env::set_var("ABRAS_DAEMON_SOCKET", mock.control_path());
    }

    assert!(entry_init());
    let harness = Harness::new(Some(host_params()));

    // Before the handshake the shell knows one step per selector.
    assert_eq!(harness.param_info(ROOM).unwrap().max_value, 0.0);

    // ---- activation opens the session and publishes what it learned ------
    assert!(harness.activate(48_000.0, 1, 512), "activate failed");
    let pdc = mock.config.pdc_frames();
    assert_eq!(pdc, 4);
    assert_eq!(harness.latency_frames(), pdc);

    let rescan = RESCAN_FLAGS.load(Ordering::SeqCst);
    assert_eq!(
        rescan & CLAP_PARAM_RESCAN_ALL,
        CLAP_PARAM_RESCAN_ALL,
        "the host was not asked for a full parameter rescan (flags {rescan:#x})"
    );
    let room = harness.param_info(ROOM).expect("room descriptor");
    assert_eq!((room.min_value, room.max_value), (0.0, 1.0));
    assert_eq!(harness.param_info(HEAD).unwrap().max_value, 1.0);
    assert_eq!(harness.param_text(ROOM, 0.0).as_deref(), Some("Anechoic"));
    assert_eq!(harness.param_text(ROOM, 1.0).as_deref(), Some("Studio"));
    assert_eq!(harness.param_value(ROOM), Some(0.0));
    assert!(harness.start_processing());

    let mut ports = Ports::new(512);
    let (left, right) = ramp(512);
    ports.set_input(&left, &right);
    let silent = EventQueue::new(&[]);

    // ---- the dry path is delayed by exactly the reported PDC -------------
    assert_eq!(harness.process(&mut ports, 512, &silent), PROCESS_CONTINUE);
    assert_eq!(&ports.output_l()[..pdc as usize], vec![0.0; pdc as usize]);
    assert_eq!(
        &ports.output_l()[pdc as usize..],
        &left[..512 - pdc as usize]
    );
    assert_eq!(
        &ports.output_r()[pdc as usize..],
        &right[..512 - pdc as usize]
    );
    assert!(
        wait_until(Duration::from_secs(2), || mock.frames() >= 512),
        "the daemon only received {} frames",
        mock.frames()
    );

    // ---- sample-accurate parameter application ---------------------------
    // A bypassed block pushes nothing. (The core also clears its ring when
    // bypass engages, so the offset test below releases bypass instead of
    // engaging it: engaging would discard whatever the pre-event segment
    // pushed, whatever the shell did.)
    let bypass_on = EventQueue::new(&[(0, BYPASS, 1.0)]);
    assert_eq!(
        harness.process(&mut ports, 512, &bypass_on),
        PROCESS_CONTINUE
    );
    assert_eq!(harness.param_value(BYPASS), Some(1.0));
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(
        mock.frames(),
        512,
        "a fully bypassed block must not send audio"
    );

    // Release bypass at frame 128 of the next block: frames [0,128) stay
    // bypassed, [128,512) are pushed, so exactly 384 reach the daemon.
    // Block-start application would push all 512; block-end none at all.
    let bypass_off = EventQueue::new(&[(128, BYPASS, 0.0)]);
    assert_eq!(
        harness.process(&mut ports, 512, &bypass_off),
        PROCESS_CONTINUE
    );
    assert_eq!(harness.param_value(BYPASS), Some(0.0));
    assert!(
        wait_until(Duration::from_secs(2), || mock.frames() >= 896),
        "the daemon received {} frames, expected 896 (512 + 384)",
        mock.frames()
    );
    std::thread::sleep(Duration::from_millis(150));
    assert_eq!(
        mock.frames(),
        896,
        "releasing bypass at frame 128 must push exactly 384 of the block's frames"
    );

    // ---- the selection reaches the daemon and the host state -------------
    let studio = EventQueue::new(&[(0, ROOM, 1.0)]);
    assert_eq!(harness.process(&mut ports, 512, &studio), PROCESS_CONTINUE);
    assert_eq!(harness.param_value(ROOM), Some(1.0));
    let state: serde_json::Value =
        serde_json::from_slice(&harness.save_state()).expect("state must be JSON");
    assert_eq!(state["room"], "studio");
    assert_eq!(state["bypass"], false);
    assert!(
        wait_until(Duration::from_secs(2), || {
            mock.stats
                .commands
                .lock()
                .map(|commands| commands.iter().any(|command| command.cmd == "set_room"))
                .unwrap_or(false)
        }),
        "the shell never sent set_room to the daemon"
    );

    harness.stop_processing();
    harness.deactivate();
    assert_eq!(harness.latency_frames(), 0);

    // ---- a queued state blob wins at the next activation -----------------
    assert!(harness.load_state(
        br#"{"schema":"abras-relay-state/1","room":"anechoic","head":"hutubs-0001","meter":true,"bypass":false}"#
    ));
    assert!(harness.activate(48_000.0, 1, 512));
    assert_eq!(
        harness.param_value(ROOM),
        Some(0.0),
        "the restored `anechoic` must win over the bank's `studio`"
    );
    assert_eq!(harness.param_value(HEAD), Some(1.0));
    assert_eq!(harness.param_value(BYPASS), Some(0.0));
    assert!(
        mock.sessions() >= 2,
        "the daemon saw {} sessions",
        mock.sessions()
    );

    harness.deactivate();
    drop(harness);
    entry_deinit();
    drop(mock);
}
