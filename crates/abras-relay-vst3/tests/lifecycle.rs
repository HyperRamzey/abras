//! Teardown lifecycle through the host ABI.
//!
//! Five contracts, each pinned against the loopback daemon's own view:
//!
//! 1. `IPluginBase::terminate` releases the worker and the daemon session.
//! 2. Dropping the last component reference without deactivating does the same
//!    (a host that never calls `setActive(0)` must not leak a worker thread).
//! 3. `setActive(0)` drains audio the host already rendered into the ring
//!    before it stops the worker; deactivation may not silently discard it.
//! 4. `setActive(1)` after `setActive(0)` reopens the relay session. The SDK
//!    marks `setupProcessing` `[UI-thread & (Initialized | Connected)]` and
//!    `setActive` `[UI-thread & Setup Done]`, so a host may toggle activation
//!    without repeating the setup call.
//! 5. `setupProcessing` while the processor is active is refused: the SDK calls
//!    it in the disabled state, and serving it would borrow the core against a
//!    running `process`.
//!
//! Sabotage legs (read at construction; the release stub ignores them):
//!
//! - `ABRAS_SABOTAGE_VST3_NO_TEARDOWN=1` restores the pre-fix no-op
//!   `terminate`/`Drop`: the worker and PCM session stay open.
//! - `ABRAS_SABOTAGE_VST3_NO_DRAIN=1` restores the pre-fix deactivation that
//!   stopped the worker with audio still queued.
//! - `ABRAS_SABOTAGE_VST3_NO_REOPEN=1` restores the pre-fix activation that
//!   stayed a dry monitor after a deactivate/reactivate cycle.
//! - `ABRAS_SABOTAGE_VST3_SETUP_ACTIVE=1` restores the pre-fix setup call that
//!   was served while the processor was active.
//!
//! Every test below is red under its leg and green without.

// The mock relay is a Unix-socket server, so this whole target is Unix-only.
#![cfg(unix)]

mod common;

use std::ptr;
use std::time::{Duration, Instant};

use abras_relay_vst3::create_processor;
use common::mock_relay::{MockConfig, MockRelay};
use common::{BusBuffers, process_data};
use vst3::{ComPtr, Steinberg::Vst::*, Steinberg::*};

/// The mock's own timeout for a teardown observation; generous because a
/// contended CI box schedules the worker thread against the test thread.
const TIMEOUT: Duration = Duration::from_secs(2);

/// Wait until the mock has exactly `expected` open PCM sessions.
fn wait_for_sessions(mock: &MockRelay, expected: u64) -> bool {
    let deadline = Instant::now() + TIMEOUT;
    while Instant::now() < deadline {
        if mock.open_sessions() == expected {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    mock.open_sessions() == expected
}

/// Wait for `frames` consumed by the daemon, polling fast enough to catch the
/// worker just after a send (see the drain test's tick handshake).
fn wait_for_frames(mock: &MockRelay, frames: u64) -> bool {
    let deadline = Instant::now() + TIMEOUT;
    while Instant::now() < deadline {
        if mock.audio_frames() >= frames {
            return true;
        }
        std::thread::sleep(Duration::from_micros(100));
    }
    mock.audio_frames() >= frames
}

unsafe fn setup(audio: &ComPtr<IAudioProcessor>, block: i32, rate: f64) {
    let mut setup = ProcessSetup {
        processMode: ProcessModes_::kRealtime as int32,
        symbolicSampleSize: SymbolicSampleSizes_::kSample32 as int32,
        maxSamplesPerBlock: block,
        sampleRate: rate,
    };
    // SAFETY: the caller owns the live component and follows the VST 3
    // setup contract.
    assert_eq!(unsafe { audio.setupProcessing(&mut setup) }, kResultOk);
}

#[test]
fn terminate_releases_the_worker_and_daemon_session() {
    let mock = MockRelay::start(MockConfig::default());
    let component = create_processor(mock.shell_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");

    // SAFETY: COM calls below follow the VST 3 lifecycle contract; the
    // component and its cast live for the whole test.
    unsafe {
        let rate = f64::from(mock.config().rate);
        setup(&audio, 64, rate);
        assert!(
            wait_for_sessions(&mock, 1),
            "setupProcessing must open one daemon session"
        );

        // terminate is the host's teardown call; it must join the worker and
        // close the PCM session even without a preceding setActive(0).
        assert_eq!(component.terminate(), kResultOk);
        assert!(
            wait_for_sessions(&mock, 0),
            "terminate leaked the daemon session ({} still open)",
            mock.open_sessions()
        );

        // Idempotent: a second terminate and a later deactivate are legal.
        assert_eq!(component.terminate(), kResultOk);
        assert_eq!(component.setActive(0), kResultOk);
    }
}

#[test]
fn dropping_the_component_without_deactivate_releases_the_worker() {
    let mock = MockRelay::start(MockConfig::default());

    {
        let component = create_processor(mock.shell_config()).expect("processor");
        let audio = component
            .cast::<IAudioProcessor>()
            .expect("IAudioProcessor");
        // SAFETY: COM call follows the VST 3 setup contract.
        unsafe {
            let rate = f64::from(mock.config().rate);
            setup(&audio, 64, rate);
        }
        assert!(
            wait_for_sessions(&mock, 1),
            "setupProcessing must open one daemon session"
        );
        // Both COM references fall out of scope here; the last release drops
        // the processor without any deactivate/terminate call.
    }

    assert!(
        wait_for_sessions(&mock, 0),
        "dropping the component leaked the daemon session ({} still open)",
        mock.open_sessions()
    );
}

#[test]
fn deactivation_drains_audio_queued_before_the_worker_stopped() {
    const FRAMES: usize = 64;
    const PRIME_BLOCKS: usize = 1;
    const QUEUED_BLOCKS: usize = 32;
    const TOTAL: u64 = ((PRIME_BLOCKS + QUEUED_BLOCKS) * FRAMES) as u64;

    let mock = MockRelay::start(MockConfig::default());
    let component = create_processor(mock.shell_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");

    // SAFETY: COM calls follow the VST 3 lifecycle contract.
    unsafe {
        let rate = f64::from(mock.config().rate);
        setup(&audio, FRAMES as i32, rate);
        assert_eq!(component.setActive(1), kResultOk);

        let mut input = BusBuffers::new(FRAMES);
        let mut output = BusBuffers::new(FRAMES);

        // Prime one block and wait until the daemon consumed it. That
        // observation pins the worker just after a send, i.e. about to sleep
        // for its 2 ms tick with an empty ring.
        for index in 0..FRAMES {
            input.channels[0][index] = index as f32 * 1e-3;
            input.channels[1][index] = -(index as f32) * 1e-3;
        }
        let mut data = process_data(FRAMES, &mut input, &mut output, ptr::null_mut());
        assert_eq!(audio.process(&mut data), kResultOk);
        assert!(
            wait_for_frames(&mock, FRAMES as u64),
            "the priming block never reached the daemon"
        );

        // Queue more audio and immediately deactivate. The worker is in its
        // inter-tick sleep, so deactivation must drain the ring itself before
        // it stops the worker; the pre-fix path discards these frames.
        for block in 0..QUEUED_BLOCKS {
            for index in 0..FRAMES {
                input.channels[0][index] = (block * FRAMES + index) as f32 * 1e-4;
                input.channels[1][index] = -((block * FRAMES + index) as f32) * 1e-4;
            }
            let mut data = process_data(FRAMES, &mut input, &mut output, ptr::null_mut());
            assert_eq!(audio.process(&mut data), kResultOk);
        }
        assert_eq!(component.setActive(0), kResultOk);
        assert!(
            wait_for_sessions(&mock, 0),
            "deactivation must close the daemon session"
        );
    }

    assert!(
        wait_for_frames(&mock, TOTAL),
        "deactivation dropped queued audio: the daemon consumed {} of {TOTAL} frames",
        mock.audio_frames()
    );
    assert_eq!(
        mock.audio_frames(),
        TOTAL,
        "every frame the host rendered while active must reach the daemon"
    );
}

#[test]
fn reactivation_reopens_the_relay_session() {
    const FRAMES: usize = 64;

    let mock = MockRelay::start(MockConfig::default());
    let component = create_processor(mock.shell_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");

    // SAFETY: COM calls follow the VST 3 lifecycle contract; the component
    // and its cast live for the whole test.
    unsafe {
        let rate = f64::from(mock.config().rate);
        setup(&audio, FRAMES as i32, rate);
        assert_eq!(component.setActive(1), kResultOk);

        let mut input = BusBuffers::new(FRAMES);
        let mut output = BusBuffers::new(FRAMES);
        for index in 0..FRAMES {
            input.channels[0][index] = index as f32 * 1e-3;
            input.channels[1][index] = -(index as f32) * 1e-3;
        }
        let mut data = process_data(FRAMES, &mut input, &mut output, ptr::null_mut());
        assert_eq!(audio.process(&mut data), kResultOk);
        assert!(
            wait_for_frames(&mock, FRAMES as u64),
            "the first activation never reached the daemon"
        );

        // Deactivate, then re-activate without a new setupProcessing. A host
        // is allowed to do this: `setActive` is `[UI-thread & Setup Done]`,
        // setup is done once for the component, not once per activation.
        assert_eq!(component.setActive(0), kResultOk);
        assert!(
            wait_for_sessions(&mock, 0),
            "deactivation must close the daemon session"
        );
        assert_eq!(component.setActive(1), kResultOk);
        assert!(
            wait_for_sessions(&mock, 1),
            "setActive(1) after setActive(0) must reopen the relay session \
             (open sessions: {})",
            mock.open_sessions()
        );

        let mut data = process_data(FRAMES, &mut input, &mut output, ptr::null_mut());
        assert_eq!(audio.process(&mut data), kResultOk);
        assert!(
            wait_for_frames(&mock, 2 * FRAMES as u64),
            "audio rendered after reactivation never reached the daemon \
             ({} frames)",
            mock.audio_frames()
        );

        assert_eq!(component.setActive(0), kResultOk);
        assert!(
            wait_for_sessions(&mock, 0),
            "the reactivated session leaked after the final deactivation"
        );
    }
}

#[test]
fn setup_while_active_is_refused() {
    const FRAMES: usize = 64;

    let mock = MockRelay::start(MockConfig::default());
    let component = create_processor(mock.shell_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");

    // SAFETY: COM calls follow the VST 3 lifecycle contract; the component
    // and its cast live for the whole test.
    unsafe {
        let rate = f64::from(mock.config().rate);
        setup(&audio, FRAMES as i32, rate);
        assert_eq!(component.setActive(1), kResultOk);
        let latency = audio.getLatencySamples();

        // The SDK calls `setupProcessing` in the disabled state; a host that
        // calls it while active must be refused rather than served by
        // borrowing the core against the running process path.
        let mut again = ProcessSetup {
            processMode: ProcessModes_::kRealtime as int32,
            symbolicSampleSize: SymbolicSampleSizes_::kSample32 as int32,
            maxSamplesPerBlock: 32,
            sampleRate: rate / 2.0,
        };
        assert_eq!(
            audio.setupProcessing(&mut again),
            kResultFalse,
            "setupProcessing while active must be refused"
        );
        assert_eq!(
            audio.getLatencySamples(),
            latency,
            "a refused setup must not change the frozen PDC"
        );

        assert_eq!(component.setActive(0), kResultOk);
        assert!(
            wait_for_sessions(&mock, 0),
            "the refused setup left the daemon session open"
        );
    }
}
