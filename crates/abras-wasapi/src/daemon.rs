//! The daemon surface: control state, the control/relay server, and telemetry.
//!
//! This module is Unix-only because `abras-daemon-core`'s control and PCM
//! listeners are Unix-domain (`IpcServer`). The WASAPI device and the engine
//! loop are platform-neutral and compile everywhere; on Windows the daemon
//! binary runs the audio path without a control socket until the shared crate
//! grows a named-pipe transport (a daemon-core item, not an abras-wasapi one).

use std::path::Path;
use std::sync::Arc;

use abras_daemon_core::ipc::{BlockTelemetry, ControlState, DaemonState, IpcServer};
use abras_daemon_core::relay::RelayState;

use crate::backend::{PeriodReport, WasapiBackend, WasapiDevice};
use crate::negotiate::WasapiError;

/// Build the control state a client sees before the first block: the honored
/// negotiation, the renderer label, and the published latency.
#[must_use]
pub fn control_state(
    backend: &WasapiBackend<impl WasapiDevice>,
    renderer: &str,
    profile: &str,
) -> Arc<ControlState> {
    let negotiated = backend.negotiated();
    Arc::new(ControlState::new(DaemonState {
        sample_rate: negotiated.engine_rate,
        quantum: negotiated.engine_period_frames(),
        latency_samples: negotiated.latency_frames as usize,
        renderer: renderer.to_string(),
        profile: profile.to_string(),
        capture_state: "connecting".to_string(),
        playback_state: "connecting".to_string(),
        ..DaemonState::default()
    }))
}

/// Bind the control socket and serve the version-1 plane plus the version-2
/// relay handshake. No selector is attached: the runtime room/head commands
/// answer with the shared crate's named `this daemon has no selector` error,
/// and every other relay command behaves as it does on the PipeWire daemon.
pub fn serve(socket: &Path, control: Arc<ControlState>) -> Result<IpcServer, WasapiError> {
    let snapshot = control.snapshot();
    let relay = RelayState::from_snapshot(
        snapshot.sample_rate,
        snapshot.quantum,
        u32::try_from(snapshot.latency_samples).unwrap_or(u32::MAX),
    );
    IpcServer::start_with_relay(socket, control, relay).map_err(|error| WasapiError::Backend {
        detail: format!("control socket {}: {error}", socket.display()),
    })
}

/// Publish one period of live telemetry into the shared control state.
pub fn publish(
    control: &ControlState,
    periods: u64,
    input_frames: u64,
    peak_l: f32,
    peak_r: f32,
    report: &PeriodReport,
) {
    control.publish_block_telemetry(&BlockTelemetry {
        blocks: periods,
        input_frames,
        output_frames: input_frames,
        overrun_frames: report.overrun_frames,
        underrun_frames: report.underrun_frames,
        format_errors: 0,
        peak_l: f64::from(peak_l),
        peak_r: f64::from(peak_r),
        integrated_lufs: None,
        level_match_db: None,
        rendered_blocks: periods,
        crossfade_samples: 1,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine;
    use crate::processor::Bypass;
    use crate::test_support::{ScriptedDevice, open};
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    fn socket_path() -> std::path::PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "abras-wasapi-test-{}-{}.sock",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ))
    }

    #[test]
    fn control_state_reports_the_negotiated_numbers() {
        let (device, _) = ScriptedDevice::new(0);
        let backend = open(device);
        let control = control_state(&backend, "bypass", "none");
        let state = control.snapshot();
        assert_eq!(state.sample_rate, 48_000);
        assert_eq!(state.quantum, 480);
        assert_eq!(state.latency_samples, 1_201);
        assert_eq!(state.renderer, "bypass");
    }

    #[test]
    fn control_state_publishes_the_engine_quantum_when_resampling() {
        let (device, _) = ScriptedDevice::at_rate(44_100, 0);
        let backend = open(device);
        assert!(backend.negotiated().resample);
        let control = control_state(&backend, "bypass", "none");
        let state = control.snapshot();
        // The device period is 441 frames at 44.1 kHz, but `sample_rate` is the
        // engine's 48 kHz, so the published quantum must be the engine period.
        assert_eq!(state.sample_rate, 48_000);
        assert_eq!(backend.negotiated().period_frames, 441);
        assert_eq!(state.quantum, 480);
        assert_eq!(state.latency_samples, 1_603);
    }

    #[test]
    fn control_socket_serves_state_and_cleans_up() {
        let path = socket_path();
        let _ = std::fs::remove_file(&path);
        let (device, _) = ScriptedDevice::new(10_000);
        let mut backend = open(device);
        let control = control_state(&backend, "bypass", "none");
        let server = serve(&path, control.clone()).expect("the control socket binds");

        let stop = Arc::new(AtomicBool::new(false));
        let thread_control = control.clone();
        let thread_stop = stop.clone();
        let handle = std::thread::spawn(move || {
            let mut periods = 0u64;
            let mut frames = 0u64;
            engine::run(
                &mut backend,
                &mut Bypass,
                Some(1_000),
                &thread_stop,
                |report| {
                    periods += 1;
                    frames += report.frames as u64;
                    publish(
                        &thread_control,
                        periods,
                        frames,
                        report.peak_l,
                        report.peak_r,
                        report,
                    );
                },
            )
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut stream = loop {
            match UnixStream::connect(&path) {
                Ok(stream) => break stream,
                Err(_) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("could not connect to {}: {error}", path.display()),
            }
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        stream
            .write_all(b"{\"v\":1,\"id\":7,\"cmd\":\"state\"}\n")
            .unwrap();
        let mut line = String::new();
        BufReader::new(stream).read_line(&mut line).unwrap();
        let reply: serde_json::Value = serde_json::from_str(&line).expect("the reply is JSON");
        assert_eq!(reply["v"], 1);
        assert_eq!(reply["id"], 7);
        assert_eq!(reply["ok"], true);
        assert_eq!(reply["state"]["sample_rate"], 48_000);
        assert_eq!(reply["state"]["quantum"], 480);
        assert_eq!(reply["state"]["latency_samples"], 1_201);
        assert!(reply["state"]["blocks"].as_u64().unwrap() > 0);

        stop.store(true, Ordering::SeqCst);
        let stats = handle.join().unwrap().expect("the engine ran");
        assert!(stats.periods > 0);
        server.stop();
        assert!(!path.exists(), "the socket file survived stop");
    }

    #[test]
    fn pump_sabotage_is_off_by_default() {
        // The engine transform test in `engine` is the discriminating test;
        // this one guards the default so a leaked env cannot silently disable
        // processing in a normal run.
        assert!(!crate::engine::pump_sabotage());
    }

    #[test]
    fn serve_refuses_a_path_that_is_not_a_socket() {
        let path = socket_path();
        std::fs::write(&path, b"not a socket").unwrap();
        let (device, _) = ScriptedDevice::new(0);
        let backend = open(device);
        let control = control_state(&backend, "bypass", "none");
        assert!(serve(&path, control).is_err());
        let _ = std::fs::remove_file(&path);
    }
}
