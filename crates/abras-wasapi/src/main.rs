//! `abras-wasapi-daemon`: the Windows system-audio daemon.
//!
//! Loopback capture of the default render endpoint → Plus binaural renderer →
//! the same endpoint. The shared control/PCM plane is served on both
//! platforms: a Unix-domain socket on Unix, a named pipe on Windows (owner-only
//! DACL, remote clients refused, first-instance flag). The Windows wiring is
//! local to this binary because `abras_wasapi::daemon` is still Unix-gated.

use std::path::PathBuf;
use std::process::ExitCode;
#[cfg(any(unix, windows))]
use std::sync::atomic::AtomicBool;

use clap::{Parser, ValueEnum};

use abras_daemon_core::backend::BackendConfig;
use abras_daemon_core::signal;
use abras_wasapi::backend::{WasapiBackend, WasapiDevice};
use abras_wasapi::engine::{self, EngineStats};
use abras_wasapi::negotiate::{WasapiFormat, WasapiMode, frames_for, negotiate_system_daemon};
use abras_wasapi::platform::PlatformDevice;
use abras_wasapi::processor::{Bypass, FrameProcessor, PlusProcessor};

#[derive(Copy, Clone, Debug, ValueEnum)]
enum Mode {
    Shared,
    Exclusive,
}

impl From<Mode> for WasapiMode {
    fn from(mode: Mode) -> Self {
        match mode {
            Mode::Shared => WasapiMode::Shared,
            Mode::Exclusive => WasapiMode::Exclusive,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "abras-wasapi-daemon",
    version,
    about = "ABRAS Windows system-audio daemon: default-endpoint loopback -> binaural render"
)]
struct Args {
    /// Engine sample rate. In shared mode the endpoint mix rate is
    /// authoritative: a differing rate is resampled in both directions and
    /// reported, and negotiate() adds one device period (plus one resampler
    /// period when the rates differ) to the published latency.
    #[arg(long, default_value_t = 48_000)]
    rate: u32,
    /// Device period in milliseconds (clamped to 3..=20).
    #[arg(long, default_value_t = 10)]
    period_ms: u32,
    /// Stream mode. Exclusive is refused for the system daemon: its loopback
    /// capture is shared-mode only on the render endpoint.
    #[arg(long, value_enum, default_value_t = Mode::Shared)]
    mode: Mode,
    /// Render queue target in milliseconds.
    #[arg(long, default_value_t = 100)]
    queue_ms: u32,
    /// Bit-exact pass-through instead of the Plus renderer (diagnostics).
    #[arg(long)]
    bypass: bool,
    /// Control endpoint override: a Unix socket path, or a Windows pipe name
    /// such as `\\.\pipe\abras-relay-<user>-<instance>`. The default is the
    /// shared runtime directory on Unix and `ABRAS_RELAY_PIPE` /
    /// `ABRAS_RELAY_INSTANCE` (else `default`) on Windows.
    #[arg(long)]
    ipc_socket: Option<PathBuf>,
    /// Print the requested negotiation and exit without opening a device.
    #[arg(long)]
    print_config: bool,
    /// Stop after this many device periods (0 = run until a signal).
    #[arg(long, default_value_t = 0)]
    periods: u64,
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("abras-wasapi-daemon: {message}");
            ExitCode::from(2)
        }
    }
}

fn run(args: Args) -> Result<(), String> {
    let period_frames = frames_for(args.rate, args.period_ms);
    let mut processor: Box<dyn FrameProcessor> = if args.bypass {
        Box::new(Bypass)
    } else {
        Box::new(
            PlusProcessor::new(args.rate, period_frames as usize)
                .map_err(|error| format!("could not build the Plus renderer: {error}"))?,
        )
    };
    let engine_latency = u32::try_from(processor.latency_samples()).unwrap_or(u32::MAX);
    let requested = negotiate_system_daemon(
        args.mode.into(),
        WasapiFormat::f32_stereo(args.rate),
        args.rate,
        args.period_ms,
        engine_latency,
    )
    .map_err(|error| error.to_string())?;

    if args.print_config {
        println!("{}", engine::config_text(&requested));
        return Ok(());
    }

    let stop = signal::install().map_err(|error| error.to_string())?;
    let device = PlatformDevice::open_default().map_err(|error| error.to_string())?;
    let queue_frames = u32::try_from(u64::from(args.rate) * u64::from(args.queue_ms) / 1000)
        .unwrap_or(u32::MAX)
        .max(period_frames * 2);
    let config = BackendConfig {
        sample_rate: args.rate,
        period_frames,
        queue_frames,
        latency_frames: engine_latency,
        channels: 2,
    };
    let mut backend = WasapiBackend::open_with(&config, device, args.mode.into(), args.period_ms)
        .map_err(|error| error.to_string())?;
    let periods = (args.periods > 0).then_some(args.periods);

    #[cfg(unix)]
    run_with_control(
        &mut backend,
        &mut processor,
        periods,
        &stop,
        args.ipc_socket,
        if args.bypass { "bypass" } else { "plus" },
        if args.bypass { "none" } else { "studio" },
    )?;
    #[cfg(windows)]
    run_with_control(
        &mut backend,
        &mut processor,
        periods,
        &stop,
        args.ipc_socket,
        if args.bypass { "bypass" } else { "plus" },
        if args.bypass { "none" } else { "studio" },
    )?;
    #[cfg(not(any(unix, windows)))]
    {
        let stats = engine::run(&mut backend, &mut processor, periods, &stop, |_| {})
            .map_err(|error| error.to_string())?;
        print_summary(&stats);
        eprintln!(
            "abras-wasapi-daemon: no control transport on this platform \
             (Unix sockets and Windows named pipes only)"
        );
    }
    Ok(())
}

#[cfg(unix)]
fn run_with_control(
    backend: &mut WasapiBackend<PlatformDevice>,
    processor: &mut dyn FrameProcessor,
    periods: Option<u64>,
    stop: &AtomicBool,
    ipc_socket: Option<PathBuf>,
    renderer: &str,
    profile: &str,
) -> Result<(), String> {
    let socket = ipc_socket
        .or_else(abras_daemon_core::ipc::default_socket_path)
        .ok_or_else(|| {
            "no runtime dir for the control socket; set XDG_RUNTIME_DIR or pass --ipc-socket"
                .to_string()
        })?;
    let control = abras_wasapi::daemon::control_state(backend, renderer, profile);
    let server =
        abras_wasapi::daemon::serve(&socket, control.clone()).map_err(|error| error.to_string())?;
    control.update(|state| {
        state.capture_state = "live".to_string();
        state.playback_state = "live".to_string();
    });

    let mut blocks = 0_u64;
    let mut frames = 0_u64;
    let mut peak_l = 0.0_f32;
    let mut peak_r = 0.0_f32;
    let stats = engine::run(backend, processor, periods, stop, |report| {
        blocks += 1;
        frames += report.frames as u64;
        peak_l = peak_l.max(report.peak_l);
        peak_r = peak_r.max(report.peak_r);
        abras_wasapi::daemon::publish(&control, blocks, frames, peak_l, peak_r, report);
    })
    .map_err(|error| error.to_string())?;
    server.stop();
    print_summary(&stats);
    Ok(())
}

/// The Windows control path: the named-pipe transport, wired here because
/// `abras_wasapi::daemon` is Unix-gated. The control state, the relay
/// snapshot, and the published telemetry are the same values the Unix helper
/// builds, so a client sees one protocol on both platforms.
#[cfg(windows)]
fn run_with_control(
    backend: &mut WasapiBackend<PlatformDevice>,
    processor: &mut dyn FrameProcessor,
    periods: Option<u64>,
    stop: &AtomicBool,
    ipc_socket: Option<PathBuf>,
    renderer: &str,
    profile: &str,
) -> Result<(), String> {
    let pipe = ipc_socket
        .or_else(abras_daemon_core::ipc::default_socket_path)
        .ok_or_else(|| {
            "no pipe name for the control channel; set ABRAS_RELAY_PIPE or pass --ipc-socket"
                .to_string()
        })?;
    let control = control_state(backend, renderer, profile);
    let server = serve(&pipe, control.clone())?;
    control.update(|state| {
        state.capture_state = "live".to_string();
        state.playback_state = "live".to_string();
    });

    let mut blocks = 0_u64;
    let mut frames = 0_u64;
    let mut peak_l = 0.0_f32;
    let mut peak_r = 0.0_f32;
    let stats = engine::run(backend, processor, periods, stop, |report| {
        blocks += 1;
        frames += report.frames as u64;
        peak_l = peak_l.max(report.peak_l);
        peak_r = peak_r.max(report.peak_r);
        publish(&control, blocks, frames, peak_l, peak_r, report);
    })
    .map_err(|error| error.to_string())?;
    server.stop();
    print_summary(&stats);
    Ok(())
}

/// The control state a client sees before the first block (mirror of
/// `abras_wasapi::daemon::control_state`).
#[cfg(windows)]
fn control_state(
    backend: &WasapiBackend<impl WasapiDevice>,
    renderer: &str,
    profile: &str,
) -> std::sync::Arc<abras_daemon_core::ipc::ControlState> {
    use abras_daemon_core::ipc::{ControlState, DaemonState};

    let negotiated = backend.negotiated();
    std::sync::Arc::new(ControlState::new(DaemonState {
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

/// Bind the named pipe and serve the version-1 plane plus the version-2 relay
/// handshake (mirror of `abras_wasapi::daemon::serve`).
#[cfg(windows)]
fn serve(
    pipe: &std::path::Path,
    control: std::sync::Arc<abras_daemon_core::ipc::ControlState>,
) -> Result<abras_daemon_core::ipc::IpcServer, String> {
    use abras_daemon_core::relay::RelayState;

    let snapshot = control.snapshot();
    let relay = RelayState::from_snapshot(
        snapshot.sample_rate,
        snapshot.quantum,
        u32::try_from(snapshot.latency_samples).unwrap_or(u32::MAX),
    );
    abras_daemon_core::ipc::IpcServer::start_with_relay(pipe, control, relay)
        .map_err(|error| format!("control pipe {}: {error}", pipe.display()))
}

/// Publish one period of live telemetry (mirror of
/// `abras_wasapi::daemon::publish`).
#[cfg(windows)]
fn publish(
    control: &abras_daemon_core::ipc::ControlState,
    periods: u64,
    input_frames: u64,
    peak_l: f32,
    peak_r: f32,
    report: &abras_wasapi::backend::PeriodReport,
) {
    use abras_daemon_core::ipc::BlockTelemetry;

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

fn print_summary(stats: &EngineStats) {
    println!(
        "abras-wasapi-daemon: {} periods, {} frames, underruns {}, overruns {}, drift {:.2} ppm",
        stats.periods,
        stats.input_frames,
        stats.underrun_frames,
        stats.overrun_frames,
        stats.drift_ppm
    );
}
