//! The PipeWire stream graph: an `Audio/Sink` capture stream feeding the ABRAS
//! renderer, and a stereo playback stream feeding the target device.
//!
//! Rendering happens in the stream's `process` callback. The callback is *not*
//! registered with `RT_PROCESS`: the `pipewire` crate's callbacks are not
//! `Send`, and the renderer (`BinauralPlus`) has no documented `Send`/`Sync`
//! guarantee, so running them on PipeWire's data thread would be a data race
//! waiting to happen. Everything therefore runs on the main-loop thread, which
//! costs scheduling jitter but keeps the boundary honest. The ring between the
//! two callbacks absorbs that jitter.

use crate::config::{ResolvedRoom, RoomIrPlan, RoomSummary, SinkConfig};
use crate::error::{ConfigError, FormatError, RunError};
use crate::format::{
    SampleFormat, format_pod, frames_in_plane, frames_interleaved, parse_negotiated,
};
use crate::ipc::{
    self, AbSide, BlockTelemetry, ControlState, DaemonState, DaemonTracking, IpcServer, PcmFeed,
    PoseError, PoseTelemetry, TrackingSettings,
};
use crate::mapping::ChannelMap;
use crate::relay::{MeterStage, RelayMeters, RelayState, Selector, renderer_latency};
use crate::ring::StereoRing;
use crate::signal;
use abras_core::dsp::{CH_FC, MASK_STEREO, SLOTS};
use abras_core::limiter::{Cfg as LimiterCfg, Limiter};
use abras_core::loudness::LoudnessMeter;
use abras_core::mask::Speaker;
use abras_core::plus::{
    BinauralPlus, KernelBank, MeasuredHead, OpenTrackPump, PRE_DELAY_S, Renderer, RendererMode,
    SlotGeometry,
};
use abras_core::tracking::{Pose, TrackingStats};
use pipewire as pw;
use pw::context::ContextRc;
use pw::main_loop::MainLoopRc;
use pw::properties::PropertiesBox;
use pw::spa::buffer::Data;
use pw::spa::param::ParamType;
use pw::spa::pod::Pod;
use pw::spa::utils::Direction;
use pw::stream::{StreamBox, StreamFlags, StreamState};
use std::cell::RefCell;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Channels the sink's playback stream carries.
///
/// The renderer is binaural and [`Bridge::accept_format`] refuses any
/// negotiated playback width but this one, so the master limiter is built with
/// exactly this many planar channels: one delay line, gain and telemetry lane
/// per delivered channel. The configured *input* bed may be 5.1/7.1.4 (see
/// `ChannelMap`); that width is the dry downmix's, never the sink's.
pub(crate) const SINK_OUTPUT_CHANNELS: usize = 2;

/// What a live run should do besides running until interrupted.
#[derive(Debug, Clone, Default)]
pub struct ConnectOptions {
    /// Quit the main loop after this long. `None` runs until a stream error,
    /// SIGINT, or the process is killed.
    pub quit_after: Option<Duration>,
    /// Exit cleanly after this long with no control, PCM, or relay client.
    /// `None` (the default) never reaps; the GUI spawn path sets 120 s.
    pub idle_exit: Option<Duration>,
    /// The typed `--xtc*` flags the process started with, retained so a live
    /// `set_xtc` can refuse a value a typed flag pins (§2.5).
    pub xtc_explicit: abras_core::profile_bundle::ExplicitSources,
    /// Control socket path; `None` resolves [`ipc::default_socket_path`].
    pub ipc_socket: Option<PathBuf>,
    /// Insert the master limiter between the renderer and the output ring.
    /// Off by default: the daemon has always been a bit-exact monitoring sink,
    /// and only a limited chain can report a non-zero `gr_db` on the relay
    /// meter plane.
    pub limiter: bool,
}

/// Facts collected from one connection, printed by the binary.
#[derive(Debug, Clone)]
pub struct RunReport {
    pub capture_node_id: u32,
    pub playback_node_id: u32,
    pub capture_state: String,
    pub playback_state: String,
    pub negotiated: Option<String>,
    pub renderer: String,
    pub profile: String,
    /// Armed live processors and their latency (`processors:` line).
    pub processors: String,
    /// Post-limiter transducer stress assessment, when `--assess` armed it.
    pub transducer: Option<abras_core::transducer::TransducerAssessment>,
    /// Measured SOFA head the live stream rendered through, when one was configured.
    pub measured_head: Option<PathBuf>,
    /// Scanned OBJ head mesh the live stream rendered through, when one was configured.
    pub head_mesh: Option<PathBuf>,
    /// Room geometry the live stream rendered through, when one was selected.
    pub room: Option<RoomSummary>,
    /// Live tracking telemetry, when the daemon bound an OpenTrack pump.
    pub tracking: Option<DaemonTracking>,
    pub latency_samples: usize,
    pub sample_rate: u32,
    pub quantum: u32,
    pub ring_frames: usize,
    pub blocks: u64,
    pub input_frames: u64,
    pub output_frames: u64,
    pub overrun_frames: u64,
    pub underrun_frames: u64,
    pub format_errors: u64,
    pub last_error: Option<String>,
    /// The control socket this run served, if any.
    pub ipc_socket: Option<PathBuf>,
    /// Why the main loop returned: `signal`, `shutdown`, `idle`, `quit_after`,
    /// or `stream_error` (see [`ExitReason`]).
    pub exit_reason: &'static str,
}

impl RunReport {
    pub fn latency_ms(&self) -> f64 {
        1000.0 * self.latency_samples as f64 / f64::from(self.sample_rate)
    }

    pub fn quantum_ms(&self) -> f64 {
        1000.0 * f64::from(self.quantum) / f64::from(self.sample_rate)
    }

    /// Deterministic, human-readable summary. No timestamps.
    pub fn summary(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        writeln!(out, "pipewire: connected").unwrap();
        writeln!(
            out,
            "capture:  node id {}, state {} (Audio/Sink)",
            self.capture_node_id, self.capture_state
        )
        .unwrap();
        writeln!(
            out,
            "playback: node id {}, state {}",
            self.playback_node_id, self.playback_state
        )
        .unwrap();
        writeln!(
            out,
            "input:    {}",
            self.negotiated
                .as_deref()
                .unwrap_or("no format negotiated (node not configured)")
        )
        .unwrap();
        writeln!(
            out,
            "renderer: {} ({}), algorithmic latency {} samples ({:.3} ms at {} Hz)",
            self.renderer,
            self.profile,
            self.latency_samples,
            self.latency_ms(),
            self.sample_rate
        )
        .unwrap();
        writeln!(out, "processors: {}", self.processors).unwrap();
        if let Some(transducer) = &self.transducer {
            writeln!(out, "transducer: {}", transducer_line(transducer)).unwrap();
        }
        if let Some(path) = &self.measured_head {
            writeln!(out, "measured: {}", path.display()).unwrap();
        }
        if let Some(path) = &self.head_mesh
            && !crate::config::head_summary_omitted()
        {
            writeln!(out, "head:     mesh {}", path.display()).unwrap();
        }
        match &self.room {
            Some(room) => writeln!(out, "room:     {}", room.line()).unwrap(),
            None => writeln!(out, "room:     none (anechoic)").unwrap(),
        }
        if let Some(tracking) = &self.tracking
            && !crate::config::tracking_summary_omitted()
        {
            writeln!(
                out,
                "tracking: opentrack {}, stale {} ms, {} accepted, {} rejected, {} stale clears",
                tracking.addr,
                tracking.stale_ms,
                tracking.accepted,
                tracking.rejected,
                tracking.stale_clears
            )
            .unwrap();
        }
        writeln!(
            out,
            "graph:    quantum {} frames ({:.3} ms); ring {} frames",
            self.quantum,
            self.quantum_ms(),
            self.ring_frames
        )
        .unwrap();
        writeln!(
            out,
            "blocks:   {} rendered, {} input frames, {} output frames, {} overruns, {} underruns, {} format errors",
            self.blocks,
            self.input_frames,
            self.output_frames,
            self.overrun_frames,
            self.underrun_frames,
            self.format_errors
        )
        .unwrap();
        if let Some(error) = &self.last_error {
            writeln!(out, "error:    {error}").unwrap();
        }
        if let Some(path) = &self.ipc_socket {
            writeln!(out, "control:  {}", path.display()).unwrap();
        }
        writeln!(out, "exit:     {}", self.exit_reason).unwrap();
        out
    }
}

/// Why the live run's main loop returned, for [`RunReport::exit_reason`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitReason {
    /// SIGINT or SIGTERM set the process signal flag.
    Signal,
    /// A `{"cmd":"shutdown"}` control command set `ControlState::shutdown`.
    Shutdown,
    /// `--idle-exit-secs` elapsed with no control, PCM, or relay client.
    Idle,
    /// `--quit-after-ms` elapsed.
    QuitAfter,
    /// A stream or format error quit the loop.
    StreamError,
}

impl ExitReason {
    /// The stable report spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Signal => "signal",
            Self::Shutdown => "shutdown",
            Self::Idle => "idle",
            Self::QuitAfter => "quit_after",
            Self::StreamError => "stream_error",
        }
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_IGNORE_SHUTDOWN=1`: the control-plane shutdown
/// flag no longer ends the loop, so the predicate test reds. Test-only, read
/// once per process.
fn ignore_shutdown_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_IGNORE_SHUTDOWN")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// The single run-loop exit predicate polled by the 100 ms timer: SIGINT/SIGTERM,
/// an explicit `shutdown` command, and the idle reap each end the loop with
/// their own reason. A signal wins over a simultaneous shutdown or idle.
fn loop_exit_reason(signal: bool, shutdown: bool, idle: bool) -> Option<ExitReason> {
    if signal {
        Some(ExitReason::Signal)
    } else if shutdown && !ignore_shutdown_sabotage() {
        Some(ExitReason::Shutdown)
    } else if idle {
        Some(ExitReason::Idle)
    } else {
        None
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_IDLE_NEVER=1`: the idle watch never fires, so
/// `idle_watch_fires_after_the_window` reds. Test-only, read once per process.
fn idle_never_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_IDLE_NEVER")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_IDLE_IGNORE_CONNECTIONS=1`: drop the control
/// connection leg of [`idle_now`], so its test reds. Test-only.
fn idle_ignore_connections_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_IDLE_IGNORE_CONNECTIONS")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_IDLE_IGNORE_PCM=1`: drop the PCM session leg of
/// [`idle_now`], so its test reds. Test-only.
fn idle_ignore_pcm_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_IDLE_IGNORE_PCM")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_IDLE_IGNORE_RELAY=1`: drop the relay session leg of
/// [`idle_now`], so its test reds. Test-only.
fn idle_ignore_relay_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_IDLE_IGNORE_RELAY")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// §1.3 idle predicate: no control client, no active PCM session, and no relay
/// session. A sabotage switch drops one leg so its test reds.
fn idle_now(control_connections: usize, pcm_active: bool, relay_busy: bool) -> bool {
    let control_idle = control_connections == 0 || idle_ignore_connections_sabotage();
    let pcm_idle = !pcm_active || idle_ignore_pcm_sabotage();
    let relay_idle = !relay_busy || idle_ignore_relay_sabotage();
    control_idle && pcm_idle && relay_idle
}

/// §1.3 idle reaper: true exactly once when `idle` has held continuously for
/// the configured window. A busy poll clears the clock, so a client arriving
/// one poll before the deadline cancels the reap.
#[derive(Debug)]
struct IdleWatch {
    window: Duration,
    since: Option<Instant>,
}

impl IdleWatch {
    fn new(window: Duration) -> Self {
        Self {
            window,
            since: None,
        }
    }

    /// Feed one poll. The first idle poll starts the clock; a busy poll resets
    /// it; the watch fires on the first poll at or past the window and then
    /// re-arms, so it can never fire twice for one idle period.
    fn poll(&mut self, now: Instant, idle: bool) -> bool {
        if idle_never_sabotage() {
            return false;
        }
        if !idle {
            self.since = None;
            return false;
        }
        let since = *self.since.get_or_insert(now);
        if now.saturating_duration_since(since) >= self.window {
            self.since = None;
            true
        } else {
            false
        }
    }
}

/// One deterministic line for a post-limiter transducer assessment. The
/// excursion headroom is `+∞` when the programme never moved the diaphragm;
/// print it as `unbounded` (its JSON form) rather than `inf`.
fn transducer_line(assessment: &abras_core::transducer::TransducerAssessment) -> String {
    let headroom = if assessment.excursion_headroom_db.is_finite() {
        format!("{:.1} dB", assessment.excursion_headroom_db)
    } else {
        "unbounded".to_string()
    };
    format!(
        "{}: excursion {:.3} mm ({:.1} % Xmax), thermal +{:.2} C, peak {:.3} W, Bl {:.3}, THD {:.2} %, headroom {}",
        assessment.profile,
        assessment.peak_excursion_mm,
        assessment.peak_excursion_pct_xmax,
        assessment.thermal_rise_c,
        assessment.peak_power_w,
        assessment.min_bl_ratio,
        assessment.est_thd_pct,
        headroom
    )
}

struct InputLayout {
    format: SampleFormat,
    channels: usize,
    map: ChannelMap,
}

/// Stereo delay of a fixed integer number of samples, fed on every block and
/// read only when B is selected. Feeding it on A too is what keeps the bypass
/// on the same absolute sample timeline after any number of switches.
struct DryDelay {
    left: Vec<f64>,
    right: Vec<f64>,
    pos: usize,
}

impl DryDelay {
    fn new(samples: usize) -> Self {
        Self {
            left: vec![0.0; samples],
            right: vec![0.0; samples],
            pos: 0,
        }
    }

    /// Replace the block with the block delayed by the buffer length; an
    /// empty delay is the identity.
    fn process(&mut self, left: &mut [f64], right: &mut [f64]) {
        if self.left.is_empty() {
            return;
        }
        for index in 0..left.len() {
            let delayed_l = self.left[self.pos];
            let delayed_r = self.right[self.pos];
            self.left[self.pos] = left[index];
            self.right[self.pos] = right[index];
            left[index] = delayed_l;
            right[index] = delayed_r;
            self.pos += 1;
            if self.pos == self.left.len() {
                self.pos = 0;
            }
        }
    }
}

/// `1/sqrt(2)`, the BS.775 downmix weight for centre and surround channels.
const DOWNMIX_SURROUND: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Dry stereo weights `(left, right)` for one renderer speaker. The front
/// pair passes at unity (stereo in is a literal passthrough); centre and
/// surrounds use the BS.775 0.7071 weight; LFE is excluded, as BS.775 allows.
/// Heights fold to their side at the same weight so 7.1.4 is not silently
/// truncated.
fn downmix_gains(speaker: Speaker) -> (f64, f64) {
    use Speaker::*;
    match speaker {
        Fl => (1.0, 0.0),
        Fr => (0.0, 1.0),
        Fc => (DOWNMIX_SURROUND, DOWNMIX_SURROUND),
        Lfe => (0.0, 0.0),
        Bl | Flc | Sl | Tfl | Tbl | Fwl | Tsl => (DOWNMIX_SURROUND, 0.0),
        Br | Frc | Sr | Tfr | Tbr | Fwr | Tsr => (0.0, DOWNMIX_SURROUND),
        Bc | Tc | Tfc | Tbc => (DOWNMIX_SURROUND, DOWNMIX_SURROUND),
    }
}

/// Cumulative pump counters that `PosePumpReport` only reports per block.
#[derive(Clone, Copy, Default)]
struct TrackingCounters {
    accepted: u64,
    rejected: u64,
    io_errors: u64,
}

/// Most OpenTrack datagrams drained in one block; a burst beyond this waits
/// for the next block instead of stretching the callback.
const MAX_POSE_PACKETS_PER_BLOCK: usize = 64;

/// The mastering-tail stages the live chain can run, in file-render order.
///
/// The file render's tail is `enhance → unmask → VBE → Retinex → limiter`
/// (`pipeline.rs`); the live chain carries the renderer, XTC, the A/B
/// crossfade and the unmasker already, so this plan names only the two stages
/// it adds: VBE first, then Retinex. The GUI's `hptf_ui::ProcessingPlan` is an
/// HPTF ensemble bake plan and has nothing to do with the daemon chain.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct LiveProcessingPlan {
    vbe: Option<abras_core::vbe::VbeCfg>,
    retinex: Option<abras_core::retinex::RetinexCfg>,
}

impl LiveProcessingPlan {
    /// The plan a [`SinkConfig`] states. The retained profile bundle is the
    /// only place the daemon sees the file render's `engine.vbe` /
    /// `engine.retinex` blocks; an inactive block is a bit-exact bypass in
    /// the file render too, so it arms nothing here. `SinkConfig::apply_bundle`
    /// accepts an *active* block (the old refusal survives only as the
    /// `ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_*_ACTIVE_REFUSE` test legs), so a saved
    /// profile arms these tails on the live chain.
    fn from_sink_config(cfg: &SinkConfig) -> Self {
        let Some(bundle) = cfg.bundle.as_ref() else {
            return Self::default();
        };
        Self {
            vbe: bundle.vbe.filter(abras_core::vbe::VbeCfg::is_active),
            retinex: bundle
                .retinex
                .filter(abras_core::retinex::RetinexCfg::is_active),
        }
    }
}

/// The startup-fixed live processors (I-14 design §1).
///
/// `xtc` is the transaural canceller on the wet A path before the A/B
/// crossfade; `unmask` is the perceptual unmasker common to both sides after
/// the crossfade; `vbe` and `retinex` are the file render's last coloration
/// stages, after the unmasker and before the limiter; `transducer` is
/// observe-only telemetry after the limiter. None has a runtime arm/disarm:
/// arming one mid-stream would change latency and reset state, which the relay
/// refuses by design.
#[derive(Default)]
struct Processors {
    xtc: Option<abras_core::xtc::XtcProcessor>,
    unmask: Option<abras_core::unmask::UnmaskEq>,
    /// RBass-class virtual bass enhancement, after the unmasker and before
    /// Retinex. Causal IIR plus memoryless shaping: zero latency.
    vbe: Option<abras_core::vbe::VbeStereo>,
    /// Multi-scale Retinex detail enhancer, after VBE and before the limiter.
    /// Adds one sample of latency when engaged, published but not on the dry
    /// path (it is post-crossfade, like the unmasker).
    retinex: Option<abras_core::retinex::RetinexProcessor>,
    transducer: Option<abras_core::transducer::TransducerMonitor>,
    /// The configured profile, for the report (the monitor does not expose it).
    transducer_profile: abras_core::transducer::TransducerProfile,
    /// `UnmaskEq::process` appends; these are its per-block output buffers.
    unm_l: Vec<f64>,
    unm_r: Vec<f64>,
    /// The unmask hop, so a block that is not a whole hop can be left
    /// unprocessed with a named error instead of a short output copy.
    unmask_hop: usize,
}

impl Processors {
    /// Delay that belongs on the dry path: stages before the crossfade only
    /// (XTC).
    fn relative_latency(&self) -> usize {
        self.xtc
            .as_ref()
            .map_or(0, abras_core::xtc::XtcProcessor::latency_samples)
    }

    /// Latency that belongs to the published capture-to-output total but not
    /// to the dry delay: XTC (pre-crossfade), then the post-crossfade tail
    /// (unmask, Retinex; VBE is tail-less).
    fn published_extra(&self) -> usize {
        self.relative_latency()
            + self
                .unmask
                .as_ref()
                .map_or(0, abras_core::unmask::UnmaskEq::latency_samples)
            + self
                .retinex
                .as_ref()
                .map_or(0, abras_core::retinex::RetinexProcessor::latency_samples)
    }

    /// Build the live mastering tail a [`LiveProcessingPlan`] names.
    ///
    /// This is the daemon-side counterpart of the file render's tail
    /// construction (`pipeline.rs`): VBE is built first, then Retinex, in the
    /// same order the callback applies them. XTC/unmask/transducer are not
    /// named by the plan and are attached by [`build_processors`].
    fn from_plan(plan: LiveProcessingPlan, sample_rate: u32) -> Result<Self, RunError> {
        let mut processors = Self::default();
        if let Some(cfg) = plan.vbe {
            processors.vbe = Some(abras_core::vbe::VbeStereo::new(cfg, sample_rate).map_err(
                |error| {
                    RunError::Config(ConfigError::BundleVbe {
                        detail: error.to_string(),
                    })
                },
            )?);
        }
        if let Some(cfg) = plan.retinex {
            processors.retinex = Some(abras_core::retinex::RetinexProcessor::new(sample_rate, cfg));
        }
        Ok(processors)
    }

    /// One line for the run report, matching the dry run's `processors:` line.
    fn summary(&self, sample_rate: u32) -> String {
        let ms = |samples: usize| 1000.0 * samples as f64 / f64::from(sample_rate);
        let mut parts = Vec::new();
        if let Some(xtc) = self.xtc.as_ref() {
            let latency = xtc.latency_samples();
            parts.push(format!("xtc {latency} samples ({:.3} ms)", ms(latency)));
        }
        if let Some(unmask) = self.unmask.as_ref() {
            let latency = unmask.latency_samples();
            parts.push(format!("unmask {latency} samples ({:.3} ms)", ms(latency)));
        }
        if let Some(vbe) = self.vbe.as_ref() {
            let latency = vbe.latency_samples();
            parts.push(format!("vbe {latency} samples ({:.3} ms)", ms(latency)));
        }
        if let Some(retinex) = self.retinex.as_ref() {
            let latency = retinex.latency_samples();
            parts.push(format!("retinex {latency} samples ({:.3} ms)", ms(latency)));
        }
        if self.transducer.is_some() {
            parts.push(format!("transducer {}", self.transducer_profile.as_str()));
        }
        if parts.is_empty() {
            "off (renderer + limiter only)".to_string()
        } else {
            parts.join("; ")
        }
    }
}

/// The pose-side facts the telemetry publish needs from a tracked renderer.
/// Read once per block under the renderer lock and cached, so the publish
/// never takes a second lock on the callback.
#[derive(Clone, Copy, Default)]
struct TrackedFacts {
    dropped_stale: u64,
    stale_clears: u64,
    renderer_fault: bool,
    pose: Option<Pose>,
}

fn tracked_facts(renderer: &Renderer) -> TrackedFacts {
    match renderer {
        Renderer::PlusTracked(tracked) => TrackedFacts {
            dropped_stale: tracked.pose_dropped_stale(),
            stale_clears: tracked.pose_stale_clears(),
            renderer_fault: tracked.last_error().is_some(),
            pose: Some(tracked.pose()),
        },
        _ => TrackedFacts::default(),
    }
}

/// The largest block `SinkConfig::validate` tolerates: `quantum == 0 ||
/// quantum > sample_rate` is a startup refusal, so a graph quantum up to one
/// second of frames is in contract. Every callback buffer is preallocated for
/// it so a quantum increase cannot malloc on the render thread.
fn max_callback_frames(cfg: &SinkConfig) -> usize {
    cfg.sample_rate as usize
}

struct Bridge {
    /// Shared with the relay selector: `set_room`/`set_head` replace the whole
    /// chain under this mutex, and the render callback takes it per block.
    renderer: Arc<Mutex<Renderer>>,
    /// Relay v2 state; `None` in capture-only test bridges.
    relay: Option<Arc<RelayState>>,
    /// Meter banks the relay `meter_subscribe` events drain.
    meters: Option<Arc<RelayMeters>>,
    /// True-peak fallback used when the chain has no limiter.
    meter_stage: MeterStage,
    /// Opt-in master limiter (`--limiter`). Without it `gr_db` is exactly zero.
    limiter: Option<Limiter>,
    /// Startup-fixed XTC / unmask / VBE / Retinex / transducer stages (I-14).
    processors: Processors,
    /// The control plane's `xtc_generation` this bridge has applied. A live
    /// `set_xtc` staged on the control thread installs on the first block that
    /// sees a newer generation; the guard keeps the mailbox mutex off the
    /// ordinary block.
    xtc_generation: u64,
    /// The renderer's own latency, without processors or the limiter. The dry
    /// delay is this plus [`Processors::relative_latency`].
    renderer_latency: usize,
    configured_map: ChannelMap,
    sample_rate: u32,
    control: Arc<ControlState>,
    /// The OpenTrack receiver bound at startup (`--tracking`), if any.
    pump: Option<OpenTrackPump>,
    /// Whether the previous block saw tracking enabled; a true→false edge
    /// clears the pose exactly once.
    tracking_was_enabled: bool,
    tracking_counts: TrackingCounters,
    /// The last published pose/tracking telemetry, compared field for field
    /// (the pose is part of the block) so a quiet stream publishes nothing.
    tracking_written: PoseTelemetry,
    /// A pose install or clear the renderer refused, surfaced through
    /// telemetry. A bounded code, never a `String`: the render callback must
    /// not allocate.
    pose_apply_error: PoseError,
    /// The `pose_apply_error` last mirrored into the telemetry. A pump-less
    /// block whose error still matches and that stages nothing needs no
    /// renderer lock at all.
    pose_apply_error_written: PoseError,
    /// The tracked renderer's counters and installed pose, refreshed whenever
    /// the pose path holds the renderer lock.
    tracked_facts: TrackedFacts,
    /// Whether the renderer is the tracked variant. It folds poses on its own
    /// worker, so its facts are re-read every block even with no pump bound.
    tracked_renderer: bool,
    /// Decaying output peaks, published every block. Kept here because the
    /// decay is callback state and `publish_block_telemetry` never takes
    /// `DaemonState` to read the previous value back.
    peak_l: f64,
    peak_r: f64,
    /// A-side loudness: the binaural render at unity, the reference B matches.
    meter_a: LoudnessMeter,
    /// B-side loudness: the dry downmix at unity, before gain and delay.
    meter_b: LoudnessMeter,
    /// Blocks since the last integrated-loudness refresh.
    meter_blocks: u64,
    /// Latest integrated loudness of A, so non-refresh blocks do not re-lock.
    lufs_a: Option<f64>,
    /// Latest integrated loudness of the dry B signal at unity.
    lufs_b: Option<f64>,
    /// `LUFS(A) - LUFS(dry B)`, clamped; `None` until both are measured.
    level_match_db: Option<f64>,
    /// The live output trim currently applied, linear. The control plane's
    /// target is read per block and ramped across the block into this value.
    output_gain: f64,
    /// Dry downmix of the current block, before delay and gain.
    dry_l: Vec<f64>,
    dry_r: Vec<f64>,
    /// Delay that aligns the dry path with the renderer's algorithmic latency.
    delay: DryDelay,
    bypass_delay: usize,
    /// Selector generation whose latency `bypass_delay`/`delay` reflect.
    chain_generation: u64,
    /// Length of the wet/dry ramp. `crossfade_pos` counts samples from A (0)
    /// to B (`crossfade_samples`); integer stepping makes both endpoints exact.
    crossfade_samples: usize,
    crossfade_pos: usize,
    /// Blocks that actually entered the renderer. Stays put on steady B.
    rendered_blocks: u64,
    ring: StereoRing,
    /// IPC PCM playback source. While it is active it owns the renderer and
    /// the sink's PipeWire capture path is ignored; `None` is capture-only.
    pcm: Option<Arc<PcmFeed>>,
    /// Scratch stereo frames pulled from the IPC feed on the sink clock.
    pcm_l: Vec<f32>,
    pcm_r: Vec<f32>,
    /// Stereo PCM input projection: stream channel -> renderer slot and the
    /// dry-downmix weights (FL at unity left, FR at unity right).
    pcm_slots: [usize; SLOTS],
    pcm_gains: [(f64, f64); SLOTS],
    input: Option<InputLayout>,
    negotiated_text: Option<String>,
    output_format: SampleFormat,
    output_channels: usize,
    planes: Vec<Vec<f64>>,
    out_l: Vec<f64>,
    out_r: Vec<f64>,
    /// The ring stores f32; these convert the renderer's f64 output once.
    push_l: Vec<f32>,
    push_r: Vec<f32>,
    scratch: Vec<f32>,
    blocks: u64,
    input_frames: u64,
    output_frames: u64,
    format_errors: u64,
    last_error: Option<String>,
    capture_state: String,
    playback_state: String,
}

/// `ABRAS_SABOTAGE_PIPEWIRE_BYPASS_ENGINE_ONLY=1`: delay the dry path by the
/// tracked engine's latency only, dropping the facade's one-hop staging. Read
/// once per process; this only runs at construction, never on a stream callback.
/// Test-only (compiled out of production builds) and enabled only by an explicit
/// `1`/`true`, so a gate that exports every sabotage flag as `0` cannot perturb
/// the bypass delay.
fn bypass_engine_only_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_BYPASS_ENGINE_ONLY")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_CALLBACK_ALLOC=1`: inject one real heap allocation into
/// every render-callback block, so the K1/K3 counting-allocator gate goes red.
/// (`Vec::new()` performs no allocation; the injected vector carries a
/// capacity.) Read once per process, before the gate arms its counter.
/// Test-only: the only call site is `#[cfg(test)]`, so the whole function is,
/// and a production build cannot carry the switch at all.
#[cfg(test)]
fn callback_alloc_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_CALLBACK_ALLOC")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// `ABRAS_SABOTAGE_PIPEWIRE_PCM_PLAYBACK=1`: never render from the IPC PCM
/// feed, so the sink-clock playback test goes red. Read once per process on the
/// playback callback path; test-only (compiled out of production builds) and
/// enabled only by an explicit `1`/`true`, so a gate exporting every sabotage
/// flag as `0` cannot silence IPC playback.
fn pcm_playback_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_PCM_PLAYBACK")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_LEVEL_MATCH_B=1`: restore the pre-fix meter feeds
/// (B pushed on every block, A pushed whenever the renderer runs), so a
/// loudness step during steady B makes the automatic match drift and the
/// regression test goes red. Test-only, like the switches above.
fn level_match_b_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_LEVEL_MATCH_B")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_BRIDGE_LATENCY=1`: keep the dry-path delay and
/// `state` latency frozen at the `Bridge::new` renderer-only value, so the
/// limiter lookahead is omitted and a selector switch is not followed.
fn chain_latency_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_BRIDGE_LATENCY")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_SKIP_XTC=1`: build no canceller even with
/// `--xtc`, so the separation assertion goes red. Read once at construction.
fn skip_xtc_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_SKIP_XTC")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_XTC_ON_DRY=1`: also filter the dry B path with
/// the canceller, so the steady-B bit-identity assertion goes red. Test-only.
fn xtc_on_dry_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_XTC_ON_DRY")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_LIVE_GAIN=1`: ignore the control plane's live
/// output trim, so the `set_output_gain_db` block-application test goes red.
/// Test-only, read once per process.
fn live_gain_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_LIVE_GAIN")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_CHAIN_NUDGE=1`: add `1e-3` to the first left
/// sample after the live mastering tail, so the live/file parity test (which
/// leaves the tail off) observes a nonzero residual. Test-only, read once per
/// process.
fn chain_nudge_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_CHAIN_NUDGE")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_LIVE_STAGE_DROP=1`: skip exactly one armed live mastering
/// stage (the first present: VBE, else Retinex) while leaving its state and
/// latency accounting intact, so a parity test that arms the tail observes a
/// nonzero residual. Test-only, read once per process.
fn live_stage_drop_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_LIVE_STAGE_DROP")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_SKIP_UNMASK=1`: build no unmasker even with
/// `--unmask`, so the measured-gain assertion goes red. Test-only.
fn skip_unmask_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_SKIP_UNMASK")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_TRANSDUCER_MUTATE=1`: nudge one output sample by
/// 1e-9 after the observe-only monitor, so the bit-identity assertion goes red.
/// Test-only.
fn transducer_mutate_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_TRANSDUCER_MUTATE")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_TRANSDUCER_SKIP_PUSH=1`: build no monitor at all,
/// so `state.transducer` stays `None` and the telemetry test goes red.
/// Test-only.
fn transducer_skip_push_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_TRANSDUCER_SKIP_PUSH")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_DRY_LIMITER_OFFSET=1`: restore R2-9(d)'s single
/// number by writing the published total (renderer + processors + limiter)
/// into the dry delay, so the P-1 split assertion goes red. Test-only.
fn dry_limiter_offset_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_DRY_LIMITER_OFFSET")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_XTC_STALE_APPLY=1`: let a staged generation older
/// than the one this bridge already applied install anyway, so the stale-refusal
/// test goes red. Test-only, read once.
fn xtc_stale_apply_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_XTC_STALE_APPLY")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_VELVET_CONSUMER=1`: force the tracked fold's
/// `use_fdn_velvet` argument to `false` (the pre-I-1 wiring), so the consumer
/// test folds a non-velvet set against a velvet bake and goes red. Test-only.
fn velvet_consumer_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_VELVET_CONSUMER")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Accept either an owned renderer (unit tests that build a bridge directly)
/// or the shared handle the selector swaps under.
trait IntoSharedRenderer {
    fn into_shared(self) -> Arc<Mutex<Renderer>>;
}

impl IntoSharedRenderer for Renderer {
    fn into_shared(self) -> Arc<Mutex<Renderer>> {
        Arc::new(Mutex::new(self))
    }
}

impl IntoSharedRenderer for Arc<Mutex<Renderer>> {
    fn into_shared(self) -> Arc<Mutex<Renderer>> {
        self
    }
}

/// Design one XTC canceller from a sink config.
///
/// Mirrors `abras --xtc`: `from_hrirs` when the daemon loaded a measured head
/// (the nearest measured direction to each speaker), `from_sphere` otherwise.
/// Shared by the startup chain and the live `set_xtc` builder
/// ([`crate::live_xtc::SinkXtcBuilder`]), so a live rebuild cannot drift from
/// the startup design.
pub(crate) fn build_startup_xtc(
    cfg: &SinkConfig,
    measured: Option<&MeasuredHead>,
) -> Result<abras_core::xtc::XtcProcessor, RunError> {
    let xcfg = cfg.xtc_config();
    let designed = if let Some(head) = measured {
        let span = xcfg.span_deg.to_radians();
        let dirs = [
            [span.cos(), span.sin(), 0.0],
            [span.cos(), -span.sin(), 0.0],
        ];
        let nearest = head.nearest_hrirs(&dirs, xcfg.taps);
        if nearest.len() != 2 {
            return Err(RunError::Internal(format!(
                "XTC: the measured head returned {} HRIR pairs for two speaker directions",
                nearest.len()
            )));
        }
        let speakers = [
            abras_core::xtc::SpeakerHrir {
                left: nearest[0].0.clone(),
                right: nearest[0].1.clone(),
            },
            abras_core::xtc::SpeakerHrir {
                left: nearest[1].0.clone(),
                right: nearest[1].1.clone(),
            },
        ];
        abras_core::xtc::XtcProcessor::from_hrirs(&xcfg, &speakers)
    } else {
        abras_core::xtc::XtcProcessor::from_sphere(&xcfg)
    };
    designed.map_err(|error| {
        RunError::Config(ConfigError::Xtc {
            detail: error.to_string(),
        })
    })
}

/// Build the startup-fixed live processors (I-14 design §3).
///
/// XTC mirrors `abras --xtc` through [`build_startup_xtc`]. Unmask and the
/// transducer monitor are built only when armed; the transducer's calibration
/// stays `Default` (operator calibration is a file-render concern). The
/// VBE/Retinex tail is built from the [`LiveProcessingPlan`] the profile
/// bundle states, in file-render order.
fn build_processors(
    cfg: &SinkConfig,
    measured: Option<&MeasuredHead>,
) -> Result<Processors, RunError> {
    let xtc = if cfg.xtc && !skip_xtc_sabotage() {
        Some(build_startup_xtc(cfg, measured)?)
    } else {
        None
    };
    let unmask = if cfg.unmask.enable && !skip_unmask_sabotage() {
        Some(abras_core::unmask::UnmaskEq::new(
            cfg.unmask.clone(),
            cfg.sample_rate,
        ))
    } else {
        None
    };
    let transducer = if cfg.transducer == abras_core::transducer::TransducerProfile::None
        || transducer_skip_push_sabotage()
    {
        None
    } else {
        abras_core::transducer::TransducerMonitor::new(cfg.transducer, cfg.sample_rate)
    };
    // The unmasker appends one output sample per input sample after the
    // callback clears these; sizing them to the largest tolerated block means
    // the push never grows the heap on the render thread.
    let max_frames = max_callback_frames(cfg);
    // The file render's last coloration stages, in its order (VBE, Retinex).
    let mut processors =
        Processors::from_plan(LiveProcessingPlan::from_sink_config(cfg), cfg.sample_rate)?;
    processors.xtc = xtc;
    processors.unmask = unmask;
    processors.transducer = transducer;
    processors.transducer_profile = cfg.transducer;
    processors.unm_l = vec![0.0; max_frames];
    processors.unm_r = vec![0.0; max_frames];
    processors.unmask_hop = cfg.unmask_hop();
    Ok(processors)
}

impl Bridge {
    fn new(
        renderer: impl IntoSharedRenderer,
        configured_map: ChannelMap,
        cfg: &SinkConfig,
        control: Arc<ControlState>,
        pump: Option<OpenTrackPump>,
    ) -> Self {
        let renderer = renderer.into_shared();
        let channels = configured_map.channel_count();
        // Preallocate every callback buffer to the largest block the config
        // tolerates, not to the configured quantum: PipeWire may raise the
        // graph quantum at run time, and that block must not allocate.
        let initial = max_callback_frames(cfg);
        // The dry path must be delayed by the renderer's reported total, exactly
        // like `latency_samples` below: for the tracked renderer that includes
        // the facade's one-hop staging, which `engine_latency_samples` omits.
        let (renderer_latency, tracked_facts, tracked_renderer) = {
            let renderer = renderer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let latency = match &*renderer {
                Renderer::Plus(plus) => plus.engine_latency_samples(),
                Renderer::PlusTracked(t) => {
                    if bypass_engine_only_sabotage() {
                        t.engine_latency_samples()
                    } else {
                        t.latency_samples()
                    }
                }
            };
            // Seed the per-block facts cache under the construction lock so
            // the first block publishes exactly what a direct read would.
            (
                latency,
                tracked_facts(&renderer),
                matches!(&*renderer, Renderer::PlusTracked(_)),
            )
        };
        // Processors are attached by `with_processors` before the relay; at
        // construction the relative delay is the renderer's alone.
        let bypass_delay = renderer_latency;
        // 5 ms is short enough to be perceived as a switch, long enough to
        // spread the wet/dry difference over many samples. Capping at one
        // quantum guarantees a flip settles within a block at the default
        // 1024 frames; at 48 kHz this is 240 samples, five times the 48-sample
        // (1 ms) 5.1 bypass delay and 23% of a 21.333 ms block.
        const CROSSFADE_MS: f64 = 5.0;
        let crossfade_samples = ((CROSSFADE_MS * f64::from(cfg.sample_rate) / 1000.0).round()
            as usize)
            .min(cfg.quantum as usize)
            .max(1);
        let initial_side = control.ab_side();
        let crossfade_pos = if initial_side == AbSide::B {
            crossfade_samples
        } else {
            0
        };
        let tracking_was_enabled = control.tracking_enabled();
        let output_gain = ipc::db_to_linear(
            control
                .output_gain_db()
                .clamp(-ipc::MAX_OUTPUT_GAIN_DB, ipc::MAX_OUTPUT_GAIN_DB),
        );
        let mut pcm_slots = [usize::MAX; SLOTS];
        let mut pcm_gains = [(0.0, 0.0); SLOTS];
        for (channel, speaker) in [Speaker::Fl, Speaker::Fr].into_iter().enumerate() {
            pcm_slots[channel] = speaker.bit().trailing_zeros() as usize;
            pcm_gains[channel] = downmix_gains(speaker);
        }
        let bridge = Self {
            renderer,
            relay: None,
            meters: None,
            meter_stage: MeterStage::default(),
            limiter: None,
            processors: Processors::default(),
            xtc_generation: 0,
            renderer_latency,
            configured_map,
            sample_rate: cfg.sample_rate,
            control,
            pump,
            tracking_was_enabled,
            tracked_facts,
            tracked_renderer,
            tracking_counts: TrackingCounters::default(),
            tracking_written: PoseTelemetry::default(),
            pose_apply_error: PoseError::None,
            pose_apply_error_written: PoseError::None,
            peak_l: 0.0,
            peak_r: 0.0,
            meter_a: LoudnessMeter::new(cfg.sample_rate),
            meter_b: LoudnessMeter::new(cfg.sample_rate),
            meter_blocks: 0,
            lufs_a: None,
            lufs_b: None,
            level_match_db: None,
            output_gain,
            dry_l: vec![0.0; initial],
            dry_r: vec![0.0; initial],
            delay: DryDelay::new(bypass_delay),
            bypass_delay,
            chain_generation: 0,
            crossfade_samples,
            crossfade_pos,
            rendered_blocks: 0,
            ring: StereoRing::new(cfg.ring_capacity_frames()),
            pcm: None,
            pcm_l: vec![0.0; initial],
            pcm_r: vec![0.0; initial],
            pcm_slots,
            pcm_gains,
            input: None,
            negotiated_text: None,
            output_format: SampleFormat::F32P,
            output_channels: SINK_OUTPUT_CHANNELS,
            planes: (0..channels).map(|_| vec![0.0; initial]).collect(),
            out_l: vec![0.0; initial],
            out_r: vec![0.0; initial],
            push_l: vec![0.0; initial],
            push_r: vec![0.0; initial],
            scratch: vec![0.0; initial * 2],
            blocks: 0,
            input_frames: 0,
            output_frames: 0,
            format_errors: 0,
            last_error: None,
            capture_state: "unconnected".to_string(),
            playback_state: "unconnected".to_string(),
        };
        // K3: every buffer the render callback writes is allocated once, here,
        // at the largest block `SinkConfig::validate` tolerates
        // (`quantum <= sample_rate`). A callback block never grows one for an
        // in-contract size (the K1 allocator gate measures that); this assert
        // trips in a debug build if an edit shrinks a buffer below the block
        // it was sized for.
        debug_assert!(
            bridge.dry_l.len() >= initial
                && bridge.dry_r.len() >= initial
                && bridge.out_l.len() >= initial
                && bridge.out_r.len() >= initial
                && bridge.push_l.len() >= initial
                && bridge.push_r.len() >= initial
                && bridge.pcm_l.len() >= initial
                && bridge.pcm_r.len() >= initial
                && bridge.scratch.len() >= initial * bridge.output_channels
                && bridge.planes.iter().all(|plane| plane.len() >= initial),
            "callback buffers must be preallocated to the largest tolerated block"
        );
        bridge
    }

    /// Attach the IPC PCM feed. Its server fills it from a GUI's playback
    /// session; `connect` always attaches one, tests build capture-only
    /// bridges without it.
    fn with_pcm(mut self, feed: Arc<PcmFeed>) -> Self {
        self.pcm = Some(feed);
        self
    }

    /// Attach the startup processors and rebuild the dry delay from the
    /// renderer plus their pre-crossfade latency (XTC only). Called before
    /// [`Self::with_relay`], which re-derives the same value from the selector.
    fn with_processors(mut self, processors: Processors) -> Self {
        let relative = processors.relative_latency();
        self.processors = processors;
        self.bypass_delay = self.renderer_latency.saturating_add(relative);
        self.delay = DryDelay::new(self.bypass_delay);
        self
    }

    /// Attach the relay plane: the open session the playback callback prefers,
    /// the meter banks, and the opt-in limiter.
    ///
    /// Two latency ledgers are adopted here (I-14/P-1): the dry path gets
    /// `renderer + relative processors` (the limiter is post-crossfade and
    /// common-mode, so it cannot change A/B alignment), while the published
    /// state gets the selector's full `renderer + processors + limiter`.
    fn with_relay(
        mut self,
        relay: Arc<RelayState>,
        meters: Arc<RelayMeters>,
        limiter: Option<Limiter>,
    ) -> Self {
        self.relay = Some(relay);
        self.meters = Some(meters);
        self.limiter = limiter;
        if !chain_latency_sabotage()
            && let Some(selector) = self.relay.as_ref().and_then(|relay| relay.selector())
        {
            let relative = self.processors.relative_latency();
            let published = selector.latency_samples() as usize;
            let dry = if dry_limiter_offset_sabotage() {
                published
            } else {
                selector.renderer_latency_samples() as usize + relative
            };
            self.bypass_delay = dry;
            self.delay = DryDelay::new(dry);
            self.chain_generation = selector.generation();
            self.control.update(|state| {
                state.latency_samples = published;
                state.bypass_delay_samples = dry as u64;
            });
        }
        self
    }

    /// Re-read the selector's latencies after a room/head switch. A switch can
    /// change the renderer (and therefore PDC); the dry-path delay and the
    /// `state` snapshot must follow it in the same block.
    fn sync_chain_latency(&mut self) {
        if chain_latency_sabotage() {
            return;
        }
        let Some(selector) = self.relay.as_ref().and_then(|relay| relay.selector()) else {
            return;
        };
        let generation = selector.generation();
        if generation == self.chain_generation {
            return;
        }
        let published = selector.latency_samples() as usize;
        let relative = self.processors.relative_latency();
        let dry = if dry_limiter_offset_sabotage() {
            published
        } else {
            selector.renderer_latency_samples() as usize + relative
        };
        if dry != self.bypass_delay {
            self.bypass_delay = dry;
            self.delay = DryDelay::new(dry);
        }
        self.chain_generation = generation;
        // Chain latency publishes lock-free: the render callback must not
        // queue behind a `state` request just because the selector swapped.
        self.control
            .publish_chain_latency(published as u64, dry as u64);
    }

    /// `true` while an IPC PCM session or a relay session owns the renderer, so
    /// the sink must render from it instead of the PipeWire capture path.
    fn pcm_active(&self) -> bool {
        if pcm_playback_sabotage() {
            return false;
        }
        if self.pcm.as_ref().is_some_and(|feed| feed.is_active()) {
            return true;
        }
        // A relay session owns the sink only once its first audio frame
        // arrives: the 60 s idle window before that must not mute the capture
        // path.
        self.relay.as_ref().is_some_and(|relay| {
            relay
                .current()
                .is_some_and(|session| session.ring.has_audio())
        })
    }

    fn accept_input_format(&mut self, pod: &Pod) -> Result<(), FormatError> {
        let negotiated = parse_negotiated(pod)?;
        if negotiated.rate != self.sample_rate {
            return Err(FormatError::RateMismatch {
                negotiated: negotiated.rate,
                fixed: self.sample_rate,
            });
        }
        let map = negotiated.channel_map(&self.configured_map)?;
        if map.mask != self.configured_map.mask
            || map.channel_count() != self.configured_map.channel_count()
        {
            return Err(FormatError::LayoutMismatch {
                negotiated: map.format_spa(),
                negotiated_mask: map.mask,
                configured: self.configured_map.format_spa(),
                configured_mask: self.configured_map.mask,
            });
        }
        self.negotiated_text = Some(negotiated.describe(&map));
        self.input = Some(InputLayout {
            format: negotiated.format,
            channels: negotiated.channels,
            map,
        });
        Ok(())
    }

    fn accept_output_format(&mut self, pod: &Pod) -> Result<(), FormatError> {
        let negotiated = parse_negotiated(pod)?;
        // The renderer emits samples at the fixed sink rate; a playback stream
        // negotiated at another rate would play them at the wrong pitch. The
        // capture side refuses the same mismatch.
        if negotiated.rate != self.sample_rate {
            return Err(FormatError::RateMismatch {
                negotiated: negotiated.rate,
                fixed: self.sample_rate,
            });
        }
        if negotiated.channels != SINK_OUTPUT_CHANNELS {
            return Err(FormatError::Parse(format!(
                "playback stream negotiated {} channels; the sink output is {} channels (stereo)",
                negotiated.channels, SINK_OUTPUT_CHANNELS
            )));
        }
        if negotiated.is_positioned() {
            let map = ChannelMap::from_positions(&negotiated.positions)?;
            if map.mask != MASK_STEREO {
                return Err(FormatError::LayoutMismatch {
                    negotiated: map.format_spa(),
                    negotiated_mask: map.mask,
                    configured: "FL FR".to_string(),
                    configured_mask: MASK_STEREO,
                });
            }
        }
        self.output_format = negotiated.format;
        self.output_channels = SINK_OUTPUT_CHANNELS;
        Ok(())
    }

    /// Install a live `set_xtc` staged on the control thread (§2.4).
    ///
    /// Guarded by the generation so an ordinary block never touches the
    /// mailbox mutex; `take_xtc` retries on `WouldBlock` next block. The new
    /// canceller starts with empty history, the same hard retune a pose change
    /// performs, and it happens at a block boundary so no block tears.
    ///
    /// The generation is read *before* the take and recorded as applied, so a
    /// second edit landing mid-drain is never skipped: the next block sees a
    /// newer generation and drains it. A staged generation older than the one
    /// this bridge already installed is stale (a reset, or a control state
    /// shared with an earlier bridge) and is refused rather than moving the
    /// chain backwards.
    fn drain_xtc(&mut self) {
        let staged = self.control.xtc_generation();
        if staged == self.xtc_generation {
            return;
        }
        if staged < self.xtc_generation && !xtc_stale_apply_sabotage() {
            return;
        }
        if let Some(new) = self.control.take_xtc() {
            self.xtc_generation = staged;
            self.control.publish_xtc(&new);
            self.processors.xtc = Some(new);
        }
    }

    /// Drain the tracking input for this block: pump the OpenTrack receiver
    /// when tracking owns the pose, apply a staged IPC pose when it does not,
    /// and publish telemetry only when a counter or the pose changed.
    ///
    /// `Renderer::set_pose` and `clear_pose` are non-blocking: the fold runs on
    /// the renderer's worker, never on this thread.
    ///
    /// Locking: a tracked block takes the renderer once, around the pump fold,
    /// and caches the publish facts there. A pump-less static bridge with
    /// nothing staged touches no renderer lock at all — nothing can change its
    /// facts. A tracked renderer refreshes them every block: its worker folds
    /// poses asynchronously, so the pose applied last block may land now.
    fn drain_pose(&mut self) {
        // One-shot IPC recenter, applied before this block's pose is chosen.
        if self.control.take_recenter()
            && let Some(pump) = self.pump.as_mut()
        {
            pump.recenter();
        }
        let enabled = self.control.tracking_enabled();
        let report = match (enabled, self.pump.as_mut()) {
            (true, Some(pump)) => {
                let mut renderer = self
                    .renderer
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let report = pump.pump_renderer(&mut renderer, MAX_POSE_PACKETS_PER_BLOCK);
                // One renderer acquisition per tracked block: the facts the
                // telemetry publish needs are read under the same lock.
                self.tracked_facts = tracked_facts(&renderer);
                Some(report)
            }
            _ => None,
        };
        if let Some(report) = report {
            self.tracking_counts.accepted += report.accepted as u64;
            self.tracking_counts.rejected += report.rejected as u64;
            if report.io_error.is_some() {
                self.tracking_counts.io_errors += 1;
            }
        }
        if enabled {
            // A fresh tracking session supersedes any pose error the disabled
            // path recorded. The error channel below prefers this field, so a
            // stale one would mask the live renderer/submit error until a
            // later set_pose happened to succeed.
            self.pose_apply_error = PoseError::None;
            self.tracking_was_enabled = true;
        } else {
            // The pump stops submitting on a true→false edge; one clear returns
            // the renderer to the baked BRIR, and later blocks stay quiet.
            let clear_edge = self.tracking_was_enabled;
            let staged = self.control.take_pose();
            // A pump-less static renderer cannot change: nothing submits,
            // nothing goes stale, nothing is staged, and the last apply error
            // is already published. Skip the lock entirely. A bound pump, a
            // tracked renderer (whose worker folds asynchronously), or a
            // recorded error still takes it.
            let needs_renderer = self.tracked_renderer
                || self.pump.is_some()
                || clear_edge
                || staged.is_some()
                || self.pose_apply_error != self.pose_apply_error_written;
            if needs_renderer {
                let mut renderer = self
                    .renderer
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if clear_edge {
                    self.pose_apply_error = renderer
                        .clear_pose()
                        .err()
                        .map_or(PoseError::None, |_| PoseError::ClearRejected);
                    self.tracking_was_enabled = false;
                }
                if let Some(pose) = staged {
                    self.pose_apply_error = renderer
                        .set_pose(pose)
                        .err()
                        .map_or(PoseError::None, |_| PoseError::PoseRejected);
                }
                self.tracked_facts = tracked_facts(&renderer);
            }
        }
        // Stage/confidence come from the staged pipeline only; a disabled
        // tracker reports none/null even if it produced samples earlier.
        let stage = if enabled {
            report.and_then(|report| report.stage)
        } else {
            None
        };
        let (changed, unchanged, submit_errors, confidence, stats, connected, transport) =
            match self.pump.as_ref() {
                Some(pump) => (
                    pump.changed_poses(),
                    pump.unchanged_packets(),
                    pump.submit_errors(),
                    if enabled {
                        pump.last_confidence()
                    } else {
                        None
                    },
                    pump.state().stats(),
                    pump.is_connected(),
                    Some(pump.transport()),
                ),
                None => (0, 0, 0, None, TrackingStats::default(), false, None),
            };
        let submit_error = if self
            .pump
            .as_ref()
            .is_some_and(|pump| pump.last_error().is_some())
        {
            PoseError::Pump
        } else {
            PoseError::None
        };
        let TrackedFacts {
            dropped_stale,
            stale_clears,
            renderer_fault,
            pose,
        } = self.tracked_facts;
        // Priority preserved from the pre-A2 string channel: a pose the daemon
        // itself failed to install, then the renderer's own error, then the
        // pump's submit/link error. Every leg is a bounded code; the wire text
        // is produced only when `snapshot` merges the slot.
        let renderer_error = if renderer_fault {
            PoseError::RendererFault
        } else {
            PoseError::None
        };
        let error = [self.pose_apply_error, renderer_error, submit_error]
            .into_iter()
            .find(|error| *error != PoseError::None)
            .unwrap_or(PoseError::None);
        let fresh = PoseTelemetry {
            pose,
            accepted: self.tracking_counts.accepted,
            rejected: self.tracking_counts.rejected,
            io_errors: self.tracking_counts.io_errors,
            outliers: stats.outliers,
            speed_rejected: stats.speed_rejected,
            low_confidence: stats.low_confidence,
            changed,
            unchanged,
            dropped_stale,
            stale_clears,
            submit_errors,
            stage,
            confidence,
            connected,
            transport,
            error,
        };
        // `PoseTelemetry` is `Copy` and carries the rendered pose, so one field
        // comparison covers counters, stage, error code and pose together.
        // The marker moves even when the publish is skipped: every input it
        // names is in `fresh`, so no reader can observe the difference.
        self.pose_apply_error_written = self.pose_apply_error;
        if fresh == self.tracking_written {
            return;
        }
        self.tracking_written = fresh;
        self.control.publish_pose_telemetry(&fresh);
    }

    fn on_input(&mut self, datas: &mut [Data]) {
        if self.pcm_active() {
            // One source owns the renderer at a time: while a GUI PCM session
            // is delivering audio, capture buffers are not mixed into the
            // same ring.
            return;
        }
        let Some(input) = self.input.as_ref() else {
            self.format_errors += 1;
            if self.last_error.is_none() {
                self.last_error =
                    Some("capture buffer arrived before a format was negotiated".into());
            }
            return;
        };
        let format = input.format;
        let channels = input.channels;

        let frames = match read_input_planes(datas, format, channels, &mut self.planes) {
            Ok(frames) => frames,
            Err(error) => {
                self.format_errors += 1;
                self.last_error = Some(error);
                return;
            }
        };
        if frames == 0 {
            return;
        }
        self.process_block(frames);
    }

    /// Render or bypass one capture block whose samples are already decoded
    /// into `self.planes` in stream order, projected through the negotiated
    /// channel map.
    fn process_block(&mut self, frames: usize) {
        let mut slots = [usize::MAX; SLOTS];
        let mut gains = [(0.0, 0.0); SLOTS];
        let channels = match self.input.as_ref() {
            Some(input) => {
                for (channel, mapped) in input.map.channels.iter().enumerate().take(input.channels)
                {
                    slots[channel] = mapped.slot;
                    gains[channel] = downmix_gains(mapped.speaker);
                }
                input.channels
            }
            None => 0,
        };
        self.process_planes(frames, &slots, &gains, channels);
    }

    /// Render or bypass one block whose samples are already decoded into
    /// `self.planes` in stream order, projected through `slots`/`gains`.
    /// The selected stereo output lands in `self.out_l`/`self.out_r`; meters,
    /// counters, and the ring are updated here so the DSP is testable without
    /// constructing a PipeWire buffer.
    fn process_planes(
        &mut self,
        frames: usize,
        slots: &[usize; SLOTS],
        gains: &[(f64, f64); SLOTS],
        channels: usize,
    ) {
        if frames == 0 {
            return;
        }
        #[cfg(test)]
        if callback_alloc_sabotage() {
            // Sabotage K1/K3: the pre-A2 callback built a `Vec` per buffer
            // view and grew the render buffers on demand. One real allocation
            // here reds the counting-allocator gate. (`Vec::new()` performs no
            // allocation, so the injected vector is given a capacity.)
            std::hint::black_box(Vec::<u8>::with_capacity(1));
        }
        // A live `set_xtc` installs before any stage runs, like the pose drain:
        // the staged canceller is heard in this same block.
        self.drain_xtc();
        // A selector switch swaps the renderer and its latency outside this
        // callback; follow it before the dry delay is applied so B stays
        // aligned and the published state names the new total.
        self.sync_chain_latency();
        // Pose first: the renderer installs a folded decoder at a hop boundary
        // inside this same block, so a packet drained now is audible now.
        self.drain_pose();
        // K3: construction preallocates these to the largest tolerated block
        // and asserts it there; this growth branch only covers an
        // out-of-contract block (a graph quantum beyond one second of frames,
        // or a test deliberately driving an oversize block).
        if self.out_l.len() < frames {
            self.out_l.resize(frames, 0.0);
            self.out_r.resize(frames, 0.0);
        }
        if self.dry_l.len() < frames {
            self.dry_l.resize(frames, 0.0);
            self.dry_r.resize(frames, 0.0);
        }
        self.dry_l[..frames].fill(0.0);
        self.dry_r[..frames].fill(0.0);

        // Dry stereo downmix at unity: this is B before gain and delay. It is
        // computed on every block, including A, so B is always sample-aligned
        // and loudness-matched the moment the operator switches.
        for channel_index in 0..channels {
            let (left_gain, right_gain) = gains[channel_index];
            if left_gain == 0.0 && right_gain == 0.0 {
                continue;
            }
            let plane = &self.planes[channel_index][..frames];
            for frame in 0..frames {
                self.dry_l[frame] += plane[frame] * left_gain;
                self.dry_r[frame] += plane[frame] * right_gain;
            }
        }
        let side = self.control.ab_side();
        let target = if side == AbSide::A { 0.0 } else { 1.0 };
        // The level match is only meaningful while A is the selected side.
        // During a fade or steady B, feeding just one meter would compare a
        // frozen A window against a moving B window; freeze both instead, so
        // the 25-block refresh re-reads the same comparable pair and the match
        // cannot drift when the programme loudness changes.
        let measuring_level_match = target == 0.0 || level_match_b_sabotage();
        if measuring_level_match {
            self.meter_b
                .push(&self.dry_l[..frames], &self.dry_r[..frames]);
        }
        self.delay
            .process(&mut self.dry_l[..frames], &mut self.dry_r[..frames]);
        // The renderer runs on A and for the whole of any fade (including the
        // block that starts an A->B switch, where A is still audible). Once
        // the mix has reached B, steady B skips the renderer entirely.
        let needs_a = target == 0.0 || self.crossfade_pos < self.crossfade_samples;
        if needs_a {
            let mut inputs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            for (channel_index, &slot) in slots.iter().enumerate().take(channels) {
                if slot < SLOTS {
                    inputs[slot] = Some(&self.planes[channel_index][..frames]);
                }
            }
            self.renderer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .process(
                    &inputs,
                    &mut self.out_l[..frames],
                    &mut self.out_r[..frames],
                    frames,
                );
            // The canceller is wet-only and pre-crossfade: it runs after the
            // renderer and before the meter, so the A loudness (and the match
            // B is scaled to) is measured post-XTC, matching what is heard.
            if let Some(xtc) = self.processors.xtc.as_mut()
                && let Err(error) =
                    xtc.process_planar(&mut self.out_l[..frames], &mut self.out_r[..frames])
            {
                self.last_error = Some(format!("xtc: {error}"));
            }
            if measuring_level_match {
                self.meter_a
                    .push(&self.out_l[..frames], &self.out_r[..frames]);
            }
            self.rendered_blocks += 1;
        }

        // B is the dry downmix, delayed to the renderer's algorithmic latency
        // and scaled by the automatic A/B match plus the manual trim.
        let total_db = (self.level_match_db.unwrap_or(0.0) + self.control.match_gain_db())
            .clamp(-ipc::MAX_GAIN_DB, ipc::MAX_GAIN_DB);
        let gain = ipc::db_to_linear(total_db);

        if !needs_a {
            // Sabotage only: filtering the steady-B dry path with the
            // canceller must break the bit identity, proving B really is
            // untouched. It runs only when the wet path is idle, so it cannot
            // disturb the A-phase separation measurement through the shared
            // canceller state.
            if xtc_on_dry_sabotage()
                && let Some(xtc) = self.processors.xtc.as_mut()
            {
                let _ = xtc.process_planar(&mut self.dry_l[..frames], &mut self.dry_r[..frames]);
            }
            // Steady B: no renderer call, no ramp arithmetic.
            for frame in 0..frames {
                self.out_l[frame] = self.dry_l[frame] * gain;
                self.out_r[frame] = self.dry_r[frame] * gain;
            }
        } else if target == 0.0 && self.crossfade_pos == 0 {
            // Steady A: `out` already holds the renderer output.
        } else {
            // Wet/dry ramp, one integer step per sample toward the selected
            // side. A switch that arrives mid-ramp simply reverses direction
            // from the current position, so repeated toggles cannot jump. The
            // position is an integer so the endpoints are exactly 0.0 and 1.0.
            let length = self.crossfade_samples as f64;
            for frame in 0..frames {
                if target > 0.5 {
                    if self.crossfade_pos < self.crossfade_samples {
                        self.crossfade_pos += 1;
                    }
                } else if self.crossfade_pos > 0 {
                    self.crossfade_pos -= 1;
                }
                let mix = self.crossfade_pos as f64 / length;
                let dry_left = self.dry_l[frame] * gain;
                let dry_right = self.dry_r[frame] * gain;
                let wet = 1.0 - mix;
                self.out_l[frame] = if self.crossfade_pos == self.crossfade_samples {
                    dry_left
                } else if self.crossfade_pos == 0 {
                    self.out_l[frame]
                } else {
                    self.out_l[frame] * wet + dry_left * mix
                };
                self.out_r[frame] = if self.crossfade_pos == self.crossfade_samples {
                    dry_right
                } else if self.crossfade_pos == 0 {
                    self.out_r[frame]
                } else {
                    self.out_r[frame] * wet + dry_right * mix
                };
            }
        }

        // The unmasker is common to both sides and sits after the crossfade,
        // before the limiter. `process` appends one hop per whole hop of
        // input; `SinkConfig::validate` guarantees the configured quantum is
        // whole hops, and a stream block that is not is left unprocessed with
        // a named error rather than copied short.
        {
            let Processors {
                unmask,
                unm_l,
                unm_r,
                unmask_hop,
                ..
            } = &mut self.processors;
            if let Some(unmask) = unmask.as_mut() {
                if *unmask_hop != 0 && frames.is_multiple_of(*unmask_hop) {
                    unm_l.clear();
                    unm_r.clear();
                    unmask.process(&self.out_l[..frames], &self.out_r[..frames], unm_l, unm_r);
                    self.out_l[..frames].copy_from_slice(&unm_l[..frames]);
                    self.out_r[..frames].copy_from_slice(&unm_r[..frames]);
                } else {
                    self.last_error = Some(format!(
                        "unmask: a {frames}-sample block is not a whole {unmask_hop}-sample hop; left unprocessed"
                    ));
                }
            }
        }
        // The file render's tail after the unmasker: VBE, then Retinex, then
        // the limiter (`pipeline.rs` applies them in exactly that order). VBE
        // is causal and tail-less; an engaged Retinex carries its one-sample
        // output delay, published through `published_extra`. Both stages are
        // startup-fixed, so the callback cost is one `Option` check per stage.
        {
            let Processors { vbe, retinex, .. } = &mut self.processors;
            // `ABRAS_SABOTAGE_LIVE_STAGE_DROP=1` skips exactly one armed stage
            // (the first present), so a parity test that arms the tail reds.
            let drop_stage = live_stage_drop_sabotage();
            if let Some(vbe) = vbe.as_mut() {
                if !drop_stage {
                    vbe.process(&mut self.out_l[..frames], &mut self.out_r[..frames]);
                }
                if let Some(retinex) = retinex.as_mut() {
                    retinex.process(&mut self.out_l[..frames], &mut self.out_r[..frames]);
                }
            } else if let Some(retinex) = retinex.as_mut()
                && !drop_stage
            {
                retinex.process(&mut self.out_l[..frames], &mut self.out_r[..frames]);
            }
        }
        // `ABRAS_SABOTAGE_PIPEWIRE_CHAIN_NUDGE=1` perturbs one sample so the
        // live/file parity test reds; the green run has this branch inert.
        if chain_nudge_sabotage() && frames > 0 {
            self.out_l[0] += 1e-3;
        }
        // The opt-in limiter is the only stage that can report a real gain
        // reduction; without it, the meter banks are fed by the true-peak
        // detector with `gr_db` exactly zero.
        if let Some(limiter) = self.limiter.as_mut() {
            limiter.process(&mut [&mut self.out_l[..frames], &mut self.out_r[..frames]]);
        }
        // Live output trim (`set_output_gain_db`), after the limiter so the
        // protection threshold does not move with a monitoring change. The
        // control-plane target is read lock-free once per block and ramped
        // across the block, so dragging the slider cannot click. A static
        // non-unity trim costs one pass; unity costs one compare.
        if !live_gain_sabotage() {
            let target = ipc::db_to_linear(
                self.control
                    .output_gain_db()
                    .clamp(-ipc::MAX_OUTPUT_GAIN_DB, ipc::MAX_OUTPUT_GAIN_DB),
            );
            if target != self.output_gain && frames > 0 {
                let step = (target - self.output_gain) / frames as f64;
                let mut gain = self.output_gain;
                for frame in 0..frames {
                    gain += step;
                    self.out_l[frame] *= gain;
                    self.out_r[frame] *= gain;
                }
                self.output_gain = target;
            } else if target != 1.0 {
                for frame in 0..frames {
                    self.out_l[frame] *= target;
                    self.out_r[frame] *= target;
                }
            }
        }
        // Observe-only transducer telemetry, after the limiter as in the file
        // render's `PeakStage`. The monitor never writes to the audio; the
        // sabotage nudge after `push` is the only thing that touches a sample.
        if let Some(transducer) = self.processors.transducer.as_mut() {
            transducer.push(&self.out_l[..frames], &self.out_r[..frames]);
            if transducer_mutate_sabotage() {
                self.out_l[0] += 1e-9;
            }
        }
        if let Some(meters) = self.meters.as_ref() {
            // Observe only while a subscriber is attached: the detector walk
            // is cheap but not free.
            if meters.watched() {
                if let Some(limiter) = self.limiter.as_ref() {
                    MeterStage::observe_limiter(meters, limiter);
                } else {
                    self.meter_stage
                        .observe(meters, &self.out_l[..frames], &self.out_r[..frames]);
                }
            }
        }

        self.blocks += 1;
        self.input_frames += frames as u64;
        if self.push_l.len() < frames {
            self.push_l.resize(frames, 0.0);
            self.push_r.resize(frames, 0.0);
        }
        let mut block_peak_l = 0.0_f64;
        let mut block_peak_r = 0.0_f64;
        for frame in 0..frames {
            block_peak_l = block_peak_l.max(self.out_l[frame].abs());
            block_peak_r = block_peak_r.max(self.out_r[frame].abs());
            self.push_l[frame] = self.out_l[frame] as f32;
            self.push_r[frame] = self.out_r[frame] as f32;
        }
        self.ring
            .push(&self.push_l[..frames], &self.push_r[..frames]);

        self.meter_blocks += 1;
        // `summarize` walks the gated block history; once every 25 blocks
        // (~0.533 s at 48 kHz / 1024) is a measurement rate, not a hot path.
        // This is also the level-match refresh granularity: B's gain steps at
        // block boundaries on that cadence, never per sample.
        let mut refreshed_transducer = None;
        if self.meter_blocks >= 25 {
            self.meter_blocks = 0;
            refreshed_transducer = self
                .processors
                .transducer
                .as_ref()
                .map(abras_core::transducer::TransducerMonitor::summarize);
            self.lufs_a = self
                .meter_a
                .summarize(f64::NEG_INFINITY)
                .integrated_lufs
                .filter(|value| value.is_finite());
            self.lufs_b = self
                .meter_b
                .summarize(f64::NEG_INFINITY)
                .integrated_lufs
                .filter(|value| value.is_finite());
            self.level_match_db = match (self.lufs_a, self.lufs_b) {
                (Some(a), Some(b)) => Some((a - b).clamp(-ipc::MAX_GAIN_DB, ipc::MAX_GAIN_DB)),
                _ => None,
            };
        }
        // A decaying peak, so the meter falls when the programme gets quiet
        // instead of latching the loudest frame forever. The decay lives on
        // the bridge because the publish below cannot read `DaemonState` back.
        self.peak_l = block_peak_l.max(self.peak_l * 0.90);
        self.peak_r = block_peak_r.max(self.peak_r * 0.90);
        // The ring owns the only loss count and `format_errors` owns the
        // conversion failures; the IPC `state` reports the same numbers as
        // the final summary, so a client never reads the constructor's zeros.
        self.control.publish_block_telemetry(&BlockTelemetry {
            blocks: self.blocks,
            input_frames: self.input_frames,
            output_frames: self.output_frames,
            overrun_frames: self.ring.overrun_frames,
            underrun_frames: self.ring.underrun_frames,
            format_errors: self.format_errors,
            peak_l: self.peak_l,
            peak_r: self.peak_r,
            integrated_lufs: self.lufs_a,
            level_match_db: self.level_match_db,
            rendered_blocks: self.rendered_blocks,
            crossfade_samples: self.crossfade_samples as u64,
        });
        // The opt-in transducer assessment is the one remaining callback lock
        // (accepted caveat, ledger 2026-12-03): it runs only when a transducer
        // monitor is configured, and only on the 25-block refresh.
        if let Some(transducer) = refreshed_transducer {
            self.control
                .update(|state| state.transducer = Some(transducer));
        }
    }

    /// Render one output block from the IPC PCM feed. Called from the playback
    /// callback, so the target sink's clock paces the GUI's stream: the feed
    /// supplies at most one block per callback, a short pull is silence (the
    /// feed counts it), and the renderer keeps running so its latency and the
    /// B-path delay stay aligned with the A render.
    fn render_pcm_block(&mut self, frames: usize) {
        if frames == 0 {
            return;
        }
        // The relay session owns the renderer once it has delivered audio, the
        // same arming predicate as `pcm_active`; an open-but-silent session
        // must not starve an active v1 file-player feed. Both sources are
        // pulled on the output clock.
        let session = self
            .relay
            .as_ref()
            .and_then(|relay| relay.current())
            .filter(|session| session.ring.has_audio());
        let feed = if session.is_some() {
            None
        } else {
            self.pcm.clone()
        };
        if session.is_none() && feed.is_none() {
            return;
        }
        if self.pcm_l.len() < frames {
            self.pcm_l.resize(frames, 0.0);
            self.pcm_r.resize(frames, 0.0);
        }
        {
            let Bridge { pcm_l, pcm_r, .. } = self;
            match (&session, &feed) {
                (Some(session), _) => {
                    session
                        .ring
                        .pop_into(&mut pcm_l[..frames], &mut pcm_r[..frames]);
                }
                (None, Some(feed)) => {
                    feed.pop_into(&mut pcm_l[..frames], &mut pcm_r[..frames]);
                }
                (None, None) => {}
            }
        }
        for plane in self.planes.iter_mut().take(2) {
            if plane.len() < frames {
                plane.resize(frames, 0.0);
            }
        }
        for frame in 0..frames {
            self.planes[0][frame] = f64::from(self.pcm_l[frame]);
            self.planes[1][frame] = f64::from(self.pcm_r[frame]);
        }
        let slots = self.pcm_slots;
        let gains = self.pcm_gains;
        self.process_planes(frames, &slots, &gains, 2);
    }

    /// Fill the output ring for one playback callback: an active IPC PCM
    /// session is rendered now; otherwise the capture callback has already
    /// queued the block. Split out so the sink-clock path is testable without
    /// a PipeWire buffer.
    fn fill_output(&mut self, frames: usize) {
        if self.pcm_active() {
            self.render_pcm_block(frames);
        }
        self.pop_output(frames);
    }

    /// Pull `frames` stereo frames out of the ring into `scratch`. A short
    /// ring is zero-filled and counted by the ring itself, and the counts are
    /// published to the IPC `state` here. Split out so the pull is testable
    /// without a PipeWire buffer.
    fn pop_output(&mut self, frames: usize) {
        let samples = frames * self.output_channels;
        if self.scratch.len() < samples {
            self.scratch.resize(samples, 0.0);
        }
        self.ring.pop_interleaved(&mut self.scratch[..samples]);
        // The IPC `state` feeds the GUI's ring-loss readout: publish the
        // ring's own counts where the pull changes them, not only in the
        // final summary. This is the playback callback, so the publish is
        // lock-free like the render path's.
        self.control.publish_stream_counters(
            self.output_frames,
            self.ring.overrun_frames,
            self.ring.underrun_frames,
            self.format_errors,
        );
    }

    fn on_output(&mut self, datas: &mut [Data], requested: usize) {
        let format = self.output_format;
        let channels = self.output_channels;
        let capacity = output_capacity(datas, format, channels);
        if capacity == 0 {
            return;
        }
        let frames = if requested > 0 {
            requested.min(capacity)
        } else {
            capacity
        };
        self.fill_output(frames);
        self.output_frames += frames as u64;
        if let Err(error) = write_output(
            datas,
            format,
            channels,
            frames,
            &self.scratch[..frames * channels],
        ) {
            self.format_errors += 1;
            self.last_error = Some(error);
        }
        // Publish after the write so a failed conversion is visible to the
        // IPC `state` on this callback, not one block late. The pull already
        // published the ring counters it owns.
        self.control.publish_stream_counters(
            self.output_frames,
            self.ring.overrun_frames,
            self.ring.underrun_frames,
            self.format_errors,
        );
    }
}

// --- buffer conversion ------------------------------------------------------

/// One mapped PipeWire buffer as the converter sees it: chunk offset/size and
/// the whole mapped region. Keeping this separate from `Data` is what makes
/// the byte/frame conversions testable without constructing a `spa_data`.
#[derive(Clone, Copy)]
struct PlaneView<'a> {
    offset: usize,
    size: usize,
    bytes: Option<&'a [u8]>,
}

/// Sample planes in one buffer: [`parse_negotiated`] refuses a stream with
/// more than 64 channels, and a planar buffer carries one plane per channel
/// (an interleaved buffer carries one).
const MAX_PLANES: usize = 64;

/// Fill `views[..count]` from `datas` and return the count. The caller owns
/// the fixed array, so the render callback never builds a `Vec`; a buffer
/// with more datas than [`MAX_PLANES`] is truncated, which the channel limit
/// already makes unreachable for a negotiated stream.
fn plane_views<'a>(datas: &'a mut [Data], views: &mut [PlaneView<'a>; MAX_PLANES]) -> usize {
    let count = datas.len().min(MAX_PLANES);
    for (view, data) in views.iter_mut().zip(datas.iter_mut()).take(count) {
        let (offset, size) = {
            let chunk = data.chunk();
            (chunk.offset() as usize, chunk.size() as usize)
        };
        *view = PlaneView {
            offset,
            size,
            bytes: data.data().map(|bytes| &*bytes),
        };
    }
    count
}

/// Read a planar or interleaved input buffer into `planes[channel][frame]`.
fn read_input_planes(
    datas: &mut [Data],
    format: SampleFormat,
    channels: usize,
    planes: &mut [Vec<f64>],
) -> Result<usize, String> {
    let mut views = [PlaneView {
        offset: 0,
        size: 0,
        bytes: None,
    }; MAX_PLANES];
    let count = plane_views(datas, &mut views);
    read_views(&views[..count], format, channels, planes)
}

/// NaN and infinities must stop at the PipeWire boundary: the render path and
/// the loudness meters are recursive, so one non-finite sample would poison
/// their state for the rest of the stream. They become silence.
fn sanitize_finite(planes: &mut [Vec<f64>], channels: usize, frames: usize) {
    for plane in planes.iter_mut().take(channels) {
        for sample in &mut plane[..frames] {
            if !sample.is_finite() {
                *sample = 0.0;
            }
        }
    }
}

/// The conversion behind [`read_input_planes`], over plain byte views.
fn read_views(
    views: &[PlaneView<'_>],
    format: SampleFormat,
    channels: usize,
    planes: &mut [Vec<f64>],
) -> Result<usize, String> {
    if channels == 0 {
        return Err("input buffer declares zero channels".to_string());
    }
    if planes.len() < channels {
        return Err(format!(
            "input has {channels} channels but the scratch plane table has {}",
            planes.len()
        ));
    }

    if format.is_planar() {
        if views.len() < channels {
            return Err(format!(
                "planar input has {} planes for {channels} channels",
                views.len()
            ));
        }
        let mut frames = usize::MAX;
        for (index, view) in views.iter().take(channels).enumerate() {
            let plane_frames = frames_in_plane(view.size, format).ok_or_else(|| {
                format!(
                    "input plane {index} has {} bytes, not a whole number of {}-byte samples",
                    view.size,
                    format.bytes_per_sample()
                )
            })?;
            frames = frames.min(plane_frames);
        }
        if frames == usize::MAX {
            return Ok(0);
        }
        let sample_bytes = frames * format.bytes_per_sample();
        for (channel, (view, plane)) in views
            .iter()
            .take(channels)
            .zip(planes.iter_mut())
            .enumerate()
        {
            let offset = view.offset;
            let bytes = view
                .bytes
                .ok_or_else(|| format!("input plane {channel} has no mapped memory"))?;
            if offset + sample_bytes > bytes.len() {
                return Err(format!(
                    "input plane {channel} chunk {offset}..{} exceeds {} mapped bytes",
                    offset + sample_bytes,
                    bytes.len()
                ));
            }
            let slice = &bytes[offset..offset + sample_bytes];
            if plane.len() < frames {
                plane.resize(frames, 0.0);
            }
            match format {
                SampleFormat::F32P => {
                    for (frame, sample) in slice.as_chunks::<4>().0.iter().enumerate() {
                        plane[frame] = f32::from_le_bytes(*sample) as f64;
                    }
                }
                SampleFormat::F64P => {
                    for (frame, sample) in slice.as_chunks::<8>().0.iter().enumerate() {
                        plane[frame] = f64::from_le_bytes(*sample);
                    }
                }
                _ => unreachable!("planar branch"),
            }
        }
        sanitize_finite(planes, channels, frames);
        Ok(frames)
    } else {
        let view = views
            .first()
            .ok_or_else(|| "interleaved input has no buffer".to_string())?;
        let (offset, size) = (view.offset, view.size);
        let frames = frames_interleaved(size, format, channels).ok_or_else(|| {
            format!(
                "interleaved input has {size} bytes, not a whole number of {}-byte {channels}-channel frames",
                format.bytes_per_sample()
            )
        })?;
        let stride = format.bytes_per_sample() * channels;
        let bytes = view
            .bytes
            .ok_or_else(|| "interleaved input has no mapped memory".to_string())?;
        if offset + frames * stride > bytes.len() {
            return Err(format!(
                "interleaved input chunk {offset}..{} exceeds {} mapped bytes",
                offset + frames * stride,
                bytes.len()
            ));
        }
        let slice = &bytes[offset..offset + frames * stride];
        for plane in planes.iter_mut().take(channels) {
            if plane.len() < frames {
                plane.resize(frames, 0.0);
            }
        }
        match format {
            SampleFormat::F32 => {
                for frame in 0..frames {
                    for (channel, plane) in planes.iter_mut().take(channels).enumerate() {
                        let at = frame * stride + channel * 4;
                        plane[frame] =
                            f32::from_le_bytes(slice[at..at + 4].try_into().unwrap()) as f64;
                    }
                }
            }
            SampleFormat::F64 => {
                for frame in 0..frames {
                    for (channel, plane) in planes.iter_mut().take(channels).enumerate() {
                        let at = frame * stride + channel * 8;
                        plane[frame] = f64::from_le_bytes(slice[at..at + 8].try_into().unwrap());
                    }
                }
            }
            _ => unreachable!("interleaved branch"),
        }
        sanitize_finite(planes, channels, frames);
        Ok(frames)
    }
}

/// Maximum frames the playback buffer's mapped memory can hold.
fn output_capacity(datas: &mut [Data], format: SampleFormat, channels: usize) -> usize {
    let mut views = [PlaneView {
        offset: 0,
        size: 0,
        bytes: None,
    }; MAX_PLANES];
    let count = plane_views(datas, &mut views);
    capacity_from_views(&views[..count], format, channels)
}

fn capacity_from_views(views: &[PlaneView<'_>], format: SampleFormat, channels: usize) -> usize {
    if channels == 0 {
        return 0;
    }
    let bytes_per_sample = format.bytes_per_sample();
    if format.is_planar() {
        if views.len() < channels {
            return 0;
        }
        views
            .iter()
            .take(channels)
            .map(|view| {
                view.bytes
                    .map(|bytes| bytes.len() / bytes_per_sample)
                    .unwrap_or(0)
            })
            .min()
            .unwrap_or(0)
    } else {
        views
            .first()
            .and_then(|view| view.bytes)
            .map(|bytes| bytes.len() / (bytes_per_sample * channels))
            .unwrap_or(0)
    }
}

/// Write interleaved f32 samples into a planar or interleaved playback buffer.
fn write_output(
    datas: &mut [Data],
    format: SampleFormat,
    channels: usize,
    frames: usize,
    samples: &[f32],
) -> Result<(), String> {
    let sample_bytes = format.bytes_per_sample();
    if samples.len() < frames * channels {
        return Err(format!(
            "playback scratch has {} samples for {frames} frames",
            samples.len()
        ));
    }
    if format.is_planar() {
        if datas.len() < channels {
            return Err(format!(
                "planar playback has {} planes for {channels} channels",
                datas.len()
            ));
        }
        let plane_size = frames * sample_bytes;
        for (channel, data) in datas.iter_mut().take(channels).enumerate() {
            {
                let chunk = data.chunk_mut();
                *chunk.offset_mut() = 0;
                *chunk.size_mut() = u32::try_from(plane_size)
                    .map_err(|_| "playback plane is too large".to_string())?;
                *chunk.stride_mut() = sample_bytes as i32;
            }
            let bytes = data
                .data()
                .ok_or_else(|| format!("playback plane {channel} has no mapped memory"))?;
            write_plane_samples(bytes, format, frames, channels, samples, channel)?;
        }
        Ok(())
    } else {
        let data = datas
            .first_mut()
            .ok_or_else(|| "interleaved playback has no buffer".to_string())?;
        let stride = sample_bytes * channels;
        let size = frames * stride;
        {
            let chunk = data.chunk_mut();
            *chunk.offset_mut() = 0;
            *chunk.size_mut() =
                u32::try_from(size).map_err(|_| "playback buffer is too large".to_string())?;
            *chunk.stride_mut() = stride as i32;
        }
        let bytes = data
            .data()
            .ok_or_else(|| "interleaved playback has no mapped memory".to_string())?;
        write_interleaved_samples(bytes, format, frames, channels, samples)
    }
}

/// Write one channel's interleaved samples into a planar playback plane.
fn write_plane_samples(
    bytes: &mut [u8],
    format: SampleFormat,
    frames: usize,
    channels: usize,
    samples: &[f32],
    channel: usize,
) -> Result<(), String> {
    let sample_bytes = format.bytes_per_sample();
    let plane_size = frames * sample_bytes;
    if bytes.len() < plane_size {
        return Err(format!(
            "playback plane {channel} holds {} bytes, needs {plane_size}",
            bytes.len()
        ));
    }
    match format {
        SampleFormat::F32P => {
            for frame in 0..frames {
                let sample = samples[frame * channels + channel];
                bytes[frame * 4..frame * 4 + 4].copy_from_slice(&sample.to_le_bytes());
            }
        }
        SampleFormat::F64P => {
            for frame in 0..frames {
                let sample = f64::from(samples[frame * channels + channel]);
                bytes[frame * 8..frame * 8 + 8].copy_from_slice(&sample.to_le_bytes());
            }
        }
        _ => unreachable!("planar branch"),
    }
    Ok(())
}

/// Write interleaved samples into one interleaved playback buffer.
fn write_interleaved_samples(
    bytes: &mut [u8],
    format: SampleFormat,
    frames: usize,
    channels: usize,
    samples: &[f32],
) -> Result<(), String> {
    let sample_bytes = format.bytes_per_sample();
    let stride = sample_bytes * channels;
    let size = frames * stride;
    if bytes.len() < size {
        return Err(format!(
            "playback buffer holds {} bytes, needs {size}",
            bytes.len()
        ));
    }
    match format {
        SampleFormat::F32 => {
            for (frame, sample) in samples[..frames * channels].iter().enumerate() {
                bytes[frame * 4..frame * 4 + 4].copy_from_slice(&sample.to_le_bytes());
            }
        }
        SampleFormat::F64 => {
            for (frame, sample) in samples[..frames * channels].iter().enumerate() {
                bytes[frame * 8..frame * 8 + 8].copy_from_slice(&f64::from(*sample).to_le_bytes());
            }
        }
        _ => unreachable!("interleaved branch"),
    }
    Ok(())
}

// --- streams ----------------------------------------------------------------

struct CaptureData {
    bridge: Rc<RefCell<Bridge>>,
    quit: MainLoopRc,
}

struct PlaybackData {
    bridge: Rc<RefCell<Bridge>>,
    quit: MainLoopRc,
}

fn state_label(state: &StreamState) -> String {
    match state {
        StreamState::Error(error) => format!("error: {error}"),
        StreamState::Unconnected => "unconnected".to_string(),
        StreamState::Connecting => "connecting".to_string(),
        StreamState::Paused => "paused".to_string(),
        StreamState::Streaming => "streaming".to_string(),
    }
}

fn pw_error(error: pw::Error) -> RunError {
    RunError::Pipewire(error.to_string())
}

fn runtime_hint() -> String {
    std::env::var("PIPEWIRE_RUNTIME_DIR")
        .or_else(|_| std::env::var("XDG_RUNTIME_DIR"))
        .unwrap_or_else(|_| "<unset>".to_string())
}

/// Load the scanned head mesh once, before any stream exists.
/// `prepare_head_mesh` has already staged a `.ply` to a temporary `.obj` in
/// `cfg.head_mesh_staged`, and [`SinkConfig::validate`] established an existing
/// `.obj` path. The staged copy wins: the OBJ reader cannot parse the user's
/// `.ply`, which stays in `head_mesh` for display.
fn load_head_mesh(cfg: &SinkConfig) -> Result<Option<abras_core::bem::TriangleMesh>, RunError> {
    match cfg.head_mesh_staged.as_ref().or(cfg.head_mesh.as_ref()) {
        Some(path) => abras_core::mesh_io::read_obj_file(path)
            .map(Some)
            .map_err(|error| RunError::HeadMesh {
                path: path.display().to_string(),
                detail: error.to_string(),
            }),
        None => Ok(None),
    }
}

/// What a tracked build measured, for the startup line and the construction
/// contract test.
struct TrackedBuild {
    renderer: Renderer,
    /// Source renders folded into the late-bus filter set
    /// ([`abras_core::room::ROOM_LATE_BUS_CHANNELS`] in production).
    renders: usize,
    /// In-process cache verdict for the fold.
    cache: abras_core::room::RoomLateBusCacheStatus,
    /// The exact bank the fold was built from, retained so the construction
    /// contract test can compare the decoder object it was handed.
    #[cfg(test)]
    bank: Arc<abras_core::plus::KernelBank>,
    /// Address of the decoder object handed to the fold; the test asserts it is
    /// [`abras_core::plus::KernelBank::room_decoder`], never a re-derivation.
    #[cfg(test)]
    decoder_addr: usize,
    /// The ISM early fold the construction wired into the bus: tap count and the
    /// ZERO-pose equivalence the producer asserted. `Some` only when the fold
    /// ran (the sabotage lever and a bank without a room leave it `None`).
    #[cfg(test)]
    early: Option<EarlyFoldStats>,
}

/// Summary of the wired ISM early fold, for the construction contract.
#[cfg(test)]
#[derive(Debug, Clone, Copy)]
struct EarlyFoldStats {
    taps: usize,
    rel_l2: [f64; 2],
    peak: f64,
}

/// The bank's own room decoder, or a loud refusal.
///
/// Option A: the decoder the full bank folded its room IR with is the one the
/// late bus must fold through. A bank without one (an anechoic Brown–Duda bank)
/// refuses; it never re-derives a decoder and never falls back to the static
/// `Plus` path.
fn tracked_room_decoder(
    bank: &abras_core::plus::KernelBank,
) -> Result<&abras_core::hoa::MagLsDecoder, RunError> {
    bank.room_decoder()
        .ok_or_else(|| RunError::TrackingUnavailable {
            detail: "the synthesized full KernelBank has no room decoder (`room_decoder()` is \
                     None); the tracked late bus refuses to re-derive one or fall back to the \
                     static plus path"
                .to_string(),
        })
}

/// Startup tracking settings, including the readiness facts reported once in
/// `state.tracking.ready`. The three build facts are reported even when
/// tracking is off, so a client can see whether a restart with `--tracking`
/// would succeed.
fn tracking_settings_for(cfg: &SinkConfig, bound_addr: String) -> TrackingSettings {
    let room_requested = !cfg.room.is_anechoic() || cfg.room_json.is_some();
    let plus_renderer = cfg.renderer == RendererMode::Plus;
    let rate_48k = cfg.sample_rate == 48_000;
    if cfg.tracking {
        let (transport, _) = abras_core::tracking::parse_tracking_addr(&cfg.tracking_addr)
            .unwrap_or((abras_core::tracking::TrackingTransport::Udp, ""));
        TrackingSettings::bound(bound_addr, cfg.tracking_stale_ms)
            .with_transport(transport)
            .with_readiness(plus_renderer, room_requested, rate_48k)
    } else {
        TrackingSettings::default().with_readiness(plus_renderer, room_requested, rate_48k)
    }
}

/// Fold the tracked late bus with the profile's own `use_fdn_velvet` carrier.
///
/// [`abras_core::room::room_late_bus_filters`] is the FDN-only convenience
/// wrapper (its last argument forwards `false`); a velvet bake folded through
/// it disagrees with the bank and matches neither cache recipe (I-1). This is
/// the daemon consumer's single fold site, kept separate so the flag plumbing
/// is testable without synthesizing the 544 MiB production banks.
#[allow(clippy::too_many_arguments)] // mirrors the 12-arg room constructor (room.rs)
fn fold_tracked_room_filters(
    plus: &abras_core::plus::PlusCfg,
    room: &ResolvedRoom,
    decoder: &abras_core::hoa::MagLsDecoder,
    freqs: &[f64],
    fs: f64,
    pre_delay_s: f64,
    tail_s: f64,
    sources: &[[f64; 3]],
    seeds: &[u64],
    schedule: &abras_core::room::LateBusSchedule,
) -> (
    std::sync::Arc<abras_core::room::RoomLateBusFilters>,
    abras_core::room::RoomLateBusCacheStatus,
) {
    let use_fdn_velvet = plus.use_fdn_velvet && !velvet_consumer_sabotage();
    abras_core::room::room_late_bus_filters_with_velvet(
        &room.geometry,
        &plus.atmosphere,
        decoder,
        freqs,
        fs,
        pre_delay_s,
        room.quality,
        tail_s,
        use_fdn_velvet,
        sources,
        seeds,
        schedule,
    )
}

/// Build the live-tracking renderer (`--tracking`).
///
/// The late bus is folded through the *full* bank's own decoder, grid and tail
/// duration (option A, live-pose change list §3.1), with the public slot recipe
/// ([`abras_core::plus::late_bus_speaker_positions`]) and the frozen per-feed
/// seeds ([`abras_core::room::late_bus_seeds`]). The direct + BTM + FDTD residual
/// engine runs from a second bank with the late layer and the ISM early layer
/// removed; the ISM early layer is folded into the same HOA ingest
/// ([`abras_core::room::early_reflection_bus_filters`] -> `add_early_ingest`),
/// so the early set rides the pose-rotated decoder with the late field instead
/// of being dropped. At `Pose::ZERO` the engine renders the full bank verbatim
/// and the bus never launches.
///
/// Startup-only, control thread: the fold costs
/// [`abras_core::room::ROOM_LATE_BUS_CHANNELS`] full room renders plus the ISM
/// fold and never runs on the audio thread.
fn build_tracked(
    cfg: &SinkConfig,
    room: Option<&ResolvedRoom>,
    head_mesh: Option<&abras_core::bem::TriangleMesh>,
    measured: Option<&MeasuredHead>,
) -> Result<TrackedBuild, RunError> {
    use abras_core::plus::{
        BinauralPlus, KernelBank, LateHoaBusDecoder, LateHoaBusEngine, LateHoaBusFilters,
        LateHoaBusSchedule,
    };
    use abras_core::room::{LateBusSchedule, ROOM_LATE_BUS_CHANNELS};

    let room = room.ok_or(RunError::Config(
        crate::error::ConfigError::TrackingNeedsRoom,
    ))?;
    let rate = cfg.sample_rate;
    if rate != 48_000 {
        return Err(RunError::TrackingUnavailable {
            detail: format!(
                "the tracked late bus is 48 kHz only (requested {rate} Hz); the room schedule \
                 is the frozen 48 kHz 8x256 + 7x2048 grid and a rate-scaled one does not exist"
            ),
        });
    }
    let plus = cfg.plus_cfg();
    let use_cuda = plus.use_cuda;
    let mask = cfg.channel_map()?.mask;
    let heights = abras_core::dsp::has_heights(mask);
    let custom_room = room.custom_room();
    let started = std::time::Instant::now();

    // 1. The two banks the bus crossfades between, with the same head/profile
    //    the static path uses. `Arc<KernelBank>` keeps the decoder accessor valid.
    let full_bank = KernelBank::synthesize_cached_with_heights_measured(
        plus.clone(),
        rate,
        custom_room,
        head_mesh,
        heights,
        measured,
    );
    // The E17 residual bank: direct + BTM + FDTD with the ISM early layer
    // suppressed. The ISM taps are not dropped: they are folded into the HOA
    // late-bus ingest below (`early_reflection_bus_filters`), so the engaged
    // path carries direct + BTM + FDTD plus a pose-rotated early set while the
    // pose-zero full bank still renders the complete room bake verbatim.
    let direct_bank = KernelBank::synthesize_direct_btm_cached_with_heights_measured(
        plus.clone(),
        rate,
        custom_room,
        head_mesh,
        heights,
        measured,
    );

    // 2. The decoder the full bank actually folded with, never a re-derivation.
    let decoder = tracked_room_decoder(&full_bank)?;
    let freqs = full_bank.synthesis_freqs();
    let tail_s = full_bank.room_tail_duration_s();
    let fs = rate as f64;
    let pre_delay_s = full_bank.pre_delay_samples as f64 / fs;

    // 3. The fold: same geometry the bank synthesized, public slot recipe,
    //    frozen seeds, the bank's own decoder/grid/tail.
    let sources = abras_core::plus::late_bus_speaker_positions(&room.geometry, &plus);
    let seeds = abras_core::room::late_bus_seeds();
    let (room_filters, cache) = fold_tracked_room_filters(
        &plus,
        room,
        decoder,
        &freqs,
        fs,
        pre_delay_s,
        tail_s,
        &sources,
        &seeds,
        &LateBusSchedule::room_48k(),
    );
    let renders = room_filters.renders();
    let ingest = room_filters.ingest();
    let mut src_re = Vec::with_capacity(ingest.len());
    let mut src_im = Vec::with_capacity(ingest.len());
    for z in ingest {
        src_re.push(z.re);
        src_im.push(z.im);
    }
    // The filter set is ~544 MiB at the production grid; release it before the
    // reordered copy allocates its own pair.
    drop(room_filters);

    // 4. Consumer + engine. The two schedules encode the same 8x256 + 7x2048
    //    layout; `from_ear_ch_hoa_part` fails loudly if they ever drift.
    let schedule = LateHoaBusSchedule::world_space(256);
    let mut filters = LateHoaBusFilters::from_ear_ch_hoa_part(
        schedule,
        ROOM_LATE_BUS_CHANNELS,
        abras_core::hoa::HOA_CH,
        2,
        &src_re,
        &src_im,
    )
    .map_err(RunError::Internal)?;
    drop(src_re);
    drop(src_im);

    // 4b. The E17 early fold: the ISM layer the residual direct bank omits is
    //     built from the same geometry, decoder, grid and tail as the bake, with
    //     the bank's own FDTD step (option A) so the complementary high-pass
    //     matches the synthesis seam instead of a re-derived grid. The fold's
    //     ingest rides the same pose-folded decoder as the late field.
    let early = abras_core::room::early_reflection_bus_filters(
        &room.geometry,
        &plus.atmosphere,
        decoder,
        &freqs,
        fs,
        pre_delay_s,
        tail_s,
        full_bank.fdtd_dt_s,
        &sources,
        &LateBusSchedule::room_48k(),
    )
    .map_err(RunError::Internal)?;
    #[cfg(test)]
    let early_stats = Some(EarlyFoldStats {
        taps: early.taps(),
        rel_l2: early.rel_l2(),
        peak: early.peak(),
    });
    add_early_fold(&mut filters, &early)?;
    drop(early);

    let base = LateHoaBusDecoder::from_magls(schedule, decoder).map_err(RunError::Internal)?;
    #[cfg(test)]
    let decoder_addr = decoder as *const abras_core::hoa::MagLsDecoder as usize;
    let full = BinauralPlus::from_bank(mask, plus.clone(), rate, &full_bank);
    let direct = BinauralPlus::from_bank(mask, plus, rate, &direct_bank);
    let engine =
        LateHoaBusEngine::new(full, direct, filters, base, use_cuda).map_err(RunError::Internal)?;
    let elapsed = started.elapsed();
    let mut renderer = Renderer::new_plus_tracked_with_stale(
        engine,
        cfg.tracking_stale_ms.saturating_mul(1_000_000),
    )
    .map_err(RunError::Internal)?;
    // Item 8: every pose installation also refreshes the direct + BTM field on
    // the worker thread (700 ms request cadence, stale results dropped, ZERO
    // restored from the resident canonical bank). The audio thread never
    // builds a bank.
    attach_direct_refresh(
        &mut renderer,
        DirectRefresh {
            plus: &cfg.plus_cfg(),
            sample_rate: rate,
            mask,
            heights,
            custom_room,
            head_mesh,
            measured,
        },
    )?;
    let build = TrackedBuild {
        renderer,
        renders,
        cache,
        #[cfg(test)]
        bank: full_bank,
        #[cfg(test)]
        decoder_addr,
        #[cfg(test)]
        early: early_stats,
    };
    eprintln!(
        "tracking: late bus folded in {:.2} s ({} room renders, cache {:?})",
        elapsed.as_secs_f64(),
        build.renders,
        build.cache
    );
    Ok(build)
}

/// `ABRAS_SABOTAGE_PIPEWIRE_SKIP_EARLY_FOLD=1`: build no ISM early fold, so the
/// daemon early-energy test (`a_tracked_bus_carries_the_ism_early_layer_at_zero_and_rotates_it`)
/// reds. Test-only; only `1`/`true` enable it.
///
/// The core's `ABRAS_SABOTAGE_EARLY_BUS_ZERO` leg cannot serve this test: it is
/// compiled into `abras-core` unit builds only, and the daemon test links the
/// crate as a library (`cfg(not(test))`), so this daemon-side lever is the one
/// that can red the wiring.
fn early_fold_skipped() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_SKIP_EARLY_FOLD")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Sum the ISM early fold into the resident late-bus filters (E17 Stage 2).
///
/// Kept as the single daemon consumer so the wiring test exercises the exact
/// call `build_tracked` makes, and so the env-gated skip lever above reds both
/// the construction contract and the runtime energy test.
fn add_early_fold(
    filters: &mut abras_core::plus::LateHoaBusFilters,
    early: &abras_core::room::EarlyReflectionBusFilters,
) -> Result<(), RunError> {
    if early_fold_skipped() {
        eprintln!("ABRAS_SABOTAGE_PIPEWIRE_SKIP_EARLY_FOLD set: dropping the ISM early fold");
        return Ok(());
    }
    filters.add_early_ingest(early).map_err(RunError::Internal)
}

/// `ABRAS_SABOTAGE_PIPEWIRE_SKIP_DIRECT_REFRESH=1`: do not attach the E17
/// direct + BTM bank worker, so the daemon wiring test reds. Test-only.
fn skip_direct_refresh_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_SKIP_DIRECT_REFRESH")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Spawn the off-thread E17 direct + BTM bank builder for a tracked renderer
/// and attach it to the pose path.
///
/// The worker owns its own copies of the bank inputs, so the pose loop can post
/// a rebuild without touching the audio thread. From then on every pose
/// installation targets the new direct field: requests are posted at most once
/// per `LATE_BUS_DIRECT_REFRESH_NS` (700 ms), a finished bank whose pose was
/// superseded is dropped, and `Pose::ZERO` restores the resident canonical bank
/// immediately instead of waiting for a rebuild.
/// The startup inputs the E17 direct-bank worker is built from.
struct DirectRefresh<'a> {
    plus: &'a abras_core::plus::PlusCfg,
    sample_rate: u32,
    mask: u32,
    heights: bool,
    custom_room: Option<&'a abras_core::room::RoomGeometry>,
    head_mesh: Option<&'a abras_core::bem::TriangleMesh>,
    measured: Option<&'a MeasuredHead>,
}

fn attach_direct_refresh(
    renderer: &mut Renderer,
    inputs: DirectRefresh<'_>,
) -> Result<(), RunError> {
    use abras_core::plus::DirectBankWorker;
    if skip_direct_refresh_sabotage() {
        return Ok(());
    }
    let worker = DirectBankWorker::new(
        inputs.plus.clone(),
        inputs.sample_rate,
        inputs.mask,
        inputs.heights,
        inputs.custom_room.cloned(),
        inputs.head_mesh.cloned(),
        inputs.measured.cloned(),
    )
    .map_err(RunError::Internal)?;
    renderer
        .attach_direct_bank_worker(worker)
        .map_err(RunError::Internal)
}

/// Build the live-tracking renderer (`--tracking`); see [`build_tracked`].
fn build_tracked_renderer(
    cfg: &SinkConfig,
    room: Option<&ResolvedRoom>,
    head_mesh: Option<&abras_core::bem::TriangleMesh>,
    measured: Option<&MeasuredHead>,
) -> Result<Renderer, RunError> {
    Ok(build_tracked(cfg, room, head_mesh, measured)?.renderer)
}

/// A decoded two-channel room BRIR (`bake.assets.brir` in a profile bundle).
#[derive(Debug)]
struct RoomBrir {
    sample_rate: u32,
    left: Vec<f64>,
    right: Vec<f64>,
}

/// Decode the interleaved float32 RIFF/WAVE the bundle's install step writes.
///
/// Strict by design: the asset is produced by
/// [`abras_core::wav::write_f32_fact`] (two channels, IEEE float, 32-bit) and
/// checked against the bundle digest before this runs, so any other shape is a
/// corrupt asset, not a format to guess at.
fn read_room_brir(path: &Path) -> Result<RoomBrir, String> {
    let (info, data_off) = abras_core::wav::read_info(path).map_err(|e| e.to_string())?;
    if info.channels != 2 {
        return Err(format!(
            "the room BRIR must be 2-channel, got {}",
            info.channels
        ));
    }
    if !info.float || info.bits != 32 {
        return Err(format!(
            "the room BRIR must be 32-bit IEEE float, got {}-bit {}",
            info.bits,
            if info.float { "float" } else { "PCM" }
        ));
    }
    if info.data_len == 0 || info.data_len % 8 != 0 {
        return Err(format!(
            "the room BRIR data chunk is {} bytes, not a whole number of stereo frames",
            info.data_len
        ));
    }
    let frames = (info.data_len / 8) as usize;
    let mut bytes = vec![0u8; info.data_len as usize];
    let mut file = std::fs::File::open(path).map_err(|e| format!("cannot open the file: {e}"))?;
    file.seek(SeekFrom::Start(data_off))
        .map_err(|e| format!("cannot seek to the data chunk: {e}"))?;
    file.read_exact(&mut bytes)
        .map_err(|e| format!("cannot read the {} data bytes: {e}", info.data_len))?;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    // `data_len % 8 == 0` above means the remainder is empty.
    for frame in bytes.as_chunks::<8>().0 {
        let l = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]) as f64;
        let r = f32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]) as f64;
        if !l.is_finite() || !r.is_finite() {
            return Err(format!("non-finite sample at frame {}", left.len()));
        }
        left.push(l);
        right.push(r);
    }
    Ok(RoomBrir {
        sample_rate: info.rate,
        left,
        right,
    })
}

/// Build the kernel bank the baked room BRIR renders through.
///
/// The asset is the front pair of the synthesized bank (`ir_l[0]` is
/// FL → left ear, `ir_r[1]` is FR → right ear), so it is installed there and
/// every other slot stays a zero kernel: the easy-mode chain is a stereo
/// front-pair render, never a per-slot bank. The pre-delay matches every other
/// bank, and there is no room decoder because the untracked renderer never
/// rebuilds one.
fn brir_kernel_bank(
    cfg: &abras_core::plus::PlusCfg,
    sample_rate: u32,
    brir: &RoomBrir,
) -> KernelBank {
    let taps = brir.left.len().min(brir.right.len());
    let mut ir_l = vec![vec![0.0_f64; taps]; SLOTS];
    let mut ir_r = vec![vec![0.0_f64; taps]; SLOTS];
    ir_l[0] = brir.left[..taps].to_vec();
    ir_r[1] = brir.right[..taps].to_vec();
    KernelBank {
        sample_rate,
        cfg: cfg.clone(),
        // The baked BRIR is a stereo front-pair render on the legacy table; the
        // plus geometry is WFX (the field only identifies the pairing).
        geometry: SlotGeometry::WFX,
        ir_l,
        ir_r,
        pre_delay_samples: (PRE_DELAY_S * f64::from(sample_rate)).round().max(1.0) as usize,
        room_decoder: None,
        fdtd_dt_s: None,
    }
}

/// Build the renderer for a bundle-carried room BRIR instead of synthesizing
/// the room.
///
/// The core's stereo pass-through is keyed on `mask == MASK_STEREO`. A baked
/// BRIR is exactly what a stereo stream must convolve, so the front pair is
/// convolved by carrying the centre bit in the mask: the centre kernel is
/// zero and no centre channel is ever fed, so only the bypass check changes.
fn build_baked_room_renderer(cfg: &SinkConfig, path: &Path) -> Result<Renderer, RunError> {
    let brir = read_room_brir(path).map_err(|detail| RunError::BakedRoomIr {
        path: path.display().to_string(),
        detail,
    })?;
    if brir.sample_rate != cfg.sample_rate {
        return Err(RunError::BakedRoomIr {
            path: path.display().to_string(),
            detail: format!(
                "was written at {} Hz but the sink runs at {} Hz; save the bundle at the sink \
                 rate or re-run room synthesis",
                brir.sample_rate, cfg.sample_rate
            ),
        });
    }
    let plus = cfg.plus_cfg();
    let bank = brir_kernel_bank(&plus, cfg.sample_rate, &brir);
    let mask = cfg.channel_map()?.mask;
    // SABOTAGE (env-gated, test-only): hand the renderer the plain stereo
    // mask, restoring the core pass-through so the convolution test goes red.
    let mask = if brir_passthrough_sabotage() {
        mask
    } else {
        mask | CH_FC
    };
    Ok(Renderer::Plus(Box::new(BinauralPlus::from_bank(
        mask,
        plus,
        cfg.sample_rate,
        &bank,
    ))))
}

/// `ABRAS_SABOTAGE_PIPEWIRE_BRIR_PASSTHROUGH=1` (test builds only): use the
/// plain stereo mask for a baked BRIR, restoring the core's pass-through.
fn brir_passthrough_sabotage() -> bool {
    #[cfg(test)]
    {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PIPEWIRE_BRIR_PASSTHROUGH")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// The live master limiter at the sink's output width.
///
/// One construction seam for the live path and its CPU-budget benchmark: a
/// limiter built for any other width would silently leave the extra output
/// channels unlimited and their telemetry lanes deaf.
fn live_limiter(rate: u32) -> Limiter {
    let mut limiter = Limiter::enabled(LimiterCfg::default(), rate, SINK_OUTPUT_CHANNELS);
    limiter.set_telemetry(true);
    limiter
}

/// Connect to the server and run the sink until `quit_after`, a stream error,
/// or the process is terminated.
pub fn connect(
    cfg: &SinkConfig,
    room: Option<&ResolvedRoom>,
    opts: &ConnectOptions,
) -> Result<RunReport, RunError> {
    cfg.validate()?;
    let map = cfg.channel_map()?;

    pw::init();
    let main_loop = MainLoopRc::new(None).map_err(pw_error)?;
    let context = ContextRc::new(&main_loop, None).map_err(pw_error)?;
    let core = context
        .connect_rc(None)
        .map_err(|error| RunError::NoServer {
            runtime: runtime_hint(),
            detail: error.to_string(),
        })?;

    let head_mesh = load_head_mesh(cfg)?;
    // A scanned mesh replaces the measured head outright; validate() already
    // refuses --sofa + --head-mesh together.
    let measured = if head_mesh.is_some() {
        None
    } else {
        match &cfg.sofa {
            Some(path) => Some(
                MeasuredHead::load(
                    path,
                    cfg.sample_rate,
                    cfg.sofa_itd_radius_m,
                    cfg.sofa_source_radius_m,
                    cfg.masked_magls,
                )
                .map_err(RunError::Sofa)?,
            ),
            None => None,
        }
    };
    // The control socket is served only from the live path: the dry run never
    // reaches this function, and a missing PipeWire server fails above.
    let socket_path = opts
        .ipc_socket
        .clone()
        .or_else(ipc::default_socket_path)
        .ok_or_else(|| {
            RunError::Ipc(
                "no runtime dir for the control socket; set PIPEWIRE_RUNTIME_DIR or XDG_RUNTIME_DIR"
                    .to_string(),
            )
        })?;
    let pcm_path = ipc::pcm_socket_path(&socket_path);
    // Bind both endpoints before the first build: a preset room can take
    // minutes to synthesize, and the host's start probe is `connect(pcm)`. A
    // reservation accepts into the listen backlog until its server starts
    // serving, so the probe succeeds while the room builds; no command is
    // answered before the state exists.
    let control_reservation =
        ipc::reserve_socket(&socket_path).map_err(|error| RunError::Ipc(error.to_string()))?;
    let pcm_reservation =
        ipc::reserve_socket(&pcm_path).map_err(|error| RunError::Ipc(error.to_string()))?;
    let custom_room = room.and_then(ResolvedRoom::custom_room);
    let renderer = if cfg.tracking {
        // No silent fallback: a tracked run never renders the static engine.
        build_tracked_renderer(cfg, room, head_mesh.as_ref(), measured.as_ref())?
    } else {
        match cfg.room_ir_plan() {
            // The bundle carries the installed chain's own room response:
            // convolve it instead of re-synthesizing the room.
            RoomIrPlan::Baked { path } => build_baked_room_renderer(cfg, &path)?,
            RoomIrPlan::Synthesize => Renderer::new_with_assets_and_measured(
                cfg.renderer,
                cfg.plus_cfg(),
                map.mask,
                cfg.sample_rate,
                custom_room,
                head_mesh.as_ref(),
                measured.as_ref(),
            ),
        }
    };
    // Bind the OpenTrack receiver on the control thread, before any stream
    // exists: an occupied port fails startup naming the address.
    let pump = if cfg.tracking {
        Some(
            OpenTrackPump::bind(
                &cfg.tracking_addr,
                cfg.tracking_stale_ms.saturating_mul(1_000_000),
            )
            .map_err(|error| RunError::TrackingBind {
                addr: cfg.tracking_addr.clone(),
                detail: error.to_string(),
            })?,
        )
    } else {
        None
    };
    // Report the port that was actually bound (`:0` resolves to an ephemeral
    // one), so a client can echo it back to `set_tracking`.
    let bound = pump
        .as_ref()
        .and_then(|pump| pump.local_addr().ok())
        .map(|addr| addr.to_string())
        .unwrap_or_else(|| cfg.tracking_addr.clone());
    let tracking_settings = tracking_settings_for(cfg, bound);
    let renderer_latency_samples = renderer_latency(&renderer) as usize;
    // Startup-fixed live processors. Built before the selector so the
    // published latency it reports includes them from the first handshake.
    let processors = build_processors(cfg, measured.as_ref())?;
    let processor_extra = processors.published_extra();
    let nupola_active = match &renderer {
        Renderer::Plus(plus) => plus.nupola_active(),
        Renderer::PlusTracked(t) => t.nupola_active(),
    };
    // The opt-in master limiter. Its lookahead is part of the chain's reported
    // latency (`pdc_frames` includes it), so the host's compensation stays
    // truthful when the flag is on.
    let limiter = opts.limiter.then(|| live_limiter(cfg.sample_rate));
    let limiter_latency = limiter.as_ref().map_or(0, Limiter::latency_samples);
    // P-1: the published capture-to-output total includes every delaying
    // stage; the dry-path delay includes only the pre-crossfade ones (renderer
    // + XTC), because the limiter and unmask are common-mode after the fade.
    let latency_samples = renderer_latency_samples + processor_extra + limiter_latency;
    let bypass_delay_samples = renderer_latency_samples + processors.relative_latency();
    let renderer = Arc::new(Mutex::new(renderer));

    let control = Arc::new(ControlState::new_with_tracking(
        DaemonState {
            sample_rate: cfg.sample_rate,
            quantum: cfg.quantum,
            latency_samples,
            renderer: cfg.renderer.label().to_string(),
            profile: cfg.profile.label().to_string(),
            nupola_active,
            // Before the first block the bridge reports the same value; this keeps
            // an early `state` request truthful about the bypass delay.
            bypass_delay_samples: bypass_delay_samples as u64,
            // The bridge computes the exact ramp from the rate/quantum on its
            // first block; this early value matches that rule.
            crossfade_samples: ((5.0 * f64::from(cfg.sample_rate) / 1000.0).round() as u64)
                .min(u64::from(cfg.quantum))
                .max(1),
            ..DaemonState::default()
        },
        tracking_settings,
    ));
    // §2.3: the live `set_xtc` design path. The builder reuses the startup
    // design through `build_startup_xtc`; `startup` records whether a
    // canceller was armed (a live edit can never arm or disarm), and the
    // startup latency is what a rebuild must keep identical.
    let startup_xtc = processors
        .xtc
        .as_ref()
        .and_then(|_| crate::live_xtc::SinkXtcBuilder::startup_spec(cfg));
    let startup_xtc_latency = processors
        .xtc
        .as_ref()
        .map_or(0, abras_core::xtc::XtcProcessor::latency_samples);
    control.attach_xtc(
        Arc::new(crate::live_xtc::SinkXtcBuilder::new(
            cfg.clone(),
            measured.clone(),
        )),
        opts.xtc_explicit.clone(),
        startup_xtc,
        startup_xtc_latency,
    );
    // The selector owns the runtime room/head command: it rebuilds the chain
    // on this thread and swaps it into the render callback under its mutex.
    let selector = Arc::new(
        Selector::new(
            cfg.clone(),
            head_mesh.clone(),
            measured.clone(),
            map.mask,
            renderer.clone(),
            u32::try_from(limiter_latency).unwrap_or(u32::MAX),
        )
        .with_processor_latency(u32::try_from(processor_extra).unwrap_or(u32::MAX)),
    );
    let relay = RelayState::new(
        cfg.sample_rate,
        cfg.quantum,
        u32::try_from(latency_samples).unwrap_or(u32::MAX),
        Some(selector),
    );
    let ipc_server =
        IpcServer::start_with_relay_on(control_reservation, control.clone(), relay.clone())
            .map_err(|error| RunError::Ipc(error.to_string()))?;
    // §1.3: the control server's accepted-connection count, so the run loop can
    // tell "no control client" from "the GUI still holds the host".
    let control_connections = ipc_server.connection_gauge();

    // The PCM data plane is the control socket's sibling. Its bounded feed is
    // pulled by the playback callback on the target sink's clock; the GUI's
    // sender is backpressured through the socket, never through the render
    // thread. `pcm_server` stays alive for the whole run and is stopped after
    // the main loop, like the control server.
    let pcm_feed = ipc::PcmFeed::new(ipc::PCM_FEED_FRAMES);
    // The idle predicate reads the feed from the timer after the bridge takes
    // the feed itself.
    let idle_pcm = Arc::clone(&pcm_feed);
    let pcm_server = ipc::PcmServer::start_with_relay_on(
        pcm_reservation,
        pcm_feed.clone(),
        cfg.sample_rate,
        relay.clone(),
    )
    .map_err(|error| RunError::Ipc(error.to_string()))?;

    let bridge = Rc::new(RefCell::new(
        Bridge::new(renderer, map.clone(), cfg, control.clone(), pump)
            .with_pcm(pcm_feed)
            .with_processors(processors)
            .with_relay(relay.clone(), relay.meters().clone(), limiter),
    ));

    let capture_name = cfg.node_name.clone();
    let playback_name = format!("{}-out", cfg.node_name);
    let description = cfg.node_description.clone();
    let latency = cfg.latency_fraction();

    let mut capture_props = PropertiesBox::new();
    capture_props.insert(*pw::keys::MEDIA_TYPE, "Audio");
    capture_props.insert(*pw::keys::MEDIA_CATEGORY, "Capture");
    capture_props.insert(*pw::keys::MEDIA_ROLE, "Music");
    capture_props.insert(*pw::keys::MEDIA_CLASS, "Audio/Sink");
    capture_props.insert(*pw::keys::NODE_NAME, capture_name.as_str());
    capture_props.insert(*pw::keys::NODE_DESCRIPTION, description.as_str());
    capture_props.insert(*pw::keys::NODE_VIRTUAL, "true");
    capture_props.insert(*pw::keys::NODE_LATENCY, latency.as_str());

    let mut playback_props = PropertiesBox::new();
    playback_props.insert(*pw::keys::MEDIA_TYPE, "Audio");
    playback_props.insert(*pw::keys::MEDIA_CATEGORY, "Playback");
    playback_props.insert(*pw::keys::MEDIA_ROLE, "Music");
    playback_props.insert(*pw::keys::NODE_NAME, playback_name.as_str());
    playback_props.insert(
        *pw::keys::NODE_DESCRIPTION,
        format!("{description} output").as_str(),
    );
    playback_props.insert(*pw::keys::NODE_LATENCY, latency.as_str());
    if let Some(target) = &cfg.target {
        playback_props.insert(*pw::keys::TARGET_OBJECT, target.as_str());
    }

    let capture = StreamBox::new(&core, &capture_name, capture_props).map_err(pw_error)?;
    let playback = StreamBox::new(&core, &playback_name, playback_props).map_err(pw_error)?;

    let capture_listener = capture
        .add_local_listener_with_user_data(CaptureData {
            bridge: bridge.clone(),
            quit: main_loop.clone(),
        })
        .state_changed(|_, data, _old, new| {
            let label = state_label(&new);
            let failed = matches!(&new, StreamState::Error(_));
            {
                let mut bridge = data.bridge.borrow_mut();
                bridge.capture_state = label.clone();
                bridge.control.update(|state| state.capture_state = label);
                if let StreamState::Error(error) = &new {
                    bridge.last_error = Some(format!("capture stream: {error}"));
                }
            }
            if failed {
                data.quit.quit();
            }
        })
        .param_changed(|_, data, id, param| {
            if id != ParamType::Format.as_raw() {
                return;
            }
            let Some(pod) = param else {
                return;
            };
            let result = data.bridge.borrow_mut().accept_input_format(pod);
            if let Err(error) = result {
                let mut bridge = data.bridge.borrow_mut();
                bridge.last_error = Some(format!("capture format: {error}"));
                bridge.format_errors += 1;
                let format_errors = bridge.format_errors;
                bridge
                    .control
                    .update(|state| state.format_errors = format_errors);
                drop(bridge);
                data.quit.quit();
            }
        })
        .process(|stream, data| {
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let datas = buffer.datas_mut();
            data.bridge.borrow_mut().on_input(datas);
        })
        .register()
        .map_err(pw_error)?;

    let playback_listener = playback
        .add_local_listener_with_user_data(PlaybackData {
            bridge: bridge.clone(),
            quit: main_loop.clone(),
        })
        .state_changed(|_, data, _old, new| {
            let label = state_label(&new);
            let failed = matches!(&new, StreamState::Error(_));
            {
                let mut bridge = data.bridge.borrow_mut();
                bridge.playback_state = label.clone();
                bridge.control.update(|state| state.playback_state = label);
                if let StreamState::Error(error) = &new {
                    bridge.last_error = Some(format!("playback stream: {error}"));
                }
            }
            if failed {
                data.quit.quit();
            }
        })
        .param_changed(|_, data, id, param| {
            if id != ParamType::Format.as_raw() {
                return;
            }
            let Some(pod) = param else {
                return;
            };
            let result = data.bridge.borrow_mut().accept_output_format(pod);
            if let Err(error) = result {
                let mut bridge = data.bridge.borrow_mut();
                bridge.last_error = Some(format!("playback format: {error}"));
                bridge.format_errors += 1;
                let format_errors = bridge.format_errors;
                bridge
                    .control
                    .update(|state| state.format_errors = format_errors);
                drop(bridge);
                data.quit.quit();
            }
        })
        .process(|stream, data| {
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let requested = buffer.requested() as usize;
            let datas = buffer.datas_mut();
            data.bridge.borrow_mut().on_output(datas, requested);
        })
        .register()
        .map_err(pw_error)?;

    let capture_values = format_pod(cfg.sample_rate, &map)?;
    let stereo = ChannelMap::from_positions(&[
        pw::spa::sys::SPA_AUDIO_CHANNEL_FL,
        pw::spa::sys::SPA_AUDIO_CHANNEL_FR,
    ])?;
    let playback_values = format_pod(cfg.sample_rate, &stereo)?;

    {
        let pod = Pod::from_bytes(&capture_values)
            .ok_or_else(|| RunError::Internal("capture format pod did not parse".into()))?;
        let mut params = [pod];
        capture
            .connect(
                Direction::Input,
                None,
                StreamFlags::MAP_BUFFERS,
                &mut params,
            )
            .map_err(pw_error)?;
    }
    {
        let pod = Pod::from_bytes(&playback_values)
            .ok_or_else(|| RunError::Internal("playback format pod did not parse".into()))?;
        let mut params = [pod];
        playback
            .connect(
                Direction::Output,
                None,
                StreamFlags::MAP_BUFFERS | StreamFlags::AUTOCONNECT,
                &mut params,
            )
            .map_err(pw_error)?;
    }

    // SIGINT/SIGTERM or a `shutdown` command: one 100 ms timer polls both and
    // records why the loop returned. The ordinary teardown below unlinks both
    // sockets and returns `Ok`, so the process exits 0 instead of dying on the
    // default disposition.
    let shutdown = signal::install().map_err(|error| RunError::Ipc(error.to_string()))?;
    let exit_reason_cell: Arc<Mutex<Option<ExitReason>>> = Arc::new(Mutex::new(None));
    let idle_watch = opts.idle_exit.map(IdleWatch::new);
    let signal_timer = main_loop.loop_().add_timer({
        let main_loop = main_loop.clone();
        let control = control.clone();
        let control_connections = Arc::clone(&control_connections);
        let idle_pcm = Arc::clone(&idle_pcm);
        let relay = Arc::clone(&relay);
        let exit_reason_cell = Arc::clone(&exit_reason_cell);
        // The timer closure is `Fn`, so the watch keeps its clock behind a
        // `RefCell`; the main loop polls it from this one thread.
        let idle_watch = std::cell::RefCell::new(idle_watch);
        move |_| {
            let idle_due = idle_watch.borrow_mut().as_mut().is_some_and(|watch| {
                watch.poll(
                    Instant::now(),
                    idle_now(
                        control_connections.load(Ordering::Relaxed),
                        idle_pcm.is_active(),
                        relay.session_busy(),
                    ),
                )
            });
            if let Some(reason) = loop_exit_reason(
                shutdown.load(Ordering::SeqCst),
                control.shutdown_requested(),
                idle_due,
            ) {
                *exit_reason_cell
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(reason);
                main_loop.quit();
            }
        }
    });
    let _ = signal_timer.update_timer(
        Some(Duration::from_millis(100)),
        Some(Duration::from_millis(100)),
    );

    let timer = main_loop.loop_().add_timer({
        let main_loop = main_loop.clone();
        let exit_reason_cell = Arc::clone(&exit_reason_cell);
        move |_| {
            *exit_reason_cell
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(ExitReason::QuitAfter);
            main_loop.quit();
        }
    });
    if let Some(quit_after) = opts.quit_after {
        let _ = timer.update_timer(Some(quit_after), None);
    }

    main_loop.run();

    let exit_reason = {
        let cell = exit_reason_cell
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // No timer named an exit: a stream or format error quit the loop.
        cell.unwrap_or(ExitReason::StreamError)
    };

    let capture_node_id = capture.node_id();
    let playback_node_id = playback.node_id();
    let _ = capture.disconnect();
    let _ = playback.disconnect();
    drop(signal_timer);
    drop(timer);
    ipc_server.stop();
    pcm_server.stop();

    let report = {
        let bridge = bridge.borrow();
        RunReport {
            capture_node_id,
            playback_node_id,
            capture_state: bridge.capture_state.clone(),
            playback_state: bridge.playback_state.clone(),
            negotiated: bridge.negotiated_text.clone(),
            renderer: cfg.renderer.label().to_string(),
            profile: cfg.profile.label().to_string(),
            processors: bridge.processors.summary(cfg.sample_rate),
            transducer: bridge
                .processors
                .transducer
                .as_ref()
                .map(abras_core::transducer::TransducerMonitor::summarize),
            measured_head: cfg.sofa.clone(),
            head_mesh: if head_mesh.is_some() {
                cfg.head_mesh.clone()
            } else {
                None
            },
            room: room.map(ResolvedRoom::summary),
            tracking: cfg.tracking.then(|| control.snapshot().tracking),
            latency_samples,
            sample_rate: cfg.sample_rate,
            quantum: cfg.quantum,
            ring_frames: bridge.ring.capacity_frames(),
            blocks: bridge.blocks,
            input_frames: bridge.input_frames,
            output_frames: bridge.output_frames,
            overrun_frames: bridge.ring.overrun_frames,
            underrun_frames: bridge.ring.underrun_frames,
            format_errors: bridge.format_errors,
            last_error: bridge.last_error.clone(),
            ipc_socket: Some(socket_path),
            exit_reason: exit_reason.as_str(),
        }
    };

    drop(capture_listener);
    drop(playback_listener);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::NegotiatedFormat;
    use crate::ipc::PoseState;
    use crate::mapping::layout_by_name;
    use crate::relay::{RelayState, Selector};
    use abras_core::plus::{PlusCfg, PlusProfile};
    use abras_core::tracking::{Pose, TrackingTransport};
    use std::time::Instant;

    /// K1/K3 counting allocator. `GlobalAlloc` is `unsafe` and this crate is
    /// `#![forbid(unsafe_code)]`, so the implementation lives in the
    /// `abras-alloc-gate` dev-dependency; this static is safe code and makes it
    /// the process-wide allocator for the lib test binary. It counts heap
    /// allocations only on a thread that has armed it, so parallel lib tests
    /// and the harness's own threads cannot pollute the count.
    #[global_allocator]
    static GLOBAL_ALLOCATOR: abras_alloc_gate::CountingAllocator = abras_alloc_gate::GLOBAL;

    /// Run `block` once to warm one-time lazies (the sabotage `OnceLock`s,
    /// renderer plans), then count allocations across `blocks` more calls.
    fn measure_allocations(blocks: usize, mut block: impl FnMut()) -> u64 {
        block();
        abras_alloc_gate::arm();
        for _ in 0..blocks {
            block();
        }
        abras_alloc_gate::disarm()
    }

    /// Positive control: a dead instrument would report zero allocations for
    /// anything and make the gates below pass for the wrong reason. The probe
    /// must observe its own allocation; only then does a zero callback count
    /// mean "the callback never allocates".
    fn assert_counting_allocator_is_live() {
        let probe = measure_allocations(1, || {
            std::hint::black_box(Vec::<u8>::with_capacity(64));
        });
        assert!(
            probe >= 1,
            "the counting allocator is dead: a 64-byte Vec counted {probe} allocations"
        );
    }

    /// K1/K3: the plane views are a fixed stack array and every render buffer
    /// is preallocated at construction, so an in-contract render callback
    /// never touches the heap. Sabotage: `ABRAS_SABOTAGE_CALLBACK_ALLOC=1`
    /// injects one real allocation per block and reds the assertion.
    #[test]
    fn callback_blocks_never_allocate() {
        assert_counting_allocator_is_live();
        let (mut bridge, _control) = bridge_and_control("stereo");
        accept_format(&mut bridge, "stereo");
        let frames = 256;
        fill_block(&mut bridge, 2, frames, tone, 0);
        let allocations = measure_allocations(1_000, || bridge.process_block(frames));
        println!("untracked callback allocations over 1,000 blocks: {allocations}");
        assert_eq!(
            allocations, 0,
            "the render callback must not allocate ({allocations} over 1,000 blocks)"
        );
    }

    /// K3: `SinkConfig::validate` tolerates any quantum up to `sample_rate`,
    /// and PipeWire may raise the graph quantum after negotiation. Every
    /// callback buffer is preallocated to that bound, so the first oversized
    /// block must not grow one. Pre-fix this measures one allocation per
    /// buffer family (`out`, `dry`, `push`, `pcm`, `scratch`).
    ///
    /// The warm block runs at the *configured* quantum: warming at the
    /// oversize would perform the growth itself and hide the defect this gate
    /// exists to catch.
    #[test]
    fn a_tolerated_quantum_increase_never_allocates() {
        assert_counting_allocator_is_live();
        let (mut bridge, _control) = bridge_and_control("stereo");
        accept_format(&mut bridge, "stereo");
        let cfg = stereo_cfg();
        let quantum = cfg.quantum as usize;
        fill_block(&mut bridge, 2, quantum, tone, 0);
        bridge.process_block(quantum);
        // The largest block `SinkConfig::validate` accepts: one second.
        let frames = cfg.sample_rate as usize;
        fill_block(&mut bridge, 2, frames, tone, 1);
        abras_alloc_gate::arm();
        bridge.process_block(frames);
        let allocations = abras_alloc_gate::disarm();
        println!("a {frames}-frame callback block allocations: {allocations}");
        assert_eq!(
            allocations, 0,
            "a tolerated quantum increase must not allocate ({allocations} at {frames} frames)"
        );
    }

    /// The same gate on the late-bus path with a non-zero pose resident: the
    /// tracked renderer, the pose drain, the telemetry publish gate and the
    /// 25-block loudness refresh must all stay allocation-free.
    ///
    /// K2 (room-bass lane) made `LateHoaBusEngine::process_hop` generic over
    /// `AsRef<[f64]>`, so `run_direct_and_bus` no longer builds its per-hop
    /// `refs: Vec<&[f64]>` with `.collect()` — the pre-K2 form measured one
    /// allocation per rendered block (1000 over 1000 blocks; `drain_pose`
    /// alone already measured 0). The test stays unignored to guard the fix.
    #[test]
    fn tracked_callback_blocks_never_allocate() {
        assert_counting_allocator_is_live();
        let stale_ns = u64::MAX / 4;
        let control = Arc::new(ControlState::new(DaemonState::default()));
        let mut bridge = Bridge::new(
            tracked_renderer(stale_ns),
            stereo_map(),
            &stereo_cfg(),
            control.clone(),
            None,
        );
        control
            .set_pose(PoseState {
                yaw_deg: 33.0,
                ..PoseState::default()
            })
            .expect("stage the IPC pose");
        run_until_applied(
            &mut bridge,
            &control,
            |state| state.pose.yaw_deg.abs() > 20.0,
            "the IPC pose",
        );
        let allocations = measure_allocations(1_000, || bridge.process_block(TRACKED_TEST_HOP));
        println!("tracked callback allocations over 1,000 blocks: {allocations}");
        assert_eq!(
            allocations, 0,
            "the tracked render callback must not allocate ({allocations} over 1,000 blocks)"
        );
    }

    /// K4: after the telemetry publish moved to the lock-free slots and the
    /// A/B reads became atomic, a render block must finish even while another
    /// thread holds `DaemonState`. The staged pose forces the pose-publish path
    /// on the first block, so `ABRAS_SABOTAGE_POSE_PUBLISH_LOCK=1` (ipc.rs)
    /// also reds this test. The holder releases after a bounded wait, so the
    /// pre-fix code fails the bound instead of deadlocking the suite.
    #[test]
    fn the_render_block_never_waits_for_the_state_lock() {
        let stale_ns = u64::MAX / 4;
        let control = Arc::new(ControlState::new(DaemonState::default()));
        let mut bridge = Bridge::new(
            tracked_renderer(stale_ns),
            stereo_map(),
            &stereo_cfg(),
            control.clone(),
            None,
        );
        control
            .set_pose(PoseState {
                yaw_deg: 12.0,
                ..PoseState::default()
            })
            .expect("stage the IPC pose");

        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let holder = control.clone();
        let handle = std::thread::spawn(move || {
            holder.update(|_| {
                locked_tx.send(()).expect("signal the held lock");
                let _ = release_rx.recv_timeout(Duration::from_secs(2));
            });
        });
        locked_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("the holder takes the state lock");

        let start = Instant::now();
        bridge.process_block(TRACKED_TEST_HOP);
        let elapsed = start.elapsed();

        let _ = release_tx.send(());
        handle.join().expect("the lock holder");
        println!("render block with DaemonState held: {elapsed:?}");
        assert!(
            elapsed < Duration::from_secs(1),
            "the render block waited {elapsed:?} on the state lock"
        );
    }

    /// Fix (1): a capture-only bridge with a static renderer and nothing
    /// staged has no pose input, so its drain must not touch the renderer lock
    /// at all. Pre-fix the disabled arm took it every block and a room bake
    /// (which holds it) stalled the callback. The holder releases on a bounded
    /// timeout, so the pre-fix code fails the bound instead of deadlocking.
    #[test]
    fn the_pump_less_pose_drain_never_waits_for_the_renderer_lock() {
        let renderer = Arc::new(Mutex::new(Renderer::new(
            RendererMode::Plus,
            stereo_cfg().plus_cfg(),
            stereo_map().mask,
            48_000,
        )));
        let control = Arc::new(ControlState::new(DaemonState::default()));
        let mut bridge = Bridge::new(renderer.clone(), stereo_map(), &stereo_cfg(), control, None);

        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let holder = renderer.clone();
        let handle = std::thread::spawn(move || {
            let _guard = holder
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            locked_tx.send(()).expect("signal the held lock");
            let _ = release_rx.recv_timeout(Duration::from_secs(2));
        });
        locked_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("the holder takes the renderer lock");

        let start = Instant::now();
        bridge.drain_pose();
        let elapsed = start.elapsed();

        let _ = release_tx.send(());
        handle.join().expect("the lock holder");
        println!("pump-less pose drain with the renderer held: {elapsed:?}");
        assert!(
            elapsed < Duration::from_secs(1),
            "the pose drain waited {elapsed:?} on the renderer lock"
        );
    }

    #[test]
    fn renderer_cost_per_quantum_is_reportable() {
        let map = ChannelMap::from_layout(&layout_by_name("5.1").unwrap()).unwrap();
        let frames = 1024usize;
        let mut renderer = Renderer::new(
            abras_core::plus::RendererMode::Plus,
            PlusCfg::from_profile(PlusProfile::Studio),
            map.mask,
            48_000,
        );
        let planes: Vec<Vec<f64>> = (0..map.channel_count())
            .map(|channel| {
                (0..frames)
                    .map(|frame| ((frame as f64) * 0.031 + channel as f64).sin() * 0.1)
                    .collect()
            })
            .collect();
        let mut inputs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        for (channel, mapped) in map.channels.iter().enumerate() {
            inputs[mapped.slot] = Some(&planes[channel]);
        }
        let mut left = vec![0.0f64; frames];
        let mut right = vec![0.0f64; frames];
        renderer.process(&inputs, &mut left, &mut right, frames);
        let iterations = 10;
        let start = Instant::now();
        for _ in 0..iterations {
            renderer.process(&inputs, &mut left, &mut right, frames);
        }
        let elapsed = start.elapsed() / iterations;
        println!(
            "measured render cost: {elapsed:?} per 1024-frame 5.1 block (block duration {:.3} ms)",
            1000.0 * frames as f64 / 48_000.0
        );
        assert!(
            left.iter()
                .chain(right.iter())
                .all(|sample| sample.is_finite())
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "one 1024-frame block took {elapsed:?}; the renderer is not usable live"
        );
    }

    /// L7: SIGINT/SIGTERM and an explicit `shutdown` command both end the
    /// loop, and the reason distinguishes them. A signal wins when both are
    /// set, so the report always names the operator's first trigger.
    ///
    /// `ABRAS_SABOTAGE_PIPEWIRE_IGNORE_SHUTDOWN=1` drops the shutdown arm, so
    /// the second assertion reds.
    #[test]
    fn shutdown_and_signal_both_end_the_loop() {
        assert_eq!(
            loop_exit_reason(true, false, false),
            Some(ExitReason::Signal)
        );
        assert_eq!(
            loop_exit_reason(false, true, false),
            Some(ExitReason::Shutdown)
        );
        assert_eq!(
            loop_exit_reason(true, true, false),
            Some(ExitReason::Signal)
        );
        assert_eq!(loop_exit_reason(false, false, true), Some(ExitReason::Idle));
        assert_eq!(loop_exit_reason(false, false, false), None);
        assert_eq!(ExitReason::Signal.as_str(), "signal");
        assert_eq!(ExitReason::Shutdown.as_str(), "shutdown");
        assert_eq!(ExitReason::Idle.as_str(), "idle");
        assert_eq!(ExitReason::QuitAfter.as_str(), "quit_after");
        assert_eq!(ExitReason::StreamError.as_str(), "stream_error");
    }

    /// L3: the watch never fires before the window and fires on the first poll
    /// at or past it. `ABRAS_SABOTAGE_PIPEWIRE_IDLE_NEVER=1` makes every poll
    /// false, so the final assertion reds.
    #[test]
    fn idle_watch_fires_after_the_window() {
        let window = Duration::from_secs(120);
        let mut watch = IdleWatch::new(window);
        let t0 = Instant::now();
        assert!(!watch.poll(t0, true), "t0 starts the clock, never fires");
        assert!(
            !watch.poll(t0 + Duration::from_millis(119_900), true),
            "just before the window must not fire"
        );
        assert!(
            watch.poll(t0 + window, true),
            "the first poll at the window must fire"
        );
        assert!(
            !watch.poll(t0 + window + Duration::from_millis(100), true),
            "one idle period fires exactly once"
        );
    }

    /// L4: a control connection keeps the daemon alive; a busy poll resets the
    /// clock, so the window restarts when the client leaves.
    /// `ABRAS_SABOTAGE_PIPEWIRE_IDLE_IGNORE_CONNECTIONS=1` treats the busy
    /// polls as idle, so the window fires and the assertion reds.
    #[test]
    fn idle_watch_never_fires_with_a_control_connection() {
        let window = Duration::from_secs(10);
        let mut watch = IdleWatch::new(window);
        let t0 = Instant::now();
        for offset in [0, 5, 10, 15] {
            assert!(
                !watch.poll(t0 + Duration::from_secs(offset), idle_now(1, false, false)),
                "a control connection must keep the host alive at +{offset}s"
            );
        }
        // The client leaves at +16 s; the window restarts from there.
        assert!(!watch.poll(t0 + Duration::from_secs(16), idle_now(0, false, false)));
        assert!(
            !watch.poll(t0 + Duration::from_secs(25), idle_now(0, false, false)),
            "the clock restarts when the connection closes"
        );
        assert!(
            watch.poll(t0 + Duration::from_secs(26), idle_now(0, false, false)),
            "one window after the client left"
        );
    }

    /// L5: an active (including paused) PCM session keeps the daemon alive.
    /// `ABRAS_SABOTAGE_PIPEWIRE_IDLE_IGNORE_PCM=1` drops the leg.
    #[test]
    fn idle_watch_never_fires_with_an_active_pcm_session() {
        assert!(!idle_now(0, true, false));
        assert!(idle_now(0, false, false));
        let window = Duration::from_secs(10);
        let mut watch = IdleWatch::new(window);
        let t0 = Instant::now();
        assert!(!watch.poll(t0, idle_now(0, true, false)));
        assert!(
            !watch.poll(t0 + window, idle_now(0, true, false)),
            "an active PCM session must not be reaped"
        );
    }

    /// L6: an open relay session keeps the daemon alive.
    /// `ABRAS_SABOTAGE_PIPEWIRE_IDLE_IGNORE_RELAY=1` drops the leg.
    #[test]
    fn idle_watch_never_fires_with_a_relay_session() {
        assert!(!idle_now(0, false, true));
        assert!(idle_now(0, false, false));
        let window = Duration::from_secs(10);
        let mut watch = IdleWatch::new(window);
        let t0 = Instant::now();
        assert!(!watch.poll(t0, idle_now(0, false, true)));
        assert!(
            !watch.poll(t0 + window, idle_now(0, false, true)),
            "an open relay session must not be reaped"
        );
    }

    #[test]
    fn run_report_summary_is_stable() {
        let report = RunReport {
            capture_node_id: 42,
            playback_node_id: 43,
            capture_state: "paused".to_string(),
            playback_state: "paused".to_string(),
            negotiated: Some("F32P 48000 Hz 2 ch [FL FR]".to_string()),
            renderer: "plus".to_string(),
            profile: "studio".to_string(),
            processors: "off (renderer + limiter only)".to_string(),
            transducer: None,
            measured_head: None,
            head_mesh: None,
            room: None,
            tracking: None,
            latency_samples: 0,
            sample_rate: 48_000,
            quantum: 1024,
            ring_frames: 4096,
            blocks: 7,
            input_frames: 7168,
            output_frames: 7168,
            overrun_frames: 0,
            underrun_frames: 3,
            format_errors: 0,
            last_error: None,
            ipc_socket: None,
            exit_reason: "quit_after",
        };
        let text = report.summary();
        assert!(text.contains("pipewire: connected"));
        assert!(
            text.contains("exit:     quit_after"),
            "the summary must name why the loop returned: {text}"
        );
        assert!(text.contains("capture:  node id 42, state paused (Audio/Sink)"));
        assert!(text.contains("algorithmic latency 0 samples (0.000 ms at 48000 Hz)"));
        assert!(text.contains("quantum 1024 frames (21.333 ms)"));
        assert!(text.contains("7 rendered"));
        assert!(!text.contains("measured:"), "no head configured: {text}");
        assert!(
            text.contains("room:     none (anechoic)"),
            "the default has no room: {text}"
        );
        assert_eq!(text, report.summary());

        let mut with_measured = report.clone();
        with_measured.measured_head = Some(PathBuf::from("/measured/pp01.sofa"));
        assert!(
            with_measured
                .summary()
                .contains("measured: /measured/pp01.sofa"),
            "the summary must name the measured head it rendered through"
        );

        let mut with_mesh = report.clone();
        with_mesh.head_mesh = Some(PathBuf::from("/scans/head.obj"));
        assert!(
            with_mesh
                .summary()
                .contains("head:     mesh /scans/head.obj"),
            "the summary must name the scanned head it rendered through: {}",
            with_mesh.summary()
        );

        let mut with_room = report.clone();
        let cfg = SinkConfig {
            room: crate::config::RoomSelection::Shoebox(
                abras_core::room::ShoeboxPreset::Musikverein,
            ),
            room_quality: abras_core::room::RoomQuality::Production,
            ..SinkConfig::default()
        };
        let resolved = cfg.resolve_room().unwrap();
        with_room.room = resolved.as_ref().map(ResolvedRoom::summary);
        assert!(
            with_room.summary().contains(
                "room:     musikverein (Vienna Musikverein, Grosser Saal), preset, production, \
                 48.80 x 19.10 x 17.75 m, V 15000 m3, T target 2.00 s"
            ),
            "the summary must name the room it rendered through: {}",
            with_room.summary()
        );

        let mut with_tracking = report.clone();
        with_tracking.tracking = Some(DaemonTracking {
            enabled: true,
            source: "opentrack".to_string(),
            addr: "127.0.0.1:4242".to_string(),
            stale_ms: 250,
            accepted: 12,
            ..DaemonTracking::default()
        });
        assert!(
            with_tracking.summary().contains(
                "tracking: opentrack 127.0.0.1:4242, stale 250 ms, 12 accepted, 0 rejected, \
                 0 stale clears"
            ),
            "the summary must name the tracker and its counters: {}",
            with_tracking.summary()
        );
    }

    /// Temp OBJ for the head-mesh load tests; removes itself on drop.
    struct TempHeadObj(std::path::PathBuf);

    impl Drop for TempHeadObj {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn tetrahedron_obj(name: &str) -> TempHeadObj {
        let path = std::env::temp_dir().join(format!(
            "abras-pipewire-{name}-{}-{:?}.obj",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(
            &path,
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n",
        )
        .unwrap();
        TempHeadObj(path)
    }

    #[test]
    fn load_head_mesh_reads_the_obj_before_the_streams_start() {
        let obj = tetrahedron_obj("head-load");
        let cfg = SinkConfig {
            head_mesh: Some(obj.0.clone()),
            ..SinkConfig::default()
        };
        let mesh = load_head_mesh(&cfg)
            .expect("tetrahedron loads")
            .expect("mesh present");
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.faces.len(), 4);
        assert!(load_head_mesh(&SinkConfig::default()).unwrap().is_none());

        // The staged `.obj` wins over the display path: the OBJ reader cannot
        // parse the user's `.ply`, which is exactly why staging exists.
        let staged = tetrahedron_obj("head-load-staged");
        let cfg = SinkConfig {
            head_mesh: Some(PathBuf::from("/nonexistent/head.ply")),
            head_mesh_staged: Some(staged.0.clone()),
            ..SinkConfig::default()
        };
        let mesh = load_head_mesh(&cfg)
            .expect("the staged OBJ is the file loaded")
            .expect("mesh present");
        assert_eq!(mesh.vertices.len(), 4);
    }

    #[test]
    fn load_head_mesh_names_the_file_on_failure() {
        let cfg = SinkConfig {
            head_mesh: Some(PathBuf::from("/nonexistent/abras-head.obj")),
            ..SinkConfig::default()
        };
        let error = load_head_mesh(&cfg).expect_err("a missing OBJ must fail");
        let text = error.to_string();
        assert!(
            text.contains("--head-mesh `/nonexistent/abras-head.obj`"),
            "{text}"
        );
    }

    // --- tracked-renderer latency ------------------------------------------

    /// A real `Renderer::PlusTracked` built from public core API only. The
    /// synthetic bank keeps the bypass engine on its single-block path, so the
    /// engine-only latency is the pre-delay while the facade's total adds one
    /// hop; a fixture that could not see the difference could not discriminate.
    fn tracked_latency_renderer() -> Renderer {
        tracked_renderer(u64::MAX)
    }

    /// `ABRAS_SABOTAGE_TRACKED_ZERO_BUS=1`: force the folded bus at `Pose::ZERO`,
    /// so the zero-bypass bit-identity test goes red. Test-only (this module) and
    /// enabled only by an explicit `1`/`true`, so a gate exporting every flag as
    /// `0` cannot force the bus.
    fn tracked_zero_bus_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_TRACKED_ZERO_BUS")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }

    /// The synthetic tracked fixture plus a static [`BinauralPlus`] built from
    /// the same bank, so the zero-pose bypass can be compared bit-for-bit.
    fn tracked_fixture(stale_after_ns: u64) -> (Renderer, abras_core::plus::BinauralPlus) {
        use abras_core::hoa::HOA_CH;
        use abras_core::plus::{
            BinauralPlus, KernelBank, LateHoaBusDecoder, LateHoaBusEngine, LateHoaBusFilters,
            LateHoaBusSchedule,
        };
        let schedule = LateHoaBusSchedule::world_space(TRACKED_TEST_HOP);
        let channels = 17usize;
        let hoa = HOA_CH;
        let ears = 2usize;
        let groups = ears * hoa;
        let stride = schedule.group_stride(channels);
        let filters = LateHoaBusFilters::new(
            schedule,
            channels,
            hoa,
            ears,
            vec![0.0; groups * stride],
            vec![0.0; groups * stride],
        )
        .expect("zero late-bus filters");
        let decoder = LateHoaBusDecoder::zeros(schedule, hoa, ears);
        let n_ir = 256usize;
        let impulse_bank = |first: f64| {
            (0..SLOTS)
                .map(|ch| {
                    let mut ir = vec![0.0_f64; n_ir];
                    ir[0] = first - 0.01 * ch as f64;
                    ir
                })
                .collect::<Vec<_>>()
        };
        let bank = KernelBank {
            sample_rate: 48_000,
            cfg: PlusCfg::default(),
            geometry: SlotGeometry::WFX,
            ir_l: impulse_bank(1.0),
            ir_r: impulse_bank(0.9),
            pre_delay_samples: 48,
            room_decoder: None,
            fdtd_dt_s: None,
        };
        let mask = (1u32 << SLOTS) - 1;
        let full = BinauralPlus::from_bank(mask, PlusCfg::default(), 48_000, &bank);
        // The direct + early bank is a different IR set in production (late layer
        // removed); a fixture that reused the full bank could not see the bus.
        let direct_bank = KernelBank {
            sample_rate: 48_000,
            cfg: PlusCfg::default(),
            geometry: SlotGeometry::WFX,
            ir_l: impulse_bank(0.5),
            ir_r: impulse_bank(0.45),
            pre_delay_samples: 48,
            room_decoder: None,
            fdtd_dt_s: None,
        };
        let direct = BinauralPlus::from_bank(mask, PlusCfg::default(), 48_000, &direct_bank);
        let static_full = BinauralPlus::from_bank(mask, PlusCfg::default(), 48_000, &bank);
        let mut engine =
            LateHoaBusEngine::new(full, direct, filters, decoder, false).expect("late-bus engine");
        engine.force_bus(tracked_zero_bus_sabotage());
        (
            Renderer::new_plus_tracked_with_stale(engine, stale_after_ns)
                .expect("tracked renderer"),
            static_full,
        )
    }

    /// The same fixture with an explicit freshness window, for the pose tests.
    fn tracked_renderer(stale_after_ns: u64) -> Renderer {
        tracked_fixture(stale_after_ns).0
    }

    /// Item 8 (daemon half): a tracked renderer carries the E17 direct + BTM
    /// worker, so the daemon pose loop refreshes the direct field through it.
    /// The fixture's synthetic banks never feed this worker; the assertions pin
    /// the wiring (`direct_refresh_active`) and the pose path reaching the
    /// worker (one request inside the first 700 ms window).
    ///
    /// `ABRAS_SABOTAGE_PIPEWIRE_SKIP_DIRECT_REFRESH=1` skips the attach, so the
    /// `direct_refresh_active` assertion reds.
    #[test]
    fn tracked_renderer_attaches_the_direct_bank_worker() {
        let (mut renderer, _) = tracked_fixture(u64::MAX);
        let mask = (1u32 << SLOTS) - 1;
        attach_direct_refresh(
            &mut renderer,
            DirectRefresh {
                plus: &PlusCfg::default(),
                sample_rate: 48_000,
                mask,
                heights: true,
                custom_room: None,
                head_mesh: None,
                measured: None,
            },
        )
        .expect("the direct-bank worker must attach to a tracked renderer");
        assert!(
            renderer.direct_refresh_active(),
            "a tracked renderer must carry the E17 direct-bank worker"
        );
        renderer
            .set_pose(Pose {
                yaw_deg: 20.0,
                ..Pose::ZERO
            })
            .expect("a nonzero pose is accepted");
        let stats = renderer.direct_refresh_stats();
        assert_eq!(
            stats.requests, 1,
            "the first pose must post exactly one direct-bank request"
        );
        assert_eq!(stats.request_throttled, 0);
    }

    /// The sphere design a real daemon attaches, for the live-XTC drain tests.
    struct TestXtcBuilder;

    impl crate::ipc::XtcBuilder for TestXtcBuilder {
        fn build(
            &self,
            spec: &crate::ipc::XtcSpec,
        ) -> Result<abras_core::xtc::XtcProcessor, String> {
            let cfg = abras_core::xtc::XtcConfig {
                sample_rate: 48_000.0,
                span_deg: spec.span_deg,
                dist_m: spec.dist_m,
                reg_beta: spec.reg_beta,
                bass_hz: spec.bass_hz,
                ..abras_core::xtc::XtcConfig::default()
            };
            abras_core::xtc::XtcProcessor::from_sphere(&cfg).map_err(|error| error.to_string())
        }
    }

    /// A staged generation older than the one this bridge already applied is
    /// stale: it is refused, not attached, and stays in the mailbox rather than
    /// moving the render chain backwards. Red under
    /// `ABRAS_SABOTAGE_PIPEWIRE_XTC_STALE_APPLY=1`.
    #[test]
    fn a_stale_xtc_generation_is_refused() {
        let map = ChannelMap::from_layout(&layout_by_name("stereo").unwrap()).unwrap();
        let cfg = SinkConfig {
            layout_name: "stereo".to_string(),
            ..SinkConfig::default()
        };
        let startup = crate::ipc::XtcSpec {
            span_deg: 20.0,
            dist_m: 0.9,
            reg_beta: 0.02,
            bass_hz: 120.0,
        };
        let latency = crate::ipc::XtcBuilder::build(&TestXtcBuilder, &startup)
            .expect("the startup design")
            .latency_samples();
        let control = Arc::new(ControlState::new(DaemonState::default()));
        control.attach_xtc(
            Arc::new(TestXtcBuilder),
            abras_core::profile_bundle::ExplicitSources::new(),
            Some(startup),
            latency,
        );
        control
            .set_xtc(&crate::ipc::XtcSpec {
                span_deg: 30.0,
                ..startup
            })
            .expect("a legal live edit stages");
        assert_eq!(control.xtc_generation(), 1);
        let renderer = Renderer::new(
            abras_core::plus::RendererMode::Plus,
            cfg.plus_cfg(),
            map.mask,
            48_000,
        );
        let mut bridge = Bridge::new(renderer, map, &cfg, control.clone(), None);
        // Pretend this bridge already applied a newer generation: the staged
        // generation 1 is now stale.
        bridge.xtc_generation = 2;
        bridge.drain_xtc();
        assert!(
            bridge.processors.xtc.is_none(),
            "a stale generation must not be attached to the render chain"
        );
        assert!(
            control.take_xtc().is_some(),
            "a refused stale candidate must stay staged, not be consumed"
        );
    }

    #[test]
    fn bypass_delay_uses_the_tracked_renderers_total_latency() {
        let renderer = tracked_latency_renderer();
        let total = renderer.latency_samples();
        let engine_only = if let Renderer::PlusTracked(tracked) = &renderer {
            tracked.engine_latency_samples()
        } else {
            panic!("the fixture must build a tracked renderer");
        };
        assert_ne!(
            total, engine_only,
            "the fixture must make the facade hop visible to the assertion"
        );
        let map = ChannelMap::from_layout(&layout_by_name("stereo").unwrap()).unwrap();
        let cfg = SinkConfig {
            layout_name: "stereo".to_string(),
            ..SinkConfig::default()
        };
        let control = Arc::new(ControlState::new(DaemonState::default()));
        let bridge = Bridge::new(renderer, map, &cfg, control, None);
        assert_eq!(
            bridge.bypass_delay, total,
            "the dry path must be delayed by the renderer's reported latency"
        );
    }

    /// P-1: the dry path carries the renderer plus the pre-crossfade
    /// processors only; the published total also carries the limiter (and the
    /// post-crossfade unmasker). The limiter is common-mode after the fade, so
    /// leaving it in the dry delay combs the 5 ms ramp. This supersedes
    /// R2-9(d)'s dry-path clause while keeping its published clause.
    ///
    /// `ABRAS_SABOTAGE_PIPEWIRE_DRY_LIMITER_OFFSET=1` restores the old single
    /// number (`bypass_delay = renderer + limiter`) and this test goes red;
    /// `ABRAS_SABOTAGE_PIPEWIRE_BRIDGE_LATENCY=1` freezes the construction
    /// value and the switch assertions go red.
    #[test]
    fn bypass_delay_is_the_relative_delay_not_the_total() {
        let map = ChannelMap::from_layout(&layout_by_name("stereo").unwrap()).unwrap();
        let cfg = SinkConfig {
            layout_name: "stereo".to_string(),
            ..SinkConfig::default()
        };
        let renderer = Renderer::new(
            abras_core::plus::RendererMode::Plus,
            cfg.plus_cfg(),
            map.mask,
            48_000,
        );
        let renderer_latency = crate::relay::renderer_latency(&renderer);
        let limiter_latency = 512u32;
        let published = renderer_latency + limiter_latency;
        let renderer = Arc::new(Mutex::new(renderer));
        let selector = Arc::new(Selector::new(
            cfg.clone(),
            None,
            None,
            map.mask,
            renderer.clone(),
            limiter_latency,
        ));
        let relay = RelayState::new(
            48_000,
            1024,
            selector.latency_samples(),
            Some(selector.clone()),
        );
        let control = Arc::new(ControlState::new(DaemonState::default()));
        let mut bridge = Bridge::new(renderer, map, &cfg, control.clone(), None).with_relay(
            relay.clone(),
            relay.meters().clone(),
            None,
        );

        assert_eq!(
            bridge.bypass_delay as u32, renderer_latency,
            "the dry path must be the renderer plus pre-crossfade processors only; \
             the limiter is common-mode after the fade"
        );
        assert_eq!(bridge.delay.left.len() as u32, renderer_latency);
        let state = control.snapshot();
        assert_eq!(state.latency_samples as u32, published);
        assert_eq!(state.bypass_delay_samples as u32, renderer_latency);

        relay.set_room("anechoic").unwrap();
        bridge.sync_chain_latency();
        assert_eq!(
            bridge.chain_generation,
            selector.generation(),
            "the bridge did not observe the selector generation"
        );
        assert_eq!(bridge.bypass_delay as u32, renderer_latency);
        let state = control.snapshot();
        assert_eq!(state.latency_samples as u32, published);
        assert_eq!(state.bypass_delay_samples as u32, renderer_latency);
    }

    // --- fold construction ---------------------------------------------------

    #[test]
    fn tracked_build_refuses_a_non_48k_rate_and_a_missing_room() {
        let cfg = SinkConfig {
            sample_rate: 44_100,
            tracking: true,
            room: crate::config::RoomSelection::Shoebox(
                abras_core::room::ShoeboxPreset::Musikverein,
            ),
            ..SinkConfig::default()
        };
        let room = cfg
            .resolve_room()
            .expect("the preset resolves")
            .expect("the preset is a room");
        let error = build_tracked(&cfg, Some(&room), None, None)
            .err()
            .expect("44.1 kHz has no tracked late-bus schedule");
        assert!(
            error.to_string().contains("48 kHz"),
            "the refusal must name the rate: {error}"
        );

        let anechoic = SinkConfig {
            tracking: true,
            ..SinkConfig::default()
        };
        let error = build_tracked(&anechoic, None, None, None)
            .err()
            .expect("an anechoic config has no room to fold");
        assert!(
            matches!(
                error,
                RunError::Config(crate::error::ConfigError::TrackingNeedsRoom)
            ),
            "{error}"
        );
    }

    #[test]
    fn the_tracked_fold_uses_the_banks_own_decoder_and_refuses_a_missing_one() {
        use abras_core::fft::Complex;
        use abras_core::hoa::{HOA_CH, MagLsDecoder};
        use abras_core::plus::KernelBank;
        let decoder = MagLsDecoder {
            freqs: vec![0.0, 24_000.0],
            dec_l: vec![[Complex::ZERO; HOA_CH]; 2],
            dec_r: vec![[Complex::ZERO; HOA_CH]; 2],
            time_shift: 0,
        };
        let bank = |room_decoder| KernelBank {
            sample_rate: 48_000,
            cfg: PlusCfg::default(),
            geometry: SlotGeometry::WFX,
            ir_l: vec![vec![0.0; 16]; SLOTS],
            ir_r: vec![vec![0.0; 16]; SLOTS],
            pre_delay_samples: 0,
            room_decoder,
            fdtd_dt_s: None,
        };
        let with = bank(Some(decoder));
        {
            let got = tracked_room_decoder(&with).expect("the bank's decoder");
            assert!(
                std::ptr::eq(got, with.room_decoder().unwrap()),
                "the fold must borrow the bank's decoder object, not a copy"
            );
        }
        let without = bank(None);
        let error = tracked_room_decoder(&without)
            .expect_err("a bank without a room decoder must be refused");
        let text = error.to_string();
        assert!(text.contains("no room decoder"), "{text}");
        assert!(
            text.contains("re-derive"),
            "the refusal must rule out re-derivation: {text}"
        );
    }

    #[test]
    fn tracked_renderer_zero_pose_is_bit_identical_to_static_plus() {
        let (mut tracked, mut stat) = tracked_fixture(u64::MAX);
        if let Renderer::PlusTracked(facade) = &tracked {
            assert_eq!(
                facade.state(),
                abras_core::plus::LateHoaBusState::Off,
                "a fresh tracked renderer must sit at Pose::ZERO"
            );
        } else {
            panic!("the fixture must build a tracked renderer");
        }
        let frames = TRACKED_TEST_HOP;
        let blocks: Vec<Vec<Vec<f64>>> = (0..3)
            .map(|block| {
                (0..SLOTS)
                    .map(|slot| {
                        (0..frames)
                            .map(|i| (((block * 31 + slot * 7 + i) as f64) * 0.017).sin() * 0.2)
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let mut tracked_blocks = Vec::new();
        let mut static_blocks = Vec::new();
        for block in &blocks {
            let mut inputs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            for (slot, plane) in block.iter().enumerate() {
                inputs[slot] = Some(plane.as_slice());
            }
            let (mut l, mut r) = (vec![0.0; frames], vec![0.0; frames]);
            stat.process(&inputs, &mut l, &mut r, frames);
            static_blocks.push((l, r));
            let (mut l, mut r) = (vec![0.0; frames], vec![0.0; frames]);
            tracked.process(&inputs, &mut l, &mut r, frames);
            tracked_blocks.push((l, r));
        }
        // The facade stages one hop of silence before its output FIFO.
        assert!(
            tracked_blocks[0].0.iter().all(|v| v.to_bits() == 0)
                && tracked_blocks[0].1.iter().all(|v| v.to_bits() == 0),
            "the first tracked block must be the one-hop staging silence"
        );
        for block in 1..tracked_blocks.len() {
            let tracked_l: Vec<u64> = tracked_blocks[block]
                .0
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let tracked_r: Vec<u64> = tracked_blocks[block]
                .1
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let static_l: Vec<u64> = static_blocks[block - 1]
                .0
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let static_r: Vec<u64> = static_blocks[block - 1]
                .1
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                tracked_l, static_l,
                "at Pose::ZERO the left ear must be the static plus render bit-for-bit \
                 (block {block}, delayed one hop)"
            );
            assert_eq!(
                tracked_r, static_r,
                "at Pose::ZERO the right ear must be the static plus render bit-for-bit \
                 (block {block}, delayed one hop)"
            );
        }
        if let Renderer::PlusTracked(facade) = &tracked {
            assert_eq!(facade.bus_hops(), 0, "Pose::ZERO must never launch the bus");
        }
    }

    #[test]
    fn tracked_renderer_pose_change_is_observable_and_stale_clears() {
        use abras_core::plus::{BinauralPlus, LateHoaBusRenderer, LateHoaBusState};

        fn process(
            renderer: &mut Renderer,
            inputs: &[Option<&[f64]>; SLOTS],
            frames: usize,
        ) -> (Vec<f64>, Vec<f64>) {
            let (mut l, mut r) = (vec![0.0; frames], vec![0.0; frames]);
            renderer.process(inputs, &mut l, &mut r, frames);
            (l, r)
        }
        fn process_static(
            renderer: &mut BinauralPlus,
            inputs: &[Option<&[f64]>; SLOTS],
            frames: usize,
        ) -> (Vec<f64>, Vec<f64>) {
            let (mut l, mut r) = (vec![0.0; frames], vec![0.0; frames]);
            renderer.process(inputs, &mut l, &mut r, frames);
            (l, r)
        }
        fn facade(renderer: &Renderer) -> &LateHoaBusRenderer {
            match renderer {
                Renderer::PlusTracked(facade) => facade,
                _ => panic!("the fixture must build a tracked renderer"),
            }
        }
        fn step(
            tracked: &mut Renderer,
            stat: &mut BinauralPlus,
            inputs: &[Option<&[f64]>; SLOTS],
            frames: usize,
            tracked_out: &mut Vec<(Vec<f64>, Vec<f64>)>,
            static_out: &mut Vec<(Vec<f64>, Vec<f64>)>,
        ) {
            static_out.push(process_static(stat, inputs, frames));
            tracked_out.push(process(tracked, inputs, frames));
        }

        // Five seconds, the same window the UDP freshness test justifies: a
        // debug block under a loaded box has stalled for over a second, and the
        // installed pose must not age out before the engaged render is sampled.
        let stale_ns = 5_000_000_000u64;
        let (mut tracked, mut stat) = tracked_fixture(stale_ns);
        let frames = TRACKED_TEST_HOP;
        let block: Vec<Vec<f64>> = (0..SLOTS)
            .map(|slot| {
                (0..frames)
                    .map(|i| (((slot * 7 + i) as f64) * 0.017).sin() * 0.2)
                    .collect()
            })
            .collect();
        // Feed only the 17 late-bus slots: the full engine's hidden state can be
        // rebuilt exactly from their history alone, so the post-clear output is
        // comparable bit-for-bit to a static render of the same input.
        let mut inputs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        for &slot in &abras_core::plus::LATE_BUS_SLOT_ORDER {
            inputs[slot] = Some(block[slot].as_slice());
        }
        let mut tracked_out: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        let mut static_out: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();

        for _ in 0..2 {
            step(
                &mut tracked,
                &mut stat,
                &inputs,
                frames,
                &mut tracked_out,
                &mut static_out,
            );
        }
        assert_eq!(facade(&tracked).state(), LateHoaBusState::Off);

        // Install a prefolded decoder synchronously (no worker fold racing the
        // freshness window). Re-install it before every block: a whole-workspace
        // gate runs this test beside ~1,000 others, and a debug block has stalled
        // for seconds under load; a stall longer than the 5 s freshness window
        // between the install and the next process would let the facade clear
        // the pose first (off, never engaged). Re-staging refreshes the facade
        // clock and leaves the already-installed decoder untouched, so the loop
        // converges deterministically however long the scheduler delays a block.
        let pose = Pose {
            yaw_deg: 35.0,
            ..Pose::ZERO
        };
        let decoder = {
            let Renderer::PlusTracked(facade) = &mut tracked else {
                panic!("the fixture must build a tracked renderer");
            };
            facade
                .prefold_decoder(pose)
                .expect("prefold the pose decoder")
        };
        let deadline = Instant::now() + TRACKED_TEST_DEADLINE;
        loop {
            {
                let Renderer::PlusTracked(facade) = &mut tracked else {
                    panic!("the fixture must build a tracked renderer");
                };
                facade
                    .set_pose_prefolded(pose, decoder.clone())
                    .expect("install the prefolded pose");
            }
            step(
                &mut tracked,
                &mut stat,
                &inputs,
                frames,
                &mut tracked_out,
                &mut static_out,
            );
            if facade(&tracked).state() == LateHoaBusState::Engaged {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "the installed pose must engage the bus; state {:?}",
                facade(&tracked).state()
            );
        }
        // The facade delays each render by one block (its FIFO starts with one
        // hop of zeros), so two more fresh blocks put pose-rendered input on the
        // last two outputs used by the difference check below.
        for _ in 0..2 {
            {
                let Renderer::PlusTracked(facade) = &mut tracked else {
                    panic!("the fixture must build a tracked renderer");
                };
                facade
                    .set_pose_prefolded(pose, decoder.clone())
                    .expect("refresh the prefolded pose");
            }
            step(
                &mut tracked,
                &mut stat,
                &inputs,
                frames,
                &mut tracked_out,
                &mut static_out,
            );
        }
        assert_eq!(
            facade(&tracked).state(),
            LateHoaBusState::Engaged,
            "the installed pose must engage the bus"
        );

        // The engaged bus renders the direct + early bank (the folded filters
        // are zero in this fixture), a different IR set from the full bank, so
        // the output must move away from the ZERO-pose render. The facade's
        // FIFO delays each render by one block, so the last two outputs carry
        // the first two engaged input blocks.
        let mut differs = false;
        for k in (tracked_out.len() - 2)..tracked_out.len() {
            let (tl, tr) = &tracked_out[k];
            let (sl, sr) = &static_out[k - 1];
            differs |= tl.iter().zip(sl).any(|(a, b)| a.to_bits() != b.to_bits())
                || tr.iter().zip(sr).any(|(a, b)| a.to_bits() != b.to_bits());
        }
        assert!(
            differs,
            "a nonzero pose must change the render; the bus never became observable"
        );

        // Let the freshness window expire without refreshing: the facade clears
        // to ZERO on its own and fades back to the full baked BRIR.
        std::thread::sleep(Duration::from_millis(5_100));
        for _ in 0..3 {
            step(
                &mut tracked,
                &mut stat,
                &inputs,
                frames,
                &mut tracked_out,
                &mut static_out,
            );
        }
        let facade = facade(&tracked);
        assert!(
            facade.pose_stale_clears() >= 1,
            "the stale pose must clear; state {:?}",
            facade.state()
        );
        assert_eq!(facade.pose(), Pose::ZERO);
        assert_eq!(facade.state(), LateHoaBusState::Off);

        // Once faded back, the full bank renders bit-identically again.
        for _ in 0..2 {
            step(
                &mut tracked,
                &mut stat,
                &inputs,
                frames,
                &mut tracked_out,
                &mut static_out,
            );
        }
        let last = tracked_out.len() - 1;
        let tracked_l: Vec<u64> = tracked_out[last].0.iter().map(|v| v.to_bits()).collect();
        let tracked_r: Vec<u64> = tracked_out[last].1.iter().map(|v| v.to_bits()).collect();
        let static_l: Vec<u64> = static_out[last - 1].0.iter().map(|v| v.to_bits()).collect();
        let static_r: Vec<u64> = static_out[last - 1].1.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            tracked_l, static_l,
            "after the stale clear the left ear must return to the static plus render bit-for-bit"
        );
        assert_eq!(
            tracked_r, static_r,
            "after the stale clear the right ear must return to the static plus render bit-for-bit"
        );
    }

    /// S8: the tracked startup direct bank is the E17 BTM + FDTD residual, not
    /// the direct + ISM early bank, and the ISM layer is not lost: it is folded
    /// into the bus ingest (`early_reflection_bus_filters` ->
    /// `add_early_fold`) so it rides the pose-rotated decoder with the late
    /// field. An ISM-bearing direct bank would double the early set and play it
    /// unrotated; the residual plus the folded ingest is the E17 split.
    /// The pose-zero full bank still renders the complete bake.
    ///
    /// A source scan is the available gate: `build_tracked` synthesizes the two
    /// production banks (17 full room renders) and the runtime test for that
    /// path is `#[ignore]`d. Reverting the builder line or dropping the fold
    /// reds this test.
    #[test]
    fn the_tracked_startup_direct_bank_is_the_btm_residual() {
        let source = include_str!("run.rs");
        // `include_str!` embeds the run.rs this test binary was built from; no
        // runtime state can change it. A failure here therefore means the
        // binary and the working tree disagree (a suite run without a
        // rebuild); the FNV-1a digest names the embedded revision.
        let revision = source
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
            });
        let build = source
            .split_once("fn build_tracked(")
            .expect("build_tracked exists in run.rs")
            .1
            .split_once("fn build_tracked_renderer(")
            .expect("build_tracked is bounded by build_tracked_renderer")
            .0;
        assert!(
            build.contains("synthesize_direct_btm_cached_with_heights_measured"),
            "the startup direct bank must be the E17 direct + BTM + FDTD residual \
             (embedded run.rs: {} bytes, fnv1a {revision:#018x})",
            source.len()
        );
        assert!(
            !build.contains("synthesize_direct_early_cached_with_heights_measured"),
            "the startup direct bank must not bake the ISM early layer"
        );
        assert!(
            build.contains("abras_core::room::early_reflection_bus_filters"),
            "the ISM early layer must be folded into the bus ingest, not dropped \
             (embedded run.rs: {} bytes, fnv1a {revision:#018x})",
            source.len()
        );
        assert!(
            build.contains("full_bank.fdtd_dt_s"),
            "the early fold must consume the bank's own FDTD step (option A), \
             not a re-derived grid"
        );
        assert!(
            build.contains("add_early_fold(&mut filters, &early)"),
            "the early fold must be summed into the resident bus filters"
        );
    }

    /// The production fold: [`abras_core::room::ROOM_LATE_BUS_CHANNELS`] full room
    /// renders at the 32,768-point grid plus the fold, so it is ignored like the
    /// room Stage 0 measurements. The daemon default quality (`preview`) keeps
    /// the measurement comparable to the Stage 0 construction figure; with
    /// `RoomQuality::Production` it is ~25x the ray work (measured 72.9 s under
    /// load average 10). Run in release:
    /// `cargo test --release -p abras-pipewire --lib tracked_construction -- --ignored --nocapture`.
    #[test]
    #[ignore = "17 full room renders at 32,768 + 1.4e9-MAC fold; run in release"]
    fn tracked_construction_folds_the_banks_own_decoder() {
        let cfg = SinkConfig {
            tracking: true,
            room: crate::config::RoomSelection::Shoebox(
                abras_core::room::ShoeboxPreset::Musikverein,
            ),
            ..SinkConfig::default()
        };
        let room = cfg
            .resolve_room()
            .expect("the preset resolves")
            .expect("the preset is a room");
        let started = std::time::Instant::now();
        let build = match build_tracked(&cfg, Some(&room), None, None) {
            Ok(build) => build,
            Err(error) => panic!("the production tracked build failed: {error}"),
        };
        eprintln!(
            "tracked construction: {:.2} s wall, {} room renders, cache {:?}",
            started.elapsed().as_secs_f64(),
            build.renders,
            build.cache
        );
        assert_eq!(
            build.renders,
            abras_core::room::ROOM_LATE_BUS_CHANNELS,
            "one render per late-bus feed"
        );
        assert_eq!(
            build.cache,
            abras_core::room::RoomLateBusCacheStatus::Miss,
            "the first folded build in this test process must be a cache miss"
        );
        let bank_decoder = build
            .bank
            .room_decoder()
            .expect("the full bank retains its room decoder");
        assert_eq!(
            build.decoder_addr, bank_decoder as *const abras_core::hoa::MagLsDecoder as usize,
            "the fold must be handed the bank's own decoder object"
        );
        assert!(
            matches!(build.renderer, Renderer::PlusTracked(_)),
            "the build must return the tracked facade"
        );
        // Row 8 closure: the construction wired the ISM early fold, and the
        // producer's ZERO-pose equivalence against the per-tap decode holds at
        // the Stage 0 tolerance (design note §5 Stage 0: 9.153e-16 <= 1e-12).
        let early = build
            .early
            .expect("the construction must build the ISM early fold");
        eprintln!(
            "tracked construction: early fold {} taps, ZERO rel L2 {:?}, peak {:.3e}",
            early.taps, early.rel_l2, early.peak
        );
        assert!(
            early.taps > 0,
            "the early fold found no ISM taps inside the bank's tail"
        );
        assert!(early.peak > 0.0, "the early fold emitted no coefficients");
        assert!(
            early.rel_l2[0] <= 1e-12 && early.rel_l2[1] <= 1e-12,
            "the early fold is not the bake at ZERO: rel L2 {:?}",
            early.rel_l2
        );
    }

    /// I-1: the tracked fold must consume the profile's `use_fdn_velvet`.
    /// `ABRAS_SABOTAGE_VELVET_CONSUMER=1` forces the pre-fix `false` and reds
    /// the bit-identity assertion against an explicit velvet fold.
    #[test]
    fn tracked_fold_passes_the_profiles_velvet_flag() {
        use abras_core::hoa::MagLsDecoder;
        use abras_core::plus::PlusCfg;
        use abras_core::room::{
            LateBusSchedule, ROOM_LATE_BUS_CHANNELS, RoomGeometry, RoomPreset, RoomQuality,
            late_bus_seeds,
        };

        // Compact partition schedule for fast fold tests, same algebra as the
        // production 8x256 + 7x2048 grid (the room-side tests use the same
        // shape; it is test-only there, so it is repeated here).
        fn compact_late_bus_schedule(head_parts: usize, tail_parts: usize) -> LateBusSchedule {
            let mut offsets = Vec::new();
            let mut blocks = Vec::new();
            let mut bins = Vec::new();
            for p in 0..head_parts {
                offsets.push(p * 256);
                blocks.push(256);
                bins.push(257);
            }
            for p in 0..tail_parts {
                offsets.push(head_parts * 256 + p * 2_048);
                blocks.push(2_048);
                bins.push(2_049);
            }
            let mut total_bins = 0;
            let mut bin_offsets = Vec::new();
            let mut term_pbase = Vec::new();
            for &n in &bins {
                bin_offsets.push(total_bins);
                term_pbase.push(total_bins * ROOM_LATE_BUS_CHANNELS);
                total_bins += n;
            }
            LateBusSchedule {
                parts: offsets.len(),
                total_bins,
                offsets,
                blocks,
                bins,
                bin_offsets,
                term_pbase,
            }
        }

        let fs = 48_000.0_f64;
        let n_fft = 8_192usize;
        let nb = n_fft / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * fs / n_fft as f64).collect();
        let decoder = MagLsDecoder::build(
            &freqs,
            abras_core::scattering::SnowmanGeom::default(),
            2.0,
            343.0,
            true,
            0.35,
        );
        let geometry = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let sources: Vec<[f64; 3]> = (0..ROOM_LATE_BUS_CHANNELS)
            .map(|ch| {
                [
                    (geometry.listener_m[0] + 0.6 + 0.02 * ch as f64)
                        .clamp(0.25, geometry.dims_m[0] - 0.25),
                    geometry.listener_m[1],
                    geometry.listener_m[2],
                ]
            })
            .collect();
        let room = ResolvedRoom {
            selection: crate::config::RoomSelection::Shoebox(
                abras_core::room::ShoeboxPreset::ControlRoom,
            ),
            source: crate::config::RoomSource::Preset,
            legacy_preset: Some(RoomPreset::ControlRoom),
            quality: RoomQuality::Preview,
            geometry: geometry.clone(),
            json_path: None,
        };
        let schedule = compact_late_bus_schedule(2, 1);
        let seeds = late_bus_seeds();
        let tail_s = 0.144_f64;
        let pre_delay_s = 0.001_f64;

        let velvet_plus = PlusCfg {
            use_fdn_velvet: true,
            ..Default::default()
        };
        let (velvet, velvet_cache) = fold_tracked_room_filters(
            &velvet_plus,
            &room,
            &decoder,
            &freqs,
            fs,
            pre_delay_s,
            tail_s,
            &sources,
            &seeds,
            &schedule,
        );
        // The same fold through the public constructor: the helper must be
        // bit-identical to an explicit velvet call. Under the consumer
        // sabotage the helper folds FDN-only, so this is the red leg.
        let (direct, direct_cache) = abras_core::room::room_late_bus_filters_with_velvet(
            &room.geometry,
            &velvet_plus.atmosphere,
            &decoder,
            &freqs,
            fs,
            pre_delay_s,
            room.quality,
            tail_s,
            true,
            &sources,
            &seeds,
            &schedule,
        );
        assert_eq!(velvet.ingest().len(), direct.ingest().len());
        for (a, b) in velvet.ingest().iter().zip(direct.ingest()) {
            assert_eq!(
                (a.re.to_bits(), a.im.to_bits()),
                (b.re.to_bits(), b.im.to_bits()),
                "the helper's ingest must equal an explicit velvet fold bit-for-bit"
            );
        }
        assert_eq!(velvet.fingerprint(), direct.fingerprint());

        let fdn_plus = PlusCfg {
            use_fdn_velvet: false,
            ..Default::default()
        };
        let (fdn, _) = fold_tracked_room_filters(
            &fdn_plus,
            &room,
            &decoder,
            &freqs,
            fs,
            pre_delay_s,
            tail_s,
            &sources,
            &seeds,
            &schedule,
        );
        assert_ne!(
            velvet.fingerprint(),
            fdn.fingerprint(),
            "use_fdn_velvet did not enter the consumer's folded set"
        );
        assert!(
            velvet
                .ingest()
                .iter()
                .zip(fdn.ingest())
                .any(|(a, b)| a.re != b.re || a.im != b.im),
            "the velvet and FDN folds rendered identical ingest"
        );
        eprintln!(
            "velvet consumer: cache {velvet_cache:?}/{direct_cache:?}, renders {} velvet vs {} fdn",
            velvet.renders(),
            fdn.renders()
        );
    }

    /// Row 8 closure: the tracked bus carries the ISM early layer at
    /// `Pose::ZERO` and rotates it at a nonzero pose.
    ///
    /// The producer here is
    /// [`abras_core::room::synthetic_early_reflection_bus_filters`] (one impulse
    /// per `(ear, channel, hoa)` group and partition, the same room-fold order);
    /// the consumer is the exact [`add_early_fold`] call `build_tracked` makes,
    /// including its env-gated skip. The real ISM fold's construction is
    /// asserted by the ignored `tracked_construction_folds_the_banks_own_decoder`.
    /// Both engines use zero direct/full banks, so the bus is the only signal
    /// path and the output energy is the folded early layer.
    ///
    /// `ABRAS_SABOTAGE_PIPEWIRE_SKIP_EARLY_FOLD=1` skips the add: the filters
    /// stay silent and both the filter-change and energy assertions red.
    #[test]
    fn a_tracked_bus_carries_the_ism_early_layer_at_zero_and_rotates_it() {
        use abras_core::dsp::SLOTS;
        use abras_core::hoa::HOA_CH;
        use abras_core::plus::{
            BinauralPlus, KernelBank, LateHoaBusDecoder, LateHoaBusEngine, LateHoaBusFilters,
            LateHoaBusSchedule, PlusCfg, SlotGeometry,
        };
        use abras_core::room::{
            LateBusSchedule, ROOM_LATE_BUS_CHANNELS, synthetic_early_reflection_bus_filters,
        };
        use abras_core::tracking::Pose;

        // The same `[part][bin]` shape the consumer validates against, at the
        // smallest legal compact counts (`head_parts >= 2`, `tail_parts >= 2`,
        // `tail_ratio <= head_parts + 1`).
        fn room_schedule(schedule: LateHoaBusSchedule) -> LateBusSchedule {
            let hb = schedule.head_bins();
            let tb = schedule.tail_bins();
            let mut offsets = Vec::new();
            let mut blocks = Vec::new();
            let mut bins = Vec::new();
            for p in 0..schedule.head_parts {
                offsets.push(p * schedule.head_block());
                blocks.push(schedule.head_block());
                bins.push(hb);
            }
            for p in 0..schedule.tail_parts {
                offsets.push(schedule.tail_offset() + p * schedule.tail_block());
                blocks.push(schedule.tail_block());
                bins.push(tb);
            }
            let mut total_bins = 0;
            let mut bin_offsets = Vec::new();
            let mut term_pbase = Vec::new();
            for &n in &bins {
                bin_offsets.push(total_bins);
                term_pbase.push(total_bins * ROOM_LATE_BUS_CHANNELS);
                total_bins += n;
            }
            LateBusSchedule {
                parts: bins.len(),
                total_bins,
                offsets,
                blocks,
                bins,
                bin_offsets,
                term_pbase,
            }
        }

        let schedule = LateHoaBusSchedule {
            hop: 64,
            head_parts: 2,
            tail_parts: 2,
            tail_ratio: 2,
        };
        let room_schedule = room_schedule(schedule);
        let gains: Vec<f64> = (0..2 * ROOM_LATE_BUS_CHANNELS * HOA_CH)
            .map(|n| 0.02 + 0.001 * ((n * 7) % 23) as f64)
            .collect();
        let early = synthetic_early_reflection_bus_filters(&room_schedule, &gains);
        assert!(early.taps() > 0, "the fixture emitted a silent early fold");

        // A non-zero synthetic decoder so the pose fold is observable (zero rows
        // would rotate into zero rows); mirrors the core engine contract fixture.
        let mut base = LateHoaBusDecoder::zeros(schedule, HOA_CH, 2);
        for e in 0..2 {
            for i in 0..HOA_CH {
                let d = 0.1 + 0.01 * (e * HOA_CH + i) as f64 + 0.05 * ((i * 7 + e * 3) % 5) as f64;
                for k in 0..schedule.head_bins() {
                    base.head_re[(e * HOA_CH + i) * schedule.head_bins() + k] = d;
                }
                for k in 0..schedule.tail_bins() {
                    base.tail_re[(e * HOA_CH + i) * schedule.tail_bins() + k] = d;
                }
            }
        }

        let groups = 2 * HOA_CH;
        let stride = schedule.group_stride(ROOM_LATE_BUS_CHANNELS);
        let silent = || {
            LateHoaBusFilters::new(
                schedule,
                ROOM_LATE_BUS_CHANNELS,
                HOA_CH,
                2,
                vec![0.0; groups * stride],
                vec![0.0; groups * stride],
            )
            .expect("silent bus filters")
        };
        let mut with_early = silent();
        add_early_fold(&mut with_early, &early).expect("the daemon early fold wiring");
        let without = silent();
        assert!(
            with_early
                .re
                .iter()
                .zip(&without.re)
                .any(|(a, b)| (a - b).abs() > 0.0),
            "ABRAS_SABOTAGE_PIPEWIRE_SKIP_EARLY_FOLD=1 or a lost fold: the early ingest did not change the bus filters"
        );

        // Zero banks: the bus is the only path, so its output is the early layer.
        let zero_bank = KernelBank {
            sample_rate: 48_000,
            cfg: PlusCfg::default(),
            geometry: SlotGeometry::WFX,
            ir_l: vec![vec![0.0; 256]; SLOTS],
            ir_r: vec![vec![0.0; 256]; SLOTS],
            pre_delay_samples: 48,
            room_decoder: None,
            fdtd_dt_s: None,
        };
        let mask = (1u32 << SLOTS) - 1;
        let engine = |filters: LateHoaBusFilters| {
            let full = BinauralPlus::from_bank(mask, PlusCfg::default(), 48_000, &zero_bank);
            let direct = BinauralPlus::from_bank(mask, PlusCfg::default(), 48_000, &zero_bank);
            LateHoaBusEngine::new(full, direct, filters, base.clone(), false)
                .expect("late-bus engine")
        };

        let hop = schedule.hop;
        let hops = 12usize;
        let frames = hops * hop;
        let signals: Vec<Vec<f64>> = (0..SLOTS)
            .map(|slot| {
                (0..frames)
                    .map(|t| ((t * 37 + slot * 101) % 211) as f64 / 211.0 - 0.5)
                    .collect()
            })
            .collect();
        let slots_at = |start: usize| -> [Option<&[f64]>; SLOTS] {
            let mut out: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            for (slot, signal) in signals.iter().enumerate() {
                out[slot] = Some(&signal[start..start + hop]);
            }
            out
        };
        let render = |mut engine: LateHoaBusEngine, pose: Option<Pose>| {
            engine.force_bus(true);
            let mut left = vec![0.0_f64; frames];
            let mut right = vec![0.0_f64; frames];
            for h in 0..hops {
                if h == 4
                    && let Some(pose) = pose
                {
                    engine.set_pose(pose).expect("pose fold");
                }
                let start = h * hop;
                engine
                    .process_hop(
                        &slots_at(start),
                        &mut left[start..start + hop],
                        &mut right[start..start + hop],
                        hop,
                    )
                    .expect("bus hop");
            }
            (left, right)
        };

        let (ref_l, ref_r) = render(engine(with_early.clone()), None);
        let turned_pose = Pose {
            yaw_deg: 45.0,
            ..Pose::ZERO
        };
        let (turn_l, turn_r) = render(engine(with_early), Some(turned_pose));
        let (silent_l, silent_r) = render(engine(without), None);
        let rms = |l: &[f64], r: &[f64], lo: usize, hi: usize| -> f64 {
            let mut acc = 0.0_f64;
            for t in lo..hi {
                acc += l[t] * l[t] + r[t] * r[t];
            }
            (acc / ((hi - lo) * 2) as f64).sqrt()
        };
        let control = rms(&silent_l, &silent_r, 2 * hop, 4 * hop);
        assert!(
            control < 1e-12,
            "a zero bank plus zero bus filters must be silent, got RMS {control:e}"
        );
        let early_rms = rms(&ref_l, &ref_r, 2 * hop, 4 * hop);
        assert!(
            early_rms > 1e-6,
            "the ISM early layer is not in the tracked bus: with-fold output RMS {early_rms:e} is silence"
        );
        let mut diff = 0.0_f64;
        for t in 5 * hop..frames {
            diff += (turn_l[t] - ref_l[t]).powi(2) + (turn_r[t] - ref_r[t]).powi(2);
        }
        let relative = (diff / ((hops - 5) * hop * 2) as f64).sqrt() / early_rms;
        eprintln!(
            "tracked early fold: {} taps, with-fold RMS {early_rms:e}, 45 deg yaw relative change {relative:e}",
            early.taps()
        );
        assert!(
            relative > 1e-3,
            "a 45 deg yaw changed the early-fold output by only {relative:e}: the fold does not rotate with the pose"
        );
    }

    // --- live pose plumbing -------------------------------------------------

    /// One late-bus hop: blocks in the pose tests render exactly one hop so a
    /// loaded machine cannot stretch a single `process_block` call past the
    /// freshness window.
    const TRACKED_TEST_HOP: usize = 32;

    /// The wait loops below guard wiring (a pose that never applies), not a
    /// slow fold: under the parallel workspace gate a debug `process_block`
    /// has stalled for seconds beside ~1,000 other tests. The deadline is
    /// therefore generous but still bounded, and every loop keeps its exact
    /// condition and assertions.
    const TRACKED_TEST_DEADLINE: Duration = Duration::from_secs(120);

    /// The 48-byte little-endian OpenTrack wire packet.
    fn open_track_packet(pose: Pose) -> [u8; 48] {
        let mut bytes = [0u8; 48];
        for (index, value) in [
            pose.x_cm,
            pose.y_cm,
            pose.z_cm,
            pose.yaw_deg,
            pose.pitch_deg,
            pose.roll_deg,
        ]
        .iter()
        .enumerate()
        {
            bytes[index * 8..(index + 1) * 8].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn stereo_map() -> ChannelMap {
        ChannelMap::from_layout(&layout_by_name("stereo").unwrap()).unwrap()
    }

    fn stereo_cfg() -> SinkConfig {
        SinkConfig {
            layout_name: "stereo".to_string(),
            ..SinkConfig::default()
        }
    }

    /// Run blocks until `applied` returns true or the deadline passes.
    fn run_until_applied(
        bridge: &mut Bridge,
        control: &ControlState,
        applied: impl Fn(&DaemonState) -> bool,
        what: &str,
    ) {
        // A loaded machine can stall one block for seconds (measured 1.4 s
        // under a debug build with 16 runnable builds), so the pose deadline
        // is generous: it guards against a wiring bug, not a slow fold.
        let deadline = Instant::now() + TRACKED_TEST_DEADLINE;
        loop {
            bridge.process_block(TRACKED_TEST_HOP);
            if applied(&control.snapshot()) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "{what} never applied; state: {:?}",
                control.snapshot().tracking
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn a_udp_packet_reaches_the_tracked_renderer_and_steady_packets_stay_fresh() {
        // A wall-clock window cannot be a gate invariant: `cargo test
        // --workspace` runs this beside ~1,000 other tests and debug blocks have
        // stalled for seconds under load, which fired the 5 s stale clear
        // mid-test (observed accepted 460, stale_clears 1). The wiring contract
        // here is "a UDP packet reaches the tracked renderer and identical
        // packets keep being accepted", not smart-stale timing: make staleness
        // impossible by construction. The timing itself is covered
        // deterministically by the core pump test
        // `open_track_pump_keeps_a_steady_pose_fresh` (plus.rs:14330); its stale
        // assertion at plus.rs:14373 reds under ABRAS_SABOTAGE_POSE_PUMP.
        let stale_ns = u64::MAX / 4;
        let pump = OpenTrackPump::bind("127.0.0.1:0", stale_ns).expect("bind pump");
        let pump_addr = pump.local_addr().expect("pump addr");
        let settings = TrackingSettings::bound(pump_addr.to_string(), 5000);
        let control = Arc::new(ControlState::new_with_tracking(
            DaemonState::default(),
            settings,
        ));
        let mut bridge = Bridge::new(
            tracked_renderer(stale_ns),
            stereo_map(),
            &stereo_cfg(),
            control.clone(),
            Some(pump),
        );
        let sender = std::net::UdpSocket::bind("127.0.0.1:0").expect("sender");
        let pose = Pose {
            x_cm: 1.5,
            yaw_deg: 33.0,
            ..Pose::ZERO
        };
        let packet = open_track_packet(pose);
        // The smart-stale stage is a wall-clock window, while the fold that
        // installs the pose runs on the renderer's worker. A block stalled for
        // longer than Hold+Decay (3.5 s) publishes the now-installed pose with
        // `stage: None` (observed under load: stage None, confidence
        // Some(1.0), accepted 1, unchanged 8). So the pose and the Phase-B
        // stage cannot be waited for with a single pre-loop packet. Keep the
        // tracker fed while waiting and require both in the same publication:
        // with a packet sent before each block, the block that observes the
        // installed pose also stages a fresh sample as Active.
        let deadline = Instant::now() + TRACKED_TEST_DEADLINE;
        let state = loop {
            sender.send_to(&packet, pump_addr).expect("send pose");
            bridge.process_block(TRACKED_TEST_HOP);
            let state = control.snapshot();
            if state.pose == PoseState::from_pose(pose) && state.tracking.stage.is_some() {
                break state;
            }
            assert!(
                Instant::now() < deadline,
                "the UDP pose never applied with staged telemetry; state: {:?}",
                state.tracking
            );
            std::thread::sleep(Duration::from_millis(2));
        };
        // Smart-stale decay can synthesize an intermediate pose before the exact
        // packet pose applies, so a sparse sender may legitimately change more
        // than once; the freshness contract is the stale-clear baseline below.
        assert!(state.tracking.changed >= 1, "{:?}", state.tracking);
        assert!(state.tracking.accepted >= 1, "{:?}", state.tracking);
        assert_eq!(state.tracking.stale_clears, 0, "{:?}", state.tracking);
        // Phase B telemetry: stage/confidence come from the staged pipeline,
        // and the link facts report the bound UDP pump.
        assert!(state.tracking.stage.is_some(), "{:?}", state.tracking);
        assert!(state.tracking.confidence.is_some(), "{:?}", state.tracking);
        assert!(state.tracking.connected, "{:?}", state.tracking);
        assert_eq!(
            state.tracking.transport.as_deref(),
            Some("udp"),
            "{:?}",
            state.tracking
        );
        let accepted_before = state.tracking.accepted;
        let stale_baseline = state.tracking.stale_clears;

        // Hold the same pose with identical packets still arriving. No window can
        // expire here (stale_ns is ~146 years), so these assertions measure
        // steady acceptance and refresh, not scheduler luck.
        for _ in 0..10 {
            sender.send_to(&packet, pump_addr).expect("hold pose");
            bridge.process_block(TRACKED_TEST_HOP);
            std::thread::sleep(Duration::from_millis(5));
        }
        let state = control.snapshot();
        assert_eq!(
            state.pose,
            PoseState::from_pose(pose),
            "a steady tracker must stay applied: {:?}",
            state.tracking
        );
        assert_eq!(
            state.tracking.stale_clears, stale_baseline,
            "{:?}",
            state.tracking
        );
        assert!(state.tracking.unchanged >= 1, "{:?}", state.tracking);
        assert!(
            state.tracking.accepted > accepted_before,
            "identical packets must keep being accepted: {:?}",
            state.tracking
        );
    }

    #[test]
    fn an_ipc_pose_is_staged_and_applied_on_a_later_block() {
        let control = Arc::new(ControlState::new(DaemonState::default()));
        let mut bridge = Bridge::new(
            tracked_renderer(u64::MAX),
            stereo_map(),
            &stereo_cfg(),
            control.clone(),
            None,
        );
        let pose = PoseState {
            yaw_deg: -22.5,
            roll_deg: 1.0,
            ..PoseState::default()
        };
        control.set_pose(pose).expect("tracking is disabled");
        assert_eq!(
            control.snapshot().pose,
            PoseState::default(),
            "a staged pose is not reported as rendered before a block"
        );
        run_until_applied(
            &mut bridge,
            &control,
            |state| state.pose == pose,
            "the IPC pose",
        );
        assert_eq!(control.snapshot().tracking.source, "ipc");
    }

    #[test]
    fn an_ipc_recenter_reaches_the_pump_and_zeroes_the_staged_pose() {
        let stale_ns = u64::MAX / 4;
        let pump = OpenTrackPump::bind("127.0.0.1:0", stale_ns).expect("bind pump");
        let pump_addr = pump.local_addr().expect("pump addr");
        let settings = TrackingSettings::bound(pump_addr.to_string(), 5000);
        let control = Arc::new(ControlState::new_with_tracking(
            DaemonState::default(),
            settings,
        ));
        let mut bridge = Bridge::new(
            tracked_renderer(stale_ns),
            stereo_map(),
            &stereo_cfg(),
            control.clone(),
            Some(pump),
        );
        let sender = std::net::UdpSocket::bind("127.0.0.1:0").expect("sender");
        let pose = Pose {
            yaw_deg: 33.0,
            ..Pose::ZERO
        };
        sender
            .send_to(&open_track_packet(pose), pump_addr)
            .expect("send pose");
        run_until_applied(
            &mut bridge,
            &control,
            |state| state.pose.yaw_deg.abs() > 20.0,
            "the UDP pose",
        );
        let raw_before = bridge
            .pump
            .as_ref()
            .expect("pump")
            .state()
            .pose()
            .expect("raw pose");
        assert!(
            (raw_before.yaw_deg - 33.0).abs() < 1e-6,
            "the raw pose must arrive before recentering: {raw_before:?}"
        );

        control.recenter().expect("tracking is bound and enabled");
        // Keep the stream Active while the worker folds the recentered output;
        // the reference must survive fresh traffic (it is not a one-block
        // measurement).
        let deadline = Instant::now() + TRACKED_TEST_DEADLINE;
        loop {
            sender
                .send_to(&open_track_packet(pose), pump_addr)
                .expect("hold pose");
            bridge.process_block(TRACKED_TEST_HOP);
            if control.snapshot().pose.yaw_deg.abs() < 0.5 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "the recentered pose never applied; state: {:?}",
                control.snapshot().tracking
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        // Recenter changes only the staged reference; the raw measurement
        // frame still reads the tracker's 33 deg.
        let raw_after = bridge
            .pump
            .as_ref()
            .expect("pump")
            .state()
            .pose()
            .expect("raw pose");
        assert!(
            (raw_after.yaw_deg - 33.0).abs() < 1e-6,
            "recenter moved the raw pose: {raw_after:?}"
        );
        assert!(
            !control.take_recenter(),
            "the recenter flag is one-shot and already drained"
        );
    }

    /// The disabled path can record a pose apply failure; when tracking is
    /// switched back on, that code is stale and must not outrank the live
    /// renderer/submit error channel. The error channel prefers
    /// `pose_apply_error`, so leaving it set silently masks every later
    /// failure.
    #[test]
    fn a_tracking_restart_drops_the_stale_disabled_pose_error() {
        let settings = TrackingSettings {
            enabled: false,
            ..TrackingSettings::bound("127.0.0.1:9", 999)
        };
        let control = Arc::new(ControlState::new_with_tracking(
            DaemonState::default(),
            settings,
        ));
        let mut bridge = Bridge::new(
            tracked_renderer(u64::MAX / 4),
            stereo_map(),
            &stereo_cfg(),
            control.clone(),
            None,
        );
        assert!(!control.tracking_enabled());

        // What a refused clear during the disabled phase leaves behind; the
        // bounded code renders to wire text only here, in the snapshot.
        bridge.pose_apply_error = PoseError::ClearRejected;
        bridge.drain_pose();
        assert_eq!(
            control.snapshot().tracking.last_error.as_deref(),
            Some("renderer refused to clear the pose"),
            "the disabled path publishes its own pose error"
        );

        control
            .set_tracking(true, "127.0.0.1:9", 999)
            .expect("the bound pump accepts its own endpoint");
        bridge.drain_pose();
        assert_eq!(
            control.snapshot().tracking.last_error,
            None,
            "a restarted tracker must not inherit the disabled path's pose error"
        );
    }

    /// `ABRAS_SABOTAGE_POSE_SUBMIT_FAIL=1`: the pump counts one refused submit
    /// per applied block (the mechanism lives in `abras_core::plus`, always
    /// compiled because this library test links core without `cfg(test)`).
    /// Cached once per process, and only an explicit `1`/`true` enables it, so a
    /// gate exporting every flag as `0` still takes the clean branch.
    fn pose_submit_fail_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_POSE_SUBMIT_FAIL")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }

    #[test]
    fn daemon_tracking_telemetry_reports_submit_errors() {
        // O-3: the daemon copies the pump's cumulative `submit_errors`, never
        // inferring it from `last_error` text. Under
        // `ABRAS_SABOTAGE_POSE_SUBMIT_FAIL=1` the pump counts one refusal per
        // successfully applied block: the injected branch reds if the E27 copy
        // is missing, and the clean branch reds if a failure is fabricated.
        let stale_ns = u64::MAX / 4;
        let pump = OpenTrackPump::bind("127.0.0.1:0", stale_ns).expect("bind pump");
        let pump_addr = pump.local_addr().expect("pump addr");
        let settings = TrackingSettings::bound(pump_addr.to_string(), 5000);
        let control = Arc::new(ControlState::new_with_tracking(
            DaemonState::default(),
            settings,
        ));
        let mut bridge = Bridge::new(
            tracked_renderer(stale_ns),
            stereo_map(),
            &stereo_cfg(),
            control.clone(),
            Some(pump),
        );
        let sender = std::net::UdpSocket::bind("127.0.0.1:0").expect("sender");
        let pose = Pose {
            yaw_deg: 33.0,
            ..Pose::ZERO
        };
        sender
            .send_to(&open_track_packet(pose), pump_addr)
            .expect("send pose");
        run_until_applied(
            &mut bridge,
            &control,
            |state| state.pose.yaw_deg.abs() > 20.0,
            "the UDP pose",
        );
        let state = control.snapshot();
        if pose_submit_fail_sabotage() {
            assert!(
                state.tracking.submit_errors >= 1,
                "the pump's submit_errors never reached the daemon: {:?}",
                state.tracking
            );
        } else {
            assert_eq!(
                state.tracking.submit_errors, 0,
                "a clean renderer must not report submit errors: {:?}",
                state.tracking
            );
        }
    }

    #[test]
    fn tracking_readiness_matches_the_build_configuration() {
        let default = tracking_settings_for(&SinkConfig::default(), "x".to_string());
        assert_eq!(
            default.ready,
            ipc::TrackingReady {
                bound: false,
                plus_renderer: true,
                room: false,
                rate_48k: true,
            }
        );
        assert!(!default.bound);
        let tracked = tracking_settings_for(
            &SinkConfig {
                tracking: true,
                room: crate::config::RoomSelection::Shoebox(
                    abras_core::room::ShoeboxPreset::Musikverein,
                ),
                ..SinkConfig::default()
            },
            "x".to_string(),
        );
        assert_eq!(
            tracked.ready,
            ipc::TrackingReady {
                bound: true,
                plus_renderer: true,
                room: true,
                rate_48k: true,
            }
        );
        let high_rate = tracking_settings_for(
            &SinkConfig {
                sample_rate: 96_000,
                ..SinkConfig::default()
            },
            "x".to_string(),
        );
        assert_eq!(
            high_rate.ready,
            ipc::TrackingReady {
                bound: false,
                plus_renderer: true,
                room: false,
                rate_48k: false,
            }
        );
        // The declared scheme survives into the startup settings so the
        // endpoint echo can be normalized.
        let tcp = tracking_settings_for(
            &SinkConfig {
                tracking: true,
                tracking_addr: "tcp://127.0.0.1:4242".to_string(),
                room: crate::config::RoomSelection::Shoebox(
                    abras_core::room::ShoeboxPreset::Musikverein,
                ),
                ..SinkConfig::default()
            },
            "127.0.0.1:4242".to_string(),
        );
        assert_eq!(tcp.transport, TrackingTransport::Tcp);
        assert_eq!(tcp.addr, "127.0.0.1:4242");
    }

    #[test]
    fn disabling_tracking_clears_the_pose_once_and_stops_submissions() {
        // Staleness is impossible by construction, as in
        // `a_udp_packet_reaches_the_tracked_renderer_and_steady_packets_stay_fresh`:
        // this test is the disable edge, and a debug block stalled by a loaded
        // machine (measured 7.0 s here under concurrent builds) would fire a
        // wall-clock stale clear mid-test and contaminate the counter. Timing
        // is covered deterministically by the core pump tests.
        let stale_ns = u64::MAX / 4;
        let pump = OpenTrackPump::bind("127.0.0.1:0", stale_ns).expect("bind pump");
        let pump_addr = pump.local_addr().expect("pump addr");
        let settings = TrackingSettings::bound(pump_addr.to_string(), 5000);
        let control = Arc::new(ControlState::new_with_tracking(
            DaemonState::default(),
            settings,
        ));
        let mut bridge = Bridge::new(
            tracked_renderer(stale_ns),
            stereo_map(),
            &stereo_cfg(),
            control.clone(),
            Some(pump),
        );
        let sender = std::net::UdpSocket::bind("127.0.0.1:0").expect("sender");
        let pose = Pose {
            pitch_deg: 4.0,
            ..Pose::ZERO
        };
        let packet = open_track_packet(pose);
        sender.send_to(&packet, pump_addr).expect("send pose");
        run_until_applied(
            &mut bridge,
            &control,
            |state| state.pose == PoseState::from_pose(pose),
            "the UDP pose",
        );

        control
            .set_tracking(false, &pump_addr.to_string(), 5000)
            .expect("disabling is accepted");
        bridge.process_block(TRACKED_TEST_HOP);
        let state = control.snapshot();
        assert_eq!(
            state.pose,
            PoseState::default(),
            "disabling must clear the pose: {:?}",
            state.tracking
        );
        assert!(!state.tracking.enabled);
        assert_eq!(state.tracking.source, "none");
        assert_eq!(
            state.tracking.stale_clears, 0,
            "a clear is not a stale clear"
        );

        // The pump is stopped: packets keep arriving but the pose stays zero.
        for _ in 0..20 {
            sender
                .send_to(&packet, pump_addr)
                .expect("send while disabled");
            bridge.process_block(TRACKED_TEST_HOP);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(control.snapshot().pose, PoseState::default());
    }

    #[test]
    fn an_occupied_udp_port_is_refused_and_named() {
        let held = std::net::UdpSocket::bind("127.0.0.1:0").expect("hold a port");
        let addr = held.local_addr().expect("held addr").to_string();
        // `OpenTrackPump` is not `Debug`, so `expect_err` cannot be used here.
        let error = OpenTrackPump::bind(&addr, 250_000_000)
            .err()
            .expect("the port is occupied");
        assert_eq!(error.kind(), std::io::ErrorKind::AddrInUse);
        let message = RunError::TrackingBind {
            addr: addr.clone(),
            detail: error.to_string(),
        }
        .to_string();
        assert!(message.contains(&addr), "{message}");

        // `:0` binds an ephemeral port, as the CLI tests use.
        let pump = OpenTrackPump::bind("127.0.0.1:0", 250_000_000).expect("ephemeral bind");
        assert_ne!(pump.local_addr().unwrap().port(), 0);
    }

    // --- buffer conversion --------------------------------------------------

    fn f32s(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn view(offset: usize, size: usize, bytes: &[u8]) -> PlaneView<'_> {
        PlaneView {
            offset,
            size,
            bytes: Some(bytes),
        }
    }

    #[test]
    fn planar_input_respects_chunk_offsets_and_the_shortest_plane() {
        let mut left_bytes = vec![0xEE; 4];
        left_bytes.extend_from_slice(&f32s(&[1.0, -2.0, 3.0, 4.0]));
        let mut right_bytes = vec![0xDD; 8];
        right_bytes.extend_from_slice(&f32s(&[-1.0, -2.0, -3.0]));
        let views = [view(4, 16, &left_bytes), view(8, 12, &right_bytes)];
        let mut planes = vec![vec![0.0; 4], vec![0.0; 4]];
        let frames = read_views(&views, SampleFormat::F32P, 2, &mut planes).unwrap();
        assert_eq!(frames, 3, "the shorter plane bounds the block");
        assert_eq!(planes[0][..3], [1.0, -2.0, 3.0]);
        assert_eq!(planes[1][..3], [-1.0, -2.0, -3.0]);
    }

    #[test]
    fn interleaved_input_splits_channels_in_stream_order() {
        let mut bytes = vec![0xAA; 4];
        bytes.extend_from_slice(&f32s(&[1.0, -1.0, 2.0, -2.0, 3.0, -3.0]));
        let views = [view(4, 24, &bytes)];
        let mut planes = vec![vec![0.0; 8], vec![0.0; 8]];
        assert_eq!(
            read_views(&views, SampleFormat::F32, 2, &mut planes).unwrap(),
            3
        );
        assert_eq!(planes[0][..3], [1.0, 2.0, 3.0]);
        assert_eq!(planes[1][..3], [-1.0, -2.0, -3.0]);
    }

    /// Non-finite samples must be zeroed at the PipeWire boundary: the loudness
    /// meters are recursive, so one NaN poisons their state for the rest of the
    /// stream. Every float sample format goes through the same guard.
    #[test]
    fn non_finite_input_samples_are_zeroed_before_the_meters_see_them() {
        use abras_core::loudness::LoudnessMeter;

        const FRAMES: usize = 4_800;
        let mut hostile = vec![0.0_f64; FRAMES];
        hostile[0] = f64::NAN;
        hostile[1] = f64::INFINITY;
        hostile[2] = f64::NEG_INFINITY;

        for format in [
            SampleFormat::F32P,
            SampleFormat::F64P,
            SampleFormat::F32,
            SampleFormat::F64,
        ] {
            let wide = format.bytes_per_sample();
            let encode = |values: &[f64]| -> Vec<u8> {
                let mut bytes = Vec::with_capacity(values.len() * wide);
                for &value in values {
                    match format {
                        SampleFormat::F32P | SampleFormat::F32 => {
                            bytes.extend_from_slice(&(value as f32).to_le_bytes());
                        }
                        _ => bytes.extend_from_slice(&value.to_le_bytes()),
                    }
                }
                bytes
            };
            let left = encode(&hostile);
            let right = encode(&hostile);
            let mut interleaved = Vec::with_capacity(FRAMES * 2 * wide);
            for &value in &hostile {
                interleaved.extend_from_slice(&encode(&[value]));
                interleaved.extend_from_slice(&encode(&[value]));
            }
            let views = if format.is_planar() {
                vec![view(0, left.len(), &left), view(0, right.len(), &right)]
            } else {
                vec![view(0, interleaved.len(), &interleaved)]
            };

            let mut planes = vec![Vec::new(), Vec::new()];
            let frames = read_views(&views, format, 2, &mut planes).unwrap();
            assert_eq!(frames, FRAMES, "{format:?}");
            for plane in &planes {
                assert!(
                    plane[..frames].iter().all(|sample| sample.is_finite()),
                    "{format:?}: a non-finite sample reached the render/meter state"
                );
            }
            for plane in &planes {
                assert_eq!(
                    plane[..3],
                    [0.0, 0.0, 0.0],
                    "{format:?}: NaN/-Inf/+Inf must all become silence"
                );
            }

            // The recursive part: a meter that saw the hostile block must still
            // produce a finite integrated loudness after ordinary audio.
            let mut meter = LoudnessMeter::new(48_000);
            meter.push(&planes[0][..frames], &planes[1][..frames]);
            let tone: Vec<f64> = (0..96_000)
                .map(|n| 0.25 * (std::f64::consts::TAU * 1_000.0 * n as f64 / 48_000.0).sin())
                .collect();
            meter.push(&tone, &tone);
            let report = meter.summarize(f64::NEG_INFINITY);
            assert!(
                report.integrated_lufs.is_some_and(f64::is_finite),
                "{format:?}: the loudness meter did not recover from the hostile block: {:?}",
                report.integrated_lufs
            );
        }
    }

    #[test]
    fn malformed_buffer_geometry_is_refused_not_truncated() {
        let bytes = [0u8; 64];
        let mut planes = vec![vec![0.0; 4], vec![0.0; 4]];
        let err =
            read_views(&[view(0, 3, &bytes)], SampleFormat::F32P, 1, &mut planes).unwrap_err();
        assert!(err.contains("not a whole number"), "{err}");
        let err =
            read_views(&[view(0, 10, &bytes)], SampleFormat::F32, 2, &mut planes).unwrap_err();
        assert!(err.contains("2-channel frames"), "{err}");
        let err =
            read_views(&[view(60, 16, &bytes)], SampleFormat::F32P, 1, &mut planes).unwrap_err();
        assert!(err.contains("exceeds 64 mapped bytes"), "{err}");

        let mut short = [0u8; 4];
        let err =
            write_plane_samples(&mut short, SampleFormat::F32P, 2, 2, &[0.0; 4], 0).unwrap_err();
        assert!(err.contains("needs 8"), "{err}");
        let err =
            write_interleaved_samples(&mut short, SampleFormat::F32, 2, 2, &[0.0; 4]).unwrap_err();
        assert!(err.contains("needs 16"), "{err}");
    }

    #[test]
    fn playback_writes_little_endian_planar_and_interleaved_samples() {
        let samples = [0.25f32, -0.5, 0.75, -1.0];
        let mut left = [0u8; 8];
        let mut right = [0u8; 8];
        write_plane_samples(&mut left, SampleFormat::F32P, 2, 2, &samples, 0).unwrap();
        write_plane_samples(&mut right, SampleFormat::F32P, 2, 2, &samples, 1).unwrap();
        assert_eq!(left[..4], 0.25f32.to_le_bytes());
        assert_eq!(left[4..], 0.75f32.to_le_bytes());
        assert_eq!(right[..4], (-0.5f32).to_le_bytes());
        assert_eq!(right[4..], (-1.0f32).to_le_bytes());

        let mut interleaved = [0u8; 32];
        write_interleaved_samples(&mut interleaved, SampleFormat::F64, 2, 2, &samples).unwrap();
        assert_eq!(interleaved[..8], 0.25f64.to_le_bytes());
        assert_eq!(interleaved[8..16], (-0.5f64).to_le_bytes());
        assert_eq!(interleaved[16..24], 0.75f64.to_le_bytes());
        assert_eq!(interleaved[24..32], (-1.0f64).to_le_bytes());
    }

    #[test]
    fn output_capacity_uses_whole_frames_and_the_smallest_plane() {
        let a = [0u8; 4096];
        let b = [0u8; 4092];
        let views = [view(0, 4096, &a), view(0, 4092, &b)];
        assert_eq!(
            capacity_from_views(&views, SampleFormat::F32P, 2),
            1023,
            "the shorter plane bounds the whole block"
        );
        let interleaved = [0u8; 8192];
        assert_eq!(
            capacity_from_views(&[view(0, 8192, &interleaved)], SampleFormat::F32, 2),
            1024
        );
        assert_eq!(capacity_from_views(&views, SampleFormat::F32P, 0), 0);
        assert_eq!(capacity_from_views(&views[..1], SampleFormat::F32P, 2), 0);
    }

    // --- negotiation --------------------------------------------------------

    fn bridge_and_control(layout: &str) -> (Bridge, Arc<ControlState>) {
        let map = ChannelMap::from_layout(&layout_by_name(layout).unwrap()).unwrap();
        let cfg = SinkConfig {
            layout_name: layout.to_string(),
            ..SinkConfig::default()
        };
        let renderer = Renderer::new(
            abras_core::plus::RendererMode::Plus,
            PlusCfg::from_profile(PlusProfile::Studio),
            map.mask,
            48_000,
        );
        let control = Arc::new(ControlState::new(DaemonState::default()));
        let bridge = Bridge::new(renderer, map, &cfg, control.clone(), None);
        (bridge, control)
    }

    fn bridge_for(layout: &str) -> Bridge {
        bridge_and_control(layout).0
    }

    /// The live limiter is built for exactly the channels the sink delivers,
    /// and negotiation is what keeps the bridge at that width: a stereo pod is
    /// accepted and sets `output_channels`, while a wider pod is refused by
    /// name before any block reaches the limiter.
    ///
    /// A 5.1/7.1.4 input bed is downmixed to this width before the limiter; if
    /// the limiter were sized from the input mask instead, the playback path
    /// would allocate dead lanes and the second output channel would be the
    /// only one the limiter actually saw.
    #[test]
    fn daemon_limiter_has_one_lane_per_sink_output_channel() {
        let limiter = live_limiter(48_000);
        assert_eq!(limiter.channels(), SINK_OUTPUT_CHANNELS);
        assert_eq!(limiter.block_pre_tp_lin().len(), SINK_OUTPUT_CHANNELS);
        assert_eq!(limiter.block_gr_db().len(), SINK_OUTPUT_CHANNELS);
        assert_eq!(limiter.block_post_tp_lin().len(), SINK_OUTPUT_CHANNELS);
        let mut bridge = bridge_for("5.1");
        let stereo = pod_for("stereo", 48_000);
        bridge
            .accept_output_format(Pod::from_bytes(&stereo).unwrap())
            .unwrap();
        assert_eq!(bridge.output_channels, SINK_OUTPUT_CHANNELS);
        let five_one = pod_for("5.1", 48_000);
        let err = bridge
            .accept_output_format(Pod::from_bytes(&five_one).unwrap())
            .unwrap_err();
        assert!(
            err.to_string().contains("stereo"),
            "a wider sink must be refused by the stereo contract: {err}"
        );
    }

    fn accept_format(bridge: &mut Bridge, layout: &str) {
        let bytes = pod_for(layout, 48_000);
        bridge
            .accept_input_format(Pod::from_bytes(&bytes).unwrap())
            .unwrap();
    }

    /// Fill every input plane for one block. `signal` receives the absolute
    /// input frame index and the stream channel.
    fn fill_block(
        bridge: &mut Bridge,
        channels: usize,
        frames: usize,
        signal: impl Fn(usize, usize) -> f64,
        block: usize,
    ) {
        for (channel, plane) in bridge.planes.iter_mut().take(channels).enumerate() {
            if plane.len() < frames {
                plane.resize(frames, 0.0);
            }
            for (frame, sample) in plane.iter_mut().take(frames).enumerate() {
                *sample = signal(block * frames + frame, channel);
            }
        }
    }

    fn tone(frame: usize, channel: usize) -> f64 {
        let hz = if channel.is_multiple_of(2) {
            220.0
        } else {
            330.0
        };
        let phase = 2.0 * std::f64::consts::PI * hz * frame as f64 / 48_000.0;
        phase.sin() * 0.25
    }

    /// The exact dry downmix the bridge produces for one output block, with
    /// the bypass delay applied: output frame `n` carries input frame
    /// `n - delay`. Uses the same channel order and accumulation as the
    /// render path.
    fn dry_block(
        bridge: &Bridge,
        frames: usize,
        block: usize,
        delay: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut left = vec![0.0; frames];
        let mut right = vec![0.0; frames];
        for (channel, mapped) in bridge.configured_map.channels.iter().enumerate() {
            let (left_gain, right_gain) = downmix_gains(mapped.speaker);
            if left_gain == 0.0 && right_gain == 0.0 {
                continue;
            }
            for frame in 0..frames {
                let absolute = block * frames + frame;
                let sample = if absolute >= delay {
                    tone(absolute - delay, channel)
                } else {
                    0.0
                };
                left[frame] += sample * left_gain;
                right[frame] += sample * right_gain;
            }
        }
        (left, right)
    }

    /// Largest absolute step between consecutive samples, continuing from the
    /// last sample of the previous block.
    fn max_adjacent_step(samples: &[f64], previous: f64) -> f64 {
        let mut max = 0.0_f64;
        let mut last = previous;
        for &sample in samples {
            max = max.max((sample - last).abs());
            last = sample;
        }
        max
    }

    fn pod_for(layout: &str, rate: u32) -> Vec<u8> {
        let map = ChannelMap::from_layout(&layout_by_name(layout).unwrap()).unwrap();
        format_pod(rate, &map).unwrap()
    }

    #[test]
    fn bridge_accepts_the_configured_layout_and_reports_it() {
        let mut bridge = bridge_for("5.1");
        let bytes = pod_for("5.1", 48_000);
        bridge
            .accept_input_format(Pod::from_bytes(&bytes).unwrap())
            .unwrap();
        assert_eq!(
            bridge.negotiated_text.as_deref(),
            Some("F32P 48000 Hz 6 ch [FL FR FC LFE RL RR]")
        );
        let input = bridge.input.as_ref().unwrap();
        assert_eq!(input.map.slots(), vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(input.channels, 6);
        assert_eq!(input.format, SampleFormat::F32P);
    }

    #[test]
    fn bridge_refuses_a_layout_or_rate_it_was_not_built_for() {
        let mut bridge = bridge_for("stereo");
        let five_one = pod_for("5.1", 48_000);
        let err = bridge
            .accept_input_format(Pod::from_bytes(&five_one).unwrap())
            .unwrap_err();
        assert!(matches!(err, FormatError::LayoutMismatch { .. }), "{err}");
        assert!(bridge.input.is_none(), "a refused format is not adopted");

        let wrong_rate = pod_for("stereo", 44_100);
        let err = bridge
            .accept_input_format(Pod::from_bytes(&wrong_rate).unwrap())
            .unwrap_err();
        assert_eq!(
            err,
            FormatError::RateMismatch {
                negotiated: 44_100,
                fixed: 48_000
            }
        );

        let five_one_bridge = bridge_for("5.1");
        let unpositioned_stereo = NegotiatedFormat {
            format: SampleFormat::F32P,
            rate: 48_000,
            channels: 2,
            positions: vec![0, 0],
        };
        assert_eq!(
            unpositioned_stereo
                .channel_map(&five_one_bridge.configured_map)
                .unwrap_err(),
            FormatError::UnpositionedMismatch {
                channels: 2,
                configured: 6
            }
        );
    }

    #[test]
    fn playback_negotiation_accepts_only_stereo() {
        let mut bridge = bridge_for("5.1");
        let five_one = pod_for("5.1", 48_000);
        let err = bridge
            .accept_output_format(Pod::from_bytes(&five_one).unwrap())
            .unwrap_err();
        assert!(err.to_string().contains("stereo"), "{err}");

        let stereo = pod_for("stereo", 48_000);
        bridge
            .accept_output_format(Pod::from_bytes(&stereo).unwrap())
            .unwrap();
        assert_eq!(bridge.output_channels, 2);
        assert_eq!(bridge.output_format, SampleFormat::F32P);
    }

    #[test]
    fn playback_negotiation_refuses_a_rate_the_renderer_does_not_produce() {
        // The capture side refuses a rate mismatch; the playback side must
        // too. Accepting it would write samples rendered at 48 kHz into a
        // stream the server resamples or plays at another rate (wrong pitch).
        let mut bridge = bridge_for("stereo");
        let wrong_rate = pod_for("stereo", 44_100);
        let err = bridge
            .accept_output_format(Pod::from_bytes(&wrong_rate).unwrap())
            .unwrap_err();
        assert_eq!(
            err,
            FormatError::RateMismatch {
                negotiated: 44_100,
                fixed: 48_000
            }
        );
    }

    #[test]
    fn ring_loss_and_runtime_format_errors_reach_the_ipc_state() {
        // The IPC `state` feeds the GUI's "Ring loss" readout; it must carry
        // the ring's own counters, not the constructor's zeros. The ring owns
        // the only loss count (the summary reads the same fields).
        let (mut bridge, control) = bridge_and_control("stereo");
        let capacity = bridge.ring.capacity_frames();
        // One block longer than the ring: the oldest frames are dropped.
        bridge.process_block(capacity + 64);
        assert_eq!(bridge.ring.overrun_frames, 64);
        assert_eq!(
            control.snapshot().overrun_frames,
            64,
            "the render path must publish the ring's overrun count"
        );
        // Drain what is queued (no loss), then pull past the ring.
        bridge.pop_output(capacity);
        assert_eq!(bridge.ring.underrun_frames, 0);
        bridge.pop_output(96);
        assert_eq!(bridge.ring.underrun_frames, 96);
        assert_eq!(
            control.snapshot().underrun_frames,
            96,
            "the output pull must publish the ring's underrun count"
        );
        // Runtime conversion errors (counted by on_input/on_output) are
        // mirrored on the next block. The producer is covered by the
        // conversion tests; this pins the mirror the IPC state reads.
        bridge.format_errors = 2;
        bridge.process_block(64);
        assert_eq!(control.snapshot().format_errors, 2);
    }

    /// The relay sink arms on audio, not on `pcm_open`: the plugin's 60 s idle
    /// window must not mute the capture path while the session is silent.
    #[test]
    fn an_open_but_silent_relay_session_does_not_claim_the_sink() {
        use abras_relay_protocol::wire::{PcmMode, PcmOpenRequest};
        let relay = RelayState::from_snapshot(48_000, 1024, 0);
        let control = Arc::new(ControlState::new(DaemonState::default()));
        let bridge = Bridge::new(
            Arc::new(Mutex::new(Renderer::new(
                RendererMode::Plus,
                stereo_cfg().plus_cfg(),
                stereo_map().mask,
                48_000,
            ))),
            stereo_map(),
            &stereo_cfg(),
            control,
            None,
        )
        .with_relay(relay.clone(), relay.meters().clone(), None);
        assert!(!bridge.pcm_active(), "no session, no claim");
        let session = relay
            .open_session(&PcmOpenRequest {
                version: 2,
                mode: PcmMode::Relay,
                rate: 48_000,
                channels: 2,
                pre_roll_frames: 960,
                block_frames: 512,
            })
            .expect("open the relay session");
        assert!(
            !bridge.pcm_active(),
            "an open session with no audio must not mute capture"
        );
        session
            .ring
            .push(&[0.0f32; 128], 0)
            .expect("push the first audio frames");
        assert!(bridge.pcm_active(), "the first audio frame claims the sink");
        relay.close_session(session.id);
        assert!(!bridge.pcm_active(), "a closed session releases the sink");
    }

    /// The source choice follows the same `has_audio()` predicate as
    /// `pcm_active`: an open-but-silent relay session must not starve an
    /// active v1 PCM feed that already owns the sink.
    #[test]
    fn a_silent_relay_session_never_starves_an_active_pcm_feed() {
        use abras_relay_protocol::wire::{PcmMode, PcmOpenRequest};
        let (bridge, control) = bridge_and_control("stereo");
        let relay = RelayState::from_snapshot(48_000, 1024, 0);
        let feed = crate::ipc::PcmFeed::new(4096);
        feed.begin_session().expect("one PCM session");
        let mut bridge =
            bridge
                .with_pcm(feed.clone())
                .with_relay(relay.clone(), relay.meters().clone(), None);
        control.set_ab_side(AbSide::B);
        let frames = 512usize;
        let mut interleaved = Vec::with_capacity(frames * 2);
        for frame in 0..frames {
            let value = 0.1 + 0.01 * (frame % 17) as f32;
            interleaved.push(value);
            interleaved.push(-0.5 * value);
        }
        feed.push(&interleaved, 0).expect("queue block 1");
        feed.push(&interleaved, frames as u64)
            .expect("queue block 2");
        assert!(bridge.pcm_active(), "delivered feed audio claims the sink");

        let _session = relay
            .open_session(&PcmOpenRequest {
                version: 2,
                mode: PcmMode::Relay,
                rate: 48_000,
                channels: 2,
                pre_roll_frames: 960,
                block_frames: 512,
            })
            .expect("open the silent relay session");
        assert!(
            bridge.pcm_active(),
            "the feed, not the silent session, still claims the sink"
        );

        bridge.fill_output(frames);
        bridge.fill_output(frames);
        assert_eq!(
            feed.stats().popped_frames,
            (2 * frames) as u64,
            "the active feed must still be consumed while the relay session is silent"
        );
        assert!(
            bridge.scratch.iter().any(|sample| *sample != 0.0),
            "the feed's audio must reach the output, not the silent relay ring"
        );
    }

    /// Item 1 (live control): `set_output_gain_db` is applied by the very next
    /// block, after the limiter, ramped across that block so a slider move
    /// cannot click; the settled trim keeps multiplying later blocks.
    /// `ABRAS_SABOTAGE_PIPEWIRE_LIVE_GAIN=1` ignores the control value, so the
    /// ramp assertions go red.
    #[test]
    fn the_live_output_trim_applies_on_the_next_block() {
        let frames = 512usize;
        let (mut bridge, control) = bridge_and_control("stereo");
        accept_format(&mut bridge, "stereo");
        control.set_ab_side(AbSide::B);
        // Settle the 5 ms wet/dry ramp (240 samples at 48 kHz).
        for block in 0..2 {
            fill_block(&mut bridge, 2, frames, tone, block);
            bridge.process_block(frames);
        }
        assert_eq!(bridge.crossfade_pos, bridge.crossfade_samples);
        assert_eq!(bridge.output_gain, 1.0);

        control.set_output_gain_db(-6.0).expect("in range");
        fill_block(&mut bridge, 2, frames, tone, 2);
        bridge.process_block(frames);
        let target = ipc::db_to_linear(-6.0);
        let step = (target - 1.0) / frames as f64;
        let first_expected = bridge.dry_l[0] * (1.0 + step);
        assert!(
            (bridge.out_l[0] - first_expected).abs() < 1e-12,
            "the trim must ramp from unity on the applied block: {} != {first_expected}",
            bridge.out_l[0]
        );
        let last = frames - 1;
        assert!(
            (bridge.out_l[last] - bridge.dry_l[last] * target).abs() < 1e-12,
            "the ramp must land exactly on the requested trim by the block end"
        );
        assert!((bridge.output_gain - target).abs() < 1e-15);

        // Steady trim: every later block carries the same gain, no ramp.
        fill_block(&mut bridge, 2, frames, tone, 3);
        bridge.process_block(frames);
        for frame in [0, frames / 2, frames - 1] {
            assert!(
                (bridge.out_l[frame] - bridge.dry_l[frame] * target).abs() < 1e-12,
                "a settled trim must apply to every sample of the next block"
            );
        }

        control.set_output_gain_db(0.0).expect("in range");
        fill_block(&mut bridge, 2, frames, tone, 4);
        bridge.process_block(frames);
        assert!(
            (bridge.out_l[frames - 1] - bridge.dry_l[frames - 1]).abs() < 1e-12,
            "returning to unity must ramp back and land exactly on the dry signal"
        );
    }

    // --- IPC PCM playback ---------------------------------------------------

    #[test]
    fn ipc_pcm_frames_are_rendered_on_the_sink_clock() {
        // The daemon paces IPC playback off the target sink's clock: the
        // playback callback pulls exactly one output block from the feed and
        // renders it through the same A/B path as capture audio. With
        // `ABRAS_SABOTAGE_PIPEWIRE_PCM_PLAYBACK=1` the feed is never consulted
        // and the pull is silence (the red leg).
        let (bridge, control) = bridge_and_control("stereo");
        let feed = crate::ipc::PcmFeed::new(4096);
        feed.begin_session().expect("one PCM session");
        let mut bridge = bridge.with_pcm(feed.clone());
        control.set_ab_side(AbSide::B);
        let frames = 512usize;
        let mut interleaved = Vec::with_capacity(frames * 2);
        for frame in 0..frames {
            let value = 0.1 + 0.01 * (frame % 17) as f32;
            interleaved.push(value);
            interleaved.push(-0.5 * value);
        }
        feed.push(&interleaved, 0).expect("queue one block");
        assert!(bridge.pcm_active(), "delivered audio claims the sink");

        bridge.fill_output(frames);
        let stats = feed.stats();
        assert_eq!(stats.popped_frames, frames as u64);
        assert_eq!(stats.underrun_frames, 0, "one block was queued");
        // The A->B ramp is `crossfade_samples` long (240 at 48 kHz / 1024);
        // the tail of this 512-frame block is the dry input at the unity match.
        let tail = frames - 1;
        let out_l = bridge.scratch[tail * 2];
        let out_r = bridge.scratch[tail * 2 + 1];
        assert!(
            (out_l - interleaved[tail * 2]).abs() < 1e-6,
            "left {out_l} != {}",
            interleaved[tail * 2]
        );
        assert!(
            (out_r - interleaved[tail * 2 + 1]).abs() < 1e-6,
            "right {out_r} != {}",
            interleaved[tail * 2 + 1]
        );
        // A short pull is silence and is counted by the feed, not the ring.
        bridge.fill_output(64);
        let stats = feed.stats();
        assert_eq!(stats.popped_frames, frames as u64);
        assert_eq!(stats.underrun_frames, 64);
    }

    // --- bypass path --------------------------------------------------------

    #[test]
    fn stereo_bypass_is_the_dry_input_at_the_automatic_match_gain() {
        let frames = 1024usize;
        let (mut bridge, control) = bridge_and_control("stereo");
        accept_format(&mut bridge, "stereo");
        assert_eq!(
            bridge.bypass_delay, 0,
            "the stereo renderer reports no algorithmic latency"
        );

        for block in 0..30 {
            fill_block(&mut bridge, 2, frames, tone, block);
            bridge.process_block(frames);
            if block == 23 {
                assert!(
                    bridge.level_match_db.is_none(),
                    "the match refreshes after 25 blocks, not sooner"
                );
            }
        }
        assert_eq!(bridge.rendered_blocks, 30);
        let auto = bridge
            .level_match_db
            .expect("25 A blocks give both loudness meters a measurement");
        assert!(
            (bridge.lufs_a.unwrap() - (bridge.lufs_b.unwrap() + auto)).abs() < 1e-9,
            "the automatic match is exactly LUFS(A) - LUFS(dry B)"
        );
        let gain = ipc::db_to_linear(auto);
        let ramp = bridge.crossfade_samples;
        assert_eq!(
            ramp, 240,
            "5 ms at 48 kHz, capped by the 1024-frame quantum"
        );

        // First B block: the ramp runs, so the renderer is still needed; after
        // the ramp the samples are exactly the dry input at the match gain.
        control.set_ab_side(AbSide::B);
        fill_block(&mut bridge, 2, frames, tone, 30);
        bridge.process_block(frames);
        assert_eq!(
            bridge.rendered_blocks, 31,
            "the A->B ramp needs A for its first 240 samples"
        );
        let mut ramp_tail_worst = 0.0_f64;
        for frame in ramp..frames {
            let absolute = 30 * frames + frame;
            ramp_tail_worst =
                ramp_tail_worst.max((bridge.out_l[frame] - tone(absolute, 0) * gain).abs());
            ramp_tail_worst =
                ramp_tail_worst.max((bridge.out_r[frame] - tone(absolute, 1) * gain).abs());
        }
        assert!(
            ramp_tail_worst < 1e-12,
            "after the ramp B must be exact, worst error {ramp_tail_worst}"
        );

        // Second B block: steady B, renderer skipped, every sample exact.
        fill_block(&mut bridge, 2, frames, tone, 31);
        bridge.process_block(frames);
        assert_eq!(
            bridge.rendered_blocks, 31,
            "steady B must not call the renderer"
        );
        let mut worst = 0.0_f64;
        for frame in 0..frames {
            let absolute = 31 * frames + frame;
            worst = worst.max((bridge.out_l[frame] - tone(absolute, 0) * gain).abs());
            worst = worst.max((bridge.out_r[frame] - tone(absolute, 1) * gain).abs());
        }
        assert!(
            worst < 1e-12,
            "B must be the dry input at the match gain, worst error {worst}"
        );

        let state = control.snapshot();
        assert_eq!(state.ab_side, AbSide::B);
        assert_eq!(state.rendered_blocks, 31);
        assert_eq!(state.bypass_delay_samples, 0);
        assert_eq!(state.crossfade_samples, ramp as u64);
        assert_eq!(state.level_match_db, Some(auto));
        assert_eq!(state.integrated_lufs, bridge.lufs_a);
        assert_eq!(bridge.blocks, 32);
    }

    /// RH-13: during steady B the dry meter used to keep integrating while the
    /// A meter froze, so a programme loudness step moved `level_match_db`
    /// against a stale reference. Both meters must freeze together while B is
    /// selected. `ABRAS_SABOTAGE_PIPEWIRE_LEVEL_MATCH_B=1` restores the
    /// one-sided feed and this test goes red.
    #[test]
    fn the_level_match_does_not_drift_when_the_programme_steps_up_during_steady_b() {
        let frames = 1024usize;
        let (mut bridge, control) = bridge_and_control("stereo");
        accept_format(&mut bridge, "stereo");

        // Run a full 25-block refresh window *and* the following one, so the
        // captured match includes every A block that was fed, not a stale
        // mid-window value.
        for block in 0..50 {
            fill_block(&mut bridge, 2, frames, tone, block);
            bridge.process_block(frames);
        }
        let auto = bridge
            .level_match_db
            .expect("two A refresh windows give both meters a measurement");

        control.set_ab_side(AbSide::B);
        for block in 50..100 {
            // The programme jumps +12 dB once the operator is in B: the first
            // stepped block is the fade block, the rest are steady B.
            fill_block(
                &mut bridge,
                2,
                frames,
                |frame, channel| {
                    let step = if frame >= 51 * frames { 4.0 } else { 1.0 };
                    tone(frame, channel) * step
                },
                block,
            );
            bridge.process_block(frames);
        }

        assert_eq!(
            bridge.level_match_db,
            Some(auto),
            "the level match moved during steady B: A {} B {:?}",
            bridge.lufs_a.unwrap(),
            bridge.lufs_b
        );
        assert_eq!(
            control.snapshot().level_match_db,
            Some(auto),
            "the published match must be the frozen, comparable one"
        );
    }

    #[test]
    fn multichannel_bypass_is_delay_aligned_and_keeps_the_block_timeline() {
        let frames = 1024usize;
        let (mut bridge, control) = bridge_and_control("5.1");
        accept_format(&mut bridge, "5.1");
        let delay = bridge.bypass_delay;
        assert!(
            delay > 0,
            "the 5.1 NUPOLA renderer must report algorithmic latency"
        );
        assert_eq!(delay, bridge.delay.left.len());
        assert!(
            delay as f64 / 48_000.0 <= 0.015,
            "bypass delay {delay} samples exceeds the 15 ms NUPOLA budget"
        );

        let mut wet_l = Vec::new();
        for block in 0..30 {
            fill_block(&mut bridge, 6, frames, tone, block);
            bridge.process_block(frames);
            if block == 29 {
                wet_l = bridge.out_l[..frames].to_vec();
            }
        }
        assert_eq!(bridge.rendered_blocks, 30);
        let auto = bridge.level_match_db.expect("both meters measured");
        let gain = ipc::db_to_linear(auto);
        println!(
            "bypass: delay {delay} samples ({:.3} ms), auto match {auto:+.3} dB, linear gain {gain:.6}",
            delay as f64 / 48.0
        );

        // A is binaural, B is the dry downmix: prove they are different.
        let dry_l: Vec<f64> = (0..frames)
            .map(|frame| {
                bridge
                    .configured_map
                    .channels
                    .iter()
                    .enumerate()
                    .map(|(channel, mapped)| {
                        let (left_gain, _) = downmix_gains(mapped.speaker);
                        tone(29 * frames + frame, channel) * left_gain
                    })
                    .sum::<f64>()
            })
            .collect();
        let wet_diff = (0..frames)
            .map(|frame| (wet_l[frame] - dry_l[frame]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            wet_diff > 1e-3,
            "A must be the binaural render, not the dry downmix: max difference {wet_diff}"
        );

        control.set_ab_side(AbSide::B);

        // A single FL impulse at a known absolute input frame, after the
        // switch, with silence everywhere else so the delayed peak is exact.
        let impulse_block = 35usize;
        let impulse_offset = 100usize;
        let impulse_input = impulse_block * frames + impulse_offset;
        let mut out = Vec::with_capacity(10 * frames);
        let mut out_right = Vec::with_capacity(10 * frames);
        for block in 30..40 {
            fill_block(
                &mut bridge,
                6,
                frames,
                |frame, channel| {
                    if channel == 0 && frame == impulse_input {
                        1.0
                    } else {
                        0.0
                    }
                },
                block,
            );
            bridge.process_block(frames);
            out.extend_from_slice(&bridge.out_l[..frames]);
            out_right.extend_from_slice(&bridge.out_r[..frames]);
        }

        let expected = impulse_input + delay - 30 * frames;
        let peak = out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap();
        assert_eq!(
            peak.0, expected,
            "B's peak must sit exactly one delay after the input sample"
        );
        assert!(
            (peak.1.abs() - gain).abs() < 1e-12,
            "B's peak must carry the automatic match only: {} vs {gain}",
            peak.1.abs()
        );
        for index in [expected - 1, expected + 1] {
            assert!(
                out[index].abs() < 1e-12,
                "the bypass must not smear the impulse at {index}"
            );
        }
        assert!(
            out_right[expected].abs() < 1e-12,
            "a front-left-only dry impulse has no right-ear path"
        );
        assert_eq!(
            bridge.rendered_blocks, 31,
            "one A->B ramp block, then the renderer is skipped on steady B"
        );
        assert_eq!(bridge.blocks, 40);
        assert_eq!(bridge.input_frames, 40 * frames as u64);

        // Switching back resumes A on the same block timeline.
        control.set_ab_side(AbSide::A);
        fill_block(&mut bridge, 6, frames, |_, _| 0.0, 40);
        bridge.process_block(frames);
        assert_eq!(bridge.blocks, 41);
        assert_eq!(bridge.rendered_blocks, 32, "A resumes the renderer");
        assert_eq!(bridge.input_frames, 41 * frames as u64);
    }

    #[test]
    fn a_hundred_side_flips_keep_the_timeline_and_every_b_tail_is_exact() {
        let frames = 1024usize;
        let (mut bridge, control) = bridge_and_control("5.1");
        accept_format(&mut bridge, "5.1");
        let ramp = bridge.crossfade_samples;
        assert_eq!(ramp, 240, "5 ms at 48 kHz, capped by the quantum");

        for block in 0..30 {
            fill_block(&mut bridge, 6, frames, tone, block);
            bridge.process_block(frames);
        }
        assert!(
            bridge.level_match_db.is_some(),
            "both meters must have measured before the flips"
        );

        let mut block = 30usize;
        let mut b_blocks = 0usize;
        let mut worst = 0.0_f64;
        for flip in 0..100 {
            let side = if flip % 2 == 0 { AbSide::B } else { AbSide::A };
            control.set_ab_side(side);
            // The gain the block will use: the match snapshot plus the trim.
            let gain = ipc::db_to_linear(
                (bridge.level_match_db.unwrap_or(0.0) + control.match_gain_db())
                    .clamp(-ipc::MAX_GAIN_DB, ipc::MAX_GAIN_DB),
            );
            fill_block(&mut bridge, 6, frames, tone, block);
            bridge.process_block(frames);
            if side == AbSide::B {
                b_blocks += 1;
                let (dry_l, dry_r) = dry_block(&bridge, frames, block, bridge.bypass_delay);
                for frame in ramp..frames {
                    worst = worst.max((bridge.out_l[frame] - dry_l[frame] * gain).abs());
                    worst = worst.max((bridge.out_r[frame] - dry_r[frame] * gain).abs());
                }
            }
            block += 1;
            assert_eq!(
                bridge.blocks, block as u64,
                "block counter after flip {flip}"
            );
            assert_eq!(
                bridge.input_frames,
                (block * frames) as u64,
                "input frame counter after flip {flip}"
            );
        }
        println!(
            "100 flips: ramp {ramp} samples, {b_blocks} B blocks, worst post-ramp error {worst:e}"
        );
        assert_eq!(b_blocks, 50);
        assert_eq!(bridge.blocks, 130);
        assert_eq!(bridge.input_frames, 130 * frames as u64);
        assert_eq!(
            bridge.rendered_blocks, 130,
            "the renderer backs A and every ramp block, so all 100 flips render"
        );
        assert_eq!(
            worst, 0.0,
            "every steady-B tail must be bit-identical to dry*gain"
        );
    }

    #[test]
    fn the_crossfade_bounds_the_splice_step_a_hard_switch_would_leave() {
        let frames = 1024usize;

        // Pass 1: run A continuously and find the block boundary where a hard
        // splice would step furthest. The boundary chosen depends only on the
        // deterministic programme signal and the A run, and picking the worst
        // one makes the comparison meaningful rather than phase-lucky.
        let (mut probe, probe_control) = bridge_and_control("5.1");
        accept_format(&mut probe, "5.1");
        let mut probe_previous = 0.0_f64;
        let mut probe_steady = 0.0_f64;
        let mut worst_block = 0usize;
        let mut worst_hard = 0.0_f64;
        for block in 0..48 {
            if block >= 30 {
                let gain = ipc::db_to_linear(
                    (probe.level_match_db.unwrap_or(0.0) + probe_control.match_gain_db())
                        .clamp(-ipc::MAX_GAIN_DB, ipc::MAX_GAIN_DB),
                );
                let (dry_l, _) = dry_block(&probe, frames, block, probe.bypass_delay);
                let hard = (dry_l[0] * gain - probe_previous).abs();
                if hard > worst_hard {
                    worst_hard = hard;
                    worst_block = block;
                }
            }
            fill_block(&mut probe, 6, frames, tone, block);
            probe.process_block(frames);
            if block >= 25 {
                probe_steady =
                    probe_steady.max(max_adjacent_step(&probe.out_l[..frames], probe_previous));
            }
            probe_previous = probe.out_l[frames - 1];
        }
        println!(
            "splice probe: worst boundary block {worst_block}, hard step {worst_hard:.6} \
             ({:.1}x the steady step {probe_steady:.6})",
            worst_hard / probe_steady
        );
        assert!(
            worst_hard > 4.0 * probe_steady,
            "no candidate boundary in 30..48 gives a hard splice over 4x the steady step; \
             worst {worst_hard:.6} vs {probe_steady:.6}"
        );

        // Pass 2: same signal, switch at that boundary, compare the ramp.
        let (mut bridge, control) = bridge_and_control("5.1");
        accept_format(&mut bridge, "5.1");
        let ramp = bridge.crossfade_samples;
        assert_eq!(ramp, 240);
        let mut previous = 0.0_f64;
        let mut steady_step = 0.0_f64;
        for block in 0..worst_block {
            fill_block(&mut bridge, 6, frames, tone, block);
            bridge.process_block(frames);
            if block >= 25 {
                steady_step = steady_step.max(max_adjacent_step(&bridge.out_l[..frames], previous));
            }
            previous = bridge.out_l[frames - 1];
        }
        assert!(
            steady_step > 0.0,
            "the binaural A signal must not be constant"
        );
        let last_a = previous;
        let gain = ipc::db_to_linear(
            (bridge.level_match_db.unwrap_or(0.0) + control.match_gain_db())
                .clamp(-ipc::MAX_GAIN_DB, ipc::MAX_GAIN_DB),
        );
        let (dry_l, _) = dry_block(&bridge, frames, worst_block, bridge.bypass_delay);
        let hard_splice = (dry_l[0] * gain - last_a).abs();

        control.set_ab_side(AbSide::B);
        fill_block(&mut bridge, 6, frames, tone, worst_block);
        bridge.process_block(frames);
        let ramp_first = (bridge.out_l[0] - last_a).abs();
        let ramp_step = max_adjacent_step(&bridge.out_l[..frames], last_a);

        println!(
            "crossfade {ramp}: steady step {steady_step:.6}, ramp first {ramp_first:.6}, \
             ramp max {ramp_step:.6}, hard splice {hard_splice:.6} ({:.1}x steady)",
            hard_splice / steady_step
        );
        assert!(
            ramp_first <= 2.0 * steady_step,
            "the first ramped sample steps {ramp_first:.6}, over twice the steady step {steady_step:.6}"
        );
        assert!(
            ramp_step <= 2.0 * steady_step,
            "a ramped block steps {ramp_step:.6}, over twice the steady step {steady_step:.6}"
        );
        assert!(
            hard_splice > 4.0 * steady_step,
            "the reference hard splice {hard_splice:.6} is not clearly larger than the steady step {steady_step:.6}; the test cannot discriminate"
        );
    }

    #[test]
    fn the_renderer_output_does_not_begin_before_its_reported_latency() {
        let frames = 1024usize;
        let (mut wet, _) = bridge_and_control("5.1");
        accept_format(&mut wet, "5.1");
        let delay = wet.bypass_delay;
        assert!(delay > 0);
        let mut out = Vec::with_capacity(8 * frames);
        for block in 0..8 {
            fill_block(
                &mut wet,
                6,
                frames,
                |frame, channel| {
                    if channel == 0 && frame == 0 { 1.0 } else { 0.0 }
                },
                block,
            );
            wet.process_block(frames);
            out.extend_from_slice(&wet.out_l[..frames]);
        }
        let first = out
            .iter()
            .position(|sample| sample.abs() > 1e-6)
            .expect("a binaural impulse response is not silent");
        println!(
            "A first output at sample {first}, reported engine latency {delay} ({:.3} ms)",
            delay as f64 / 48.0
        );
        assert!(
            first >= delay,
            "A emitted before its reported latency: first {first}, delay {delay}"
        );
    }

    /// P-2 CPU gate (I-14 design §5): per-stage cost of the live chain at
    /// 48 kHz / 1,024 frames. Release-only and ignored by default; run it with
    /// `cargo test --release -p abras-pipewire live_processor_chain_cost --
    /// --ignored --nocapture` and record the printed table with the host.
    ///
    /// Thresholds are percentages of the 21.333 ms block: XTC median ≤ 25 %,
    /// p99 ≤ 50 %; unmask ≤ 10 % / ≤ 25 %; transducer ≤ 5 % / ≤ 10 %; the
    /// whole chain ≤ 80 % / ≤ 100 %. A stage that fails stays offline.
    #[test]
    #[ignore = "release-only CPU budget measurement; run with --release --ignored --nocapture"]
    fn live_processor_chain_cost() {
        use abras_core::transducer::{TransducerMonitor, TransducerProfile};
        use abras_core::unmask::{UnmaskCfg, UnmaskEq};
        use abras_core::xtc::{XtcConfig, XtcProcessor};
        use std::time::{Duration, Instant};

        const FRAMES: usize = 1024;
        const RATE: u32 = 48_000;
        const ITERS: usize = 1_000;
        let block = Duration::from_secs_f64(FRAMES as f64 / f64::from(RATE));

        fn stats(mut samples: Vec<Duration>) -> (Duration, Duration) {
            samples.sort();
            let at = |q: f64| samples[((q * (samples.len() - 1) as f64).round()) as usize];
            (at(0.5), at(0.99))
        }

        // Deterministic programme-like stereo: white noise plus a cheap
        // one-pole low-pass, so the limiter/unmasker see a realistic spectrum.
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let (mut low_l, mut low_r) = (0.0f64, 0.0f64);
        let mut input_l = vec![0.0f64; FRAMES];
        let mut input_r = vec![0.0f64; FRAMES];
        for frame in 0..FRAMES {
            low_l = 0.9 * low_l + 0.1 * next();
            low_r = 0.9 * low_r + 0.1 * next();
            input_l[frame] = (low_l * 0.5 + next() * 0.02) * 0.5;
            input_r[frame] = (low_r * 0.5 + next() * 0.02) * 0.5;
        }

        let mut xtc = XtcProcessor::from_sphere(&XtcConfig::default()).unwrap();
        let mut unmask = UnmaskEq::new(
            UnmaskCfg {
                enable: true,
                ..UnmaskCfg::default()
            },
            RATE,
        );
        let mut transducer =
            TransducerMonitor::new(TransducerProfile::HeadphoneDynamic32, RATE).unwrap();
        let mut limiter = live_limiter(RATE);
        let map = ChannelMap::from_layout(&layout_by_name("stereo").unwrap()).unwrap();
        let mut renderer = Renderer::new(
            RendererMode::Plus,
            PlusCfg::from_profile(PlusProfile::Studio),
            map.mask,
            RATE,
        );

        let mut left = input_l.clone();
        let mut right = input_r.clone();
        let mut out_l = Vec::with_capacity(FRAMES);
        let mut out_r = Vec::with_capacity(FRAMES);

        // Warm every stage once so first-call plan allocation is not measured.
        let mut warm = [None; SLOTS];
        warm[0] = Some(&input_l[..]);
        warm[1] = Some(&input_r[..]);
        renderer.process(&warm, &mut left, &mut right, FRAMES);
        xtc.process_planar(&mut left, &mut right).unwrap();
        out_l.clear();
        out_r.clear();
        unmask.process(&left, &right, &mut out_l, &mut out_r);
        transducer.push(&left, &right);
        limiter.process(&mut [&mut left[..], &mut right[..]]);

        // Renderer alone.
        let mut times = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            left.copy_from_slice(&input_l);
            right.copy_from_slice(&input_r);
            let start = Instant::now();
            renderer.process(&warm, &mut left, &mut right, FRAMES);
            times.push(start.elapsed());
        }
        let (renderer_med, renderer_p99) = stats(times);

        // XTC alone.
        let mut times = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            left.copy_from_slice(&input_l);
            right.copy_from_slice(&input_r);
            let start = Instant::now();
            xtc.process_planar(&mut left, &mut right).unwrap();
            times.push(start.elapsed());
        }
        let (xtc_med, xtc_p99) = stats(times);

        // Unmask alone.
        let mut times = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            out_l.clear();
            out_r.clear();
            let start = Instant::now();
            unmask.process(&input_l, &input_r, &mut out_l, &mut out_r);
            times.push(start.elapsed());
        }
        let (unmask_med, unmask_p99) = stats(times);

        // Transducer alone.
        let mut times = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let start = Instant::now();
            transducer.push(&input_l, &input_r);
            times.push(start.elapsed());
        }
        let (transducer_med, transducer_p99) = stats(times);

        // Limiter alone.
        let mut times = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            left.copy_from_slice(&input_l);
            right.copy_from_slice(&input_r);
            let start = Instant::now();
            limiter.process(&mut [&mut left[..], &mut right[..]]);
            times.push(start.elapsed());
        }
        let (limiter_med, limiter_p99) = stats(times);

        // Whole chain, in the daemon's order.
        let mut times = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            left.copy_from_slice(&input_l);
            right.copy_from_slice(&input_r);
            let start = Instant::now();
            renderer.process(&warm, &mut left, &mut right, FRAMES);
            xtc.process_planar(&mut left, &mut right).unwrap();
            out_l.clear();
            out_r.clear();
            unmask.process(&left, &right, &mut out_l, &mut out_r);
            transducer.push(&out_l[..FRAMES], &out_r[..FRAMES]);
            limiter.process(&mut [&mut left[..], &mut right[..]]);
            times.push(start.elapsed());
        }
        let (all_med, all_p99) = stats(times);

        let pct = |d: Duration| 100.0 * d.as_secs_f64() / block.as_secs_f64();
        println!(
            "live processor chain cost: 1024 frames @ 48000 Hz (block {:.3} ms)",
            block.as_secs_f64() * 1000.0
        );
        for (name, med, p99, med_budget, p99_budget) in [
            ("renderer", renderer_med, renderer_p99, f64::NAN, f64::NAN),
            ("xtc", xtc_med, xtc_p99, 25.0, 50.0),
            ("unmask", unmask_med, unmask_p99, 10.0, 25.0),
            ("transducer", transducer_med, transducer_p99, 5.0, 10.0),
            ("limiter", limiter_med, limiter_p99, f64::NAN, f64::NAN),
            ("all-on", all_med, all_p99, 80.0, 100.0),
        ] {
            println!(
                "  {name:<10} median {:>9.3} ms ({:>5.1} %)  p99 {:>9.3} ms ({:>5.1} %)",
                med.as_secs_f64() * 1000.0,
                pct(med),
                p99.as_secs_f64() * 1000.0,
                pct(p99)
            );
            if med_budget.is_finite() {
                assert!(
                    pct(med) <= med_budget,
                    "{name} median {:.1} % exceeds the {med_budget:.0} % budget",
                    pct(med)
                );
                assert!(
                    pct(p99) <= p99_budget,
                    "{name} p99 {:.1} % exceeds the {p99_budget:.0} % budget",
                    pct(p99)
                );
            }
        }
    }

    // --- I-14 live processors ------------------------------------------------

    /// Build a bridge with a processor set attached, without a relay.
    fn bridge_and_control_with(
        layout: &str,
        processors: Processors,
    ) -> (Bridge, Arc<ControlState>) {
        let map = ChannelMap::from_layout(&layout_by_name(layout).unwrap()).unwrap();
        let cfg = SinkConfig {
            layout_name: layout.to_string(),
            ..SinkConfig::default()
        };
        let renderer = Renderer::new(
            abras_core::plus::RendererMode::Plus,
            PlusCfg::from_profile(PlusProfile::Studio),
            map.mask,
            48_000,
        );
        let control = Arc::new(ControlState::new(DaemonState::default()));
        let bridge =
            Bridge::new(renderer, map, &cfg, control.clone(), None).with_processors(processors);
        (bridge, control)
    }

    fn rms(samples: &[f64]) -> f64 {
        (samples.iter().map(|sample| sample * sample).sum::<f64>() / samples.len() as f64).sqrt()
    }

    /// I-14 §3.1: the canceller lowers contralateral energy on the wet A path,
    /// and steady B is exactly the delayed dry downmix (the canceller is not
    /// called on B). `ABRAS_SABOTAGE_PIPEWIRE_SKIP_XTC=1` removes the
    /// separation and `..._XTC_ON_DRY=1` filters B, so each assertion goes red
    /// on its own leg.
    #[test]
    fn xtc_cancels_crosstalk_on_the_wet_path_and_leaves_the_dry_side_untouched() {
        let frames = 1024usize;
        let cfg = SinkConfig {
            layout_name: "5.1".to_string(),
            xtc: true,
            ..SinkConfig::default()
        };
        let processors = build_processors(&cfg, None).expect("the sphere canceller builds");
        let (mut off, _) = bridge_and_control("5.1");
        let (mut on, control) = bridge_and_control_with("5.1", processors);
        accept_format(&mut off, "5.1");
        accept_format(&mut on, "5.1");

        // Hard-left programme: the right ear hears only the renderer's
        // interaural leakage, and that is what the canceller must lower.
        let hard_left = |frame: usize, channel: usize| {
            if channel == 0 { tone(frame, 0) } else { 0.0 }
        };
        for block in 0..16 {
            fill_block(&mut off, 6, frames, hard_left, block);
            fill_block(&mut on, 6, frames, hard_left, block);
            off.process_block(frames);
            on.process_block(frames);
        }
        let right_off = rms(&off.out_r[..frames]);
        let right_on = rms(&on.out_r[..frames]);
        assert!(right_off > 0.0, "the renderer must produce crosstalk");
        assert!(
            right_on < right_off * 0.9,
            "XTC must lower the contralateral energy: {right_on:.6} vs {right_off:.6}"
        );

        // Steady B: the canceller is wet-only, so B is exactly the delayed
        // dry downmix scaled by the match gain.
        control.set_ab_side(AbSide::B);
        for block in 16usize..48 {
            let gain = ipc::db_to_linear(
                (on.level_match_db.unwrap_or(0.0) + control.match_gain_db())
                    .clamp(-ipc::MAX_GAIN_DB, ipc::MAX_GAIN_DB),
            );
            fill_block(&mut on, 6, frames, tone, block);
            on.process_block(frames);
            if block >= 16 + 2 {
                let (dry_l, dry_r) = dry_block(&on, frames, block, on.bypass_delay);
                assert_eq!(
                    &on.out_l[..frames],
                    &dry_l.iter().map(|sample| sample * gain).collect::<Vec<_>>()[..],
                    "steady B must not carry the canceller (block {block})"
                );
                assert_eq!(
                    &on.out_r[..frames],
                    &dry_r.iter().map(|sample| sample * gain).collect::<Vec<_>>()[..],
                    "steady B must not carry the canceller (block {block})"
                );
            }
        }
    }

    /// I-14 §2.1 with XTC: the dry delay is renderer + XTC; the published
    /// total is renderer + XTC + limiter. `..._SKIP_PROCESSOR_LATENCY=1`
    /// drops XTC from the published total and the second assertion goes red.
    #[test]
    fn xtc_latency_enters_the_dry_delay_and_the_published_total() {
        let map = ChannelMap::from_layout(&layout_by_name("stereo").unwrap()).unwrap();
        let cfg = SinkConfig {
            layout_name: "stereo".to_string(),
            xtc: true,
            ..SinkConfig::default()
        };
        let processors = build_processors(&cfg, None).expect("the sphere canceller builds");
        let xtc_latency = processors.relative_latency();
        assert!(xtc_latency > 0);
        let renderer = Renderer::new(
            abras_core::plus::RendererMode::Plus,
            cfg.plus_cfg(),
            map.mask,
            48_000,
        );
        let base = crate::relay::renderer_latency(&renderer) as usize;
        let limiter_latency = 512u32;
        let selector = Arc::new(
            Selector::new(
                cfg.clone(),
                None,
                None,
                map.mask,
                Arc::new(Mutex::new(renderer)),
                limiter_latency,
            )
            .with_processor_latency(u32::try_from(processors.published_extra()).unwrap()),
        );
        assert_eq!(
            selector.latency_samples() as usize,
            base + xtc_latency + limiter_latency as usize
        );
        let relay = RelayState::new(
            48_000,
            1024,
            selector.latency_samples(),
            Some(selector.clone()),
        );
        let control = Arc::new(ControlState::new(DaemonState::default()));
        let mut bridge = Bridge::new(
            Arc::new(Mutex::new(Renderer::new(
                abras_core::plus::RendererMode::Plus,
                cfg.plus_cfg(),
                map.mask,
                48_000,
            ))),
            map,
            &cfg,
            control.clone(),
            None,
        )
        .with_processors(processors)
        .with_relay(relay.clone(), relay.meters().clone(), None);

        assert_eq!(
            bridge.bypass_delay,
            base + xtc_latency,
            "the dry path carries XTC (pre-crossfade) but not the limiter"
        );
        assert_eq!(bridge.delay.left.len(), base + xtc_latency);
        let state = control.snapshot();
        assert_eq!(
            state.latency_samples,
            base + xtc_latency + limiter_latency as usize,
            "the published total carries XTC and the limiter"
        );
        assert_eq!(state.bypass_delay_samples as usize, base + xtc_latency);

        relay.set_room("anechoic").unwrap();
        bridge.sync_chain_latency();
        let state = control.snapshot();
        assert_eq!(state.latency_samples, base + xtc_latency + 512);
        assert_eq!(state.bypass_delay_samples as usize, base + xtc_latency);
    }

    /// I-14 §3.3: the unmasker produces a measured band gain on a masker +
    /// probe stimulus, and a bridge with no processors is bit-identical to the
    /// same bridge with an empty [`Processors`]. `..._SKIP_UNMASK=1` removes
    /// the stage, so the `max_abs_gain_db` assertion goes red.
    #[test]
    fn unmask_applies_a_measured_band_gain_and_only_when_armed() {
        let frames = 1024usize;
        let cfg = SinkConfig {
            layout_name: "stereo".to_string(),
            unmask: abras_core::unmask::UnmaskCfg {
                enable: true,
                ..abras_core::unmask::UnmaskCfg::default()
            },
            ..SinkConfig::default()
        };
        let processors = build_processors(&cfg, None).expect("the unmasker builds");
        let (mut armed, _) = bridge_and_control_with("stereo", processors);
        let (mut without, _) = bridge_and_control("stereo");
        let (mut empty, _) = bridge_and_control_with("stereo", Processors::default());
        accept_format(&mut armed, "stereo");
        accept_format(&mut without, "stereo");
        accept_format(&mut empty, "stereo");

        let stimulus = |frame: usize, _channel: usize| {
            let t = frame as f64 / 48_000.0;
            (2.0 * std::f64::consts::PI * 1000.0 * t).sin() * 0.6
                + (2.0 * std::f64::consts::PI * 2500.0 * t).sin() * 0.03
        };
        for block in 0..80 {
            fill_block(&mut armed, 2, frames, stimulus, block);
            fill_block(&mut without, 2, frames, stimulus, block);
            fill_block(&mut empty, 2, frames, stimulus, block);
            armed.process_block(frames);
            without.process_block(frames);
            empty.process_block(frames);
            // An empty processor set must be the plain chain, bit for bit.
            assert_eq!(
                &empty.out_l[..frames],
                &without.out_l[..frames],
                "an empty processor set must not touch the chain (block {block})"
            );
            assert_eq!(&empty.out_r[..frames], &without.out_r[..frames]);
        }
        let unmask = armed
            .processors
            .unmask
            .as_ref()
            .expect("the unmasker must be armed");
        let gain = unmask.max_abs_gain_db();
        assert!(
            gain > 0.0,
            "the masker+probe stimulus must produce a correction, got {gain} dB"
        );
        let difference = armed
            .out_l
            .iter()
            .take(frames)
            .zip(without.out_l.iter().take(frames))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            difference > 0.01,
            "the armed chain must differ from bypass, max |diff| {difference}"
        );
    }

    /// I-14 §3.3/P-1: the unmasker sits after the crossfade, so its latency is
    /// published but not part of the dry delay. `..._SKIP_PROCESSOR_LATENCY=1`
    /// drops it from the published total and the assertion goes red.
    #[test]
    fn unmask_latency_is_published_only() {
        let map = ChannelMap::from_layout(&layout_by_name("stereo").unwrap()).unwrap();
        let cfg = SinkConfig {
            layout_name: "stereo".to_string(),
            unmask: abras_core::unmask::UnmaskCfg {
                enable: true,
                ..abras_core::unmask::UnmaskCfg::default()
            },
            ..SinkConfig::default()
        };
        let processors = build_processors(&cfg, None).expect("the unmasker builds");
        let unmask_latency = processors.published_extra();
        assert!(unmask_latency > 0);
        assert_eq!(processors.relative_latency(), 0);
        let renderer = Renderer::new(
            abras_core::plus::RendererMode::Plus,
            cfg.plus_cfg(),
            map.mask,
            48_000,
        );
        let base = crate::relay::renderer_latency(&renderer) as usize;
        let selector = Arc::new(
            Selector::new(
                cfg.clone(),
                None,
                None,
                map.mask,
                Arc::new(Mutex::new(renderer)),
                0,
            )
            .with_processor_latency(u32::try_from(unmask_latency).unwrap()),
        );
        let relay = RelayState::new(48_000, 1024, selector.latency_samples(), Some(selector));
        let control = Arc::new(ControlState::new(DaemonState::default()));
        let bridge = Bridge::new(
            Arc::new(Mutex::new(Renderer::new(
                abras_core::plus::RendererMode::Plus,
                cfg.plus_cfg(),
                map.mask,
                48_000,
            ))),
            map,
            &cfg,
            control.clone(),
            None,
        )
        .with_processors(processors)
        .with_relay(relay.clone(), relay.meters().clone(), None);

        assert_eq!(
            bridge.bypass_delay, base,
            "a post-crossfade stage must not delay the dry path"
        );
        let state = control.snapshot();
        assert_eq!(
            state.latency_samples,
            base + unmask_latency,
            "the published total carries the unmasker"
        );
        assert_eq!(state.bypass_delay_samples as usize, base);
    }

    /// The live mastering tail is the file render's tail: VBE, then Retinex,
    /// then the limiter. `pipeline.rs` builds and applies the same two
    /// processors in that order; this test drives identical blocks through the
    /// daemon bridge and through a fresh pair of the same processors applied
    /// to the stages-off bridge output, and requires bit identity on every
    /// sample. A stages-off plan must be the plain chain, also bit for bit.
    ///
    /// `ABRAS_SABOTAGE_LIVE_STAGE_DROP=1` skips the VBE stage, so the armed
    /// bridge stops matching the reference and the residual assertion reds.
    #[test]
    fn live_vbe_retinex_tail_matches_the_file_render_order_bit_for_bit() {
        let frames = 1024usize;
        let blocks = 48usize;
        let plan = LiveProcessingPlan {
            vbe: Some(abras_core::vbe::VbeCfg {
                enable: true,
                amount: 1.0,
                original_bass: 0.0,
                ..abras_core::vbe::VbeCfg::default()
            }),
            retinex: Some(abras_core::retinex::RetinexCfg {
                enable: true,
                intensity: 1.0,
                ..abras_core::retinex::RetinexCfg::default()
            }),
        };
        let (mut armed, _) =
            bridge_and_control_with("stereo", Processors::from_plan(plan, 48_000).unwrap());
        let (mut without, _) = bridge_and_control("stereo");
        let (mut empty, _) = bridge_and_control_with(
            "stereo",
            Processors::from_plan(LiveProcessingPlan::default(), 48_000).unwrap(),
        );
        accept_format(&mut armed, "stereo");
        accept_format(&mut without, "stereo");
        accept_format(&mut empty, "stereo");
        assert!(
            armed.processors.vbe.is_some() && armed.processors.retinex.is_some(),
            "the plan must arm both tail stages, or the parity check is vacuous"
        );

        // A signal both stages act on: a 60 Hz fundamental for VBE and a
        // 1 kHz, 20 Hz-amplitude-modulated tone for Retinex.
        let stimulus = |frame: usize, _channel: usize| {
            let t = frame as f64 / 48_000.0;
            0.1 * (2.0 * std::f64::consts::PI * 60.0 * t).sin()
                + 0.2
                    * (2.0 * std::f64::consts::PI * 1_000.0 * t).sin()
                    * (1.0 - 0.5 * (2.0 * std::f64::consts::PI * 20.0 * t).cos())
        };

        let mut reference = Processors::from_plan(plan, 48_000).unwrap();
        let mut off_residual = 0.0f64;
        let mut armed_residual = 0.0f64;
        for block in 0..blocks {
            fill_block(&mut armed, 2, frames, stimulus, block);
            fill_block(&mut without, 2, frames, stimulus, block);
            fill_block(&mut empty, 2, frames, stimulus, block);
            armed.process_block(frames);
            without.process_block(frames);
            empty.process_block(frames);
            for frame in 0..frames {
                off_residual = off_residual
                    .max((empty.out_l[frame] - without.out_l[frame]).abs())
                    .max((empty.out_r[frame] - without.out_r[frame]).abs());
            }
            // The file render's order, on the stages-off bridge output: VBE,
            // then Retinex.
            let mut left = without.out_l[..frames].to_vec();
            let mut right = without.out_r[..frames].to_vec();
            if let Some(vbe) = reference.vbe.as_mut() {
                vbe.process(&mut left, &mut right);
            }
            if let Some(retinex) = reference.retinex.as_mut() {
                retinex.process(&mut left, &mut right);
            }
            for frame in 0..frames {
                armed_residual = armed_residual
                    .max((armed.out_l[frame] - left[frame]).abs())
                    .max((armed.out_r[frame] - right[frame]).abs());
            }
        }
        println!(
            "live tail parity: stages-off residual {off_residual:e}; armed vs file-order \
             residual {armed_residual:e} ({blocks} blocks x {frames} frames)"
        );
        assert_eq!(
            off_residual, 0.0,
            "a stages-off plan must not touch the chain"
        );
        assert_eq!(
            armed_residual, 0.0,
            "the live tail must be the file render's stages, in its order"
        );
    }

    /// End to end: with the live mastering stages off, the daemon chain's
    /// samples are the file render's samples, bit for bit at the file
    /// encoder's width. The file render writes `pcm_f32le`, so the live f64
    /// output is compared as f32; the file run disables its true-peak limiter
    /// because the capture-only test bridge has none (with it on, its
    /// lookahead would delay the file against the live block output).
    ///
    /// ffmpeg is required; `ABRAS_REQUIRE_FFMPEG_TESTS=1` turns a missing
    /// toolchain into a failure instead of a skip, matching the core render
    /// tests. In this crate the test is the first live/file parity check.
    #[test]
    fn live_stages_off_is_the_file_render_bit_for_bit() {
        let tools = abras_core::probe::Tools::discover();
        if !tools.is_usable() {
            if matches!(
                std::env::var("ABRAS_REQUIRE_FFMPEG_TESTS").as_deref(),
                Ok("1") | Ok("true")
            ) {
                panic!(
                    "ffmpeg is required but Tools::discover found none ({})",
                    tools.describe()
                );
            }
            eprintln!(
                "skipping: no ffmpeg on PATH ({}); set ABRAS_REQUIRE_FFMPEG_TESTS=1 to make this a failure",
                tools.describe()
            );
            return;
        }
        let caps = abras_core::probe::probe_caps(&tools);
        let frames = 1024usize;
        let blocks = 24usize; // 24_576 samples = 0.512 s at 48 kHz
        let rate = 48_000u32;
        let n = frames * blocks;
        let stimulus = |frame: usize, _channel: usize| {
            let t = frame as f64 / f64::from(rate);
            (0.2 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                + 0.1 * (2.0 * std::f64::consts::PI * 60.0 * t).sin()) as f32
        };

        let dir =
            std::env::temp_dir().join(format!("abras-live-file-parity-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("in.wav");
        let mut pcm = Vec::with_capacity(n * 2 * 4);
        for frame in 0..n {
            let v = stimulus(frame, 0);
            pcm.extend_from_slice(&v.to_le_bytes());
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        let mut wr = abras_core::wav::WavWriter::create(&src, rate, 2, 32, true, None).unwrap();
        wr.write(&pcm).unwrap();
        wr.finish().unwrap();

        let mut cfg = abras_core::stages::RenderCfg::with_defaults();
        cfg.out.format = abras_core::stages::OutFormat::Wav;
        cfg.out.depth = abras_core::pcm::BitDepth::F32;
        cfg.limiter.enable = false;
        let opts = abras_core::pipeline::RenderOpts::new(&tools, &caps);
        let rendered = dir.join("rendered.wav");
        abras_core::pipeline::render_file(&src, &rendered, &cfg, &opts).unwrap();

        // The encoder writes `pcm_f32le` stereo; read the data chunk directly
        // (ffmpeg may place LIST/fact chunks around it).
        let bytes = std::fs::read(&rendered).unwrap();
        assert!(bytes.starts_with(b"RIFF"));
        let mut pos = 12usize;
        let mut file: Vec<(f32, f32)> = Vec::new();
        while pos + 8 <= bytes.len() {
            let id = &bytes[pos..pos + 4];
            let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body = pos + 8;
            if id == &b"data"[..] {
                let end = (body + size).min(bytes.len());
                for chunk in bytes[body..end].as_chunks::<8>().0 {
                    file.push((
                        f32::from_le_bytes(chunk[0..4].try_into().unwrap()),
                        f32::from_le_bytes(chunk[4..8].try_into().unwrap()),
                    ));
                }
                break;
            }
            pos = body + size + (size & 1);
        }
        assert!(file.len() >= n, "the file render came back short");

        let (mut live, _) = bridge_and_control("stereo");
        accept_format(&mut live, "stereo");
        let mut live_l = Vec::with_capacity(n);
        let mut live_r = Vec::with_capacity(n);
        for block in 0..blocks {
            fill_block(
                &mut live,
                2,
                frames,
                |frame, channel| f64::from(stimulus(frame, channel)),
                block,
            );
            live.process_block(frames);
            live_l.extend_from_slice(&live.out_l[..frames]);
            live_r.extend_from_slice(&live.out_r[..frames]);
        }
        let mut residual = 0.0f32;
        for frame in 0..n {
            residual = residual
                .max((live_l[frame] as f32 - file[frame].0).abs())
                .max((live_r[frame] as f32 - file[frame].1).abs());
        }
        println!(
            "live/file parity: {blocks} blocks x {frames} frames, stages off, residual {residual:e}"
        );
        assert_eq!(
            residual, 0.0,
            "the stages-off live chain must write the file render's samples"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The live Retinex stage reproduces the file render's measured spectral
    /// signature. The file test
    /// `retinex_stage_off_is_bit_exact_and_on_changes_the_spectrum` prints
    /// sideband/carrier -12.04 dB off and -9.43 dB on (a 2.61 dB change,
    /// 2026-12-04, 48 kHz, 1 kHz carrier, 20 Hz modulation, intensity 1.0);
    /// this test drives the same stimulus through the live bridge and requires
    /// the same change within 0.5 dB.
    ///
    /// `ABRAS_SABOTAGE_LIVE_STAGE_DROP=1` skips the Retinex stage when VBE is
    /// not armed, so the ratio stays at the off value and the change
    /// assertion reds.
    #[test]
    fn live_retinex_raises_the_sidebands_like_the_file_render() {
        let frames = 1024usize;
        let blocks = 72usize; // 1.536 s at 48 kHz
        let rate = 48_000.0;
        let retinex_on = LiveProcessingPlan {
            vbe: None,
            retinex: Some(abras_core::retinex::RetinexCfg {
                enable: true,
                intensity: 1.0,
                ..abras_core::retinex::RetinexCfg::default()
            }),
        };
        let (mut off, _) = bridge_and_control_with(
            "stereo",
            Processors::from_plan(LiveProcessingPlan::default(), 48_000).unwrap(),
        );
        let (mut on, _) =
            bridge_and_control_with("stereo", Processors::from_plan(retinex_on, 48_000).unwrap());
        accept_format(&mut off, "stereo");
        accept_format(&mut on, "stereo");
        assert!(on.processors.retinex.is_some());

        // The file test's stimulus: 1 kHz carrier, 20 Hz full modulation.
        let stimulus = |frame: usize, _channel: usize| {
            let t = frame as f64 / rate;
            let env = 1.0 - 0.5 * (2.0 * std::f64::consts::PI * 20.0 * t).cos();
            0.2 * env * (2.0 * std::f64::consts::PI * 1_000.0 * t).sin()
        };
        let mut off_left = Vec::with_capacity(blocks * frames);
        let mut on_left = Vec::with_capacity(blocks * frames);
        for block in 0..blocks {
            fill_block(&mut off, 2, frames, stimulus, block);
            fill_block(&mut on, 2, frames, stimulus, block);
            off.process_block(frames);
            on.process_block(frames);
            off_left.extend_from_slice(&off.out_l[..frames]);
            on_left.extend_from_slice(&on.out_l[..frames]);
        }

        // Single-bin DFT over 0.5..1.4 s, exactly the file test's metric.
        let measure = |samples: &[f64], hz: f64| -> f64 {
            let a = (0.5 * rate) as usize;
            let b = (1.4 * rate) as usize;
            let mut re = 0.0;
            let mut im = 0.0;
            for (i, v) in samples[a..b].iter().enumerate() {
                let t = i as f64 / rate;
                let w = 2.0 * std::f64::consts::PI * hz * t;
                re += v * w.cos();
                im -= v * w.sin();
            }
            let m = (re * re + im * im).sqrt() * 2.0 / (b - a) as f64;
            20.0 * m.max(1e-12).log10()
        };
        let side_ratio = |samples: &[f64]| -> f64 {
            let carrier = measure(samples, 1_000.0);
            let lower = measure(samples, 980.0);
            let upper = measure(samples, 1_020.0);
            let side = 10.0 * ((10f64.powf(lower / 10.0) + 10f64.powf(upper / 10.0)) / 2.0).log10();
            side - carrier
        };
        let ratio_off = side_ratio(&off_left);
        let ratio_on = side_ratio(&on_left);
        let delta = ratio_on - ratio_off;
        println!(
            "live retinex: sideband/carrier off {ratio_off:.2} dB on {ratio_on:.2} dB \
             (change {delta:.2} dB; file render -12.04 -> -9.43, change 2.61 dB)"
        );
        assert!(
            delta > 1.0,
            "live Retinex must raise the sidebands: off {ratio_off:.2} dB, on {ratio_on:.2} dB"
        );
        assert!(
            (delta - 2.61).abs() <= 0.5,
            "the live change must match the file render's 2.61 dB within 0.5 dB, got {delta:.2} dB"
        );
        assert!(
            (ratio_off + 12.04).abs() <= 0.1 && (ratio_on + 9.43).abs() <= 0.1,
            "the live ratios must be the file render's printed values: off {ratio_off:.2} dB \
             (file -12.04), on {ratio_on:.2} dB (file -9.43)"
        );
    }

    /// I-14 §3.4: the transducer monitor observes the post-limiter output and
    /// never changes a sample; after one refresh cadence the state carries the
    /// assessment. `..._TRANSDUCER_MUTATE=1` breaks the bit identity and
    /// `..._TRANSDUCER_SKIP_PUSH=1` leaves the state `None`; each leg is red.
    #[test]
    fn transducer_monitor_is_observe_only() {
        let frames = 1024usize;
        let cfg = SinkConfig {
            layout_name: "stereo".to_string(),
            transducer: abras_core::transducer::TransducerProfile::HeadphoneDynamic32,
            ..SinkConfig::default()
        };
        let processors = build_processors(&cfg, None).expect("the monitor builds");
        assert!(processors.transducer.is_some());
        let (mut observed, control) = bridge_and_control_with("stereo", processors);
        let (mut plain, _) = bridge_and_control("stereo");
        accept_format(&mut observed, "stereo");
        accept_format(&mut plain, "stereo");

        for block in 0..30 {
            fill_block(&mut observed, 2, frames, tone, block);
            fill_block(&mut plain, 2, frames, tone, block);
            observed.process_block(frames);
            plain.process_block(frames);
            assert_eq!(
                &observed.out_l[..frames],
                &plain.out_l[..frames],
                "the monitor must not touch a sample (block {block})"
            );
            assert_eq!(&observed.out_r[..frames], &plain.out_r[..frames]);
        }
        let state = control.snapshot();
        let assessment = state
            .transducer
            .as_ref()
            .expect("after 25 blocks the assessment must be published");
        assert!(
            assessment.profile.contains("headphone"),
            "the assessment must name the profile: {assessment:?}"
        );
        for value in [
            assessment.peak_excursion_mm,
            assessment.peak_excursion_pct_xmax,
            assessment.thermal_rise_c,
            assessment.peak_power_w,
            assessment.min_bl_ratio,
            assessment.est_thd_pct,
        ] {
            assert!(
                value.is_finite(),
                "assessment field must be finite: {value}"
            );
        }
        assert!(
            !assessment.excursion_headroom_db.is_nan(),
            "excursion headroom must not be NaN"
        );
    }

    /// K4: the tracked pose drain — the pump poll, the repeated-pose freshness
    /// refresh, the counter/telemetry publish gate — never touches the heap
    /// while a non-zero pose is resident. This is the tracked half of the
    /// callback that `run.rs` owns; the end-to-end tracked gate additionally
    /// waits on K2 (plus.rs per-hop refs), so it is the ignored test above.
    #[test]
    fn tracked_pose_drain_and_publish_never_allocate() {
        assert_counting_allocator_is_live();
        let stale_ns = u64::MAX / 4;
        let control = Arc::new(ControlState::new(DaemonState::default()));
        let mut bridge = Bridge::new(
            tracked_renderer(stale_ns),
            stereo_map(),
            &stereo_cfg(),
            control.clone(),
            None,
        );
        control
            .set_pose(PoseState {
                yaw_deg: 33.0,
                ..PoseState::default()
            })
            .expect("stage the IPC pose");
        run_until_applied(
            &mut bridge,
            &control,
            |state| state.pose.yaw_deg.abs() > 20.0,
            "the IPC pose",
        );
        let allocations = measure_allocations(1_000, || bridge.drain_pose());
        println!("tracked pose-drain allocations over 1,000 blocks: {allocations}");
        assert_eq!(
            allocations, 0,
            "the tracked pose drain and telemetry publish must not allocate \
             ({allocations} over 1,000 blocks)"
        );
    }

    /// The bundle's install step writes the BRIR with the core WAV writer; the
    /// daemon's reader must see exactly those samples back.
    #[test]
    fn a_bundle_room_brir_round_trips_through_the_daemon_reader() {
        let dir = std::env::temp_dir().join(format!(
            "abras_pipewire_brir_read_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("brir.wav");
        let interleaved = [0.5f32, -0.5, 0.25, -0.25, 0.0, 0.125];
        abras_core::wav::write_f32_fact(&path, 48_000, 2, &interleaved).unwrap();
        let brir = read_room_brir(&path).expect("the writer's own WAV must decode");
        assert_eq!(brir.sample_rate, 48_000);
        assert_eq!(brir.left, vec![0.5, 0.25, 0.0]);
        assert_eq!(brir.right, vec![-0.5, -0.25, 0.125]);

        // A mono asset is refused, naming the shape.
        let mono = dir.join("mono.wav");
        abras_core::wav::write_f32_fact(&mono, 48_000, 1, &[0.1f32; 4]).unwrap();
        let error = read_room_brir(&mono).expect_err("a mono BRIR must be refused");
        assert!(
            error.contains("2-channel") && error.contains("got 1"),
            "{error}"
        );

        // A sample-rate mismatch is a startup refusal, not a resample.
        let cfg = SinkConfig {
            sample_rate: 96_000,
            ..SinkConfig::default()
        };
        let error = match build_baked_room_renderer(&cfg, &path) {
            Ok(_) => panic!("rate mismatch must refuse"),
            Err(error) => error,
        };
        let detail = error.to_string();
        assert!(
            detail.contains("written at 48000 Hz") && detail.contains("sink runs at 96000 Hz"),
            "{detail}"
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_baked_brir_bank_carries_the_front_pair_and_zeroes_the_rest() {
        let brir = RoomBrir {
            sample_rate: 48_000,
            left: vec![0.1, 0.2, 0.3],
            right: vec![-0.1, -0.2, -0.3],
        };
        let bank = brir_kernel_bank(&PlusCfg::default(), 48_000, &brir);
        assert_eq!(bank.ir_l.len(), SLOTS);
        assert_eq!(bank.ir_r.len(), SLOTS);
        assert_eq!(bank.ir_l[0], vec![0.1, 0.2, 0.3]);
        assert_eq!(bank.ir_r[1], vec![-0.1, -0.2, -0.3]);
        // The cross terms are not in the asset, and no other slot is fed.
        assert!(bank.ir_l[1].iter().all(|v| *v == 0.0));
        assert!(bank.ir_r[0].iter().all(|v| *v == 0.0));
        for ch in 2..SLOTS {
            assert!(bank.ir_l[ch].iter().all(|v| *v == 0.0), "slot {ch}");
            assert!(bank.ir_r[ch].iter().all(|v| *v == 0.0), "slot {ch}");
        }
        assert_eq!(
            bank.pre_delay_samples,
            (abras_core::plus::PRE_DELAY_S * 48_000.0).round().max(1.0) as usize
        );
        assert!(bank.room_decoder.is_none());
        assert_eq!(bank.sample_rate, 48_000);
    }

    /// The mask sentinel is load-bearing: a stereo mask alone selects the
    /// core's pass-through, while the baked renderer must convolve the front
    /// pair with the BRIR.
    #[test]
    fn a_baked_room_renderer_convolves_a_stereo_stream() {
        let dir = std::env::temp_dir().join(format!(
            "abras_pipewire_brir_convolve_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("brir.wav");
        let frames = 64usize;
        let mut left = vec![0.0f32; frames];
        let mut right = vec![0.0f32; frames];
        left[0] = 0.5;
        left[5] = 0.25;
        right[0] = -0.5;
        right[7] = -0.25;
        let mut interleaved = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            interleaved.push(left[i]);
            interleaved.push(right[i]);
        }
        abras_core::wav::write_f32_fact(&path, 48_000, 2, &interleaved).unwrap();

        let cfg = SinkConfig::default();
        let mut renderer =
            build_baked_room_renderer(&cfg, &path).expect("the baked renderer builds");
        let in_l = {
            let mut v = vec![0.0f64; 256];
            v[0] = 1.0;
            v
        };
        let in_r = in_l.clone();
        let mut inputs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        inputs[0] = Some(&in_l);
        inputs[1] = Some(&in_r);
        let mut out_l = vec![0.0f64; 256];
        let mut out_r = vec![0.0f64; 256];
        renderer.process(&inputs, &mut out_l, &mut out_r, 256);

        // The IR taps, not the dry input: a pass-through would put 1.0 at
        // sample 0 and zeros after.
        for (index, expected) in [(0usize, 0.5), (5, 0.25)] {
            assert!(
                (out_l[index] - expected).abs() < 1e-12,
                "left tap {index}: got {} expected {expected}",
                out_l[index]
            );
        }
        for (index, expected) in [(0usize, -0.5), (7, -0.25)] {
            assert!(
                (out_r[index] - expected).abs() < 1e-12,
                "right tap {index}: got {} expected {expected}",
                out_r[index]
            );
        }
        // No cross terms: the left output at the right-only tap is silent.
        assert!(out_l[7].abs() < 1e-12, "left leaked tap 7: {}", out_l[7]);
        assert!(out_r[5].abs() < 1e-12, "right leaked tap 5: {}", out_r[5]);
        // The engine reports the pre-delay, as every other bank does.
        assert_eq!(
            renderer.latency_samples(),
            (abras_core::plus::PRE_DELAY_S * 48_000.0).round().max(1.0) as usize
        );

        let _ = std::fs::remove_dir_all(dir);
    }
}
