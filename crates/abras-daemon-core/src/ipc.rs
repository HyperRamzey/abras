//! Versioned local control channel between `abras-gui` and the daemon.
//!
//! # Transport
//!
//! One local stream connection per client, newline-delimited JSON (UTF-8),
//! at most [`MAX_LINE_BYTES`] bytes per line. [`default_socket_path`] is the
//! single resolver both sides use. On Unix the daemon binds a Unix domain
//! stream socket at `$PIPEWIRE_RUNTIME_DIR/abras-pipewire.sock`, falling back
//! to `$XDG_RUNTIME_DIR`; a socket another process is already accepting on is
//! never replaced, and [`IpcServer::start`] reports
//! [`IpcError::AlreadyRunning`].
//!
//! On Windows the same protocol runs over a named pipe created with explicit
//! security: remote clients are refused (`accept_remote(false)` →
//! `PIPE_REJECT_REMOTE_CLIENTS`), and a protected DACL grants full access only
//! to LocalSystem (`SY`) and the pipe's owner (`OW`, the creating user), so a
//! second local account is denied at connect. The default name is the relay
//! client's `\\.\pipe\abras-relay-<user>-<instance>` (override with
//! `ABRAS_RELAY_PIPE`). Windows owns a pipe name in the kernel, so there is no
//! socket file and no bind lock: the first instance is created with
//! `FILE_FLAG_FIRST_PIPE_INSTANCE`, which fails instead of joining a listener
//! another process already owns.
//!
//! # Message set, protocol version [`PROTOCOL_VERSION`]
//!
//! Every request is one line: `{"v":1,"id":<u64>,"cmd":"…",…}`. `id` is
//! optional and echoed on the reply so a client can match them.
//!
//! | `cmd`                | fields                                             | effect |
//! |----------------------|----------------------------------------------------|--------|
//! | `state`              | —                                                  | reply with the full [`DaemonState`] |
//! | `recenter`           | —                                                  | make the current filtered tracker orientation the forward reference |
//! | `set_ab_side`        | `"side":"a"\|"b"`                                  | A = binaural render; B = dry, delayed, level-matched bypass |
//! | `set_match_gain_db`  | `"db":<number>`, finite and \|db\| ≤ 60             | manual trim added to B's automatic match |
//! | `set_tracking`       | `"enabled":bool`, `"addr":string`, `"stale_ms":<10..=5000>` | enable/disable the startup-bound OpenTrack pump (the endpoint itself is fixed at startup) |
//! | `set_pose`           | `x_cm,y_cm,z_cm,yaw_deg,pitch_deg,roll_deg` numbers | listener pose from `abras_core::tracking`; refused while tracking is enabled |
//! | `set_xtc`            | `span_deg,dist_m,reg_beta,bass_hz` numbers (all required) | stage a live canceller rebuild for the next block; refused while a relay session is open or when the modeling delay would move |
//! | `subscribe`          | `"hz":<1..=60>` (default 20)                       | push a telemetry event at that rate |
//! | `unsubscribe`        | —                                                  | stop telemetry on this connection |
//! | `shutdown`           | —                                                  | reply with the snapshot, then exit 0 cleanly |
//!
//! Replies: `{"v":1,"id":…,"ok":true,"state":{…}}` or
//! `{"v":1,"id":…,"ok":false,"error":"…"}`. Telemetry pushes are
//! `{"v":1,"event":"telemetry","state":{…}}`.
//!
//! A request with any other `v` is refused with an error naming both versions;
//! it is never interpreted as version 1.
//!
//! # Playback data plane
//!
//! Audio never rides the newline-JSON control plane. A second listener at
//! [`pcm_socket_path`] (the control endpoint's name with `.pcm` inserted
//! before `.sock`; a Unix stream socket on Unix, the sibling pipe name on
//! Windows) accepts one PCM session at a time:
//!
//! ```text
//! client -> daemon  {"v":1,"cmd":"pcm_open","rate":48000,"channels":2,"format":"f32le"}\n
//! daemon -> client  {"v":1,"ok":true,"pcm":{"rate":48000,"channels":2,
//!                    "format":"f32le","max_payload_bytes":65536,
//!                    "queue_frames":8192}}\n
//! then binary frames, each a 28-byte little-endian header and its payload:
//!
//! offset size field
//! 0      4    magic "ABR1"
//! 4      1    kind: 0 = audio, 1 = flush (pause/seek)
//! 5      1    flags, must be 0
//! 6      2    reserved, must be 0
//! 8      4    sample_rate, must equal the daemon's fixed rate
//! 12     4    frame_count (0 for flush)
//! 16     4    payload_bytes = frame_count * 2 channels * 4 bytes
//! 20     8    position: timeline frame of the first audio sample, or the
//!             new timeline base for a flush
//! 28     …    interleaved f32le payload (L, R, L, R, …)
//! ```
//!
//! The daemon pulls [`PcmFeed`] on the target sink's clock: a short pull is
//! silence and is counted, and a full queue stops the socket reader so
//! backpressure reaches the sender instead of the daemon growing a buffer. A
//! flush drops every queued frame and re-bases the timeline, which is how
//! pause and seek cut audio that is already buffered. While a session has
//! delivered audio (`PcmFeed::is_active`), the sink's PipeWire capture path is
//! ignored: one source owns the renderer at a time.
//!
//! # What the controls actually do
//!
//! B is a real bypass: the input is downmixed to stereo by a fixed BS.775
//! table, the renderer is not called, and the dry signal is delayed by
//! `bypass_delay_samples` so it shares A's sample timeline. Its gain is the
//! automatic `LUFS(A) - LUFS(dry B)` match plus the manual
//! `set_match_gain_db` trim, refreshed every 25 blocks (~0.533 s at 48 kHz /
//! 1024). `level_match_db` stays null until both loudness meters have a real
//! integrated value, so the GUI never shows a fabricated match.
//!
//! Every side change in either direction ramps wet/dry over
//! `crossfade_samples` samples (5 ms at 48 kHz, capped by the quantum); the
//! renderer still runs during a fade and is skipped only once B is fully
//! selected.
//!
//! `set_pose` stages the pose in a one-slot mailbox; the render block drains it
//! on the next block and applies it through `Renderer::set_pose`. `state.pose`
//! is therefore what is actually rendering, not the last request. While
//! OpenTrack tracking is enabled the mailbox is closed: the tracker owns the
//! pose, and an IPC writer would fight it block by block.

use crate::config::DEFAULT_TRACKING_STALE_MS;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Write};
#[cfg(unix)]
use std::os::unix::ffi::{OsStrExt, OsStringExt};
#[cfg(unix)]
use std::os::unix::fs::FileTypeExt;
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, PermissionsExt};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
#[cfg(any(test, feature = "test-support"))]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, TryLockError};
use std::thread;
use std::time::{Duration, Instant};

use abras_core::meter::LimiterDisplay;
use abras_core::tracking::{OPENTRACK_DEFAULT_ADDR, Pose, StaleStage, TrackingTransport};
use abras_relay_protocol::frame::{FrameHeader, FrameKind};
use abras_relay_protocol::wire::{self as relay_wire, PpmBanks};
use abras_relay_protocol::{
    METER_DEFAULT_HZ, METER_MAX_HZ, RELAY_IDLE_TIMEOUT, STATS_DEFAULT_HZ, STATS_MAX_HZ,
};

use crate::relay::{MeterWatch, RelayState};

/// Wire version this build speaks.
pub const PROTOCOL_VERSION: u64 = 1;

/// Longest accepted request line. Longer lines are refused, not buffered.
pub const MAX_LINE_BYTES: usize = 8 * 1024;

/// Socket file name inside the runtime directory.
pub const DEFAULT_SOCKET_FILE: &str = "abras-pipewire.sock";

/// Telemetry rate used when `subscribe` omits `hz`.
pub const DEFAULT_PUSH_HZ: u32 = 20;

/// Highest telemetry rate a client may request.
pub const MAX_PUSH_HZ: u32 = 60;

/// Largest accepted match gain magnitude, dB.
pub const MAX_GAIN_DB: f64 = 60.0;
/// Largest live output trim. Tighter than the A/B match trim on purpose: this
/// one multiplies the final programme after the limiter, so an extreme value
/// is a monitoring mistake, not a measurement.
pub const MAX_OUTPUT_GAIN_DB: f64 = 24.0;

/// Most client connections one socket serves at once. The accept loop answers
/// past this bound with an error line and closes, rather than spawning an
/// unbounded thread per connection.
pub const MAX_CLIENT_CONNECTIONS: usize = 32;

/// A control connection that has sent no request and holds no telemetry
/// subscription for this long is closed, so an idle client cannot pin a
/// handler thread forever.
pub const CLIENT_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// A PCM client must send its opening line within this window.
pub const PCM_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// A PCM session that delivers no complete frame for this long is closed.
pub const PCM_STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(10);

/// Test-only perturbation switch by name: `ABRAS_SABOTAGE_PIPEWIRE_<NAME>=1`
/// restores one pre-audit behavior so the named unit test goes red. Production
/// builds compile the read out, and only an explicit `1`/`true` enables it, so
/// a gate exporting every flag as `0` cannot perturb the daemon. Each switch is
/// consulted by exactly one test, so it is read per call rather than cached;
/// unlike a per-process cache this also lets one test binary exercise several
/// legs in sequence.
#[cfg(test)]
fn sabotage(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1") | Some("true")
    )
}

#[cfg(not(test))]
fn sabotage(_name: &str) -> bool {
    false
}

/// Pose values beyond this magnitude (cm or degrees) are refused.
const MAX_POSE_MAGNITUDE: f64 = 1.0e6;

/// Resolve the control endpoint both sides use.
///
/// On Unix, `None` when neither runtime directory variable is set; callers
/// must report that rather than guess a path in a shared directory.
///
/// On Windows, `ABRAS_RELAY_PIPE` names the control pipe verbatim; otherwise
/// the relay client's per-user default
/// (`\\.\pipe\abras-relay-<user>-<instance>`, instance from
/// `ABRAS_RELAY_INSTANCE`, default `default`) is returned. `None` only when
/// `USERNAME` is unset and no override was given.
#[cfg(unix)]
pub fn default_socket_path() -> Option<PathBuf> {
    let pipewire = std::env::var_os("PIPEWIRE_RUNTIME_DIR");
    let xdg = std::env::var_os("XDG_RUNTIME_DIR");
    default_socket_path_from(pipewire.as_deref(), xdg.as_deref())
}

/// The Unix resolver as a pure function: `PIPEWIRE_RUNTIME_DIR` wins over
/// `XDG_RUNTIME_DIR`, exactly as [`default_socket_path`] reads them. The unit
/// test uses this directly, so it never mutates the process environment —
/// `std::env::set_var` is unsafe since edition 2024 and this crate forbids
/// unsafe code.
#[cfg(unix)]
fn default_socket_path_from(
    pipewire: Option<&std::ffi::OsStr>,
    xdg: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    pipewire
        .or(xdg)
        .map(|dir| PathBuf::from(dir).join(DEFAULT_SOCKET_FILE))
}

/// Windows counterpart of [`default_socket_path`]: a `\\.\pipe\` path.
#[cfg(windows)]
pub fn default_socket_path() -> Option<PathBuf> {
    if let Some(name) = std::env::var_os("ABRAS_RELAY_PIPE") {
        return Some(PathBuf::from(name));
    }
    let user = std::env::var("USERNAME").ok()?;
    let instance = std::env::var("ABRAS_RELAY_INSTANCE").unwrap_or_else(|_| "default".to_string());
    Some(PathBuf::from(
        abras_relay_protocol::transport::default_pipe_name(&user, &instance),
    ))
}

/// Which side of the level-matched comparison is live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbSide {
    A,
    B,
}

impl AbSide {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::A => "a",
            Self::B => "b",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::A => "A (processed)",
            Self::B => "B (match gain)",
        }
    }

    /// Atomic code for the render callback's lock-free read.
    fn code(self) -> u8 {
        match self {
            Self::A => 0,
            Self::B => 1,
        }
    }

    fn from_code(code: u8) -> Self {
        if code == 1 { Self::B } else { Self::A }
    }

    fn parse(value: &str) -> Option<Self> {
        match value {
            "a" => Some(Self::A),
            "b" => Some(Self::B),
            _ => None,
        }
    }
}

/// The six OpenTrack fields as they cross the wire. Same units and order as
/// [`abras_core::tracking::Pose`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoseState {
    pub x_cm: f64,
    pub y_cm: f64,
    pub z_cm: f64,
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    pub roll_deg: f64,
}

impl PoseState {
    pub fn to_pose(self) -> Pose {
        Pose {
            x_cm: self.x_cm,
            y_cm: self.y_cm,
            z_cm: self.z_cm,
            yaw_deg: self.yaw_deg,
            pitch_deg: self.pitch_deg,
            roll_deg: self.roll_deg,
        }
    }

    pub fn from_pose(pose: Pose) -> Self {
        Self {
            x_cm: pose.x_cm,
            y_cm: pose.y_cm,
            z_cm: pose.z_cm,
            yaw_deg: pose.yaw_deg,
            pitch_deg: pose.pitch_deg,
            roll_deg: pose.roll_deg,
        }
    }

    fn validate(self) -> Result<(), String> {
        for (name, value) in [
            ("x_cm", self.x_cm),
            ("y_cm", self.y_cm),
            ("z_cm", self.z_cm),
            ("yaw_deg", self.yaw_deg),
            ("pitch_deg", self.pitch_deg),
            ("roll_deg", self.roll_deg),
        ] {
            if !value.is_finite() || value.abs() > MAX_POSE_MAGNITUDE {
                return Err(format!(
                    "pose field `{name}` = {value} is not finite or exceeds {MAX_POSE_MAGNITUDE}"
                ));
            }
        }
        Ok(())
    }
}

/// Startup readiness for live tracking; fixed for the process lifetime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrackingReady {
    /// The OpenTrack pump was bound at startup (`--tracking`).
    pub bound: bool,
    /// The renderer is Plus, so it has a pose path.
    pub plus_renderer: bool,
    /// A room was configured, so there is a late bus to rotate.
    pub room: bool,
    /// The stream runs at the tracked late bus's only rate (48 kHz).
    pub rate_48k: bool,
}

/// Live tracking telemetry. Counters are cumulative from process start;
/// `source` names the writer that owns the pose (`none`, `opentrack`, `ipc`).
#[derive(Clone, Debug, PartialEq)]
pub struct DaemonTracking {
    pub enabled: bool,
    pub source: String,
    /// The endpoint bound at startup; empty when tracking was never bound.
    pub addr: String,
    pub stale_ms: u64,
    /// Smart-stale stage of the last staged output; `"none"` on the wire when
    /// `None` (pre-sample, after decay, or disabled).
    pub stage: Option<StaleStage>,
    /// Confidence of the last accepted sample; `null` before the first and
    /// while disabled.
    pub confidence: Option<f64>,
    /// Valid packets drained by the pump.
    pub accepted: u64,
    /// Malformed datagrams drained by the pump.
    pub rejected: u64,
    /// Socket errors other than `WouldBlock`.
    pub io_errors: u64,
    /// Samples dropped by the 3-tap geodesic median gate.
    pub outliers: u64,
    /// Samples dropped by the angular-speed cap.
    pub speed_rejected: u64,
    /// Samples whose confidence tightened the filter cutoff.
    pub low_confidence: u64,
    /// Poses that differed from the previous submission.
    pub changed: u64,
    /// Identical poses that only refreshed the freshness clock.
    pub unchanged: u64,
    /// Poses the renderer rejected as older than the freshness window.
    pub dropped_stale: u64,
    /// Times the renderer fell back to `Pose::ZERO` after the stream went stale.
    pub stale_clears: u64,
    /// Renderer `set_pose` refusals (O-3): cumulative, never inferred from
    /// `last_error` text.
    pub submit_errors: u64,
    /// Tracker link state: bound UDP, or a live TCP stream.
    pub connected: bool,
    /// `"udp"` / `"tcp"` once bound, `null` when tracking was never bound.
    pub transport: Option<String>,
    /// Startup readiness; never changes after construction.
    pub ready: TrackingReady,
    pub last_error: Option<String>,
}

impl Default for DaemonTracking {
    fn default() -> Self {
        Self {
            enabled: false,
            source: "none".to_string(),
            addr: String::new(),
            stale_ms: 0,
            stage: None,
            confidence: None,
            accepted: 0,
            rejected: 0,
            io_errors: 0,
            outliers: 0,
            speed_rejected: 0,
            low_confidence: 0,
            changed: 0,
            unchanged: 0,
            dropped_stale: 0,
            stale_clears: 0,
            submit_errors: 0,
            connected: false,
            transport: None,
            ready: TrackingReady::default(),
            last_error: None,
        }
    }
}

/// Tracking settings fixed when the daemon starts (`--tracking*`). Runtime
/// commands may toggle `enabled`; the endpoint and window never change.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrackingSettings {
    /// The OpenTrack pump was bound at startup.
    pub bound: bool,
    /// Tracking starts enabled (only meaningful when `bound`).
    pub enabled: bool,
    /// The endpoint actually bound (an ephemeral port when `:0` was given).
    pub addr: String,
    pub stale_ms: u64,
    /// Transport of the declared startup address (`tcp://` selects `Tcp`).
    pub transport: TrackingTransport,
    /// Startup readiness reported as `state.tracking.ready`.
    pub ready: TrackingReady,
}

impl Default for TrackingSettings {
    fn default() -> Self {
        Self {
            bound: false,
            enabled: false,
            addr: OPENTRACK_DEFAULT_ADDR.to_string(),
            stale_ms: DEFAULT_TRACKING_STALE_MS,
            transport: TrackingTransport::Udp,
            ready: TrackingReady::default(),
        }
    }
}

impl TrackingSettings {
    /// Startup settings for a daemon that bound its pump.
    pub fn bound(addr: impl Into<String>, stale_ms: u64) -> Self {
        let addr = addr.into();
        let transport = abras_core::tracking::parse_tracking_addr(&addr)
            .map(|(transport, _)| transport)
            .unwrap_or(TrackingTransport::Udp);
        Self {
            bound: true,
            enabled: true,
            addr,
            stale_ms,
            transport,
            ready: TrackingReady {
                bound: true,
                ..TrackingReady::default()
            },
        }
    }

    /// Override the transport when the bound endpoint string lost its scheme
    /// (`local_addr()` returns a bare peer for `tcp://`).
    pub fn with_transport(mut self, transport: TrackingTransport) -> Self {
        self.transport = transport;
        self
    }

    /// Fill in the three build readiness facts; `ready.bound` mirrors `bound`.
    pub fn with_readiness(mut self, plus_renderer: bool, room: bool, rate_48k: bool) -> Self {
        self.ready = TrackingReady {
            bound: self.bound,
            plus_renderer,
            room,
            rate_48k,
        };
        self
    }
}

/// The live XTC canceller as the wire reports it: the four-knob design the
/// render block last installed, the modeling delay it adds, and the
/// generation it was staged at. `None` on [`DaemonState`] when no canceller
/// was armed at startup.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DaemonXtc {
    /// Speaker half-span, degrees.
    pub span_deg: f64,
    /// Listener-to-speaker distance, metres.
    pub dist_m: f64,
    /// Tikhonov regularization relative to the largest singular value.
    pub reg_beta: f64,
    /// Bass-bypass crossover, Hz (`0` = full-band canceller).
    pub bass_hz: f64,
    /// Modeling delay the stage adds, samples.
    pub latency_samples: usize,
    /// The `set_xtc` generation this design was installed at (`0` = startup).
    pub generation: u64,
}

/// Everything a client can observe. Every number is written by the render or
/// connection path; nothing here is estimated. `Option` fields are `None`
/// until a real measurement exists.
#[derive(Clone, Debug, PartialEq)]
pub struct DaemonState {
    pub ab_side: AbSide,
    pub match_gain_db: f64,
    /// Live output trim in dB, applied after the limiter on the next block.
    /// `set_output_gain_db` writes it; the render callback reads it lock-free.
    pub output_gain_db: f64,
    /// The pose actually rendering (written from `Renderer::pose` each block).
    pub pose: PoseState,
    pub tracking: DaemonTracking,
    pub blocks: u64,
    pub input_frames: u64,
    pub output_frames: u64,
    pub overrun_frames: u64,
    pub underrun_frames: u64,
    pub format_errors: u64,
    /// Decaying linear peak of the rendered stereo output, 0.0 before audio.
    pub peak_l: f64,
    pub peak_r: f64,
    /// Integrated BS.1770 loudness of the A render, when defined.
    pub integrated_lufs: Option<f64>,
    /// Automatic `LUFS(A) - LUFS(dry B)` match, `None` until both are measured.
    pub level_match_db: Option<f64>,
    /// Samples the dry B path is delayed to meet the renderer's latency.
    pub bypass_delay_samples: u64,
    /// Blocks that entered the renderer. Does not advance on steady B.
    pub rendered_blocks: u64,
    /// Wet/dry ramp length in samples, applied on every side switch.
    pub crossfade_samples: u64,
    pub latency_samples: usize,
    pub sample_rate: u32,
    pub quantum: u32,
    pub renderer: String,
    pub profile: String,
    /// Post-limiter transducer stress assessment, when `--assess` armed it.
    /// Additive: `None` (and no wire key) when the monitor is off.
    pub transducer: Option<abras_core::transducer::TransducerAssessment>,
    /// The canceller actually rendering when a live XTC stage is attached.
    /// Additive: `None` (and no wire key) when the canceller was not armed.
    pub xtc: Option<DaemonXtc>,
    pub nupola_active: bool,
    pub capture_state: String,
    pub playback_state: String,
}

impl Default for DaemonState {
    fn default() -> Self {
        Self {
            ab_side: AbSide::A,
            match_gain_db: 0.0,
            output_gain_db: 0.0,
            pose: PoseState::default(),
            tracking: DaemonTracking::default(),
            blocks: 0,
            input_frames: 0,
            output_frames: 0,
            overrun_frames: 0,
            underrun_frames: 0,
            format_errors: 0,
            peak_l: 0.0,
            peak_r: 0.0,
            integrated_lufs: None,
            level_match_db: None,
            bypass_delay_samples: 0,
            rendered_blocks: 0,
            crossfade_samples: 0,
            latency_samples: 0,
            sample_rate: 0,
            quantum: 0,
            renderer: String::new(),
            profile: String::new(),
            transducer: None,
            xtc: None,
            nupola_active: false,
            capture_state: "unconnected".to_string(),
            playback_state: "unconnected".to_string(),
        }
    }
}

/// The parts of the tracking configuration that are fixed at startup.
#[derive(Debug, Clone)]
struct TrackingRuntime {
    bound: bool,
    addr: String,
    stale_ms: u64,
    transport: TrackingTransport,
}

/// Test-only interleaving hook for [`ControlState::set_pose`]; compiled and
/// stored only in test builds of this crate.
#[cfg(test)]
type PoseStageHook = Box<dyn FnOnce() + Send>;

/// Test-only interleaving hook for [`ControlState::set_tracking`]; compiled and
/// stored only in test builds of this crate.
#[cfg(test)]
type TrackingStageHook = Box<dyn FnOnce() + Send>;

/// Ownership word layout, one atomic so `enabled` and `source` are never seen
/// disagreeing: the low 8 bits name the pose writer, bit 8 is the tracking
/// enabled flag, and the bits above are a generation that every
/// [`ControlState::set_tracking`] publication bumps.
/// [`ControlState::set_pose`] relabels the source with a compare-exchange
/// keyed on the generation it read under the mailbox lock, so the last
/// ownership decision wins whole without nesting the mailbox lock under the
/// state lock.
const OWN_SOURCE_MASK: u64 = 0xFF;
const OWN_ENABLED: u64 = 1 << 8;
const OWN_GENERATION_STEP: u64 = 1 << 9;

/// `DaemonTracking::source` codes ([`source_name`] is the wire text).
const SOURCE_NONE: u64 = 0;
const SOURCE_OPENTRACK: u64 = 1;
const SOURCE_IPC: u64 = 2;

fn source_name(source: u64) -> &'static str {
    match source {
        SOURCE_OPENTRACK => "opentrack",
        SOURCE_IPC => "ipc",
        _ => "none",
    }
}

/// The next ownership word: new generation, new enabled flag, new source.
fn ownership_publish(current: u64, enabled: bool, source: u64) -> u64 {
    let generation = (current & !(OWN_GENERATION_STEP - 1)).wrapping_add(OWN_GENERATION_STEP);
    generation | if enabled { OWN_ENABLED } else { 0 } | source
}

/// The same generation and enabled flag with a new source label.
fn ownership_relabel(current: u64, source: u64) -> u64 {
    (current & !OWN_SOURCE_MASK) | source
}

/// Bounded identity of the last render-path pose error (A2/K4). The render
/// callback stores one `Copy` code in an atomic and never builds a `String`;
/// the wire text is produced only when [`ControlState::snapshot`] merges the
/// slot into a [`DaemonTracking`]. Variants are append-only because the code
/// crosses an atomic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PoseError {
    #[default]
    None,
    /// `Renderer::set_pose` refused the staged pose.
    PoseRejected,
    /// `Renderer::clear_pose` failed at the tracking true→false edge.
    ClearRejected,
    /// The renderer's stale-clear path failed.
    StaleClearRejected,
    /// The OpenTrack pump reported a link or submit error.
    Pump,
    /// The tracked renderer's own error channel reported a refusal (an engine
    /// pose install, a stale clear, or a malformed block). The detailed
    /// message stays on the renderer; telemetry carries the bounded code so
    /// the render callback never builds a `String`.
    RendererFault,
}

impl PoseError {
    /// Wire text for `state.tracking.last_error`; `None` is a JSON null.
    pub fn as_str(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::PoseRejected => Some("renderer rejected the pose"),
            Self::ClearRejected => Some("renderer refused to clear the pose"),
            Self::StaleClearRejected => Some("renderer stale clear failed"),
            Self::Pump => Some("tracker link error"),
            Self::RendererFault => Some("renderer fault"),
        }
    }

    fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::PoseRejected => 1,
            Self::ClearRejected => 2,
            Self::StaleClearRejected => 3,
            Self::Pump => 4,
            Self::RendererFault => 5,
        }
    }

    fn from_code(code: u8) -> Self {
        match code {
            1 => Self::PoseRejected,
            2 => Self::ClearRejected,
            3 => Self::StaleClearRejected,
            4 => Self::Pump,
            5 => Self::RendererFault,
            _ => Self::None,
        }
    }
}

/// One callback-written pose/tracking telemetry block. `Copy` and
/// allocation-free: the render path builds it and hands it to
/// [`ControlState::publish_pose_telemetry`], which stores it into atomics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoseTelemetry {
    /// The pose actually installed in the renderer; `None` leaves
    /// [`DaemonState::pose`] at its previous value.
    pub pose: Option<Pose>,
    pub accepted: u64,
    pub rejected: u64,
    pub io_errors: u64,
    pub outliers: u64,
    pub speed_rejected: u64,
    pub low_confidence: u64,
    pub changed: u64,
    pub unchanged: u64,
    pub dropped_stale: u64,
    pub stale_clears: u64,
    pub submit_errors: u64,
    pub stage: Option<StaleStage>,
    pub confidence: Option<f64>,
    pub connected: bool,
    pub transport: Option<TrackingTransport>,
    pub error: PoseError,
}

/// One callback-written block/stream telemetry block. Counters are monotonic,
/// so a snapshot that straddles a block boundary still reports a real
/// measurement of every field.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BlockTelemetry {
    pub blocks: u64,
    pub input_frames: u64,
    pub output_frames: u64,
    pub overrun_frames: u64,
    pub underrun_frames: u64,
    pub format_errors: u64,
    pub peak_l: f64,
    pub peak_r: f64,
    pub integrated_lufs: Option<f64>,
    pub level_match_db: Option<f64>,
    pub rendered_blocks: u64,
    pub crossfade_samples: u64,
}

/// Lock-free mirrors of the callback-written telemetry (A2/K4). The render
/// callback publishes here and never takes `DaemonState`;
/// [`ControlState::snapshot`] merges the groups into its clone. Each group has
/// a published flag, so until the
/// callback writes a group the `DaemonState` mirror (tests, connection
/// bookkeeping) is what a snapshot reports.
///
/// The pose/tracking group is a single-writer seqlock: the writer bumps
/// `pose_seq` odd, stores the block, and bumps it even; a reader retries
/// while the sequence is odd or changed, so it never mixes two blocks' poses.
/// Every other slot is an independent atomic (all counters are monotonic).
/// `Option<f64>` values use NaN as the `None` sentinel; the render path never
/// publishes a non-finite level or confidence.
#[derive(Default)]
struct LiveTelemetry {
    latency_samples: AtomicU64,
    bypass_delay_samples: AtomicU64,
    chain_published: AtomicBool,
    pose_seq: AtomicU64,
    pose_present: AtomicBool,
    pose: [AtomicU64; 6],
    track_published: AtomicBool,
    accepted: AtomicU64,
    rejected: AtomicU64,
    io_errors: AtomicU64,
    outliers: AtomicU64,
    speed_rejected: AtomicU64,
    low_confidence: AtomicU64,
    changed: AtomicU64,
    unchanged: AtomicU64,
    dropped_stale: AtomicU64,
    stale_clears: AtomicU64,
    submit_errors: AtomicU64,
    stage: AtomicU8,
    confidence_bits: AtomicU64,
    connected: AtomicBool,
    transport: AtomicU8,
    error: AtomicU8,
    blocks: AtomicU64,
    input_frames: AtomicU64,
    output_frames: AtomicU64,
    overrun_frames: AtomicU64,
    underrun_frames: AtomicU64,
    format_errors: AtomicU64,
    peak_l_bits: AtomicU64,
    peak_r_bits: AtomicU64,
    integrated_lufs_bits: AtomicU64,
    level_match_db_bits: AtomicU64,
    rendered_blocks: AtomicU64,
    crossfade_samples: AtomicU64,
    block_published: AtomicBool,
    /// The playback-side counters (`output_frames`, ring loss, conversion
    /// errors) publish from the output callback, which may run before the
    /// first capture block; they carry their own flag so a snapshot never
    /// mixes them with the never-written render group.
    stream_published: AtomicBool,
    /// The live XTC design the render block last installed. Atomics only: the
    /// render callback publishes here through [`ControlState::publish_xtc`],
    /// and the flag tells "no canceller armed" from an all-zero design.
    xtc_published: AtomicBool,
    xtc_span_deg_bits: AtomicU64,
    xtc_dist_m_bits: AtomicU64,
    xtc_reg_beta_bits: AtomicU64,
    xtc_bass_hz_bits: AtomicU64,
    xtc_latency_samples: AtomicU64,
    xtc_generation: AtomicU64,
}

fn stage_code(stage: Option<StaleStage>) -> u8 {
    match stage {
        None => 0,
        Some(StaleStage::Active) => 1,
        Some(StaleStage::Hold) => 2,
        Some(StaleStage::Decay) => 3,
    }
}

fn stage_from_code(code: u8) -> Option<StaleStage> {
    match code {
        1 => Some(StaleStage::Active),
        2 => Some(StaleStage::Hold),
        3 => Some(StaleStage::Decay),
        _ => None,
    }
}

fn transport_code(transport: Option<TrackingTransport>) -> u8 {
    match transport {
        None => 0,
        Some(TrackingTransport::Udp) => 1,
        Some(TrackingTransport::Tcp) => 2,
    }
}

fn transport_from_code(code: u8) -> Option<TrackingTransport> {
    match code {
        1 => Some(TrackingTransport::Udp),
        2 => Some(TrackingTransport::Tcp),
        _ => None,
    }
}

fn option_f64_bits(value: Option<f64>) -> u64 {
    value.unwrap_or(f64::NAN).to_bits()
}

fn option_f64(bits: u64) -> Option<f64> {
    let value = f64::from_bits(bits);
    (!value.is_nan()).then_some(value)
}

impl LiveTelemetry {
    fn publish_chain(&self, latency_samples: u64, bypass_delay_samples: u64) {
        self.latency_samples
            .store(latency_samples, Ordering::Relaxed);
        self.bypass_delay_samples
            .store(bypass_delay_samples, Ordering::Relaxed);
        self.chain_published.store(true, Ordering::Release);
    }

    fn publish_pose(&self, telemetry: &PoseTelemetry) {
        let seq = self.pose_seq.load(Ordering::Relaxed);
        self.pose_seq.store(seq.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        // `DaemonState::pose` is the pose actually rendering: a publication
        // with no pose (a renderer without a tracked path, a disable edge)
        // leaves the last rendered pose in place, exactly like the pre-A2
        // `if let Some(pose)` write.
        if let Some(pose) = telemetry.pose {
            for (slot, value) in self.pose.iter().zip([
                pose.x_cm,
                pose.y_cm,
                pose.z_cm,
                pose.yaw_deg,
                pose.pitch_deg,
                pose.roll_deg,
            ]) {
                slot.store(value.to_bits(), Ordering::Relaxed);
            }
            self.pose_present.store(true, Ordering::Relaxed);
        }
        self.accepted.store(telemetry.accepted, Ordering::Relaxed);
        self.rejected.store(telemetry.rejected, Ordering::Relaxed);
        self.io_errors.store(telemetry.io_errors, Ordering::Relaxed);
        self.outliers.store(telemetry.outliers, Ordering::Relaxed);
        self.speed_rejected
            .store(telemetry.speed_rejected, Ordering::Relaxed);
        self.low_confidence
            .store(telemetry.low_confidence, Ordering::Relaxed);
        self.changed.store(telemetry.changed, Ordering::Relaxed);
        self.unchanged.store(telemetry.unchanged, Ordering::Relaxed);
        self.dropped_stale
            .store(telemetry.dropped_stale, Ordering::Relaxed);
        self.stale_clears
            .store(telemetry.stale_clears, Ordering::Relaxed);
        self.submit_errors
            .store(telemetry.submit_errors, Ordering::Relaxed);
        self.stage
            .store(stage_code(telemetry.stage), Ordering::Relaxed);
        self.confidence_bits
            .store(option_f64_bits(telemetry.confidence), Ordering::Relaxed);
        self.connected.store(telemetry.connected, Ordering::Relaxed);
        self.transport
            .store(transport_code(telemetry.transport), Ordering::Relaxed);
        self.error.store(telemetry.error.code(), Ordering::Relaxed);
        fence(Ordering::Release);
        self.pose_seq.store(seq.wrapping_add(2), Ordering::Relaxed);
        self.track_published.store(true, Ordering::Release);
    }

    fn read_pose(&self) -> PoseTelemetry {
        loop {
            let seq = self.pose_seq.load(Ordering::Acquire);
            if seq & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let pose = if self.pose_present.load(Ordering::Relaxed) {
                Some(Pose {
                    x_cm: f64::from_bits(self.pose[0].load(Ordering::Relaxed)),
                    y_cm: f64::from_bits(self.pose[1].load(Ordering::Relaxed)),
                    z_cm: f64::from_bits(self.pose[2].load(Ordering::Relaxed)),
                    yaw_deg: f64::from_bits(self.pose[3].load(Ordering::Relaxed)),
                    pitch_deg: f64::from_bits(self.pose[4].load(Ordering::Relaxed)),
                    roll_deg: f64::from_bits(self.pose[5].load(Ordering::Relaxed)),
                })
            } else {
                None
            };
            let telemetry = PoseTelemetry {
                pose,
                accepted: self.accepted.load(Ordering::Relaxed),
                rejected: self.rejected.load(Ordering::Relaxed),
                io_errors: self.io_errors.load(Ordering::Relaxed),
                outliers: self.outliers.load(Ordering::Relaxed),
                speed_rejected: self.speed_rejected.load(Ordering::Relaxed),
                low_confidence: self.low_confidence.load(Ordering::Relaxed),
                changed: self.changed.load(Ordering::Relaxed),
                unchanged: self.unchanged.load(Ordering::Relaxed),
                dropped_stale: self.dropped_stale.load(Ordering::Relaxed),
                stale_clears: self.stale_clears.load(Ordering::Relaxed),
                submit_errors: self.submit_errors.load(Ordering::Relaxed),
                stage: stage_from_code(self.stage.load(Ordering::Relaxed)),
                confidence: option_f64(self.confidence_bits.load(Ordering::Relaxed)),
                connected: self.connected.load(Ordering::Relaxed),
                transport: transport_from_code(self.transport.load(Ordering::Relaxed)),
                error: PoseError::from_code(self.error.load(Ordering::Relaxed)),
            };
            fence(Ordering::Acquire);
            if self.pose_seq.load(Ordering::Relaxed) == seq {
                return telemetry;
            }
        }
    }

    fn publish_block(&self, telemetry: &BlockTelemetry) {
        self.blocks.store(telemetry.blocks, Ordering::Relaxed);
        self.input_frames
            .store(telemetry.input_frames, Ordering::Relaxed);
        self.output_frames
            .store(telemetry.output_frames, Ordering::Relaxed);
        self.overrun_frames
            .store(telemetry.overrun_frames, Ordering::Relaxed);
        self.underrun_frames
            .store(telemetry.underrun_frames, Ordering::Relaxed);
        self.format_errors
            .store(telemetry.format_errors, Ordering::Relaxed);
        self.peak_l_bits
            .store(telemetry.peak_l.to_bits(), Ordering::Relaxed);
        self.peak_r_bits
            .store(telemetry.peak_r.to_bits(), Ordering::Relaxed);
        self.integrated_lufs_bits.store(
            option_f64_bits(telemetry.integrated_lufs),
            Ordering::Relaxed,
        );
        self.level_match_db_bits
            .store(option_f64_bits(telemetry.level_match_db), Ordering::Relaxed);
        self.rendered_blocks
            .store(telemetry.rendered_blocks, Ordering::Relaxed);
        self.crossfade_samples
            .store(telemetry.crossfade_samples, Ordering::Relaxed);
        self.block_published.store(true, Ordering::Release);
    }

    /// Publish the XTC design the render block just installed. Lock-free:
    /// called from the audio callback, so every store is a relaxed atomic and
    /// the published flag is the release.
    fn publish_xtc(&self, spec: &XtcSpec, latency_samples: usize, generation: u64) {
        self.xtc_span_deg_bits
            .store(spec.span_deg.to_bits(), Ordering::Relaxed);
        self.xtc_dist_m_bits
            .store(spec.dist_m.to_bits(), Ordering::Relaxed);
        self.xtc_reg_beta_bits
            .store(spec.reg_beta.to_bits(), Ordering::Relaxed);
        self.xtc_bass_hz_bits
            .store(spec.bass_hz.to_bits(), Ordering::Relaxed);
        self.xtc_latency_samples.store(
            u64::try_from(latency_samples).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.xtc_generation.store(generation, Ordering::Relaxed);
        self.xtc_published.store(true, Ordering::Release);
    }

    fn publish_stream(
        &self,
        output_frames: u64,
        overrun_frames: u64,
        underrun_frames: u64,
        format_errors: u64,
    ) {
        self.output_frames.store(output_frames, Ordering::Relaxed);
        self.overrun_frames.store(overrun_frames, Ordering::Relaxed);
        self.underrun_frames
            .store(underrun_frames, Ordering::Relaxed);
        self.format_errors.store(format_errors, Ordering::Relaxed);
        self.stream_published.store(true, Ordering::Release);
    }

    fn merge_into(&self, state: &mut DaemonState) {
        if self.chain_published.load(Ordering::Acquire) {
            state.latency_samples = self.latency_samples.load(Ordering::Relaxed) as usize;
            state.bypass_delay_samples = self.bypass_delay_samples.load(Ordering::Relaxed);
        }
        if self.track_published.load(Ordering::Acquire) {
            let telemetry = self.read_pose();
            if let Some(pose) = telemetry.pose {
                state.pose = PoseState::from_pose(pose);
            }
            state.tracking.accepted = telemetry.accepted;
            state.tracking.rejected = telemetry.rejected;
            state.tracking.io_errors = telemetry.io_errors;
            state.tracking.outliers = telemetry.outliers;
            state.tracking.speed_rejected = telemetry.speed_rejected;
            state.tracking.low_confidence = telemetry.low_confidence;
            state.tracking.changed = telemetry.changed;
            state.tracking.unchanged = telemetry.unchanged;
            state.tracking.dropped_stale = telemetry.dropped_stale;
            state.tracking.stale_clears = telemetry.stale_clears;
            state.tracking.submit_errors = telemetry.submit_errors;
            state.tracking.stage = telemetry.stage;
            state.tracking.confidence = telemetry.confidence;
            state.tracking.connected = telemetry.connected;
            state.tracking.transport = telemetry
                .transport
                .map(|transport| transport.as_str().to_string());
            state.tracking.last_error = telemetry.error.as_str().map(str::to_string);
        }
        if self.block_published.load(Ordering::Acquire) {
            state.blocks = self.blocks.load(Ordering::Relaxed);
            state.input_frames = self.input_frames.load(Ordering::Relaxed);
            state.output_frames = self.output_frames.load(Ordering::Relaxed);
            state.overrun_frames = self.overrun_frames.load(Ordering::Relaxed);
            state.underrun_frames = self.underrun_frames.load(Ordering::Relaxed);
            state.format_errors = self.format_errors.load(Ordering::Relaxed);
            state.peak_l = f64::from_bits(self.peak_l_bits.load(Ordering::Relaxed));
            state.peak_r = f64::from_bits(self.peak_r_bits.load(Ordering::Relaxed));
            state.integrated_lufs = option_f64(self.integrated_lufs_bits.load(Ordering::Relaxed));
            state.level_match_db = option_f64(self.level_match_db_bits.load(Ordering::Relaxed));
            state.rendered_blocks = self.rendered_blocks.load(Ordering::Relaxed);
            state.crossfade_samples = self.crossfade_samples.load(Ordering::Relaxed);
        }
        if self.xtc_published.load(Ordering::Acquire) {
            state.xtc = Some(DaemonXtc {
                span_deg: f64::from_bits(self.xtc_span_deg_bits.load(Ordering::Relaxed)),
                dist_m: f64::from_bits(self.xtc_dist_m_bits.load(Ordering::Relaxed)),
                reg_beta: f64::from_bits(self.xtc_reg_beta_bits.load(Ordering::Relaxed)),
                bass_hz: f64::from_bits(self.xtc_bass_hz_bits.load(Ordering::Relaxed)),
                latency_samples: usize::try_from(self.xtc_latency_samples.load(Ordering::Relaxed))
                    .unwrap_or(usize::MAX),
                generation: self.xtc_generation.load(Ordering::Relaxed),
            });
        }
        // The playback callback's counters are fresher than the render
        // group's copy of the same four fields, so they merge last.
        if self.stream_published.load(Ordering::Acquire) {
            state.output_frames = self.output_frames.load(Ordering::Relaxed);
            state.overrun_frames = self.overrun_frames.load(Ordering::Relaxed);
            state.underrun_frames = self.underrun_frames.load(Ordering::Relaxed);
            state.format_errors = self.format_errors.load(Ordering::Relaxed);
        }
    }
}

/// The four knobs a live `set_xtc` document carries. A document, not a delta:
/// every field is required, so a lost or duplicated line cannot leave a
/// half-applied configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XtcSpec {
    /// Speaker half-span, degrees.
    pub span_deg: f64,
    /// Listener-to-speaker distance, metres.
    pub dist_m: f64,
    /// Tikhonov regularization relative to the largest singular value.
    pub reg_beta: f64,
    /// Bass-bypass crossover, Hz (`0` disables the bypass).
    pub bass_hz: f64,
}

impl XtcSpec {
    /// The ranges the front end accepts, checked before any filter design.
    /// The sample-rate-dependent `bass < 0.45 * rate` rule belongs to the
    /// builder's `XtcConfig::validate`, which knows the rate.
    /// `ABRAS_SABOTAGE_PIPEWIRE_XTC_RANGE=1` skips the checks so the parser
    /// test reds. The switch is `cfg(test)`-only: the pipewire socket
    /// integration test links a non-`cfg(test)` library, so its out-of-range
    /// cases are green wire assertions whose red leg is that unit test.
    fn validate(&self) -> Result<(), String> {
        if sabotage("ABRAS_SABOTAGE_PIPEWIRE_XTC_RANGE") {
            return Ok(());
        }
        for (name, value, low, high) in [
            ("span_deg", self.span_deg, 1.0, 60.0),
            ("dist_m", self.dist_m, 0.2, 4.0),
            ("reg_beta", self.reg_beta, 0.0, 10.0),
        ] {
            if !value.is_finite() || !(low..=high).contains(&value) {
                return Err(format!("`{name}` must be in {low}..={high}, got {value}"));
            }
        }
        if !self.bass_hz.is_finite() || self.bass_hz < 0.0 {
            return Err(format!("`bass_hz` must be >= 0, got {}", self.bass_hz));
        }
        Ok(())
    }
}

/// Designs a live `set_xtc` candidate. The daemon's implementation reuses the
/// startup design path so a live rebuild cannot drift from the chain the
/// process booted with; tests use a stub.
pub trait XtcBuilder: Send + Sync {
    /// Design one canceller for `spec`. The error text goes to the client
    /// verbatim (geometry vs taps, bass vs rate).
    fn build(&self, spec: &XtcSpec) -> Result<abras_core::xtc::XtcProcessor, String>;
}

/// A refused live `set_xtc`: the message, plus the relay-plane code when the
/// refusal has one, so the v1 reply can carry `code` beside `error`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XtcRefusal {
    pub message: String,
    pub code: Option<relay_wire::ErrorCode>,
}

impl XtcRefusal {
    fn plain(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: None,
        }
    }

    fn coded(message: impl Into<String>, code: relay_wire::ErrorCode) -> Self {
        Self {
            message: message.into(),
            code: Some(code),
        }
    }
}

/// The startup facts a live `set_xtc` edit must respect: the designer, the
/// typed `--xtc*` flags that outrank a live value, the four-knob design the
/// daemon booted with (`None` = the canceller was never armed, which a live
/// edit cannot change), and the modeling delay a rebuild must keep identical.
struct LiveXtc {
    builder: Arc<dyn XtcBuilder>,
    explicit: abras_core::profile_bundle::ExplicitSources,
    startup: Option<XtcSpec>,
    latency: usize,
}

/// Shared control/telemetry state. The render thread writes; IPC threads read.
pub struct ControlState {
    inner: Mutex<DaemonState>,
    /// One-slot pose mailbox drained by the render block (`latest wins`).
    pending_pose: Mutex<Option<Pose>>,
    /// One-shot recenter request drained by the render block.
    pending_recenter: AtomicBool,
    /// Clean-shutdown request, polled by the run loop on its 100 ms timer.
    /// Set by the `shutdown` command only after its reply has been written.
    shutdown: AtomicBool,
    /// Live `set_xtc` design path; `None` until the daemon attaches one.
    live_xtc: Mutex<Option<LiveXtc>>,
    /// One-slot live-XTC mailbox drained by the render block (`latest wins`).
    pending_xtc: Mutex<Option<abras_core::xtc::XtcProcessor>>,
    /// Generation of the latest staged candidate. The render block compares
    /// this before touching `pending_xtc`, so an ordinary block never takes
    /// the mailbox lock.
    xtc_generation: AtomicU64,
    /// Pose-writer ownership: enabled flag, source label, and generation in
    /// one word (see the `OWN_*` constants). `set_tracking` writes it under
    /// the mailbox lock; `set_pose` relabels with a CAS after releasing that
    /// lock, keyed on the generation it read inside it.
    ownership: AtomicU64,
    /// The render callback's lock-free view of the A/B switch and the manual
    /// trim, so a block never takes `DaemonState` for either. The mirror
    /// fields in `inner` stay authoritative for the wire `state`.
    ab_side_value: AtomicU8,
    match_gain_db_bits: AtomicU64,
    /// Live output trim, read lock-free by the render callback every block.
    output_gain_db_bits: AtomicU64,
    /// Endpoint/window fixed at startup; only `enabled` may change at runtime.
    tracking: Mutex<TrackingRuntime>,
    /// Callback-written telemetry, merged into [`Self::snapshot`] without the
    /// render callback ever taking `DaemonState`.
    live: LiveTelemetry,
    /// Test-only: fires once inside [`ControlState::set_pose`], at the point
    /// where tracking ownership is decided. Production builds have no field.
    #[cfg(test)]
    stage_pose_hook: Mutex<Option<PoseStageHook>>,
    /// Test-only: fires once inside [`ControlState::set_tracking`], after the
    /// ownership publication (flag, mailbox, mirror). Production builds have
    /// no field.
    #[cfg(test)]
    stage_tracking_hook: Mutex<Option<TrackingStageHook>>,
}

impl ControlState {
    pub fn new(state: DaemonState) -> Self {
        Self::new_with_tracking(state, TrackingSettings::default())
    }

    /// Construct with the startup tracking settings (bound endpoint/window and
    /// the initial enabled state). The daemon uses this after `connect` has
    /// bound the pump; tests may pass [`TrackingSettings::default`].
    pub fn new_with_tracking(mut state: DaemonState, settings: TrackingSettings) -> Self {
        state.tracking.enabled = settings.enabled;
        state.tracking.source = if settings.enabled {
            "opentrack".to_string()
        } else {
            "none".to_string()
        };
        state.tracking.addr = if settings.bound {
            settings.addr.clone()
        } else {
            String::new()
        };
        state.tracking.stale_ms = settings.stale_ms;
        state.tracking.ready = TrackingReady {
            bound: settings.bound,
            ..settings.ready
        };
        let mut ownership = if settings.enabled {
            SOURCE_OPENTRACK
        } else {
            SOURCE_NONE
        };
        if settings.enabled {
            ownership |= OWN_ENABLED;
        }
        let ab_side = state.ab_side;
        let match_gain_db = state.match_gain_db;
        let output_gain_db = state.output_gain_db;
        Self {
            inner: Mutex::new(state),
            pending_pose: Mutex::new(None),
            pending_recenter: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            live_xtc: Mutex::new(None),
            pending_xtc: Mutex::new(None),
            xtc_generation: AtomicU64::new(0),
            ownership: AtomicU64::new(ownership),
            ab_side_value: AtomicU8::new(ab_side.code()),
            match_gain_db_bits: AtomicU64::new(match_gain_db.to_bits()),
            output_gain_db_bits: AtomicU64::new(output_gain_db.to_bits()),
            tracking: Mutex::new(TrackingRuntime {
                bound: settings.bound,
                addr: settings.addr,
                stale_ms: settings.stale_ms,
                transport: settings.transport,
            }),
            live: LiveTelemetry::default(),
            #[cfg(test)]
            stage_pose_hook: Mutex::new(None),
            #[cfg(test)]
            stage_tracking_hook: Mutex::new(None),
        }
    }

    /// Test-only: install a hook that runs once inside [`Self::set_pose`], at
    /// the point where tracking ownership is decided, so a test can
    /// interleave [`Self::set_tracking`] deterministically. Compiled only for
    /// test builds.
    #[cfg(test)]
    #[cfg_attr(windows, allow(dead_code))]
    pub(crate) fn set_stage_pose_hook(&self, hook: PoseStageHook) {
        *self
            .stage_pose_hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(hook);
    }

    #[cfg(test)]
    fn run_stage_pose_hook(&self) {
        let hook = self
            .stage_pose_hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(hook) = hook {
            hook();
        }
    }

    /// Test-only: install a hook that runs once inside [`Self::set_tracking`],
    /// after the ownership publication, so a test can stage a pose exactly at
    /// that point. The hook runs while the tracking-runtime lock is held and
    /// therefore must not call `set_tracking` itself. Compiled only for test
    /// builds.
    #[cfg(test)]
    #[cfg_attr(windows, allow(dead_code))]
    pub(crate) fn set_stage_tracking_hook(&self, hook: TrackingStageHook) {
        *self
            .stage_tracking_hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(hook);
    }

    #[cfg(test)]
    fn run_stage_tracking_hook(&self) {
        let hook = self
            .stage_tracking_hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(hook) = hook {
            hook();
        }
    }

    /// Whether the OpenTrack pump currently owns the pose.
    pub fn tracking_enabled(&self) -> bool {
        self.ownership.load(Ordering::SeqCst) & OWN_ENABLED != 0
    }

    /// Toggle tracking, or confirm the state with the startup endpoint/window.
    ///
    /// The endpoint and freshness window are fixed when the pump binds; changing
    /// either at runtime is refused instead of silently re-pointing a live
    /// stream. Enabling requires a pump that was bound at startup.
    pub fn set_tracking(&self, enabled: bool, addr: &str, stale_ms: u64) -> Result<(), String> {
        let (bound, fixed_addr, fixed_stale_ms, fixed_transport) = {
            let runtime = self
                .tracking
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            (
                runtime.bound,
                runtime.addr.clone(),
                runtime.stale_ms,
                runtime.transport,
            )
        };
        if !bound {
            if enabled {
                return Err("tracking was not enabled at startup; restart with --tracking".into());
            }
            // Nothing is bound, so disabling is already in force regardless of
            // the echoed endpoint. The mailbox clear and the ownership word are
            // one critical section (a `set_pose` staged in the middle is
            // discarded with it); the state mirror is published after that
            // lock is released, never nested under it.
            self.publish_ownership(false, SOURCE_NONE);
            self.update(|state| {
                state.tracking.enabled = false;
                state.tracking.source = source_name(SOURCE_NONE).to_string();
            });
            // Test-only interleaving point: after the whole ownership
            // publication (word, mailbox, mirror).
            #[cfg(test)]
            self.run_stage_tracking_hook();
            return Ok(());
        }
        let (transport, endpoint) = abras_core::tracking::parse_tracking_addr(addr)
            .map_err(|detail| format!("`addr` {addr:?} is not a tracking address: {detail}"))?;
        let endpoint_matches = if tracking_endpoint_raw_sabotage() {
            // Sabotage: the pre-Phase-B raw-string comparison.
            addr == fixed_addr
        } else {
            transport == fixed_transport && endpoint == fixed_addr
        };
        if !endpoint_matches {
            return Err(
                "tracking endpoint is fixed at startup; restart with --tracking-addr".into(),
            );
        }
        if stale_ms != fixed_stale_ms {
            return Err(
                "tracking stale window is fixed at startup; restart with --tracking-stale-ms"
                    .into(),
            );
        }
        let source = if enabled {
            SOURCE_OPENTRACK
        } else {
            SOURCE_NONE
        };
        // One critical section publishes the ownership decision: clear the
        // mailbox and store the word (enabled flag + source + next
        // generation). `set_pose` checks the flag, stages the pose, and reads
        // the generation under this same lock, so the last ownership decision
        // wins whole: a pose accepted after the flag flips keeps "ipc", and a
        // pose staged before an enable is discarded with the mailbox clear and
        // can no longer win its relabel compare-exchange.
        self.publish_ownership(enabled, source);
        self.update(|state| {
            state.tracking.enabled = enabled;
            state.tracking.source = source_name(source).to_string();
            state.tracking.addr = fixed_addr;
            state.tracking.stale_ms = fixed_stale_ms;
        });
        // Test-only interleaving point: after the whole ownership publication
        // (word, mailbox, mirror).
        #[cfg(test)]
        self.run_stage_tracking_hook();
        Ok(())
    }

    /// Clear the pose mailbox and publish the ownership word as one step. The
    /// mailbox lock serializes this against [`Self::set_pose`], which reads
    /// the word under the same lock; the CAS loop tolerates a `set_pose`
    /// relabel that landed between the load and the exchange.
    fn publish_ownership(&self, enabled: bool, source: u64) {
        let mut pending = self
            .pending_pose
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        pending.take();
        let mut current = self.ownership.load(Ordering::SeqCst);
        loop {
            let next = ownership_publish(current, enabled, source);
            match self.ownership.compare_exchange_weak(
                current,
                next,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
    }

    /// Take the pose staged by `set_pose`, if any. The render block calls this
    /// once per block; `None` means nothing new arrived.
    ///
    /// Never blocks: `try_lock` returns `None` while a writer holds the
    /// mailbox, and the staged pose is retried on the next block. A blocking
    /// lock here would put an IPC writer's critical section on the callback.
    pub fn take_pose(&self) -> Option<Pose> {
        #[cfg(test)]
        if pose_hold_sabotage_us().is_some() {
            // Sabotage: the pre-A2 blocking drain, so the mailbox gate reds.
            return self
                .pending_pose
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
        }
        match self.pending_pose.try_lock() {
            Ok(mut pending) => pending.take(),
            Err(TryLockError::WouldBlock) => None,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner().take(),
        }
    }

    /// Stage a recenter for the next render block. Errors mirror the contract:
    /// a daemon that never bound the pump, or a bound pump that is disabled.
    pub fn recenter(&self) -> Result<(), String> {
        let runtime = self
            .tracking
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !runtime.bound {
            return Err("tracking was not enabled at startup; restart with --tracking".into());
        }
        if !self.tracking_enabled() {
            return Err("tracking is disabled; enable it before recentering".into());
        }
        self.pending_recenter.store(true, Ordering::SeqCst);
        Ok(())
    }

    /// Take the pending recenter request (one-shot).
    pub fn take_recenter(&self) -> bool {
        self.pending_recenter.swap(false, Ordering::SeqCst)
    }

    /// Ask the daemon to shut down cleanly. Idempotent: the run loop polls
    /// [`Self::shutdown_requested`] and performs the ordinary teardown, which
    /// unlinks both sockets and exits 0. The `shutdown` command calls this
    /// only after its reply has been written, so the snapshot is never lost to
    /// the teardown.
    pub fn request_shutdown(&self) {
        if shutdown_noop_sabotage() {
            return;
        }
        self.shutdown.store(true, Ordering::SeqCst);
    }

    /// Whether a clean shutdown has been requested.
    #[must_use]
    pub fn shutdown_requested(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst)
    }

    /// Attach the live `set_xtc` design path after the startup chain is built.
    ///
    /// `builder` designs candidates off the render callback; `explicit` carries
    /// the typed `--xtc*` flags that outrank a live value; `startup` is the
    /// four-knob design the daemon booted with (`None` when the canceller was
    /// not armed — a live edit can never arm it); `latency` is the startup
    /// modeling delay a rebuild must keep identical. The startup design is
    /// published immediately, so `state.xtc` reports the canceller that is
    /// actually rendering before the first live edit.
    pub fn attach_xtc(
        &self,
        builder: Arc<dyn XtcBuilder>,
        explicit: abras_core::profile_bundle::ExplicitSources,
        startup: Option<XtcSpec>,
        latency: usize,
    ) {
        if let Some(spec) = startup.as_ref() {
            self.live
                .publish_xtc(spec, latency, self.xtc_generation.load(Ordering::Acquire));
        }
        *self
            .live_xtc
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(LiveXtc {
            builder,
            explicit,
            startup,
            latency,
        });
    }

    /// Stage a live `set_xtc` candidate for the next render block.
    ///
    /// The document's ranges are checked at parse time; here the typed
    /// `--xtc*` flags still outrank a live value, and a change that would move
    /// the modeling delay is refused with `latency_change_requires_reactivate`
    /// (the relay contract forbids a PDC change without reactivation). The
    /// build is FFT work, which is why it runs on the control-socket thread,
    /// never the render callback; the candidate is handed over through the
    /// one-slot mailbox.
    pub fn set_xtc(&self, spec: &XtcSpec) -> Result<(), XtcRefusal> {
        let live_guard = self
            .live_xtc
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(live) = live_guard.as_ref() else {
            return Err(XtcRefusal::plain("this daemon has no live XTC stage"));
        };
        let startup = match live.startup {
            Some(startup) => startup,
            None if sabotage("ABRAS_SABOTAGE_PIPEWIRE_XTC_ALLOW_UNARMED") => *spec,
            None => {
                return Err(XtcRefusal::plain(
                    "the XTC canceller was not armed at startup; restart the daemon with \
                     `--xtc` or a bundle whose `engine.xtc.mode` is `binaural`",
                ));
            }
        };
        if !sabotage("ABRAS_SABOTAGE_PIPEWIRE_XTC_IGNORE_EXPLICIT") {
            for (id, value, startup_value) in [
                ("xtc_span_deg", spec.span_deg, startup.span_deg),
                ("xtc_dist_m", spec.dist_m, startup.dist_m),
                ("xtc_reg_beta", spec.reg_beta, startup.reg_beta),
                ("xtc_bass_hz", spec.bass_hz, startup.bass_hz),
            ] {
                if let Some(flag) = live.explicit.flag(id)
                    && value != startup_value
                {
                    return Err(XtcRefusal::plain(format!(
                        "{flag} and a live `set_xtc` state different values for the \
                         canceller; the typed flag is authoritative — align them, drop \
                         the flag, or restart the daemon with the new value"
                    )));
                }
            }
        }
        let candidate = live.builder.build(spec).map_err(XtcRefusal::plain)?;
        let candidate_latency = candidate.latency_samples();
        if candidate_latency != live.latency
            && !sabotage("ABRAS_SABOTAGE_PIPEWIRE_XTC_ALLOW_LATENCY")
        {
            return Err(XtcRefusal::coded(
                format!(
                    "set_xtc: this change moves the XTC modeling delay from {} to {} \
                     samples; close the relay session and restart the daemon with the new \
                     value",
                    live.latency, candidate_latency
                ),
                relay_wire::ErrorCode::LatencyChangeRequiresReactivate,
            ));
        }
        if xtc_publish_early_sabotage() {
            // Sabotage: publish the staged design before the render block has
            // installed it, so the wire state claims a config that is not
            // rendering yet.
            let generation = self.xtc_generation.load(Ordering::Acquire).wrapping_add(1);
            self.live.publish_xtc(spec, candidate_latency, generation);
        }
        {
            let mut pending = self
                .pending_xtc
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *pending = Some(candidate);
        }
        self.xtc_generation.fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Take the `set_xtc` candidate staged for the next render block, if any.
    /// Never blocks: `try_lock` returns `None` while the control thread holds
    /// the mailbox, and the candidate is retried on the next block.
    pub fn take_xtc(&self) -> Option<abras_core::xtc::XtcProcessor> {
        match self.pending_xtc.try_lock() {
            Ok(mut pending) => pending.take(),
            Err(TryLockError::WouldBlock) => None,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner().take(),
        }
    }

    /// Publish the design of the canceller the render block just installed, so
    /// `state.xtc` reports what is actually rendering (the reply to `set_xtc`
    /// means "staged", not "rendered"). Atomics only: the render callback must
    /// never take a lock here.
    pub fn publish_xtc(&self, processor: &abras_core::xtc::XtcProcessor) {
        if sabotage("ABRAS_SABOTAGE_PIPEWIRE_XTC_NO_PUBLISH") {
            return;
        }
        let config = processor.config();
        let spec = XtcSpec {
            span_deg: config.span_deg,
            dist_m: config.dist_m,
            reg_beta: config.reg_beta,
            bass_hz: config.bass_hz,
        };
        self.live.publish_xtc(
            &spec,
            processor.latency_samples(),
            self.xtc_generation.load(Ordering::Acquire),
        );
    }

    /// The generation of the latest staged `set_xtc`; `0` until the first one.
    #[must_use]
    pub fn xtc_generation(&self) -> u64 {
        self.xtc_generation.load(Ordering::Acquire)
    }

    /// Clone the published state. The ownership fields always come from the
    /// atomic word (never the mirror), and the callback-written groups are
    /// merged from their lock-free slots, so a snapshot never waits for the
    /// render callback and the callback never waits for this lock.
    pub fn snapshot(&self) -> DaemonState {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        let ownership = self.ownership.load(Ordering::SeqCst);
        state.tracking.enabled = ownership & OWN_ENABLED != 0;
        state.tracking.source = source_name(ownership & OWN_SOURCE_MASK).to_string();
        state.output_gain_db = f64::from_bits(self.output_gain_db_bits.load(Ordering::SeqCst));
        self.live.merge_into(&mut state);
        state
    }

    /// Publish the chain latency ledger (`latency_samples`,
    /// `bypass_delay_samples`) without taking `DaemonState`.
    pub fn publish_chain_latency(&self, latency_samples: u64, bypass_delay_samples: u64) {
        #[cfg(test)]
        if publish_lock_sabotage() {
            // Sabotage: the pre-A2 publish took the state lock per block.
            let _guard = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        self.live
            .publish_chain(latency_samples, bypass_delay_samples);
    }

    /// Publish one pose/tracking telemetry block without taking `DaemonState`.
    pub fn publish_pose_telemetry(&self, telemetry: &PoseTelemetry) {
        #[cfg(test)]
        if publish_lock_sabotage() {
            // Sabotage: the pre-A2 publish took the state lock per block.
            let _guard = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        self.live.publish_pose(telemetry);
    }

    /// Publish one block/stream telemetry block without taking `DaemonState`.
    pub fn publish_block_telemetry(&self, telemetry: &BlockTelemetry) {
        #[cfg(test)]
        if publish_lock_sabotage() {
            // Sabotage: the pre-A2 publish took the state lock per block.
            let _guard = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        self.live.publish_block(telemetry);
    }

    /// Publish the playback-side counters (`output_frames`, ring loss,
    /// conversion errors) without taking `DaemonState`. They carry their own
    /// published flag, so an output callback that runs before the first
    /// capture block cannot expose the render group's unwritten zeros.
    pub fn publish_stream_counters(
        &self,
        output_frames: u64,
        overrun_frames: u64,
        underrun_frames: u64,
        format_errors: u64,
    ) {
        #[cfg(test)]
        if publish_lock_sabotage() {
            // Sabotage: the pre-A2 publish took the state lock per block.
            let _guard = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        self.live.publish_stream(
            output_frames,
            overrun_frames,
            underrun_frames,
            format_errors,
        );
    }

    /// Mutate the state under one lock. The closure must not panic; a panic
    /// poisons the mutex, which every accessor recovers from.
    pub fn update(&self, f: impl FnOnce(&mut DaemonState)) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        f(&mut guard);
    }

    pub fn set_ab_side(&self, side: AbSide) {
        // Publish the lock-free copy first: the render callback follows the
        // operator immediately, while the mirror update below keeps the wire
        // `state` in step.
        self.ab_side_value.store(side.code(), Ordering::SeqCst);
        self.update(|state| state.ab_side = side);
    }

    pub fn set_match_gain_db(&self, db: f64) -> Result<(), String> {
        if !db.is_finite() || db.abs() > MAX_GAIN_DB {
            return Err(format!(
                "match gain {db} dB is not finite or exceeds ±{MAX_GAIN_DB} dB"
            ));
        }
        self.match_gain_db_bits
            .store(db.to_bits(), Ordering::SeqCst);
        self.update(|state| state.match_gain_db = db);
        Ok(())
    }

    /// Stage a pose for the next render block. Refused while the OpenTrack pump
    /// owns the pose, so the two writers cannot alternate block by block.
    pub fn set_pose(&self, pose: PoseState) -> Result<(), String> {
        pose.validate()?;
        // Test-only interleaving point: a test can enable tracking here. The
        // ownership check below runs under the mailbox lock, which
        // `set_tracking` also takes before it clears the mailbox and publishes
        // the ownership word, so the two writers are serialized: a pose is
        // either staged before the tracker takes over (and discarded with the
        // mailbox clear) or refused.
        #[cfg(test)]
        self.run_stage_pose_hook();
        let ownership = {
            let mut pending = self
                .pending_pose
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if self.tracking_enabled() {
                return Err("tracking is enabled; the pose is driven by OpenTrack".into());
            }
            *pending = Some(pose.to_pose());
            #[cfg(test)]
            pose_hold_sabotage();
            self.ownership.load(Ordering::SeqCst)
        };
        // The mailbox lock is released before the source label is published.
        // The compare-exchange is keyed on the whole ownership word read under
        // the lock: a `set_tracking` publication bumps the generation and
        // clears the mailbox under that same lock, so a lost exchange means
        // this pose was discarded with the clear, and a won exchange can only
        // be overwritten by a later ownership decision that clears it again.
        let _ = self.ownership.compare_exchange(
            ownership,
            ownership_relabel(ownership, SOURCE_IPC),
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
        Ok(())
    }

    /// The selected side. `O(1)` and lock-free: the render callback reads
    /// this every block, and a blocked `DaemonState` must not stall audio.
    pub fn ab_side(&self) -> AbSide {
        AbSide::from_code(self.ab_side_value.load(Ordering::SeqCst))
    }

    /// The manual match trim in dB, independent of the selected side. The
    /// render path adds it to the automatic level match before converting;
    /// like [`Self::ab_side`] this is a lock-free read.
    pub fn match_gain_db(&self) -> f64 {
        f64::from_bits(self.match_gain_db_bits.load(Ordering::SeqCst))
    }

    /// Live output trim in dB. Range-checked like the manual match trim; the
    /// render callback reads it without the state lock and ramps to it over the
    /// next block, so a change never produces a click.
    pub fn set_output_gain_db(&self, db: f64) -> Result<(), String> {
        if !db.is_finite() || db.abs() > MAX_OUTPUT_GAIN_DB {
            return Err(format!(
                "output gain {db} dB is not finite or exceeds ±{MAX_OUTPUT_GAIN_DB} dB"
            ));
        }
        if live_command_sabotage() {
            // Sabotage: acknowledge the command without publishing it, the
            // silent no-op the typed command exists to prevent. The red leg is
            // `live_control_commands_round_trip_and_apply` in this module.
            return Ok(());
        }
        self.output_gain_db_bits
            .store(db.to_bits(), Ordering::SeqCst);
        self.update(|state| state.output_gain_db = db);
        Ok(())
    }

    /// The live output trim in dB, lock-free for the render callback.
    pub fn output_gain_db(&self) -> f64 {
        f64::from_bits(self.output_gain_db_bits.load(Ordering::SeqCst))
    }

    /// Linear trim the operator set: unity on A, dB-to-linear on B. This is
    /// the manual component only; the automatic A/B match lives in the render
    /// path because only it can measure loudness.
    pub fn applied_gain(&self) -> f64 {
        let state = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match state.ab_side {
            AbSide::A => 1.0,
            AbSide::B => 10f64.powf(state.match_gain_db / 20.0),
        }
    }
}

/// One parsed request line.
#[derive(Debug, PartialEq)]
pub struct Request {
    pub id: Option<u64>,
    pub command: Command,
}

#[derive(Debug, PartialEq)]
pub enum Command {
    State,
    Recenter,
    SetAbSide(AbSide),
    SetMatchGainDb(f64),
    /// Live output trim; applied on the next block after the limiter.
    SetOutputGainDb(f64),
    /// Enumerate the daemon's selectable rooms and heads.
    ListSources,
    /// Rebuild the chain on a room preset while playback runs.
    SetRoom(String),
    /// Rebuild the chain on a head while playback runs. Refused by name when
    /// the XTC canceller is armed or the rebuild would change latency.
    SetHead(String),
    /// Selecting any renderer but the active one is refused typed: the chain
    /// cannot be rebuilt live.
    SetRenderer(String),
    SetPose(PoseState),
    /// Stage a live canceller rebuild for the next render block. All four
    /// knobs are required: a document, not a delta.
    SetXtc(XtcSpec),
    SetTracking {
        enabled: bool,
        addr: String,
        stale_ms: u64,
    },
    Subscribe {
        hz: u32,
    },
    Unsubscribe,
    /// Ask the daemon to shut down cleanly. The reply is written before the
    /// run loop observes the request, so the client always sees the snapshot.
    Shutdown,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ParseError {
    Malformed(String),
    UnsupportedVersion { got: u64, expected: u64 },
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Malformed(detail) => write!(f, "malformed request: {detail}"),
            Self::UnsupportedVersion { got, expected } => write!(
                f,
                "unsupported protocol version {got}; this daemon speaks version {expected}"
            ),
        }
    }
}

fn number(obj: &serde_json::Map<String, Value>, key: &str) -> Result<f64, ParseError> {
    obj.get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| ParseError::Malformed(format!("`{key}` must be a number")))
}

fn text<'a>(obj: &'a serde_json::Map<String, Value>, key: &str) -> Result<&'a str, ParseError> {
    obj.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| ParseError::Malformed(format!("`{key}` must be a string")))
}

/// Parse one request line. Unknown fields are ignored; unknown commands and
/// missing/ill-typed fields are errors, never defaults.
pub fn parse_request(line: &str) -> Result<Request, ParseError> {
    let value: Value = serde_json::from_str(line)
        .map_err(|error| ParseError::Malformed(format!("not JSON: {error}")))?;
    let object = value
        .as_object()
        .ok_or_else(|| ParseError::Malformed("request must be a JSON object".into()))?;
    let version = object
        .get("v")
        .and_then(Value::as_u64)
        .ok_or_else(|| ParseError::Malformed("`v` must be an integer".into()))?;
    if version != PROTOCOL_VERSION {
        return Err(ParseError::UnsupportedVersion {
            got: version,
            expected: PROTOCOL_VERSION,
        });
    }
    let id = match object.get("id") {
        None => None,
        Some(value) => Some(
            value
                .as_u64()
                .ok_or_else(|| ParseError::Malformed("`id` must be an integer".into()))?,
        ),
    };
    let cmd = object
        .get("cmd")
        .and_then(Value::as_str)
        .ok_or_else(|| ParseError::Malformed("`cmd` must be a string".into()))?;
    let command = match cmd {
        "state" => Command::State,
        "recenter" => Command::Recenter,
        "set_ab_side" => {
            let side = object
                .get("side")
                .and_then(Value::as_str)
                .ok_or_else(|| ParseError::Malformed("`side` must be \"a\" or \"b\"".into()))?;
            Command::SetAbSide(AbSide::parse(side).ok_or_else(|| {
                ParseError::Malformed(format!("unknown side `{side}` (expected a or b)"))
            })?)
        }
        "set_match_gain_db" => Command::SetMatchGainDb(number(object, "db")?),
        "set_output_gain_db" => Command::SetOutputGainDb(number(object, "db")?),
        "list_sources" => Command::ListSources,
        "set_room" => Command::SetRoom(text(object, "target")?.to_string()),
        "set_head" => Command::SetHead(text(object, "target")?.to_string()),
        "set_renderer" => Command::SetRenderer(text(object, "renderer")?.to_string()),
        "set_pose" => Command::SetPose(PoseState {
            x_cm: number(object, "x_cm")?,
            y_cm: number(object, "y_cm")?,
            z_cm: number(object, "z_cm")?,
            yaw_deg: number(object, "yaw_deg")?,
            pitch_deg: number(object, "pitch_deg")?,
            roll_deg: number(object, "roll_deg")?,
        }),
        "set_xtc" => {
            let spec = XtcSpec {
                span_deg: number(object, "span_deg")?,
                dist_m: number(object, "dist_m")?,
                reg_beta: number(object, "reg_beta")?,
                bass_hz: number(object, "bass_hz")?,
            };
            spec.validate().map_err(ParseError::Malformed)?;
            Command::SetXtc(spec)
        }
        "set_tracking" => {
            let enabled = object
                .get("enabled")
                .and_then(Value::as_bool)
                .ok_or_else(|| ParseError::Malformed("`enabled` must be true or false".into()))?;
            let addr = object
                .get("addr")
                .and_then(Value::as_str)
                .ok_or_else(|| ParseError::Malformed("`addr` must be a socket address".into()))?;
            if tracking_tcp_refuse_sabotage() {
                // Sabotage: restore the pre-Phase-B SocketAddr-only validator.
                addr.parse::<std::net::SocketAddr>().map_err(|error| {
                    ParseError::Malformed(format!(
                        "`addr` {addr:?} is not a socket address: {error}"
                    ))
                })?;
            } else {
                let (_, endpoint) =
                    abras_core::tracking::parse_tracking_addr(addr).map_err(|detail| {
                        ParseError::Malformed(format!("`addr` {addr:?}: {detail}"))
                    })?;
                endpoint.parse::<std::net::SocketAddr>().map_err(|error| {
                    ParseError::Malformed(format!(
                        "`addr` {addr:?} is not a tracking endpoint: {error}"
                    ))
                })?;
            }
            let stale_ms = object
                .get("stale_ms")
                .and_then(Value::as_u64)
                .ok_or_else(|| ParseError::Malformed("`stale_ms` must be an integer".into()))?;
            if !(10..=5000).contains(&stale_ms) {
                return Err(ParseError::Malformed(format!(
                    "`stale_ms` must be in 10..=5000, got {stale_ms}"
                )));
            }
            Command::SetTracking {
                enabled,
                addr: addr.to_string(),
                stale_ms,
            }
        }
        "subscribe" => {
            let hz = match object.get("hz") {
                None => DEFAULT_PUSH_HZ,
                Some(value) => value
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| ParseError::Malformed("`hz` must be an integer".into()))?,
            };
            if hz == 0 || hz > MAX_PUSH_HZ {
                return Err(ParseError::Malformed(format!(
                    "`hz` must be in 1..={MAX_PUSH_HZ}, got {hz}"
                )));
            }
            Command::Subscribe { hz }
        }
        "unsubscribe" => Command::Unsubscribe,
        "shutdown" => Command::Shutdown,
        other => {
            return Err(ParseError::Malformed(format!(
                "unknown command `{other}` (state, recenter, set_ab_side, set_match_gain_db, set_output_gain_db, list_sources, set_room, set_head, set_renderer, set_pose, set_xtc, set_tracking, subscribe, unsubscribe, shutdown)"
            )));
        }
    };
    Ok(Request { id, command })
}

/// `ABRAS_SABOTAGE_PIPEWIRE_WIRE_KEY=<name>`: omit that top-level key from
/// every emitted state object, so the wire pins go red. Value-typed (a key
/// name, not a `1`/`true` boolean). Its red leg is the unit test
/// `every_state_key_crosses_the_wire_with_its_own_value` in this module, so a
/// `cfg(test)` build is enough and production compiles both the read and the
/// name out (`tests/ipc_socket.rs` never sets this variable).
fn wire_key_sabotage() -> Option<&'static str> {
    #[cfg(test)]
    {
        static KEY: OnceLock<Option<String>> = OnceLock::new();
        KEY.get_or_init(|| std::env::var("ABRAS_SABOTAGE_PIPEWIRE_WIRE_KEY").ok())
            .as_deref()
    }
    #[cfg(not(test))]
    {
        None
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_LIVE_COMMAND=1`: acknowledge
/// [`ControlState::set_output_gain_db`] without publishing the value — the
/// silent no-op the typed live commands exist to prevent. The red leg is
/// `live_control_commands_round_trip_and_apply` in this module, so a test-only
/// build is enough and production compiles the leg out.
fn live_command_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_LIVE_COMMAND")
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

/// `ABRAS_SABOTAGE_PIPEWIRE_STATE_OMIT_TRANSDUCER=1`: keep the additive
/// `transducer` object off the wire even when an assessment exists, so the
/// state-snapshot test goes red. Read once per process; test-only.
fn state_omit_transducer_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_STATE_OMIT_TRANSDUCER")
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

/// `true` restores the pre-Phase-B 12-key tracking object (missing-key red leg
/// for `state_tracking_exposes_the_v2_contract`). Test-only: the exercising test
/// is a unit test in this module, so production and integration builds compile
/// the leg out. Cached once per process; only an explicit `1`/`true` enables it,
/// so a gate exporting every flag as `0` cannot perturb the wire.
fn tracking_telemetry_omit_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_TRACKING_TELEMETRY")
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

/// `true` reports all-false readiness (readiness red leg for
/// `tracking_settings_publish_startup_readiness`). Test-only, cached, and only
/// an explicit `1`/`true` enables it.
fn tracking_ready_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_TRACKING_READY")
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

/// `true` restores the SocketAddr-only `set_tracking` validator (tcp red leg for
/// `set_tracking_accepts_tcp_and_refuses_unknown_transports`). Test-only, cached,
/// and only an explicit `1`/`true` enables it.
fn tracking_tcp_refuse_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_TRACKING_TCP_REFUSE")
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

/// `true` restores the pre-Phase-B raw endpoint comparison (the echoed string
/// had to equal the bound string byte for byte), reddening the TCP echo
/// normalization test `set_tracking_tcp_echo_matches_the_bound_peer`. Test-only,
/// cached, and only an explicit `1`/`true` enables it.
fn tracking_endpoint_raw_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_TRACKING_ENDPOINT_RAW")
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

/// `ABRAS_SABOTAGE_POSE_HOLD_US`: test-only microseconds. When set to N > 0,
/// [`ControlState::set_pose`] sleeps N microseconds inside its mailbox
/// critical section and [`ControlState::take_pose`] reverts to the pre-A2
/// blocking `lock()`. The gate `render_drain_never_blocks_more_than_one_quantum`
/// is green at the try-lock drain and must red at 50_000 µs, one 1024-frame
/// quantum being 21.3 ms at 48 kHz.
#[cfg(test)]
fn pose_hold_sabotage_us() -> Option<u64> {
    std::env::var("ABRAS_SABOTAGE_POSE_HOLD_US")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|micros| *micros > 0)
}

/// Sleep for [`pose_hold_sabotage_us`] while the caller holds the mailbox.
#[cfg(test)]
fn pose_hold_sabotage() {
    if let Some(micros) = pose_hold_sabotage_us() {
        thread::sleep(Duration::from_micros(micros));
    }
}

/// Test-only handler gate: while a gate is installed, the request line whose
/// text contains the gate's marker pauses at the top of [`respond`] until the
/// test releases it. This lets the slow-handler idle regression advance an
/// injected clock through a handler with no real work and no sleep.
#[cfg(test)]
mod handler_gate {
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::sync::{Mutex, OnceLock};
    use std::time::Duration;

    type Gate = (String, Sender<()>, Receiver<()>);

    static GATE: OnceLock<Mutex<Option<Gate>>> = OnceLock::new();

    fn slot() -> &'static Mutex<Option<Gate>> {
        GATE.get_or_init(|| Mutex::new(None))
    }

    fn unlock(mutex: &Mutex<Option<Gate>>) -> std::sync::MutexGuard<'_, Option<Gate>> {
        mutex
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Install a gate for lines containing `marker`. Returns the channel that
    /// reports "handler entered" and the sender that releases the handler.
    #[cfg_attr(windows, allow(dead_code))]
    pub(crate) fn install(marker: &str) -> (Receiver<()>, Sender<()>) {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        *unlock(slot()) = Some((marker.to_string(), entered_tx, release_rx));
        (entered_rx, release_tx)
    }

    #[cfg_attr(windows, allow(dead_code))]
    pub(crate) fn clear() {
        *unlock(slot()) = None;
    }

    /// Called from [`respond`]: a matching line reports entry and waits for the
    /// release. The wait is bounded so a broken test cannot wedge the suite.
    pub(crate) fn wait_if_matching(line: &str) {
        let gate = {
            let mut slot = unlock(slot());
            match slot.as_ref() {
                Some((marker, _, _)) if line.contains(marker.as_str()) => slot.take(),
                _ => None,
            }
        };
        if let Some((_, entered, release)) = gate {
            let _ = entered.send(());
            let _ = release.recv_timeout(Duration::from_secs(30));
        }
    }
}

/// `ABRAS_SABOTAGE_POSE_PUBLISH_LOCK=1`: test-only. Restores the pre-A2
/// publish, which took the `DaemonState` lock per block, so
/// `telemetry_publish_never_waits_for_the_state_lock` reds.
#[cfg(test)]
fn publish_lock_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_POSE_PUBLISH_LOCK")
            .ok()
            .as_deref(),
        Some("1") | Some("true")
    )
}

/// One `stage` string; `None` is `"none"`, never an omitted key.
fn stage_name(stage: Option<StaleStage>) -> &'static str {
    match stage {
        None => "none",
        Some(StaleStage::Active) => "active",
        Some(StaleStage::Hold) => "hold",
        Some(StaleStage::Decay) => "decay",
    }
}

/// The full `state.tracking` object. Every key is present in every reply and
/// telemetry push; only `confidence`, `transport` and `last_error` may be null.
fn tracking_value(tracking: &DaemonTracking) -> Value {
    let ready = if tracking_ready_sabotage() {
        TrackingReady::default()
    } else {
        tracking.ready
    };
    let mut value = json!({
        "enabled": tracking.enabled,
        "source": tracking.source,
        "addr": tracking.addr,
        "stale_ms": tracking.stale_ms,
        "stage": stage_name(tracking.stage),
        "confidence": tracking.confidence,
        "accepted": tracking.accepted,
        "rejected": tracking.rejected,
        "io_errors": tracking.io_errors,
        "outliers": tracking.outliers,
        "speed_rejected": tracking.speed_rejected,
        "low_confidence": tracking.low_confidence,
        "changed": tracking.changed,
        "unchanged": tracking.unchanged,
        "dropped_stale": tracking.dropped_stale,
        "stale_clears": tracking.stale_clears,
        "submit_errors": tracking.submit_errors,
        "connected": tracking.connected,
        "transport": tracking.transport,
        "ready": {
            "bound": ready.bound,
            "plus_renderer": ready.plus_renderer,
            "room": ready.room,
            "rate_48k": ready.rate_48k,
        },
        "last_error": tracking.last_error,
    });
    if tracking_telemetry_omit_sabotage() {
        let object = value.as_object_mut().expect("tracking is an object");
        for key in [
            "stage",
            "confidence",
            "outliers",
            "speed_rejected",
            "low_confidence",
            "submit_errors",
            "connected",
            "transport",
            "ready",
        ] {
            object.remove(key);
        }
    }
    value
}

/// The state object as it appears on the wire.
pub fn state_value(state: &DaemonState) -> Value {
    let mut value = json!({
        "ab_side": state.ab_side.as_str(),
        "match_gain_db": state.match_gain_db,
        "output_gain_db": state.output_gain_db,
        "pose": {
            "x_cm": state.pose.x_cm,
            "y_cm": state.pose.y_cm,
            "z_cm": state.pose.z_cm,
            "yaw_deg": state.pose.yaw_deg,
            "pitch_deg": state.pose.pitch_deg,
            "roll_deg": state.pose.roll_deg,
        },
        "tracking": tracking_value(&state.tracking),
        "blocks": state.blocks,
        "input_frames": state.input_frames,
        "output_frames": state.output_frames,
        "overrun_frames": state.overrun_frames,
        "underrun_frames": state.underrun_frames,
        "format_errors": state.format_errors,
        "peak_l": state.peak_l,
        "peak_r": state.peak_r,
        "integrated_lufs": state.integrated_lufs,
        "level_match_db": state.level_match_db,
        "bypass_delay_samples": state.bypass_delay_samples,
        "rendered_blocks": state.rendered_blocks,
        "crossfade_samples": state.crossfade_samples,
        "latency_samples": state.latency_samples,
        "sample_rate": state.sample_rate,
        "quantum": state.quantum,
        "renderer": state.renderer,
        "profile": state.profile,
        "nupola_active": state.nupola_active,
        "capture_state": state.capture_state,
        "playback_state": state.playback_state,
    });
    if let Some(transducer) = &state.transducer
        && !state_omit_transducer_sabotage()
        && let Ok(encoded) = serde_json::to_value(transducer)
        && let Some(object) = value.as_object_mut()
    {
        object.insert("transducer".to_string(), encoded);
    }
    if let Some(xtc) = &state.xtc
        && let Some(object) = value.as_object_mut()
    {
        object.insert(
            "xtc".to_string(),
            json!({
                "span_deg": xtc.span_deg,
                "dist_m": xtc.dist_m,
                "reg_beta": xtc.reg_beta,
                "bass_hz": xtc.bass_hz,
                "latency_samples": xtc.latency_samples,
                "generation": xtc.generation,
            }),
        );
    }
    if let Some(key) = wire_key_sabotage()
        && let Some(object) = value.as_object_mut()
    {
        object.remove(key);
    }
    value
}

/// `{"v":1,"id":…,"ok":true,"state":{…}}`, newline-terminated.
pub fn ok_reply(id: Option<u64>, state: &DaemonState) -> String {
    let mut line = json!({
        "v": PROTOCOL_VERSION,
        "id": id,
        "ok": true,
        "state": state_value(state),
    })
    .to_string();
    line.push('\n');
    line
}

/// An `ok` reply that carries one extra v1 payload key (`sources`,
/// `active`) beside the mandatory `state`, so a v1 control client keeps its
/// snapshot and gets the live-chain detail in the same line.
fn ok_reply_extra(id: Option<u64>, state: &DaemonState, key: &str, value: Value) -> String {
    let mut reply = json!({
        "v": PROTOCOL_VERSION,
        "id": id,
        "ok": true,
        "state": state_value(state),
    });
    if let Some(object) = reply.as_object_mut() {
        object.insert(key.to_string(), value);
    }
    let mut line = reply.to_string();
    line.push('\n');
    line
}

/// A v1 refusal with the relay plane's named code beside the message, so a
/// live-selection client can branch on `unknown_room`/`head_locked_by_xtc`
/// instead of parsing prose. Additive: `error` alone is still the v1 shape.
fn error_reply_code(id: Option<u64>, message: &str, code: relay_wire::ErrorCode) -> String {
    let mut line = json!({
        "v": PROTOCOL_VERSION,
        "id": id,
        "ok": false,
        "error": message,
        "code": code.as_str(),
    })
    .to_string();
    line.push('\n');
    line
}

fn sources_value(sources: &relay_wire::Sources) -> Value {
    let rooms: Vec<Value> = sources
        .rooms
        .iter()
        .map(|room| json!({"id": room.id, "label": room.label}))
        .collect();
    let heads: Vec<Value> = sources
        .heads
        .iter()
        .map(|head| json!({"id": head.id, "kind": head.kind}))
        .collect();
    json!({"rooms": rooms, "heads": heads})
}

fn active_value(active: &relay_wire::ActiveChain) -> Value {
    let mut value = json!({
        "generation": active.generation,
        "latency_samples": active.latency_samples,
    });
    if let Some(object) = value.as_object_mut() {
        object.insert(active.kind.to_string(), json!(active.id));
    }
    value
}

/// `{"v":1,"id":…,"ok":false,"error":"…"}`, newline-terminated.
pub fn error_reply(id: Option<u64>, message: &str) -> String {
    let mut line = json!({
        "v": PROTOCOL_VERSION,
        "id": id,
        "ok": false,
        "error": message,
    })
    .to_string();
    line.push('\n');
    line
}

/// `{"v":1,"event":"telemetry","state":{…}}`, newline-terminated.
pub fn telemetry_event(state: &DaemonState) -> String {
    let mut line = json!({
        "v": PROTOCOL_VERSION,
        "event": "telemetry",
        "state": state_value(state),
    })
    .to_string();
    line.push('\n');
    line
}

// ---------------------------------------------------------------------------
// Local transport: Unix domain sockets or Windows named pipes.
// ---------------------------------------------------------------------------

/// Named-pipe buffer hint for both directions. Windows clips and aligns it;
/// 64 KiB is the largest single relay payload.
#[cfg(windows)]
const PIPE_BUFFER_HINT_BYTES: u32 = 64 * 1024;

/// How long a Windows read loop parks when the nonblocking pipe has no data.
/// Named pipes have no socket-style receive timeout, so this replaces the
/// wait `set_read_timeout` performs on Unix.
#[cfg(windows)]
const PIPE_POLL_QUANTUM: Duration = Duration::from_millis(5);

/// Park after a `WouldBlock`/`TimedOut` read. On Unix the blocking read
/// already waited inside its socket timeout, so this does nothing.
fn poll_pause() {
    #[cfg(windows)]
    thread::sleep(PIPE_POLL_QUANTUM);
}

/// One accepted control/PCM connection: a Unix stream socket on Unix, the
/// server side of a byte-mode named pipe on Windows. The protocol code below
/// is written once against `Read` + `Write`; this wrapper and
/// [`LocalListener`] are its only platform dependency.
struct LocalStream {
    #[cfg(unix)]
    inner: UnixStream,
    #[cfg(windows)]
    inner: interprocess::os::windows::named_pipe::DuplexPipeStream<
        interprocess::os::windows::named_pipe::pipe_mode::Bytes,
    >,
}

impl Read for LocalStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.inner.read(buf)
    }
}

impl Write for LocalStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

impl LocalStream {
    /// Adopt one side of an in-process Unix socket pair (tests only).
    #[cfg(all(test, unix))]
    fn from_unix(stream: UnixStream) -> Self {
        Self { inner: stream }
    }

    /// Connect as a client, for the loopback tests that inject a fake peer.
    #[cfg(all(test, unix))]
    fn connect(path: &Path) -> std::io::Result<Self> {
        Ok(Self {
            inner: UnixStream::connect(path)?,
        })
    }

    /// Windows loopback connect. A five-second wait mode keeps a broken
    /// server from wedging the test suite; the production client lives in
    /// `abras-relay-protocol`, not here.
    #[cfg(all(test, windows))]
    fn connect(path: &Path) -> std::io::Result<Self> {
        use interprocess::ConnectWaitMode;
        use interprocess::os::windows::named_pipe::{DuplexPipeStream, pipe_mode::Bytes};
        Ok(Self {
            inner: DuplexPipeStream::<Bytes>::connect_by_path_with_wait_mode(
                path,
                ConnectWaitMode::Timeout(Duration::from_secs(5)),
            )?,
        })
    }

    /// Set the receive timeout. Windows named pipes do not implement I/O
    /// timeouts; accepted streams are nonblocking and every read loop calls
    /// [`poll_pause`] on `WouldBlock`, which is the same observable behavior.
    fn set_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        #[cfg(unix)]
        {
            self.inner.set_read_timeout(timeout)
        }
        #[cfg(windows)]
        {
            let _ = timeout;
            Ok(())
        }
    }

    fn set_write_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        #[cfg(unix)]
        {
            self.inner.set_write_timeout(timeout)
        }
        #[cfg(windows)]
        {
            let _ = timeout;
            Ok(())
        }
    }
}

/// The control/PCM listener: a Unix domain socket on Unix, a Windows named
/// pipe listener with its security policy built at creation on Windows.
struct LocalListener {
    #[cfg(unix)]
    inner: UnixListener,
    #[cfg(windows)]
    inner: interprocess::os::windows::named_pipe::PipeListener<
        interprocess::os::windows::named_pipe::pipe_mode::Bytes,
        interprocess::os::windows::named_pipe::pipe_mode::Bytes,
    >,
}

impl LocalListener {
    /// Adopt an already-bound Unix listener (the connection-cap test binds
    /// one itself to control the backlog).
    #[cfg(unix)]
    fn from_unix(listener: UnixListener) -> Self {
        Self { inner: listener }
    }

    fn accept(&self) -> std::io::Result<LocalStream> {
        #[cfg(unix)]
        let stream = {
            let (stream, _addr) = self.inner.accept()?;
            LocalStream { inner: stream }
        };
        #[cfg(windows)]
        let stream = LocalStream {
            inner: self.inner.accept()?,
        };
        if sabotage("ABRAS_SABOTAGE_PIPEWIRE_TRANSPORT_DROP") {
            // Sabotage: drop the accepted peer instead of serving it, so the
            // loopback transport test goes red.
            drop(stream);
            return Err(std::io::Error::new(
                ErrorKind::ConnectionAborted,
                "sabotage: accepted peer dropped",
            ));
        }
        Ok(stream)
    }
}

/// What `stop`/`Drop` must remove: the socket file's inode identity on Unix;
/// nothing on Windows, where closing the last handle releases the pipe name.
#[cfg(unix)]
type BoundId = SocketId;
#[cfg(windows)]
type BoundId = ();

/// Why the control socket could not be served.
#[derive(Debug, thiserror::Error)]
pub enum IpcError {
    #[error("control socket `{0}` already has a live listener; refusing to replace it")]
    AlreadyRunning(String),
    #[error("control socket path `{0}` exists and is not a socket")]
    PathInUse(String),
    #[error("control socket I/O: {0}")]
    Io(#[from] std::io::Error),
}

/// Identity of the socket file a server bound. `stop`/`Drop` unlink the path
/// only while it still names this inode, so a server that lost the path to a
/// later bind never removes the replacement.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SocketId {
    dev: u64,
    ino: u64,
}

#[cfg(unix)]
fn socket_id(path: &Path) -> std::io::Result<SocketId> {
    let meta = std::fs::symlink_metadata(path)?;
    Ok(SocketId {
        dev: meta.dev(),
        ino: meta.ino(),
    })
}

/// Remove `path` only while it still names `id`'s inode.
#[cfg(unix)]
fn unlink_socket(path: &Path, id: SocketId) {
    if sabotage("ABRAS_SABOTAGE_PIPEWIRE_UNLINK_ANY") {
        let _ = std::fs::remove_file(path);
        return;
    }
    let ours = std::fs::symlink_metadata(path)
        .map(|meta| meta.file_type().is_socket() && meta.dev() == id.dev && meta.ino() == id.ino)
        .unwrap_or(false);
    if ours {
        let _ = std::fs::remove_file(path);
    }
}

/// Spawn an accept thread after a reservation handed over its socket parts.
/// A failed spawn must not leave a stale socket behind: the reservation was
/// already consumed, so its `Drop` no longer owns the path, and the listener
/// inside the dropped closure is not enough to release a Unix socket file.
fn spawn_accept_thread(
    path: &Path,
    id: BoundId,
    spawn: impl FnOnce() -> std::io::Result<thread::JoinHandle<()>>,
) -> Result<thread::JoinHandle<()>, IpcError> {
    match spawn() {
        Ok(thread) => Ok(thread),
        Err(error) => {
            #[cfg(unix)]
            unlink_socket(path, id);
            #[cfg(not(unix))]
            {
                let _ = (path, id);
            }
            Err(IpcError::Io(error))
        }
    }
}

/// The lock file that serializes [`bind_listener`]'s check-clear-bind sequence
/// between daemons sharing one runtime directory. It is deliberately left in
/// place: unlinking a lock file reopens the classic race where a waiter holds
/// the old inode while a third process locks a fresh one.
#[cfg(unix)]
fn bind_lock_path(path: &Path) -> PathBuf {
    let mut bytes = path.as_os_str().as_bytes().to_vec();
    bytes.extend_from_slice(b".lock");
    PathBuf::from(std::ffi::OsString::from_vec(bytes))
}

/// Take the exclusive bind lock. `ABRAS_SABOTAGE_PIPEWIRE_BIND_LOCK=1` skips the
/// lock and restores the check-clear-bind TOCTOU.
#[cfg(unix)]
fn acquire_bind_lock(path: &Path) -> Result<std::fs::File, IpcError> {
    let lock_path = bind_lock_path(path);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        // The lock file is an inode, not content: never truncate or rewrite it.
        .truncate(false)
        .open(&lock_path)?;
    let _ = std::fs::set_permissions(&lock_path, std::fs::Permissions::from_mode(0o600));
    if !sabotage("ABRAS_SABOTAGE_PIPEWIRE_BIND_LOCK") {
        file.lock()?;
    }
    Ok(file)
}

/// A running accept loop. [`IpcServer::stop`] signals, joins, and unlinks;
/// dropping without it still signals (the loop exits within one 20 ms poll)
/// and unlinks, but does not join.
pub struct IpcServer {
    shutdown: Arc<AtomicBool>,
    /// Accepted control connections currently being served. The run loop polls
    /// this through [`Self::connection_gauge`] for its idle-exit predicate; the
    /// accept loop increments it before spawning a handler and
    /// [`ConnectionSlot`] decrements it when that handler returns.
    connections: Arc<AtomicUsize>,
    /// Read by `stop`/`Drop` to unlink by inode identity on Unix; Windows
    /// releases the pipe name when the last handle closes.
    #[cfg_attr(windows, allow(dead_code))]
    path: PathBuf,
    /// The bound socket file's inode identity; `()` on Windows, where the
    /// kernel owns the pipe name and closing the last handle releases it.
    #[cfg_attr(windows, allow(dead_code))]
    id: BoundId,
    thread: Option<thread::JoinHandle<()>>,
}

impl IpcServer {
    /// Bind `path` and serve it on a worker thread. Fails rather than replacing
    /// a socket another process is accepting on.
    ///
    /// This form serves the version-1 plane plus the version-2 relay commands
    /// that need no renderer (`relay_hello`, subscriptions, meter reset); the
    /// selector commands answer `protocol_error`. [`Self::start_with_relay`]
    /// attaches the live chain.
    pub fn start(path: &Path, control: Arc<ControlState>) -> Result<Self, IpcError> {
        Self::start_on(reserve_socket(path)?, control)
    }

    /// Serve a socket [`reserve_socket`] bound earlier, with the version-1
    /// plane plus the relay commands that need no renderer. Mirrors
    /// [`Self::start`]; use it when the bind must precede a long startup
    /// build.
    pub fn start_on(
        reservation: SocketReservation,
        control: Arc<ControlState>,
    ) -> Result<Self, IpcError> {
        let snapshot = control.snapshot();
        let relay = RelayState::from_snapshot(
            snapshot.sample_rate,
            snapshot.quantum,
            snapshot.latency_samples as u32,
        );
        Self::start_with_relay_on(reservation, control, relay)
    }

    /// Bind `path` and serve both control planes against `relay`.
    pub fn start_with_relay(
        path: &Path,
        control: Arc<ControlState>,
        relay: Arc<RelayState>,
    ) -> Result<Self, IpcError> {
        Self::start_with_relay_on(reserve_socket(path)?, control, relay)
    }

    /// Serve a socket [`reserve_socket`] bound earlier.
    ///
    /// Use this when the caller must bind before a long startup build: clients
    /// can connect against the reservation's backlog, but every command is
    /// answered by the state passed here, which is only served once this call
    /// starts the accept loop.
    pub fn start_with_relay_on(
        reservation: SocketReservation,
        control: Arc<ControlState>,
        relay: Arc<RelayState>,
    ) -> Result<Self, IpcError> {
        let (listener, path, id) = reservation.into_serving_parts();
        let shutdown = Arc::new(AtomicBool::new(false));
        let connections = Arc::new(AtomicUsize::new(0));
        let thread = {
            let shutdown = shutdown.clone();
            let connections = connections.clone();
            spawn_accept_thread(&path, id, move || {
                thread::Builder::new()
                    .name("abras-ipc".to_string())
                    .spawn(move || accept_loop(listener, control, relay, shutdown, connections))
            })?
        };
        Ok(Self {
            shutdown,
            connections,
            path,
            id,
            thread: Some(thread),
        })
    }

    /// Live control-connection gauge for the run loop's idle-exit predicate.
    /// The accept loop bumps it before a handler thread is spawned and the
    /// handler's `ConnectionSlot` drops it back on return (including a failed
    /// spawn), so `0` means no client can currently send a command. This is the
    /// gauge `run.rs` polls before reaping an idle daemon.
    #[must_use]
    pub fn connection_gauge(&self) -> Arc<AtomicUsize> {
        self.connections.clone()
    }

    /// Stop accepting, join the accept loop, and (on Unix) remove the socket
    /// file if it is still the one this server bound.
    pub fn stop(mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        #[cfg(unix)]
        unlink_socket(&self.path, self.id);
    }
}

impl Drop for IpcServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        #[cfg(unix)]
        unlink_socket(&self.path, self.id);
    }
}

/// Remove a stale socket file before binding. `NotFound` is success: a
/// concurrent remover (or a stale-clean by a peer between the metadata probe
/// and this call) already produced the state the bind needs, and failing here
/// would turn a harmless race into a daemon start failure.
#[cfg(unix)]
fn clear_stale_socket(path: &Path) -> Result<(), IpcError> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(IpcError::Io(error)),
    }
}

#[cfg(unix)]
fn bind_listener(path: &Path) -> Result<(LocalListener, SocketId), IpcError> {
    // Serialize probe-clear-bind. Without this lock two daemons starting
    // against one stale socket can interleave so that the second unlinks the
    // first's freshly bound socket and binds over it, leaving two listeners.
    let _lock = acquire_bind_lock(path)?;
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            // A regular file (or a symlink, which `symlink_metadata` reports
            // without following) is never deleted by mistake.
            if !meta.file_type().is_socket() {
                return Err(IpcError::PathInUse(path.display().to_string()));
            }
            // A live listener means another daemon owns this runtime; its
            // socket must survive. A stale socket file (connect refused) is
            // ours to clear while the bind lock is held.
            // `ABRAS_SABOTAGE_PIPEWIRE_BIND_TAKEOVER=1` skips the live probe so
            // the second daemon binds over a live one and
            // `a_second_daemon_is_refused_on_a_live_endpoint` goes red.
            if UnixStream::connect(path).is_ok()
                && !sabotage("ABRAS_SABOTAGE_PIPEWIRE_BIND_TAKEOVER")
            {
                return Err(IpcError::AlreadyRunning(path.display().to_string()));
            }
            clear_stale_socket(path)?;
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(IpcError::Io(error)),
    }
    let listener = UnixListener::bind(path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    listener.set_nonblocking(true)?;
    let id = socket_id(path)?;
    Ok((LocalListener::from_unix(listener), id))
}

/// The named-pipe creation options. Security is explicit, never defaulted:
///
/// * `security_descriptor` is a protected DACL (`D:P`, no inherited ACEs)
///   granting full access to LocalSystem (`SY`) and to the pipe's owner
///   (`OW`, the creating user's token SID) and to no one else. A second local
///   account has no ACE and is denied at connect; because an `OW` ACE is
///   present, it replaces the implicit owner grant instead of widening it.
/// * `accept_remote(false)` makes `CreateNamedPipeW` set
///   `PIPE_REJECT_REMOTE_CLIENTS`, so `\\host\pipe\<name>` is not reachable.
/// * `nonblocking(true)` gives the accept loop and every accepted stream the
///   same `WouldBlock` polling the Unix listener has.
/// * `instance_limit` covers the handler cap plus the one connection that is
///   accepted only to be refused.
#[cfg(windows)]
fn pipe_listener_options(
    path: &Path,
) -> std::io::Result<interprocess::os::windows::named_pipe::PipeListenerOptions<'_>> {
    use interprocess::os::windows::named_pipe::{PipeListenerOptions, PipeMode};
    use interprocess::os::windows::security_descriptor::SecurityDescriptor;

    let descriptor =
        SecurityDescriptor::deserialize(widestring::u16cstr!("D:P(A;;GA;;;SY)(A;;GA;;;OW)"))?;
    Ok(PipeListenerOptions::new()
        .path(path)
        .mode(PipeMode::Bytes)
        .nonblocking(true)
        .accept_remote(false)
        .instance_limit(std::num::NonZeroU8::new(
            u8::try_from(MAX_CLIENT_CONNECTIONS + 1).unwrap_or(u8::MAX),
        ))
        .input_buffer_size_hint(PIPE_BUFFER_HINT_BYTES)
        .output_buffer_size_hint(PIPE_BUFFER_HINT_BYTES)
        .security_descriptor(Some(descriptor)))
}

#[cfg(windows)]
fn bind_listener(path: &Path) -> Result<(LocalListener, BoundId), IpcError> {
    let options = pipe_listener_options(path).map_err(IpcError::Io)?;
    // `interprocess` creates the first instance with
    // `FILE_FLAG_FIRST_PIPE_INSTANCE`, so a name another daemon owns fails
    // here with access-denied instead of silently joining it. That is the
    // Windows equivalent of the Unix probe-clear-bind lock, and it needs no
    // separate check.
    let listener = options
        .create_duplex::<interprocess::os::windows::named_pipe::pipe_mode::Bytes>()
        .map_err(|error| match error.kind() {
            ErrorKind::PermissionDenied | ErrorKind::AddrInUse => {
                IpcError::AlreadyRunning(path.display().to_string())
            }
            _ => IpcError::Io(error),
        })?;
    Ok((LocalListener { inner: listener }, ()))
}

/// A socket bound with the same stale-socket/lock-file rules as
/// [`bind_listener`], but not yet accepting.
///
/// The daemon binds the control and PCM endpoints before a long startup build
/// (a preset room can take minutes) and hands each reservation to
/// [`IpcServer::start_with_relay_on`] / [`PcmServer::start_with_relay_on`] once
/// the state the sockets will serve exists. A client that connects in between
/// completes against the listen backlog, so the GUI's start probe succeeds;
/// no command is answered until the server starts. Dropping an unserved
/// reservation releases the socket and (on Unix) unlinks it by inode identity.
pub struct SocketReservation {
    /// `None` once [`Self::into_serving_parts`] has handed the listener to a
    /// server; `Drop` then leaves the path to that server.
    listener: Option<LocalListener>,
    path: PathBuf,
    id: BoundId,
}

/// Bind `path` exactly as a server start would, without accepting on it.
///
/// `ABRAS_SABOTAGE_PIPEWIRE_RESERVE_UNLINK=1` removes the path right after the
/// bind, restoring the old bind-inside-start behavior where the socket only
/// appeared when the accept loop did; the reservation tests go red.
pub fn reserve_socket(path: &Path) -> Result<SocketReservation, IpcError> {
    let (listener, id) = bind_listener(path)?;
    #[cfg(unix)]
    if sabotage("ABRAS_SABOTAGE_PIPEWIRE_RESERVE_UNLINK") {
        std::fs::remove_file(path)?;
    }
    Ok(SocketReservation {
        listener: Some(listener),
        path: path.to_path_buf(),
        id,
    })
}

impl SocketReservation {
    /// Consume the reservation for a server that will serve it. The
    /// reservation is inert afterwards: its `Drop` no longer owns the path.
    fn into_serving_parts(mut self) -> (LocalListener, PathBuf, BoundId) {
        let listener = self
            .listener
            .take()
            .expect("a socket reservation is consumed by at most one server");
        (listener, std::mem::take(&mut self.path), self.id)
    }
}

impl Drop for SocketReservation {
    fn drop(&mut self) {
        // An unserved reservation must not leave a stale socket behind; a
        // consumed one has already handed its identity to the server.
        #[cfg(unix)]
        if self.listener.is_some() {
            unlink_socket(&self.path, self.id);
        }
    }
}

fn accept_loop(
    listener: LocalListener,
    control: Arc<ControlState>,
    relay: Arc<RelayState>,
    shutdown: Arc<AtomicBool>,
    connections: Arc<AtomicUsize>,
) {
    accept_loop_capped(
        listener,
        control,
        relay,
        shutdown,
        MAX_CLIENT_CONNECTIONS,
        connections,
    );
}

/// The accept loop proper. The cap and the shared gauge are parameters so the
/// unit tests can drive them with small values; production passes
/// [`MAX_CLIENT_CONNECTIONS`] and the [`IpcServer::connection_gauge`] counter.
fn accept_loop_capped(
    listener: LocalListener,
    control: Arc<ControlState>,
    relay: Arc<RelayState>,
    shutdown: Arc<AtomicBool>,
    cap: usize,
    active: Arc<AtomicUsize>,
) {
    // `ABRAS_SABOTAGE_PIPEWIRE_GAUGE=1`: serve connections without counting
    // them, so `the_connection_gauge_tracks_accepted_control_clients` reds.
    let counted = !sabotage("ABRAS_SABOTAGE_PIPEWIRE_GAUGE");
    while !shutdown.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok(mut stream) => {
                if !sabotage("ABRAS_SABOTAGE_PIPEWIRE_CONN_CAP")
                    && active.load(Ordering::SeqCst) >= cap
                {
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
                    let _ = stream.write_all(
                        error_reply(None, "too many concurrent control clients").as_bytes(),
                    );
                    continue;
                }
                if counted {
                    active.fetch_add(1, Ordering::SeqCst);
                }
                let slot = counted.then(|| ConnectionSlot(active.clone()));
                let control = control.clone();
                let relay = relay.clone();
                let shutdown = shutdown.clone();
                let _ = thread::Builder::new()
                    .name("abras-ipc-client".to_string())
                    .spawn(move || {
                        let _slot = slot;
                        handle_client(stream, control, relay, shutdown);
                    });
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(_) => thread::sleep(Duration::from_millis(20)),
        }
    }
}

/// Decrements the accept loop's live-connection count when a handler exits,
/// including when the spawn itself fails (the closure is dropped).
struct ConnectionSlot(Arc<AtomicUsize>);

impl Drop for ConnectionSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Interval between two pushes at `hz`, rounded up. Truncating millisecond
/// division is not neutral: 1_000 / 60 = 16 ms runs a 60 Hz subscription at
/// 62.5 Hz, past `METER_MAX_HZ`, so the interval never rounds down.
/// `ABRAS_SABOTAGE_PIPEWIRE_PUSH_INTERVAL=1` restores the truncating division.
fn push_interval(hz: u32) -> Duration {
    let hz = u64::from(hz.max(1));
    if sabotage("ABRAS_SABOTAGE_PIPEWIRE_PUSH_INTERVAL") {
        // Sabotage: the pre-fix truncating millisecond interval.
        return Duration::from_millis(1_000 / hz);
    }
    Duration::from_micros(1_000_000_u64.div_ceil(hz))
}

/// How long the control handler may block in `read` before the next
/// subscription event is due. The 50 ms ceiling is the wake bound that keeps
/// shutdown and the idle check responsive when the slowest subscription is
/// 1 Hz. A fixed 50 ms timeout here capped every push at 20 Hz, so a
/// `meter_subscribe` at its 30 Hz default (or 60 Hz maximum) silently ran
/// slower than requested. `ABRAS_SABOTAGE_PIPEWIRE_PUSH_WAKE=1` restores the
/// fixed timeout.
fn push_wake(
    now: Instant,
    stats_hz: u32,
    next_stats: Instant,
    meter_hz: u32,
    next_meter: Instant,
    push_hz: u32,
    next_push: Instant,
) -> Duration {
    if sabotage("ABRAS_SABOTAGE_PIPEWIRE_PUSH_WAKE") {
        // Sabotage: the pre-fix fixed 50 ms read timeout.
        return Duration::from_millis(50);
    }
    let mut wake = Duration::from_millis(50);
    if stats_hz > 0 {
        wake = wake.min(next_stats.saturating_duration_since(now));
    }
    if meter_hz > 0 {
        wake = wake.min(next_meter.saturating_duration_since(now));
    }
    if push_hz > 0 {
        wake = wake.min(next_push.saturating_duration_since(now));
    }
    wake.max(Duration::from_millis(1))
}

fn handle_client(
    stream: LocalStream,
    control: Arc<ControlState>,
    relay: Arc<RelayState>,
    shutdown: Arc<AtomicBool>,
) {
    handle_client_with(stream, control, relay, shutdown, CLIENT_IDLE_TIMEOUT);
}

fn handle_client_with(
    stream: LocalStream,
    control: Arc<ControlState>,
    relay: Arc<RelayState>,
    shutdown: Arc<AtomicBool>,
    idle_timeout: Duration,
) {
    handle_client_with_now(stream, control, relay, shutdown, idle_timeout, Instant::now);
}

/// The client loop with an injectable clock. Production passes [`Instant::now`];
/// the slow-handler regression test advances a fake clock while a handler is
/// gated, so the idle rule is exercised without waiting on real time.
fn handle_client_with_now<F: Fn() -> Instant>(
    mut stream: LocalStream,
    control: Arc<ControlState>,
    relay: Arc<RelayState>,
    shutdown: Arc<AtomicBool>,
    idle_timeout: Duration,
    now: F,
) {
    // `ABRAS_SABOTAGE_PIPEWIRE_IDLE=1`: restore the unbounded idle connection.
    let idle_timeout = if sabotage("ABRAS_SABOTAGE_PIPEWIRE_IDLE") {
        Duration::MAX
    } else {
        idle_timeout
    };
    // Re-armed each iteration from the earliest due subscription event
    // (`push_wake`); 50 ms is the ceiling when no push subscription is active.
    let mut read_timeout = Duration::from_millis(50);
    let _ = stream.set_read_timeout(Some(read_timeout));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
    let mut pending: Vec<u8> = Vec::new();
    let mut buf = [0u8; 1024];
    let mut push_hz: u32 = 0;
    let mut next_push = now();
    let mut last_activity = now();
    let mut discarding = false;
    let mut conn = ConnectionSubs::default();
    let mut next_stats = now();
    let mut next_meter = now();

    loop {
        // `ABRAS_SABOTAGE_PIPEWIRE_HANDLER_IGNORES_SHUTDOWN=1`: keep serving a
        // live client after the server's stop flag is set, so
        // `stopping_the_server_ends_the_accept_loop_and_its_handlers` reds.
        if shutdown.load(Ordering::SeqCst)
            && !sabotage("ABRAS_SABOTAGE_PIPEWIRE_HANDLER_IGNORES_SHUTDOWN")
        {
            break;
        }
        // A connection with no subscription and no traffic is dead weight; a
        // subscribed one keeps pushing, so it is never idle. The version-2
        // relay stats/meter subscriptions are pushes too: a shell that only
        // reads the event stream sends no request lines after subscribing, and
        // the idle rule must not close it mid-session.
        let subscribed = if sabotage("ABRAS_SABOTAGE_PIPEWIRE_IDLE_SUBSCRIPTION") {
            // Sabotage: the pre-fix predicate counted only the v1 telemetry push.
            push_hz > 0
        } else {
            push_hz > 0 || conn.stats_hz > 0 || conn.meter_hz > 0
        };
        if !subscribed && now().saturating_duration_since(last_activity) >= idle_timeout {
            break;
        }
        let wake = push_wake(
            now(),
            conn.stats_hz,
            next_stats,
            conn.meter_hz,
            next_meter,
            push_hz,
            next_push,
        );
        if wake != read_timeout {
            let _ = stream.set_read_timeout(Some(wake));
            read_timeout = wake;
        }
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                last_activity = now();
                pending.extend_from_slice(&buf[..n]);
                if discarding {
                    // Swallow the rest of the refused line through its newline
                    // before framing anything else. Clearing `pending` without
                    // this state is what desynchronised the stream: the tail of
                    // the refused line would be read as lines of its own.
                    if let Some(position) = pending.iter().position(|&byte| byte == b'\n') {
                        pending.drain(..=position);
                        discarding = false;
                    } else {
                        pending.clear();
                    }
                }
                if !discarding {
                    while let Some(position) = pending.iter().position(|&byte| byte == b'\n') {
                        let line: Vec<u8> = pending.drain(..=position).collect();
                        let payload = &line[..line.len() - 1];
                        let before_hz = push_hz;
                        if payload.len() > MAX_LINE_BYTES {
                            // A complete but oversized line is refused as a whole;
                            // it must not be fed to the parser as a partial one.
                            let _ = stream.write_all(
                                error_reply(
                                    None,
                                    &format!("request line exceeds {MAX_LINE_BYTES} bytes"),
                                )
                                .as_bytes(),
                            );
                        } else {
                            let text = String::from_utf8_lossy(payload);
                            if !respond(
                                &mut stream,
                                &text,
                                &control,
                                &relay,
                                &mut conn,
                                &mut push_hz,
                            ) {
                                return;
                            }
                            // A handler can run longer than the idle timeout (a
                            // Plus room switch bakes the room's late field). The
                            // client has just been answered, so the connection is
                            // not idle: measure idleness from the finished
                            // exchange, not from the read that delivered it.
                            // `ABRAS_SABOTAGE_PIPEWIRE_IDLE_ACTIVITY=1` restores
                            // the old read-only timestamp and closes the
                            // connection right after such a reply.
                            if !sabotage("ABRAS_SABOTAGE_PIPEWIRE_IDLE_ACTIVITY") {
                                last_activity = now();
                            }
                        }
                        // The push schedule restarts when the client changes
                        // its rate, not on every request line: resetting per
                        // line delivered one extra event per request.
                        if push_hz != before_hz || sabotage("ABRAS_SABOTAGE_PIPEWIRE_PUSH_RESET") {
                            next_push = now();
                        }
                    }
                    if pending.len() > MAX_LINE_BYTES {
                        // A line that never ends is refused as soon as it exceeds
                        // the bound, so memory cannot grow without limit; the rest
                        // of it is then discarded through its newline.
                        let _ = stream.write_all(
                            error_reply(
                                None,
                                &format!("request line exceeds {MAX_LINE_BYTES} bytes"),
                            )
                            .as_bytes(),
                        );
                        pending.clear();
                        discarding = true;
                    }
                }
            }
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                // Unix blocked inside `read` for its socket timeout; Windows
                // pipes are nonblocking, so park instead of spinning.
                poll_pause();
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(_) => break,
        }

        let now = now();
        if conn.stats_hz > 0 && now >= next_stats {
            if let Some(session) = relay.current() {
                let ring = session.ring.stats();
                conn.stats_seq += 1;
                let stats = relay_wire::RelayStats {
                    queued_frames: ring.queued_frames as u32,
                    target_frames: session.pre_roll_frames,
                    underrun_frames: ring.underrun_frames,
                    overrun_frames: ring.overrun_frames,
                    drift_ppm: 0.0,
                    pdc_frames: session.pdc_frames(),
                    generation: relay.generation(),
                };
                let event = relay_wire::relay_stats_event(conn.stats_seq, session.id, &stats);
                if stream.write_all(event.as_bytes()).is_err() {
                    break;
                }
            }
            next_stats = now + push_interval(conn.stats_hz);
        }
        if conn.meter_hz > 0 && now >= next_meter {
            let reading = relay.meters().take();
            let dt = now
                .saturating_duration_since(conn.last_meter)
                .as_secs_f64()
                .clamp(0.001, 1.0);
            conn.last_meter = now;
            conn.display.consume(&reading, dt);
            conn.meter_seq += 1;
            let payload = relay_wire::MeterPayload {
                pre_tp_lin: reading.pre_tp_lin,
                gr_db: reading.gr_db,
                post_tp_lin: reading.post_tp_lin,
                blocks: reading.blocks,
                ppm: PpmBanks {
                    input_db: [conn.display.input[0].db(), conn.display.input[1].db()],
                    reduction_db: [
                        conn.display.reduction[0].db(),
                        conn.display.reduction[1].db(),
                    ],
                    output_db: [conn.display.output[0].db(), conn.display.output[1].db()],
                },
                max_gr_db: conn.display.max_reduction_db(),
            };
            let session_id = relay.current().map_or(0, |session| session.id);
            let event = relay_wire::meter_event(conn.meter_seq, session_id, &payload);
            if stream.write_all(event.as_bytes()).is_err() {
                break;
            }
            next_meter = now + push_interval(conn.meter_hz);
        }
        if push_hz > 0 && now >= next_push {
            let event = telemetry_event(&control.snapshot());
            if stream.write_all(event.as_bytes()).is_err() {
                break;
            }
            next_push = now + push_interval(push_hz);
        }
    }
}

/// Best-effort `id` for a refusal: a line that is a JSON object with an
/// integer id keeps it even when a later part of the request is refused, so
/// the client can still match the error to its request.
fn request_id(line: &str) -> Option<u64> {
    if sabotage("ABRAS_SABOTAGE_PIPEWIRE_ERROR_ID") {
        return None;
    }
    serde_json::from_str::<Value>(line)
        .ok()?
        .get("id")?
        .as_u64()
}

/// Per-connection version-2 state: negotiation, the two event schedules, and
/// one PPM display. A v1 client never touches any of it.
struct ConnectionSubs {
    negotiated: bool,
    stats_hz: u32,
    meter_hz: u32,
    display: LimiterDisplay,
    watch: Option<MeterWatch>,
    stats_seq: u64,
    meter_seq: u64,
    last_meter: Instant,
}

impl Default for ConnectionSubs {
    fn default() -> Self {
        Self {
            negotiated: false,
            stats_hz: 0,
            meter_hz: 0,
            display: LimiterDisplay::default(),
            watch: None,
            stats_seq: 0,
            meter_seq: 0,
            last_meter: Instant::now(),
        }
    }
}

/// `true` when `line` is a version-2 relay command this daemon must answer on
/// the relay half of the control plane.
///
/// A client that declares `"v":1` speaks the v1 control plane, which carries
/// `list_sources`/`set_room`/`set_head` itself (extended 2026-12: the playback
/// window enumerates and selects sources while PCM plays). Those three lines
/// belong to [`parse_request`], not the relay half. Every other relay verb —
/// notably a `"v":1` `relay_hello` — keeps the old routing, so the relay half
/// enforces its own version rule and answers with the typed "requires v:2"
/// refusal instead of the control parser's "unknown command".
fn is_relay_command(line: &str) -> bool {
    /// The relay verbs the v1 control plane learned to serve itself.
    const V1_CONTROL_COMMANDS: [&str; 3] = [
        relay_wire::CMD_LIST_SOURCES,
        relay_wire::CMD_SET_ROOM,
        relay_wire::CMD_SET_HEAD,
    ];
    let Ok(value) = serde_json::from_str::<Value>(line) else {
        return false;
    };
    let Some(cmd) = value.get("cmd").and_then(Value::as_str) else {
        return false;
    };
    if !relay_wire::RELAY_COMMANDS.contains(&cmd) {
        return false;
    }
    !(value.get("v").and_then(Value::as_u64) == Some(1) && V1_CONTROL_COMMANDS.contains(&cmd))
}

/// Handle one line. Returns `false` when the connection can no longer be
/// written to.
fn respond(
    stream: &mut LocalStream,
    line: &str,
    control: &ControlState,
    relay: &RelayState,
    conn: &mut ConnectionSubs,
    push_hz: &mut u32,
) -> bool {
    #[cfg(test)]
    handler_gate::wait_if_matching(line);
    if is_relay_command(line) {
        return relay_respond(stream, line, relay, conn);
    }
    // `shutdown` requests the exit only after its reply has been written, so
    // the run loop's 100 ms poll can never unlink the sockets in between.
    let mut shutdown_after_reply = false;
    let reply = match parse_request(line) {
        Err(error) => error_reply(request_id(line), &error.to_string()),
        Ok(request) => {
            let id = request.id;
            match request.command {
                Command::State => ok_reply(id, &control.snapshot()),
                Command::Recenter => match control.recenter() {
                    Ok(()) => ok_reply(id, &control.snapshot()),
                    Err(message) => error_reply(id, &message),
                },
                Command::SetAbSide(side) => {
                    control.set_ab_side(side);
                    ok_reply(id, &control.snapshot())
                }
                Command::SetMatchGainDb(db) => match control.set_match_gain_db(db) {
                    Ok(()) => ok_reply(id, &control.snapshot()),
                    Err(message) => error_reply(id, &message),
                },
                Command::SetOutputGainDb(db) => match control.set_output_gain_db(db) {
                    Ok(()) => ok_reply(id, &control.snapshot()),
                    Err(message) => error_reply(id, &message),
                },
                Command::ListSources => match relay.selector() {
                    Some(selector) => ok_reply_extra(
                        id,
                        &control.snapshot(),
                        "sources",
                        sources_value(&selector.sources()),
                    ),
                    None => error_reply(id, "this daemon serves no selectable chain"),
                },
                Command::SetRoom(target) => match relay.set_room(&target) {
                    Ok(active) => {
                        ok_reply_extra(id, &control.snapshot(), "active", active_value(&active))
                    }
                    Err(error) => error_reply_code(id, error.message(), error.code()),
                },
                Command::SetHead(target) => match relay.set_head(&target) {
                    Ok(active) => {
                        ok_reply_extra(id, &control.snapshot(), "active", active_value(&active))
                    }
                    Err(error) => error_reply_code(id, error.message(), error.code()),
                },
                Command::SetRenderer(name) => {
                    let active = control.snapshot().renderer;
                    let available = abras_core::plus::RendererMode::Plus.label();
                    if name == available || (!active.is_empty() && name == active) {
                        ok_reply(id, &control.snapshot())
                    } else {
                        error_reply(
                            id,
                            &format!(
                                "renderer `{name}` is not available; this build renders \
                                 `{available}` and the chain cannot be rebuilt live"
                            ),
                        )
                    }
                }
                Command::SetPose(pose) => match control.set_pose(pose) {
                    Ok(()) => ok_reply(id, &control.snapshot()),
                    Err(message) => error_reply(id, &message),
                },
                Command::SetXtc(spec) => set_xtc_reply(id, &spec, control, relay),
                Command::SetTracking {
                    enabled,
                    addr,
                    stale_ms,
                } => match control.set_tracking(enabled, &addr, stale_ms) {
                    Ok(()) => ok_reply(id, &control.snapshot()),
                    Err(message) => error_reply(id, &message),
                },
                Command::Subscribe { hz } => {
                    *push_hz = hz;
                    ok_reply(id, &control.snapshot())
                }
                Command::Unsubscribe => {
                    *push_hz = 0;
                    ok_reply(id, &control.snapshot())
                }
                Command::Shutdown => {
                    shutdown_after_reply = true;
                    ok_reply(id, &control.snapshot())
                }
            }
        }
    };
    let wrote = stream.write_all(reply.as_bytes()).is_ok();
    if shutdown_after_reply {
        control.request_shutdown();
    }
    wrote
}

/// The `set_xtc` reply. The relay-session guard lives here because the control
/// state does not know the relay plane: a live rebuild resets the canceller
/// history, which is a hard retune a DAW's PDC- and state-stable session must
/// not absorb, so an open relay session is refused with `session_busy`.
/// `ABRAS_SABOTAGE_PIPEWIRE_XTC_ALLOW_BUSY=1` drops the guard so the refusal
/// test reds.
fn set_xtc_reply(
    id: Option<u64>,
    spec: &XtcSpec,
    control: &ControlState,
    relay: &RelayState,
) -> String {
    if relay.session_busy() && !sabotage("ABRAS_SABOTAGE_PIPEWIRE_XTC_ALLOW_BUSY") {
        return error_reply_code(
            id,
            "set_xtc is refused while a relay session is open: a live rebuild resets the \
             canceller history, which a DAW session must not absorb; close the session and \
             retry",
            relay_wire::ErrorCode::SessionBusy,
        );
    }
    match control.set_xtc(spec) {
        Ok(()) => ok_reply(id, &control.snapshot()),
        Err(refusal) => match refusal.code {
            Some(code) => error_reply_code(id, &refusal.message, code),
            None => error_reply(id, &refusal.message),
        },
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_XTC_PUBLISH_EARLY=1`: `set_xtc` publishes the
/// staged design before the render block installs it, so the wire state claims
/// a config that is not rendering yet. The red leg is the socket integration
/// test (X8), which links a non-`cfg(test)` library, so the reader is gated on
/// the non-default `test-support` feature (and on `cfg(test)` for unit runs).
/// The default release build compiles the read and the name out.
fn xtc_publish_early_sabotage() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_XTC_PUBLISH_EARLY")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_SHUTDOWN_NOOP=1`: accept the `shutdown` command and
/// reply ok without setting the exit flag, so its flag assertion goes red.
/// The red leg is the unit test
/// `shutdown_command_replies_then_requests_the_exit_flag` in this module, so a
/// `cfg(test)` build is enough and production compiles the read out.
fn shutdown_noop_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_SHUTDOWN_NOOP")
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

/// `ABRAS_SABOTAGE_PIPEWIRE_RELAY_NOT_NEGOTIATED=1`: let a relay command other
/// than `relay_hello` through without negotiation. The red leg,
/// `tests/relay_socket.rs::relay_commands_require_negotiation`, is an
/// integration test, so the reader is gated on the non-default `test-support`
/// feature; the default release build compiles the read and the name out.
fn relay_not_negotiated_sabotage() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_RELAY_NOT_NEGOTIATED")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_RELAY_TARGET_ID=1`: read the `set_room`/`set_head`
/// target from `id` again and drop the correlation id, reproducing the
/// collided-key wire bug. The relay socket tests then go red; they are
/// integration tests, so the reader is gated on the non-default `test-support`
/// feature and the release build compiles the read and the name out.
fn relay_target_id_sabotage() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_RELAY_TARGET_ID")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_RELAY_KEEPALIVE=1`: treat a `kind=2` keepalive as a
/// protocol violation, ending the session. Integration red leg, so the reader
/// is gated on the non-default `test-support` feature like the switch above.
fn relay_keepalive_sabotage() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_RELAY_KEEPALIVE")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        false
    }
}

/// Named version-2 failure for a handled command.
fn relay_failure(id: Option<u64>, code: relay_wire::ErrorCode, message: &str) -> String {
    relay_wire::error_reply(id, code, message)
}

/// `{"v":2,"id":…,"ok":true,"event":…}` with no extra payload.
fn relay_ok(id: Option<u64>) -> String {
    let mut line =
        json!({"v": relay_wire::RELAY_PROTOCOL_VERSION, "id": id, "ok": true}).to_string();
    line.push('\n');
    line
}

/// Read an optional `hz` for a relay subscription. `0` disables it.
fn relay_hz(
    object: &serde_json::Map<String, Value>,
    key: &str,
    default: u32,
    max: u32,
) -> Result<u32, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_u64()
            .and_then(|hz| u32::try_from(hz).ok())
            .filter(|hz| *hz <= max)
            .ok_or_else(|| format!("`{key}` must be an integer in 0..={max}")),
    }
}

/// The version-2 control plane, on the same connection and line framing as v1.
fn relay_respond(
    stream: &mut LocalStream,
    line: &str,
    relay: &RelayState,
    conn: &mut ConnectionSubs,
) -> bool {
    let value: Value = match serde_json::from_str(line) {
        Ok(value) => value,
        Err(error) => {
            return stream
                .write_all(
                    relay_failure(
                        None,
                        relay_wire::ErrorCode::ProtocolError,
                        &format!("not JSON: {error}"),
                    )
                    .as_bytes(),
                )
                .is_ok();
        }
    };
    let Some(object) = value.as_object() else {
        return stream
            .write_all(
                relay_failure(
                    None,
                    relay_wire::ErrorCode::ProtocolError,
                    "relay message must be a JSON object",
                )
                .as_bytes(),
            )
            .is_ok();
    };
    let id = object.get("id").and_then(Value::as_u64);
    let version = object.get("v").and_then(Value::as_u64);
    let cmd = object
        .get("cmd")
        .and_then(Value::as_str)
        .unwrap_or_default();

    if cmd == relay_wire::CMD_RELAY_HELLO {
        if version != Some(relay_wire::RELAY_PROTOCOL_VERSION) {
            return stream
                .write_all(
                    relay_failure(
                        id,
                        relay_wire::ErrorCode::ProtocolError,
                        "relay_hello requires \"v\":2",
                    )
                    .as_bytes(),
                )
                .is_ok();
        }
        return match relay_wire::parse_relay_hello(line) {
            Ok(_) => {
                conn.negotiated = true;
                let reply = relay_wire::relay_hello_reply(
                    id,
                    &relay_wire::RelayHelloReply {
                        rates: relay.supported_rates().to_vec(),
                        latency_samples: relay.latency_samples(),
                        session_busy: relay.session_busy(),
                    },
                );
                stream.write_all(reply.as_bytes()).is_ok()
            }
            Err(error) => stream
                .write_all(
                    relay_failure(id, relay_wire::ErrorCode::ProtocolError, &error.to_string())
                        .as_bytes(),
                )
                .is_ok(),
        };
    }

    if version != Some(relay_wire::RELAY_PROTOCOL_VERSION) {
        return stream
            .write_all(
                relay_failure(
                    id,
                    relay_wire::ErrorCode::ProtocolError,
                    "relay commands require \"v\":2",
                )
                .as_bytes(),
            )
            .is_ok();
    }
    if !conn.negotiated && !relay_not_negotiated_sabotage() {
        return stream
            .write_all(
                relay_failure(
                    id,
                    relay_wire::ErrorCode::NotNegotiated,
                    "send relay_hello before any other relay command",
                )
                .as_bytes(),
            )
            .is_ok();
    }

    let reply = match cmd {
        relay_wire::CMD_RELAY_STATS => match relay_hz(object, "hz", STATS_DEFAULT_HZ, STATS_MAX_HZ)
        {
            Ok(hz) => {
                conn.stats_hz = hz;
                relay_ok(id)
            }
            Err(message) => relay_failure(id, relay_wire::ErrorCode::ProtocolError, &message),
        },
        relay_wire::CMD_METER_SUBSCRIBE => {
            match relay_hz(object, "hz", METER_DEFAULT_HZ, METER_MAX_HZ) {
                Ok(0) => {
                    conn.meter_hz = 0;
                    conn.watch = None;
                    relay_ok(id)
                }
                Ok(hz) => {
                    if conn.watch.is_none() {
                        match relay.meters().watch() {
                            Some(watch) => conn.watch = Some(watch),
                            None => {
                                return stream
                                    .write_all(
                                        relay_failure(
                                            id,
                                            relay_wire::ErrorCode::ProtocolError,
                                            "another client already holds the meter subscription",
                                        )
                                        .as_bytes(),
                                    )
                                    .is_ok();
                            }
                        }
                    }
                    conn.meter_hz = hz;
                    conn.last_meter = Instant::now();
                    relay_ok(id)
                }
                Err(message) => relay_failure(id, relay_wire::ErrorCode::ProtocolError, &message),
            }
        }
        relay_wire::CMD_RESET_METERS => {
            relay.meters().clear();
            conn.display.reset();
            relay_ok(id)
        }
        relay_wire::CMD_LIST_SOURCES => match relay.selector() {
            Some(selector) => relay_wire::sources_reply(id, &selector.sources()),
            None => relay_failure(
                id,
                relay_wire::ErrorCode::ProtocolError,
                "this daemon serves no selectable chain",
            ),
        },
        relay_wire::CMD_SET_ROOM | relay_wire::CMD_SET_HEAD => {
            // `id` is the request-correlation integer. The room/head target
            // has its own key; sharing `id` made an integer request id fail
            // with "must be a string" and a string target reply with a null
            // correlation id.
            if relay_target_id_sabotage() {
                // Pre-fix wire shape: the target came from `id` and the reply
                // had no correlation id. The round-trip and legacy-rejection
                // wire tests go red with this switch set.
                let Some(target) = object.get("id").and_then(Value::as_str) else {
                    return stream
                        .write_all(
                            relay_failure(
                                id,
                                relay_wire::ErrorCode::ProtocolError,
                                "`id` must be a string",
                            )
                            .as_bytes(),
                        )
                        .is_ok();
                };
                let result = if cmd == relay_wire::CMD_SET_ROOM {
                    relay.set_room(target)
                } else {
                    relay.set_head(target)
                };
                let reply = match result {
                    Ok(active) => relay_wire::active_reply(None, &active),
                    Err(error) => relay_failure(None, error.code(), error.message()),
                };
                return stream.write_all(reply.as_bytes()).is_ok();
            }
            if object
                .get("id")
                .is_some_and(|value| value.as_u64().is_none())
            {
                return stream
                    .write_all(
                        relay_failure(
                            id,
                            relay_wire::ErrorCode::ProtocolError,
                            "`id` must be an integer request id; use `target` for the room/head id",
                        )
                        .as_bytes(),
                    )
                    .is_ok();
            }
            let Some(target) = object.get("target").and_then(Value::as_str) else {
                return stream
                    .write_all(
                        relay_failure(
                            id,
                            relay_wire::ErrorCode::ProtocolError,
                            "`target` must be a string",
                        )
                        .as_bytes(),
                    )
                    .is_ok();
            };
            let result = if cmd == relay_wire::CMD_SET_ROOM {
                relay.set_room(target)
            } else {
                relay.set_head(target)
            };
            match result {
                Ok(active) => relay_wire::active_reply(id, &active),
                Err(error) => relay_failure(id, error.code(), error.message()),
            }
        }
        other => relay_failure(
            id,
            relay_wire::ErrorCode::ProtocolError,
            &format!("unknown relay command `{other}`"),
        ),
    };
    stream.write_all(reply.as_bytes()).is_ok()
}

// --- PCM playback data plane ------------------------------------------------
//
// See the module docs for the wire shapes. Everything below is deliberately
// independent of PipeWire: the data plane is a plain Unix stream socket, so
// the protocol and the bounded feed are testable without a server.

/// Wire version of the PCM data plane. The handshake carries the same `v`
/// value as the control plane and is refused by name on mismatch.
pub const PCM_PROTOCOL_VERSION: u64 = PROTOCOL_VERSION;

/// The only sample format the PCM data plane carries in version 1.
pub const PCM_FORMAT_F32LE: &str = "f32le";

/// Channels per PCM frame in version 1 (interleaved left, right).
pub const PCM_CHANNELS: u16 = 2;

/// Magic that starts every binary frame.
pub const PCM_MAGIC: [u8; 4] = *b"ABR1";

/// Bytes in one binary frame header.
pub const PCM_HEADER_BYTES: usize = 28;

/// Largest audio payload one frame may carry: 8192 stereo f32 frames.
pub const PCM_MAX_PAYLOAD_BYTES: usize = 64 * 1024;

/// Bounded feed capacity in frames: 8192 frames, about 170.7 ms at 48 kHz.
pub const PCM_FEED_FRAMES: usize = 8192;

/// `ABRAS_SABOTAGE_PIPEWIRE_PCM_FEED=1`: remove the queue bound and make a
/// flush keep its queued frames, so the bound/flush test
/// `pcm_feed_enforces_the_bound_and_flush_clears_it` goes red. Test-only (that
/// test is a unit test in this module, so production and integration builds
/// compile the leg out). Cached once per process; only an explicit `1`/`true`
/// enables it, so a gate exporting every flag as `0` keeps the bound.
fn pcm_feed_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_PCM_FEED")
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

/// Frame kinds on the binary plane.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcmKind {
    /// Interleaved audio; `frames` samples per channel follow the header.
    Audio = 0,
    /// Drop everything queued and re-base the timeline at `position`.
    Flush = 1,
}

impl PcmKind {
    fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            0 => Some(Self::Audio),
            1 => Some(Self::Flush),
            _ => None,
        }
    }
}

/// The control socket's sibling that serves the binary PCM plane:
/// `abras-pipewire.sock` becomes `abras-pipewire.pcm.sock`; a control path
/// without a `.sock` suffix gets `.pcm` appended. Both sides derive the path
/// with this rule, so a `--socket`/`ABRAS_DAEMON_SOCKET` override moves both.
pub fn pcm_socket_path(control: &Path) -> PathBuf {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::{OsStrExt, OsStringExt};
        let name = control
            .file_name()
            .map(|name| name.as_bytes())
            .unwrap_or(DEFAULT_SOCKET_FILE.as_bytes());
        let mut bytes = name.to_vec();
        match bytes.strip_suffix(b".sock".as_slice()) {
            Some(stem) => {
                let mut replaced = stem.to_vec();
                replaced.extend_from_slice(b".pcm.sock");
                bytes = replaced;
            }
            None => bytes.extend_from_slice(b".pcm"),
        }
        control.with_file_name(std::ffi::OsString::from_vec(bytes))
    }
    #[cfg(windows)]
    {
        // `\\.\pipe\` is a path prefix on Windows but not a Unix one, so the
        // shared textual rule lives in the relay protocol crate and both
        // sides' tests pin it.
        abras_relay_protocol::transport::pcm_path(control)
    }
}

/// One parsed `pcm_open` handshake.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcmOpen {
    pub rate: u32,
    pub channels: u16,
}

/// Parse the single JSON line that opens a PCM session. Unknown fields are
/// ignored (as on the control plane); missing or ill-typed fields are errors.
pub fn parse_pcm_open(line: &str) -> Result<PcmOpen, ParseError> {
    let value: Value = serde_json::from_str(line)
        .map_err(|error| ParseError::Malformed(format!("not JSON: {error}")))?;
    let object = value
        .as_object()
        .ok_or_else(|| ParseError::Malformed("pcm handshake must be a JSON object".into()))?;
    let version = object
        .get("v")
        .and_then(Value::as_u64)
        .ok_or_else(|| ParseError::Malformed("`v` must be an integer".into()))?;
    if version != PCM_PROTOCOL_VERSION {
        return Err(ParseError::UnsupportedVersion {
            got: version,
            expected: PCM_PROTOCOL_VERSION,
        });
    }
    let cmd = object
        .get("cmd")
        .and_then(Value::as_str)
        .ok_or_else(|| ParseError::Malformed("`cmd` must be a string".into()))?;
    if cmd != "pcm_open" {
        return Err(ParseError::Malformed(format!(
            "unknown pcm command `{cmd}` (pcm_open)"
        )));
    }
    let format = object
        .get("format")
        .and_then(Value::as_str)
        .ok_or_else(|| ParseError::Malformed("`format` must be a string".into()))?;
    if format != PCM_FORMAT_F32LE {
        return Err(ParseError::Malformed(format!(
            "`format` must be \"{PCM_FORMAT_F32LE}\", got \"{format}\""
        )));
    }
    let rate = object
        .get("rate")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .filter(|rate| *rate > 0)
        .ok_or_else(|| ParseError::Malformed("`rate` must be a positive integer".into()))?;
    let channels = object
        .get("channels")
        .and_then(Value::as_u64)
        .and_then(|value| u16::try_from(value).ok())
        .ok_or_else(|| ParseError::Malformed("`channels` must be an integer".into()))?;
    if channels != PCM_CHANNELS {
        return Err(ParseError::Malformed(format!(
            "`channels` must be {PCM_CHANNELS} in version 1, got {channels}"
        )));
    }
    Ok(PcmOpen { rate, channels })
}

/// The daemon's acceptance line for a session it is about to serve.
pub fn pcm_open_reply(open: PcmOpen) -> String {
    let mut line = json!({
        "v": PCM_PROTOCOL_VERSION,
        "ok": true,
        "pcm": {
            "rate": open.rate,
            "channels": open.channels,
            "format": PCM_FORMAT_F32LE,
            "max_payload_bytes": PCM_MAX_PAYLOAD_BYTES,
            "queue_frames": PCM_FEED_FRAMES,
        }
    })
    .to_string();
    line.push('\n');
    line
}

/// A refused handshake or a violated binary frame. Once frames have started,
/// a violation ends the session (there is no line channel to report on).
pub fn pcm_error_reply(message: &str) -> String {
    error_reply(None, message)
}

/// One binary frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcmFrameHeader {
    pub kind: PcmKind,
    pub sample_rate: u32,
    pub frames: u32,
    pub position: u64,
}

impl PcmFrameHeader {
    pub fn audio(sample_rate: u32, frames: u32, position: u64) -> Self {
        Self {
            kind: PcmKind::Audio,
            sample_rate,
            frames,
            position,
        }
    }

    pub fn flush(sample_rate: u32, position: u64) -> Self {
        Self {
            kind: PcmKind::Flush,
            sample_rate,
            frames: 0,
            position,
        }
    }

    /// Payload bytes this header promises.
    pub fn payload_bytes(&self) -> usize {
        match self.kind {
            PcmKind::Audio => self.frames as usize * usize::from(PCM_CHANNELS) * 4,
            PcmKind::Flush => 0,
        }
    }

    /// Encode the header. Refused instead of truncated when `frames` makes a
    /// payload that does not fit the 32-bit `payload_bytes` field, so a header
    /// can never carry a frame count its payload field contradicts.
    pub fn to_bytes(&self) -> Result<[u8; PCM_HEADER_BYTES], PcmFrameError> {
        let payload = match self.kind {
            PcmKind::Audio => {
                let bytes = u64::from(self.frames) * u64::from(PCM_CHANNELS) * 4;
                if sabotage("ABRAS_SABOTAGE_PIPEWIRE_PAYLOAD_CAST") {
                    // Pre-audit behavior: truncate the computed payload.
                    bytes as u32
                } else {
                    u32::try_from(bytes).map_err(|_| PcmFrameError::PayloadOverflow {
                        frames: self.frames,
                        bytes,
                    })?
                }
            }
            PcmKind::Flush => 0,
        };
        let mut out = [0u8; PCM_HEADER_BYTES];
        out[..4].copy_from_slice(&PCM_MAGIC);
        out[4] = self.kind as u8;
        out[8..12].copy_from_slice(&self.sample_rate.to_le_bytes());
        out[12..16].copy_from_slice(&self.frames.to_le_bytes());
        out[16..20].copy_from_slice(&payload.to_le_bytes());
        out[20..28].copy_from_slice(&self.position.to_le_bytes());
        Ok(out)
    }

    /// Parse exactly one header's worth of bytes (extra bytes are ignored, so
    /// a caller can parse from the front of a receive buffer).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PcmFrameError> {
        if bytes.len() < PCM_HEADER_BYTES {
            return Err(PcmFrameError::ShortHeader { got: bytes.len() });
        }
        if bytes[..4] != PCM_MAGIC {
            return Err(PcmFrameError::BadMagic);
        }
        let kind = PcmKind::from_byte(bytes[4]).ok_or(PcmFrameError::UnknownKind(bytes[4]))?;
        if bytes[5] != 0 || bytes[6] != 0 || bytes[7] != 0 {
            return Err(PcmFrameError::NonZeroFlags {
                flags: bytes[5],
                reserved: u16::from_le_bytes([bytes[6], bytes[7]]),
            });
        }
        let sample_rate = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if sample_rate == 0 {
            return Err(PcmFrameError::ZeroRate);
        }
        let frames = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let payload = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let position = u64::from_le_bytes([
            bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
        ]);
        match kind {
            PcmKind::Audio => {
                if frames == 0 {
                    return Err(PcmFrameError::ZeroFrames);
                }
                let expected = frames.saturating_mul(u32::from(PCM_CHANNELS) * 4);
                if expected != payload {
                    return Err(PcmFrameError::PayloadSize {
                        frames,
                        bytes: payload,
                        expected,
                    });
                }
                if payload as usize > PCM_MAX_PAYLOAD_BYTES {
                    return Err(PcmFrameError::PayloadTooLarge(payload as usize));
                }
            }
            PcmKind::Flush => {
                if frames != 0 || payload != 0 {
                    return Err(PcmFrameError::FlushHasPayload {
                        frames,
                        bytes: payload,
                    });
                }
            }
        }
        Ok(Self {
            kind,
            sample_rate,
            frames,
            position,
        })
    }
}

/// Why a binary frame was refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PcmFrameError {
    #[error("frame header is {got} bytes; {PCM_HEADER_BYTES} are required")]
    ShortHeader { got: usize },
    #[error("frame does not start with the ABR1 magic")]
    BadMagic,
    #[error("unknown frame kind {0}")]
    UnknownKind(u8),
    #[error("frame flags {flags} / reserved {reserved} must be zero")]
    NonZeroFlags { flags: u8, reserved: u16 },
    #[error("frame sample rate must be non-zero")]
    ZeroRate,
    #[error("audio frame carries zero frames")]
    ZeroFrames,
    #[error("audio frame claims {frames} frames but {bytes} payload bytes (expected {expected})")]
    PayloadSize {
        frames: u32,
        bytes: u32,
        expected: u32,
    },
    #[error("audio payload of {0} bytes exceeds the {PCM_MAX_PAYLOAD_BYTES}-byte cap")]
    PayloadTooLarge(usize),
    #[error(
        "audio frame count {frames} makes a {bytes}-byte payload, which does not fit the 32-bit header field"
    )]
    PayloadOverflow { frames: u32, bytes: u64 },
    #[error("flush frame must carry no samples (got {frames} frames, {bytes} payload bytes)")]
    FlushHasPayload { frames: u32, bytes: u32 },
}

/// Convert an interleaved f32le payload into `out`. Non-finite samples are
/// zeroed later by [`PcmFeed::push`], which owns the count.
pub fn pcm_payload_to_f32(payload: &[u8], out: &mut Vec<f32>) {
    out.clear();
    out.reserve(payload.len() / 4);
    for chunk in payload.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
}

/// Why a push was refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PcmFeedError {
    #[error("no PCM session is open")]
    SessionClosed,
    #[error("audio chunk of {frames} frames exceeds the {capacity}-frame feed")]
    FrameTooLarge { frames: usize, capacity: usize },
    #[error("audio chunk has an odd sample count ({0})")]
    OddSamples(usize),
}

/// Everything the feed counts. `queued_frames` is the only level; the rest are
/// monotonic counters since the feed was created.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PcmFeedStats {
    pub session_open: bool,
    pub started: bool,
    pub queued_frames: usize,
    pub base_position: u64,
    pub pushed_frames: u64,
    pub popped_frames: u64,
    pub underrun_frames: u64,
    pub flush_count: u64,
    pub non_finite_samples: u64,
    pub discontinuities: u64,
    pub protocol_errors: u64,
}

struct FeedInner {
    queue: VecDeque<f32>,
    base_position: u64,
    pushed_frames: u64,
    popped_frames: u64,
    underrun_frames: u64,
    flush_count: u64,
    non_finite_samples: u64,
    discontinuities: u64,
    protocol_errors: u64,
}

/// Bounded interleaved stereo queue between the PCM socket reader and the
/// renderer's sink-clock pull. One session at a time; the queue stores f32
/// because that is the wire format, and the render path converts to f64 once.
pub struct PcmFeed {
    inner: Mutex<FeedInner>,
    space: Condvar,
    capacity_frames: usize,
    session_open: AtomicBool,
    started: AtomicBool,
}

impl PcmFeed {
    pub fn new(capacity_frames: usize) -> Arc<Self> {
        let capacity_frames = capacity_frames.max(1);
        Arc::new(Self {
            inner: Mutex::new(FeedInner {
                queue: VecDeque::with_capacity(capacity_frames * 2),
                base_position: 0,
                pushed_frames: 0,
                popped_frames: 0,
                underrun_frames: 0,
                flush_count: 0,
                non_finite_samples: 0,
                discontinuities: 0,
                protocol_errors: 0,
            }),
            space: Condvar::new(),
            capacity_frames,
            session_open: AtomicBool::new(false),
            started: AtomicBool::new(false),
        })
    }

    pub fn capacity_frames(&self) -> usize {
        self.capacity_frames
    }

    /// Open the one PCM session. Refused while another session is open, so
    /// two GUIs cannot interleave into one renderer.
    pub fn begin_session(&self) -> Result<(), String> {
        self.session_open
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .map_err(|_| "another PCM session is already open; close it first".to_string())?;
        self.started.store(false, Ordering::SeqCst);
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.queue.clear();
        inner.base_position = 0;
        Ok(())
    }

    /// Close the session and drop whatever it queued.
    pub fn end_session(&self) {
        self.session_open.store(false, Ordering::SeqCst);
        self.started.store(false, Ordering::SeqCst);
        {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            inner.queue.clear();
        }
        self.space.notify_all();
    }

    /// Whether a PCM session is open, even before it has delivered audio.
    /// This is the slot the relay plane must see when it admits its own
    /// session (D2: one PCM session per daemon).
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.session_open.load(Ordering::SeqCst)
    }

    /// `true` once a session is open **and** it has delivered audio. The
    /// bridge only takes the sink over on this condition, so merely loading a
    /// track in the GUI does not mute another PipeWire client.
    pub fn is_active(&self) -> bool {
        self.is_open() && self.started.load(Ordering::SeqCst)
    }

    /// Append interleaved stereo frames, blocking while the bounded queue is
    /// full. `position` is the timeline frame of the first sample; it re-bases
    /// an empty queue and is checked for continuity otherwise.
    pub fn push(&self, interleaved: &[f32], position: u64) -> Result<(), PcmFeedError> {
        if !interleaved.len().is_multiple_of(2) {
            return Err(PcmFeedError::OddSamples(interleaved.len()));
        }
        let frames = interleaved.len() / 2;
        if frames == 0 {
            return Ok(());
        }
        if frames > self.capacity_frames && !pcm_feed_sabotage() {
            return Err(PcmFeedError::FrameTooLarge {
                frames,
                capacity: self.capacity_frames,
            });
        }
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if !self.session_open.load(Ordering::SeqCst) {
                return Err(PcmFeedError::SessionClosed);
            }
            let queued = inner.queue.len() / 2;
            if queued + frames <= self.capacity_frames || pcm_feed_sabotage() {
                break;
            }
            let (guard, _) = self
                .space
                .wait_timeout(inner, Duration::from_millis(100))
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            inner = guard;
        }
        let queued = inner.queue.len() / 2;
        if queued == 0 {
            inner.base_position = position;
        } else {
            let expected = inner.base_position + queued as u64;
            if position != expected {
                inner.discontinuities += 1;
                inner.base_position = position.saturating_sub(queued as u64);
            }
        }
        for &sample in interleaved {
            if sample.is_finite() {
                inner.queue.push_back(sample);
            } else {
                inner.non_finite_samples += 1;
                inner.queue.push_back(0.0);
            }
        }
        inner.pushed_frames += frames as u64;
        self.started.store(true, Ordering::SeqCst);
        Ok(())
    }

    /// Drop everything queued and re-base the timeline. A pause or seek uses
    /// this to cut audio that is already buffered; it does not start a
    /// session by itself.
    pub fn flush(&self, position: u64) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !pcm_feed_sabotage() {
            inner.queue.clear();
        }
        inner.base_position = position;
        inner.flush_count += 1;
        drop(inner);
        self.space.notify_all();
    }

    /// Pull up to `left.len()` frames; a short pull is zero-filled and counted
    /// as an underrun while a session is open. Returns the real frame count.
    pub fn pop_into(&self, left: &mut [f32], right: &mut [f32]) -> usize {
        let want = left.len().min(right.len());
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let queued = inner.queue.len() / 2;
        let real = want.min(queued);
        for index in 0..real {
            left[index] = inner.queue.pop_front().unwrap_or(0.0);
            right[index] = inner.queue.pop_front().unwrap_or(0.0);
        }
        left[real..want].fill(0.0);
        right[real..want].fill(0.0);
        if real > 0 {
            inner.base_position += real as u64;
            inner.popped_frames += real as u64;
        }
        if self.session_open.load(Ordering::SeqCst) && real < want {
            inner.underrun_frames += (want - real) as u64;
        }
        drop(inner);
        if real > 0 {
            self.space.notify_one();
        }
        real
    }

    pub fn stats(&self) -> PcmFeedStats {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        PcmFeedStats {
            session_open: self.session_open.load(Ordering::SeqCst),
            started: self.started.load(Ordering::SeqCst),
            queued_frames: inner.queue.len() / 2,
            base_position: inner.base_position,
            pushed_frames: inner.pushed_frames,
            popped_frames: inner.popped_frames,
            underrun_frames: inner.underrun_frames,
            flush_count: inner.flush_count,
            non_finite_samples: inner.non_finite_samples,
            discontinuities: inner.discontinuities,
            protocol_errors: inner.protocol_errors,
        }
    }

    fn note_protocol_error(&self) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.protocol_errors += 1;
    }
}

/// A running PCM data-plane accept loop. `stop`/`drop` signal, unlink, and
/// (on `stop`) join, mirroring [`IpcServer`].
pub struct PcmServer {
    shutdown: Arc<AtomicBool>,
    /// See [`IpcServer::path`]: Unix-only unlink bookkeeping.
    #[cfg_attr(windows, allow(dead_code))]
    path: PathBuf,
    /// See [`IpcServer`]: the socket file's inode identity on Unix, `()` on
    /// Windows where the kernel owns the pipe name.
    #[cfg_attr(windows, allow(dead_code))]
    id: BoundId,
    thread: Option<thread::JoinHandle<()>>,
}

impl PcmServer {
    /// Bind `path` and serve PCM sessions against `feed`, validating each
    /// handshake against the daemon's fixed `sample_rate`.
    pub fn start(path: &Path, feed: Arc<PcmFeed>, sample_rate: u32) -> Result<Self, IpcError> {
        Self::start_on(reserve_socket(path)?, feed, sample_rate)
    }

    /// Serve a reserved PCM socket with the default relay plane. Mirrors
    /// [`Self::start`]; see [`IpcServer::start_on`].
    pub fn start_on(
        reservation: SocketReservation,
        feed: Arc<PcmFeed>,
        sample_rate: u32,
    ) -> Result<Self, IpcError> {
        let relay = RelayState::from_snapshot(sample_rate, 0, 0);
        Self::start_with_relay_on(reservation, feed, sample_rate, relay)
    }

    /// Bind `path` and serve both the v1 file-player feed and the v2 relay
    /// ring.
    pub fn start_with_relay(
        path: &Path,
        feed: Arc<PcmFeed>,
        sample_rate: u32,
        relay: Arc<RelayState>,
    ) -> Result<Self, IpcError> {
        Self::start_with_relay_on(reserve_socket(path)?, feed, sample_rate, relay)
    }

    /// Serve a PCM socket [`reserve_socket`] bound earlier, mirroring
    /// [`IpcServer::start_with_relay_on`].
    pub fn start_with_relay_on(
        reservation: SocketReservation,
        feed: Arc<PcmFeed>,
        sample_rate: u32,
        relay: Arc<RelayState>,
    ) -> Result<Self, IpcError> {
        let (listener, path, id) = reservation.into_serving_parts();
        let shutdown = Arc::new(AtomicBool::new(false));
        let thread = {
            let shutdown = shutdown.clone();
            spawn_accept_thread(&path, id, move || {
                thread::Builder::new()
                    .name("abras-pcm".to_string())
                    .spawn(move || pcm_accept_loop(listener, feed, sample_rate, relay, shutdown))
            })?
        };
        Ok(Self {
            shutdown,
            path,
            id,
            thread: Some(thread),
        })
    }

    pub fn stop(mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        #[cfg(unix)]
        unlink_socket(&self.path, self.id);
    }
}

impl Drop for PcmServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        #[cfg(unix)]
        unlink_socket(&self.path, self.id);
    }
}

fn pcm_accept_loop(
    listener: LocalListener,
    feed: Arc<PcmFeed>,
    sample_rate: u32,
    relay: Arc<RelayState>,
    shutdown: Arc<AtomicBool>,
) {
    pcm_accept_loop_capped(
        listener,
        feed,
        sample_rate,
        relay,
        shutdown,
        MAX_CLIENT_CONNECTIONS,
    );
}

fn pcm_accept_loop_capped(
    listener: LocalListener,
    feed: Arc<PcmFeed>,
    sample_rate: u32,
    relay: Arc<RelayState>,
    shutdown: Arc<AtomicBool>,
    cap: usize,
) {
    let active = Arc::new(AtomicUsize::new(0));
    while !shutdown.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok(mut stream) => {
                if !sabotage("ABRAS_SABOTAGE_PIPEWIRE_CONN_CAP")
                    && active.load(Ordering::SeqCst) >= cap
                {
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
                    let _ = stream
                        .write_all(pcm_error_reply("too many concurrent PCM clients").as_bytes());
                    continue;
                }
                active.fetch_add(1, Ordering::SeqCst);
                let slot = ConnectionSlot(active.clone());
                let feed = feed.clone();
                let relay = relay.clone();
                let shutdown = shutdown.clone();
                let _ = thread::Builder::new()
                    .name("abras-pcm-client".to_string())
                    .spawn(move || {
                        let _slot = slot;
                        handle_pcm_client(stream, feed, sample_rate, relay, shutdown);
                    });
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(_) => thread::sleep(Duration::from_millis(20)),
        }
    }
}

/// Outcome of reading the PCM handshake line.
enum PcmHandshake {
    /// A complete line.
    Line(String),
    /// The peer or the daemon went away; there is nobody to answer.
    Closed,
    /// A protocol violation or timeout that must be answered with
    /// [`pcm_error_reply`] before closing, like every other handshake refusal.
    Refused(String),
}

/// Read one newline-terminated handshake line, bounded by [`MAX_LINE_BYTES`]
/// and by `idle`. A violation is reported, never silently dropped.
fn read_pcm_line(stream: &mut LocalStream, shutdown: &AtomicBool, idle: Duration) -> PcmHandshake {
    // `ABRAS_SABOTAGE_PIPEWIRE_IDLE=1`: restore the unbounded handshake wait.
    let idle = if sabotage("ABRAS_SABOTAGE_PIPEWIRE_IDLE") {
        Duration::MAX
    } else {
        idle
    };
    let mut deadline = Instant::now().checked_add(idle);
    let mut pending: Vec<u8> = Vec::new();
    let mut buf = [0u8; 1024];
    loop {
        if shutdown.load(Ordering::SeqCst) {
            return PcmHandshake::Closed;
        }
        match stream.read(&mut buf) {
            Ok(0) => return PcmHandshake::Closed,
            Ok(n) => {
                pending.extend_from_slice(&buf[..n]);
                if let Some(position) = pending.iter().position(|&byte| byte == b'\n') {
                    if position > MAX_LINE_BYTES {
                        return PcmHandshake::Refused(format!(
                            "pcm handshake line exceeds {MAX_LINE_BYTES} bytes"
                        ));
                    }
                    return match String::from_utf8(pending[..position].to_vec()) {
                        Ok(line) => PcmHandshake::Line(line),
                        Err(_) => PcmHandshake::Refused(
                            "pcm handshake line is not valid UTF-8".to_string(),
                        ),
                    };
                }
                if pending.len() > MAX_LINE_BYTES {
                    return PcmHandshake::Refused(format!(
                        "pcm handshake line exceeds {MAX_LINE_BYTES} bytes"
                    ));
                }
                deadline = Instant::now().checked_add(idle);
            }
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                    return PcmHandshake::Refused(format!(
                        "pcm handshake not received within {} ms",
                        idle.as_millis()
                    ));
                }
                poll_pause();
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(_) => return PcmHandshake::Closed,
        }
    }
}

/// Fill `buf` completely or report end of stream/shutdown/idle. Read timeouts
/// keep the loop responsive to shutdown; a partial read never loses its
/// offset, and a sender that stops mid-frame for `idle` is dropped.
fn read_pcm_exact(
    stream: &mut LocalStream,
    buf: &mut [u8],
    shutdown: &AtomicBool,
    idle: Duration,
) -> bool {
    let idle = if sabotage("ABRAS_SABOTAGE_PIPEWIRE_IDLE") {
        Duration::MAX
    } else {
        idle
    };
    let mut filled = 0;
    let mut deadline = Instant::now().checked_add(idle);
    while filled < buf.len() {
        if shutdown.load(Ordering::SeqCst) {
            return false;
        }
        match stream.read(&mut buf[filled..]) {
            Ok(0) => return false,
            Ok(n) => {
                filled += n;
                deadline = Instant::now().checked_add(idle);
            }
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                    return false;
                }
                poll_pause();
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(_) => return false,
        }
    }
    true
}

fn handle_pcm_client(
    stream: LocalStream,
    feed: Arc<PcmFeed>,
    sample_rate: u32,
    relay: Arc<RelayState>,
    shutdown: Arc<AtomicBool>,
) {
    handle_pcm_client_with(
        stream,
        feed,
        sample_rate,
        relay,
        shutdown,
        PCM_HANDSHAKE_TIMEOUT,
        PCM_STREAM_IDLE_TIMEOUT,
    );
}

fn handle_pcm_client_with(
    mut stream: LocalStream,
    feed: Arc<PcmFeed>,
    sample_rate: u32,
    relay: Arc<RelayState>,
    shutdown: Arc<AtomicBool>,
    handshake_timeout: Duration,
    stream_idle: Duration,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
    let line = match read_pcm_line(&mut stream, &shutdown, handshake_timeout) {
        PcmHandshake::Line(line) => line,
        PcmHandshake::Closed => return,
        PcmHandshake::Refused(message) => {
            // `ABRAS_SABOTAGE_PIPEWIRE_PCM_LINE=1`: restore the silent close.
            if !sabotage("ABRAS_SABOTAGE_PIPEWIRE_PCM_LINE") {
                let _ = stream.write_all(pcm_error_reply(&message).as_bytes());
            }
            return;
        }
    };
    // Version 1 keeps its original parse and byte-for-byte refusals; version 2
    // takes the shared relay parser and branches on `mode`.
    let version = serde_json::from_str::<Value>(&line)
        .ok()
        .and_then(|value| value.get("v").and_then(Value::as_u64));
    let open = if version == Some(relay_wire::RELAY_PROTOCOL_VERSION) {
        match relay_wire::parse_pcm_open(&line) {
            Ok(request) if request.is_relay() => {
                serve_relay(stream, &request, feed.as_ref(), &relay, &shutdown);
                return;
            }
            Ok(request) => PcmOpen {
                rate: request.rate,
                channels: request.channels,
            },
            Err(error) => {
                let _ = stream.write_all(
                    relay_wire::error_reply(
                        None,
                        relay_wire::ErrorCode::ProtocolError,
                        &error.to_string(),
                    )
                    .as_bytes(),
                );
                return;
            }
        }
    } else {
        match parse_pcm_open(&line) {
            Ok(open) => open,
            Err(error) => {
                let _ = stream.write_all(pcm_error_reply(&error.to_string()).as_bytes());
                return;
            }
        }
    };
    serve_player(
        stream,
        feed,
        sample_rate,
        &relay,
        shutdown,
        stream_idle,
        open,
    );
}

/// The version-1 file-player feed, unchanged: fixed rate, 8192-frame bound.
fn serve_player(
    mut stream: LocalStream,
    feed: Arc<PcmFeed>,
    sample_rate: u32,
    relay: &RelayState,
    shutdown: Arc<AtomicBool>,
    stream_idle: Duration,
    open: PcmOpen,
) {
    if open.rate != sample_rate {
        let _ = stream.write_all(
            pcm_error_reply(&format!(
                "PCM rate {} does not match the daemon's fixed {sample_rate} Hz; resampling is not implemented",
                open.rate
            ))
            .as_bytes(),
        );
        return;
    }
    // D2: the v1 player session and the v2 relay session share one PCM slot.
    // The admission gate is held across "is the relay plane busy?" and "claim
    // the feed", so a relay handshake cannot slip between the two.
    let refusal = {
        let _gate = relay.admission_gate();
        if relay.session_busy() {
            Some(error_reply_code(
                None,
                "another PCM session is already open; close it first",
                relay_wire::ErrorCode::SessionBusy,
            ))
        } else {
            feed.begin_session()
                .err()
                .map(|message| error_reply_code(None, &message, relay_wire::ErrorCode::SessionBusy))
        }
    };
    if let Some(line) = refusal {
        let _ = stream.write_all(line.as_bytes());
        return;
    }
    if stream.write_all(pcm_open_reply(open).as_bytes()).is_err() {
        feed.end_session();
        return;
    }
    let mut header = [0u8; PCM_HEADER_BYTES];
    let mut payload: Vec<u8> = Vec::new();
    let mut samples: Vec<f32> = Vec::new();
    loop {
        if shutdown.load(Ordering::SeqCst) {
            break;
        }
        if !read_pcm_exact(&mut stream, &mut header, &shutdown, stream_idle) {
            break;
        }
        let frame = match PcmFrameHeader::from_bytes(&header) {
            Ok(frame) => frame,
            Err(_) => {
                feed.note_protocol_error();
                break;
            }
        };
        if frame.sample_rate != sample_rate {
            feed.note_protocol_error();
            break;
        }
        match frame.kind {
            PcmKind::Audio => {
                payload.resize(frame.payload_bytes(), 0);
                if !read_pcm_exact(&mut stream, &mut payload, &shutdown, stream_idle) {
                    break;
                }
                pcm_payload_to_f32(&payload, &mut samples);
                if feed.push(&samples, frame.position).is_err() {
                    break;
                }
            }
            PcmKind::Flush => feed.flush(frame.position),
        }
    }
    feed.end_session();
}

/// The version-2 relay session: rate negotiation by name, the pre-roll reply,
/// the 60 s idle window, keepalives, and backpressure before the ring's
/// drop-oldest.
fn serve_relay(
    mut stream: LocalStream,
    request: &relay_wire::PcmOpenRequest,
    feed: &PcmFeed,
    relay: &RelayState,
    shutdown: &AtomicBool,
) {
    if !relay.supported_rates().contains(&request.rate) {
        let _ = stream.write_all(
            relay_wire::error_reply_with_supported(
                None,
                relay_wire::ErrorCode::RateUnsupported,
                &format!(
                    "relay rate {} is not buildable by this chain; resampling is not implemented",
                    request.rate
                ),
                relay.supported_rates(),
            )
            .as_bytes(),
        );
        return;
    }
    // D2: the one PCM slot is shared with the v1 file-player plane. Holding
    // the admission gate across the check and the claim keeps a player
    // handshake from slipping into the same slot.
    let session = {
        let _gate = relay.admission_gate();
        if feed.is_open() {
            let _ = stream.write_all(
                relay_wire::error_reply(
                    None,
                    relay_wire::ErrorCode::SessionBusy,
                    "another PCM session is already open; close it first",
                )
                .as_bytes(),
            );
            return;
        }
        match relay.open_session(request) {
            Ok(session) => session,
            Err(code) => {
                let message = match code {
                    relay_wire::ErrorCode::RateUnsupported => {
                        "relay rate is not buildable by this chain".to_string()
                    }
                    relay_wire::ErrorCode::SessionBusy => {
                        "another relay session is already open; close it first".to_string()
                    }
                    other => format!("relay session refused ({})", other.as_str()),
                };
                let _ = stream.write_all(relay_wire::error_reply(None, code, &message).as_bytes());
                return;
            }
        }
    };
    let reply = relay_wire::relay_open_reply(&relay_wire::RelayOpenReply {
        rate: session.rate,
        pre_roll_frames: session.pre_roll_frames,
        latency_samples: session.latency_samples,
        quantum: session.quantum,
        queue_frames: session.queue_frames,
        session_id: session.id,
    });
    if stream.write_all(reply.as_bytes()).is_err() {
        relay.close_session(session.id);
        return;
    }
    let mut header = [0u8; abras_relay_protocol::frame::HEADER_BYTES];
    let mut payload: Vec<u8> = Vec::new();
    let mut samples: Vec<f32> = Vec::new();
    loop {
        if shutdown.load(Ordering::SeqCst) {
            break;
        }
        if !read_pcm_exact(&mut stream, &mut header, shutdown, RELAY_IDLE_TIMEOUT) {
            break;
        }
        let frame = match FrameHeader::from_bytes(&header) {
            Ok(frame) => frame,
            Err(_) => break,
        };
        if frame.sample_rate != session.rate {
            break;
        }
        match frame.kind {
            FrameKind::Keepalive => {
                // `ABRAS_SABOTAGE_PIPEWIRE_RELAY_KEEPALIVE=1`: end the session
                // instead of refreshing its idle timer.
                if relay_keepalive_sabotage() {
                    break;
                }
            }
            FrameKind::Flush => session.ring.flush(frame.position),
            FrameKind::Audio => {
                payload.resize(frame.payload_bytes(), 0);
                if !read_pcm_exact(&mut stream, &mut payload, shutdown, RELAY_IDLE_TIMEOUT) {
                    break;
                }
                pcm_payload_to_f32(&payload, &mut samples);
                let frames = samples.len() / 2;
                let deadline = Instant::now() + Duration::from_millis(100);
                while session.ring.queued_frames() + frames > session.ring.capacity_frames()
                    && Instant::now() < deadline
                    && !shutdown.load(Ordering::SeqCst)
                {
                    thread::sleep(Duration::from_millis(1));
                }
                if session.ring.push(&samples, frame.position).is_err() {
                    break;
                }
            }
        }
    }
    relay.close_session(session.id);
}

/// Convert a dB gain to the linear factor applied by the render path.
pub fn db_to_linear(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// A unique loopback endpoint for the transport tests: a temp socket path on
/// Unix, a unique `\\.\pipe\` name on Windows.
#[cfg(test)]
fn unique_test_endpoint() -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let tag = format!(
        "abras-ipc-transport-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    );
    #[cfg(unix)]
    {
        std::env::temp_dir().join(format!("{tag}.sock"))
    }
    #[cfg(windows)]
    {
        PathBuf::from(format!(r"\\.\pipe\{tag}"))
    }
}

/// The transport abstraction exercised over the real platform transport:
/// bind a listener through [`IpcServer`], inject a peer through
/// [`LocalStream::connect`], and read the protocol's reply. On Unix this runs
/// in the normal suite; the identical source compiles into the Windows test
/// binary, where the peer is a named pipe and the listener carries the DACL.
#[cfg(test)]
mod local_transport_tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::sync::mpsc;

    fn state() -> DaemonState {
        DaemonState {
            sample_rate: 48_000,
            quantum: 1024,
            ..DaemonState::default()
        }
    }

    /// Read one newline-terminated line on a worker thread and bound the
    /// wait: a Windows pipe stream has no receive timeout to bound it.
    fn read_line_bounded(peer: LocalStream, timeout: Duration) -> std::io::Result<String> {
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(peer);
            let mut line = String::new();
            let _ = sender.send(reader.read_line(&mut line).map(|_| line));
        });
        receiver.recv_timeout(timeout).map_err(|_| {
            std::io::Error::new(ErrorKind::TimedOut, "no reply within the test bound")
        })?
    }

    #[test]
    fn the_transport_serves_a_state_request_to_an_injected_peer() {
        let endpoint = unique_test_endpoint();
        let control = Arc::new(ControlState::new(state()));
        let server = IpcServer::start(&endpoint, control).expect("the listener binds");

        let mut peer = LocalStream::connect(&endpoint).expect("the fake peer connects");
        peer.write_all(b"{\"v\":1,\"id\":7,\"cmd\":\"state\"}\n")
            .unwrap();
        peer.flush().unwrap();
        let line = read_line_bounded(peer, Duration::from_secs(10))
            .expect("the injected peer is answered");
        let reply: Value = serde_json::from_str(&line).expect("one JSON reply line");
        assert_eq!(reply["v"], 1);
        assert_eq!(reply["id"], 7);
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["state"]["sample_rate"], 48_000);
        assert_eq!(reply["state"]["quantum"], 1024);
        server.stop();
    }

    #[test]
    fn a_disconnected_peer_leaves_the_listener_serving() {
        let endpoint = unique_test_endpoint();
        let control = Arc::new(ControlState::new(state()));
        let server = IpcServer::start(&endpoint, control).expect("the listener binds");

        // The first peer drops without sending a byte: the handler reads end
        // of stream and exits, and the listener must keep accepting.
        drop(LocalStream::connect(&endpoint).expect("the first peer connects"));
        thread::sleep(Duration::from_millis(50));

        let mut peer = LocalStream::connect(&endpoint).expect("the second peer connects");
        peer.write_all(b"{\"v\":1,\"cmd\":\"state\"}\n").unwrap();
        peer.flush().unwrap();
        let line =
            read_line_bounded(peer, Duration::from_secs(10)).expect("the second peer is answered");
        let reply: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(reply["ok"], true, "{reply}");
        server.stop();
    }

    #[test]
    fn pcm_sibling_matches_the_shared_relay_rule() {
        // The daemon binds the PCM plane and the M2 client connects to it;
        // both must derive the endpoint with one rule. On Unix these are two
        // independent implementations, so a change on either side goes red.
        for control in [
            "/run/user/1000/abras-pipewire.sock",
            "/tmp/custom",
            "/tmp/name.pcm.sock",
        ] {
            let control = Path::new(control);
            assert_eq!(
                pcm_socket_path(control),
                abras_relay_protocol::transport::pcm_path(control),
                "PCM naming drifted from the shared relay rule for {}",
                control.display()
            );
        }
        #[cfg(windows)]
        assert_eq!(
            pcm_socket_path(Path::new(r"\\.\pipe\abras-relay-user-default")),
            PathBuf::from(r"\\.\pipe\abras-relay-user-default.pcm"),
            "the Windows PCM pipe name lost its sibling suffix"
        );
    }

    #[test]
    fn a_second_daemon_is_refused_on_a_live_endpoint() {
        let endpoint = unique_test_endpoint();
        let control = Arc::new(ControlState::new(state()));
        let server =
            IpcServer::start(&endpoint, control.clone()).expect("the first listener binds");
        match IpcServer::start(&endpoint, control) {
            Err(IpcError::AlreadyRunning(reported)) => {
                assert_eq!(reported, endpoint.display().to_string())
            }
            Err(other) => panic!("expected AlreadyRunning, got {other}"),
            Ok(_) => panic!(
                "a second daemon replaced a live listener; Wine does not enforce \
                 FILE_FLAG_FIRST_PIPE_INSTANCE, so this test requires real Windows"
            ),
        }
        server.stop();
    }
}

/// Windows-only proofs: the security policy encoded in the pipe creation
/// options, and the kernel's first-instance refusal. The protocol behavior
/// over a real pipe is covered by `local_transport_tests`, which runs here
/// too.
#[cfg(all(test, windows))]
mod windows_pipe_tests {
    use super::*;

    #[test]
    fn pipe_listener_options_lock_down_remote_clients_and_the_dacl() {
        let endpoint = unique_test_endpoint();
        let options = pipe_listener_options(&endpoint).expect("the SDDL descriptor parses");
        assert!(
            !options.accept_remote,
            "remote pipe clients must be refused (PIPE_REJECT_REMOTE_CLIENTS)"
        );
        assert!(
            options.security_descriptor.is_some(),
            "an explicit per-owner DACL must be installed, never the token default"
        );
        assert!(options.nonblocking, "the accept loop must poll, not block");
        assert!(matches!(
            options.mode,
            interprocess::os::windows::named_pipe::PipeMode::Bytes
        ));
        assert_eq!(
            options.instance_limit.map(std::num::NonZeroU8::get),
            Some((MAX_CLIENT_CONNECTIONS + 1) as u8),
            "one instance beyond the handler cap serves the refusal"
        );
    }

    #[test]
    fn the_first_pipe_instance_flag_refuses_a_second_daemon() {
        let endpoint = unique_test_endpoint();
        let control = Arc::new(ControlState::new(DaemonState {
            sample_rate: 48_000,
            ..DaemonState::default()
        }));
        let server = IpcServer::start(&endpoint, control.clone()).expect("the first pipe listener");
        assert!(
            matches!(
                IpcServer::start(&endpoint, control),
                Err(IpcError::AlreadyRunning(_))
            ),
            "FILE_FLAG_FIRST_PIPE_INSTANCE must refuse the second daemon on real \
             Windows; Wine ignores the flag and lets the second create succeed"
        );
        server.stop();
    }
}

/// The Unix-socket test suite. The cross-platform transport tests live in
/// `local_transport_tests` (above this module) and run on both targets; these
/// use `UnixStream::pair` and raw socket paths directly.
#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// A relay plane with no renderer attached, for the socket tests.
    fn test_relay() -> Arc<RelayState> {
        RelayState::from_snapshot(48_000, 1024, 0)
    }

    /// A relay plane whose selector can rebuild the chain at runtime, so a
    /// socket test can pay a real (slow) room bake through `handle_client_with`.
    fn selector_relay() -> Arc<RelayState> {
        let cfg = crate::config::SinkConfig {
            renderer: abras_core::plus::RendererMode::Plus,
            sample_rate: 48_000,
            ..crate::config::SinkConfig::default()
        };
        let renderer = Arc::new(Mutex::new(abras_core::plus::Renderer::new(
            abras_core::plus::RendererMode::Plus,
            cfg.plus_cfg(),
            abras_core::dsp::MASK_STEREO,
            48_000,
        )));
        let selector = Arc::new(crate::relay::Selector::new(
            cfg,
            None,
            None,
            abras_core::dsp::MASK_STEREO,
            renderer,
            0,
        ));
        RelayState::new(48_000, 1024, 0, Some(selector))
    }

    fn state() -> DaemonState {
        DaemonState {
            sample_rate: 48_000,
            quantum: 1024,
            latency_samples: 48,
            renderer: "plus".to_string(),
            profile: "studio".to_string(),
            nupola_active: true,
            ..DaemonState::default()
        }
    }

    /// Read one newline-terminated JSON value, buffering partial reads.
    fn read_json_line(
        reader: &mut UnixStream,
        pending: &mut Vec<u8>,
        timeout: Duration,
    ) -> Result<Value, ErrorKind> {
        if let Some(position) = pending.iter().position(|&byte| byte == b'\n') {
            let line: Vec<u8> = pending.drain(..=position).collect();
            return Ok(serde_json::from_slice(&line[..line.len() - 1]).unwrap());
        }
        reader
            .set_read_timeout(Some(timeout.max(Duration::from_millis(1))))
            .unwrap();
        loop {
            if let Some(position) = pending.iter().position(|&byte| byte == b'\n') {
                let line: Vec<u8> = pending.drain(..=position).collect();
                return Ok(serde_json::from_slice(&line[..line.len() - 1]).unwrap());
            }
            let mut buf = [0u8; 4096];
            match reader.read(&mut buf) {
                Ok(0) => return Err(ErrorKind::UnexpectedEof),
                Ok(n) => pending.extend_from_slice(&buf[..n]),
                // A signal can interrupt a blocking read with a timeout set;
                // every production read path retries this, so the test helper
                // must too or a loaded suite reports a spurious EINTR.
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(error) => return Err(error.kind()),
            }
        }
    }

    fn unique_temp_dir(tag: &str) -> PathBuf {
        static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "abras-pw-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Poll an accept-loop gauge until it reads `want`, with a deadline. The
    /// accept loop and its handlers run on other threads, so every gauge
    /// observation in a test is asynchronous.
    fn wait_for_gauge(gauge: &AtomicUsize, want: usize, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if gauge.load(Ordering::SeqCst) == want {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn every_request_parses_from_the_documented_wire_shape() {
        let parsed = parse_request(r#"{"v":1,"id":7,"cmd":"state"}"#).unwrap();
        assert_eq!(
            parsed,
            Request {
                id: Some(7),
                command: Command::State
            }
        );

        let parsed = parse_request(r#"{"v":1,"cmd":"set_ab_side","side":"b"}"#).unwrap();
        assert_eq!(parsed.id, None);
        assert_eq!(parsed.command, Command::SetAbSide(AbSide::B));

        let parsed = parse_request(r#"{"v":1,"cmd":"set_match_gain_db","db":-6.0206}"#).unwrap();
        assert_eq!(parsed.command, Command::SetMatchGainDb(-6.0206));

        // Live control plane (v1): typed selection and gain commands.
        let parsed = parse_request(r#"{"v":1,"cmd":"set_output_gain_db","db":-6.0}"#).unwrap();
        assert_eq!(parsed.command, Command::SetOutputGainDb(-6.0));
        let parsed = parse_request(r#"{"v":1,"cmd":"list_sources"}"#).unwrap();
        assert_eq!(parsed.command, Command::ListSources);
        let parsed = parse_request(r#"{"v":1,"cmd":"set_room","target":"anechoic"}"#).unwrap();
        assert_eq!(parsed.command, Command::SetRoom("anechoic".to_string()));
        let parsed = parse_request(r#"{"v":1,"cmd":"set_head","target":"synthesized"}"#).unwrap();
        assert_eq!(parsed.command, Command::SetHead("synthesized".to_string()));
        let parsed = parse_request(r#"{"v":1,"cmd":"set_renderer","renderer":"plus"}"#).unwrap();
        assert_eq!(parsed.command, Command::SetRenderer("plus".to_string()));
        assert!(
            parse_request(r#"{"v":1,"cmd":"set_room"}"#).is_err(),
            "a missing `target` must be refused, never defaulted"
        );
        assert!(
            parse_request(r#"{"v":1,"cmd":"set_renderer","renderer":3}"#).is_err(),
            "a non-string renderer must be refused"
        );

        let parsed = parse_request(
            r#"{"v":1,"cmd":"set_pose","x_cm":1.0,"y_cm":-2.0,"z_cm":3.0,"yaw_deg":12.5,"pitch_deg":-4.0,"roll_deg":0.5}"#,
        )
        .unwrap();
        assert_eq!(
            parsed.command,
            Command::SetPose(PoseState {
                x_cm: 1.0,
                y_cm: -2.0,
                z_cm: 3.0,
                yaw_deg: 12.5,
                pitch_deg: -4.0,
                roll_deg: 0.5,
            })
        );

        assert_eq!(
            parse_request(r#"{"v":1,"cmd":"subscribe"}"#)
                .unwrap()
                .command,
            Command::Subscribe {
                hz: DEFAULT_PUSH_HZ
            }
        );
        assert_eq!(
            parse_request(r#"{"v":1,"cmd":"subscribe","hz":5}"#)
                .unwrap()
                .command,
            Command::Subscribe { hz: 5 }
        );
        assert_eq!(
            parse_request(r#"{"v":1,"cmd":"unsubscribe"}"#)
                .unwrap()
                .command,
            Command::Unsubscribe
        );
    }

    #[test]
    fn a_foreign_protocol_version_is_refused_by_name() {
        let error = parse_request(r#"{"v":2,"id":1,"cmd":"state"}"#).unwrap_err();
        assert_eq!(
            error,
            ParseError::UnsupportedVersion {
                got: 2,
                expected: 1
            }
        );
        assert!(error.to_string().contains("version 2"));
        assert!(error.to_string().contains("version 1"));
        // A missing version is malformed, not "assume current".
        assert!(matches!(
            parse_request(r#"{"cmd":"state"}"#).unwrap_err(),
            ParseError::Malformed(_)
        ));
    }

    #[test]
    fn malformed_and_out_of_range_requests_are_refused() {
        for line in [
            "not json",
            "[]",
            r#"{"v":1,"id":1}"#,
            r#"{"v":1,"cmd":7}"#,
            r#"{"v":1,"cmd":"nope"}"#,
            r#"{"v":1,"cmd":"set_ab_side","side":"c"}"#,
            r#"{"v":1,"cmd":"set_match_gain_db"}"#,
            r#"{"v":1,"cmd":"set_match_gain_db","db":"-6"}"#,
            r#"{"v":1,"cmd":"subscribe","hz":0}"#,
            r#"{"v":1,"cmd":"subscribe","hz":61}"#,
        ] {
            assert!(
                matches!(parse_request(line), Err(ParseError::Malformed(_))),
                "{line} must be refused"
            );
        }
    }

    #[test]
    fn shutdown_parses_and_is_listed_by_name() {
        assert_eq!(
            parse_request(r#"{"v":1,"id":9,"cmd":"shutdown"}"#).unwrap(),
            Request {
                id: Some(9),
                command: Command::Shutdown
            }
        );
        // A version-less `shutdown` must not be routed to the relay half: the
        // v1 verb is not in the relay command set.
        assert!(!is_relay_command(r#"{"cmd":"shutdown"}"#));
        // An unknown verb's refusal names every verb, `shutdown` included.
        let error = parse_request(r#"{"v":1,"cmd":"shutdown_now"}"#)
            .unwrap_err()
            .to_string();
        assert!(error.contains("shutdown"), "{error}");
    }

    #[test]
    fn a_version_one_relay_verb_is_routed_to_the_half_that_can_name_its_refusal() {
        assert!(is_relay_command(
            r#"{"v":2,"id":1,"cmd":"relay_hello","protocol":2}"#
        ));
        // v1 cannot express the relay plane: the relay half answers
        // `protocol_error`, so the line must reach it rather than the control
        // parser, whose only v1 answer is "unknown command".
        assert!(is_relay_command(
            r#"{"v":1,"id":2,"cmd":"relay_hello","protocol":2}"#
        ));
        for cmd in [
            relay_wire::CMD_LIST_SOURCES,
            relay_wire::CMD_SET_ROOM,
            relay_wire::CMD_SET_HEAD,
        ] {
            assert!(
                !is_relay_command(&format!(r#"{{"v":1,"id":3,"cmd":"{cmd}"}}"#)),
                "v1 `{cmd}` belongs to the control parser"
            );
        }
    }

    /// L1 in `docs/design/daemon-lifecycle-xtc-2026-12-04.md`: the command
    /// replies with the snapshot and sets the flag the run loop polls. The
    /// write-before-flag ordering is enforced in `respond` (the flag is not
    /// set in the match arm), so the 100 ms poll cannot unlink the sockets
    /// between the two. `ABRAS_SABOTAGE_PIPEWIRE_SHUTDOWN_NOOP=1`
    /// acknowledges without setting the flag, reddening the last assertion.
    #[test]
    fn shutdown_command_replies_then_requests_the_exit_flag() {
        let control = Arc::new(ControlState::new(state()));
        let server_shutdown = Arc::new(AtomicBool::new(false));
        let (mut client, server) = UnixStream::pair().unwrap();
        let handle = {
            let control = control.clone();
            let server_shutdown = server_shutdown.clone();
            thread::spawn(move || {
                handle_client_with(
                    LocalStream::from_unix(server),
                    control,
                    test_relay(),
                    server_shutdown,
                    Duration::from_secs(5),
                )
            })
        };
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        client
            .write_all(b"{\"v\":1,\"id\":11,\"cmd\":\"shutdown\"}\n")
            .unwrap();
        let mut pending = Vec::new();
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5)).unwrap();
        assert_eq!(reply["ok"], json!(true), "{reply}");
        assert_eq!(reply["id"], json!(11));
        assert_eq!(reply["state"]["sample_rate"], json!(48_000));
        assert!(
            control.shutdown_requested(),
            "the command must set the flag the run loop polls"
        );
        drop(client);
        server_shutdown.store(true, Ordering::SeqCst);
        let _ = handle.join();
    }

    /// L2: a second `shutdown` on the same live connection is accepted again
    /// (the listener is still up), and ordinary commands still work. The same
    /// `ABRAS_SABOTAGE_PIPEWIRE_SHUTDOWN_NOOP=1` reddens the flag assertion.
    #[test]
    fn shutdown_is_idempotent_and_leaves_the_connection_usable() {
        let control = Arc::new(ControlState::new(state()));
        let server_shutdown = Arc::new(AtomicBool::new(false));
        let (mut client, server) = UnixStream::pair().unwrap();
        let handle = {
            let control = control.clone();
            let server_shutdown = server_shutdown.clone();
            thread::spawn(move || {
                handle_client_with(
                    LocalStream::from_unix(server),
                    control,
                    test_relay(),
                    server_shutdown,
                    Duration::from_secs(5),
                )
            })
        };
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut pending = Vec::new();
        let send = |client: &mut UnixStream, line: &str| {
            client.write_all(line.as_bytes()).unwrap();
            client.write_all(b"\n").unwrap();
        };
        for id in [21, 22] {
            send(
                &mut client,
                &format!(r#"{{"v":1,"id":{id},"cmd":"shutdown"}}"#),
            );
            let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5)).unwrap();
            assert_eq!(reply["ok"], json!(true), "shutdown {id}: {reply}");
            assert_eq!(reply["id"], json!(id));
        }
        send(&mut client, r#"{"v":1,"id":23,"cmd":"state"}"#);
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5)).unwrap();
        assert_eq!(reply["ok"], json!(true), "{reply}");
        assert!(
            control.shutdown_requested(),
            "either shutdown must leave the flag set"
        );
        drop(client);
        server_shutdown.store(true, Ordering::SeqCst);
        let _ = handle.join();
    }

    #[test]
    fn control_state_validates_and_applies_the_gain() {
        let control = ControlState::new(state());
        assert_eq!(control.applied_gain(), 1.0, "A is unity");
        control.set_ab_side(AbSide::B);
        control.set_match_gain_db(-6.0206).unwrap();
        // The render callback reads both through the lock-free copies; they
        // must agree with the mirror the wire `state` serializes.
        assert_eq!(control.ab_side(), AbSide::B);
        assert_eq!(control.match_gain_db(), -6.0206);
        let expected = db_to_linear(-6.0206);
        assert!((control.applied_gain() - expected).abs() < 1e-12);
        assert!((control.applied_gain() - 0.5).abs() < 1e-4);
        control.set_ab_side(AbSide::A);
        assert_eq!(control.ab_side(), AbSide::A);
        assert_eq!(control.applied_gain(), 1.0, "A ignores the match gain");

        assert!(control.set_match_gain_db(f64::NAN).is_err());
        assert!(control.set_match_gain_db(60.1).is_err());
        assert!(control.set_match_gain_db(-60.1).is_err());

        let pose = PoseState {
            yaw_deg: 90.0,
            ..PoseState::default()
        };
        control.set_pose(pose).unwrap();
        // The request is staged, not reported as applied: `state.pose` is the
        // renderer's truth, written by the render block.
        assert_eq!(control.snapshot().pose, PoseState::default());
        assert_eq!(control.take_pose(), Some(pose.to_pose()));
        assert_eq!(control.take_pose(), None, "the mailbox is one-shot");
        assert_eq!(control.snapshot().tracking.source, "ipc");
        assert!(
            control
                .set_pose(PoseState {
                    yaw_deg: f64::INFINITY,
                    ..PoseState::default()
                })
                .is_err()
        );
    }

    #[test]
    fn set_tracking_parses_the_documented_wire_shape() {
        let parsed = parse_request(
            r#"{"v":1,"id":4,"cmd":"set_tracking","enabled":true,"addr":"127.0.0.1:4242","stale_ms":250}"#,
        )
        .unwrap();
        assert_eq!(parsed.id, Some(4));
        assert_eq!(
            parsed.command,
            Command::SetTracking {
                enabled: true,
                addr: "127.0.0.1:4242".to_string(),
                stale_ms: 250,
            }
        );
        let parsed = parse_request(
            r#"{"v":1,"cmd":"set_tracking","enabled":false,"addr":"[::1]:5000","stale_ms":10}"#,
        )
        .unwrap();
        assert_eq!(
            parsed.command,
            Command::SetTracking {
                enabled: false,
                addr: "[::1]:5000".to_string(),
                stale_ms: 10,
            }
        );
        for line in [
            r#"{"v":1,"cmd":"set_tracking"}"#,
            r#"{"v":1,"cmd":"set_tracking","enabled":"yes","addr":"127.0.0.1:4242","stale_ms":250}"#,
            r#"{"v":1,"cmd":"set_tracking","enabled":true,"addr":"not-an-addr","stale_ms":250}"#,
            r#"{"v":1,"cmd":"set_tracking","enabled":true,"addr":"127.0.0.1:4242","stale_ms":9}"#,
            r#"{"v":1,"cmd":"set_tracking","enabled":true,"addr":"127.0.0.1:4242","stale_ms":5001}"#,
        ] {
            assert!(
                matches!(parse_request(line), Err(ParseError::Malformed(_))),
                "{line} must be refused"
            );
        }
    }

    #[test]
    fn tracking_toggles_only_at_the_startup_endpoint() {
        let settings = TrackingSettings::bound("127.0.0.1:0", 250);
        let control = ControlState::new_with_tracking(DaemonState::default(), settings);
        assert!(control.tracking_enabled());
        assert_eq!(control.snapshot().tracking.source, "opentrack");
        assert_eq!(control.snapshot().tracking.addr, "127.0.0.1:0");
        assert_eq!(control.snapshot().tracking.stale_ms, 250);

        // A different endpoint or window is refused, not re-pointed.
        assert_eq!(
            control.set_tracking(true, "127.0.0.1:9", 250).unwrap_err(),
            "tracking endpoint is fixed at startup; restart with --tracking-addr"
        );
        assert_eq!(
            control.set_tracking(true, "127.0.0.1:0", 100).unwrap_err(),
            "tracking stale window is fixed at startup; restart with --tracking-stale-ms"
        );

        // While tracking is enabled the IPC pose writer is closed.
        let pose = PoseState {
            yaw_deg: 12.0,
            ..PoseState::default()
        };
        assert_eq!(
            control.set_pose(pose).unwrap_err(),
            "tracking is enabled; the pose is driven by OpenTrack"
        );
        assert_eq!(control.take_pose(), None);

        control
            .set_tracking(false, "127.0.0.1:0", 250)
            .expect("disabling is accepted with the startup endpoint");
        assert!(!control.tracking_enabled());
        assert_eq!(control.snapshot().tracking.source, "none");

        // Disabled again: IPC may stage a pose once more.
        control.set_pose(pose).unwrap();
        assert_eq!(control.take_pose(), Some(pose.to_pose()));
        assert_eq!(control.snapshot().tracking.source, "ipc");

        // Re-enabling needs the startup endpoint and restores the pump source.
        control.set_tracking(true, "127.0.0.1:0", 250).unwrap();
        assert!(control.tracking_enabled());
        assert_eq!(control.snapshot().tracking.source, "opentrack");
    }

    #[test]
    fn set_tracking_tcp_echo_matches_the_bound_peer() {
        // A TCP receiver's `local_addr()` is the peer without the scheme, so
        // the startup settings carry a bare endpoint plus `Tcp`. An echo of
        // the declared `tcp://` address must match after normalization, while
        // a bare echo changes the transport and is refused. Sabotage
        // `ABRAS_SABOTAGE_PIPEWIRE_TRACKING_ENDPOINT_RAW=1` restores the raw
        // string comparison, so the scheme echo expectation reds.
        let settings =
            TrackingSettings::bound("127.0.0.1:5555", 250).with_transport(TrackingTransport::Tcp);
        let control = ControlState::new_with_tracking(DaemonState::default(), settings);
        control
            .set_tracking(true, "tcp://127.0.0.1:5555", 250)
            .expect("the scheme echo matches the normalized endpoint");
        control
            .set_tracking(false, "tcp://127.0.0.1:5555", 250)
            .expect("disabling with the declared address");
        assert_eq!(
            control
                .set_tracking(true, "127.0.0.1:5555", 250)
                .unwrap_err(),
            "tracking endpoint is fixed at startup; restart with --tracking-addr",
            "a bare echo of a TCP endpoint changes the transport"
        );
        assert_eq!(
            control
                .set_tracking(true, "tcp://127.0.0.1:5556", 250)
                .unwrap_err(),
            "tracking endpoint is fixed at startup; restart with --tracking-addr"
        );
        assert_eq!(
            control
                .set_tracking(true, "ws://127.0.0.1:5555", 250)
                .unwrap_err(),
            "`addr` \"ws://127.0.0.1:5555\" is not a tracking address: unknown tracking \
             transport in \"ws://127.0.0.1:5555\"; use udp:// or tcp://"
        );
    }

    #[test]
    fn state_tracking_exposes_the_v2_contract() {
        let state = fully_populated_state();
        let value = state_value(&state);
        let tracking = value["tracking"]
            .as_object()
            .expect("tracking is a JSON object");
        assert_eq!(
            tracking.len(),
            21,
            "the v2 contract is 21 keys: {tracking:?}"
        );
        assert_eq!(tracking["stage"], "decay");
        assert_eq!(tracking["confidence"], 0.5);
        assert_eq!(tracking["outliers"], 18);
        assert_eq!(tracking["speed_rejected"], 19);
        assert_eq!(tracking["low_confidence"], 20);
        assert_eq!(tracking["submit_errors"], 31);
        assert_eq!(tracking["connected"], true);
        assert_eq!(tracking["transport"], "tcp");
        assert_eq!(tracking["ready"]["bound"], true);
        assert_eq!(tracking["ready"]["plus_renderer"], true);
        assert_eq!(tracking["ready"]["room"], true);
        assert_eq!(tracking["ready"]["rate_48k"], true);
        assert_eq!(tracking["last_error"], "pump stalled");
        for (stage, name) in [
            (Some(StaleStage::Active), "active"),
            (Some(StaleStage::Hold), "hold"),
            (Some(StaleStage::Decay), "decay"),
            (None, "none"),
        ] {
            let mut probe = state.clone();
            probe.tracking.stage = stage;
            assert_eq!(state_value(&probe)["tracking"]["stage"], name);
        }
    }

    #[test]
    fn state_tracking_defaults_when_nothing_bound() {
        let control = ControlState::new(DaemonState::default());
        let state = control.snapshot();
        let value = state_value(&state);
        let tracking = value["tracking"]
            .as_object()
            .expect("tracking is a JSON object");
        assert_eq!(tracking.len(), 21);
        assert_eq!(tracking["enabled"], false);
        assert_eq!(tracking["source"], "none");
        assert_eq!(tracking["addr"], "");
        assert_eq!(tracking["stage"], "none");
        assert_eq!(tracking["confidence"], Value::Null);
        for key in [
            "accepted",
            "rejected",
            "io_errors",
            "outliers",
            "speed_rejected",
            "low_confidence",
            "changed",
            "unchanged",
            "dropped_stale",
            "stale_clears",
            "submit_errors",
        ] {
            assert_eq!(tracking[key], 0, "`{key}` must be zero");
        }
        assert_eq!(tracking["connected"], false);
        assert_eq!(tracking["transport"], Value::Null);
        for key in ["bound", "plus_renderer", "room", "rate_48k"] {
            assert_eq!(tracking["ready"][key], false, "`ready.{key}`");
        }
        assert_eq!(tracking["last_error"], Value::Null);
    }

    #[test]
    fn tracking_settings_publish_startup_readiness() {
        let settings = TrackingSettings::bound("127.0.0.1:0", 250).with_readiness(true, true, true);
        let control = ControlState::new_with_tracking(DaemonState::default(), settings);
        let value = state_value(&control.snapshot());
        for key in ["bound", "plus_renderer", "room", "rate_48k"] {
            assert_eq!(
                value["tracking"]["ready"][key], true,
                "`ready.{key}` must report the build fact"
            );
        }
        let settings = TrackingSettings::default().with_readiness(true, false, true);
        let control = ControlState::new_with_tracking(DaemonState::default(), settings);
        let value = state_value(&control.snapshot());
        assert_eq!(value["tracking"]["ready"]["bound"], false);
        assert_eq!(value["tracking"]["ready"]["plus_renderer"], true);
        assert_eq!(value["tracking"]["ready"]["room"], false);
        assert_eq!(value["tracking"]["ready"]["rate_48k"], true);
    }

    #[test]
    fn recenter_requires_a_bound_enabled_pump() {
        let control = ControlState::new(DaemonState::default());
        assert_eq!(
            control.recenter().unwrap_err(),
            "tracking was not enabled at startup; restart with --tracking"
        );
        assert!(!control.take_recenter(), "nothing may be staged");

        let settings = TrackingSettings::bound("127.0.0.1:0", 250);
        let control = ControlState::new_with_tracking(DaemonState::default(), settings);
        control.set_tracking(false, "127.0.0.1:0", 250).unwrap();
        assert_eq!(
            control.recenter().unwrap_err(),
            "tracking is disabled; enable it before recentering"
        );
        control.set_tracking(true, "127.0.0.1:0", 250).unwrap();
        control.recenter().expect("bound and enabled");
        assert!(control.take_recenter(), "the request must be staged");
        assert!(!control.take_recenter(), "the request is one-shot");

        assert_eq!(
            parse_request(r#"{"v":1,"id":7,"cmd":"recenter"}"#)
                .unwrap()
                .command,
            Command::Recenter
        );
    }

    #[test]
    fn set_tracking_accepts_tcp_and_refuses_unknown_transports() {
        let parsed = parse_request(
            r#"{"v":1,"id":5,"cmd":"set_tracking","enabled":true,"addr":"tcp://127.0.0.1:4242","stale_ms":250}"#,
        )
        .unwrap();
        assert_eq!(
            parsed.command,
            Command::SetTracking {
                enabled: true,
                addr: "tcp://127.0.0.1:4242".to_string(),
                stale_ms: 250,
            }
        );
        let parsed = parse_request(
            r#"{"v":1,"id":6,"cmd":"set_tracking","enabled":false,"addr":"udp://127.0.0.1:4242","stale_ms":250}"#,
        )
        .unwrap();
        assert_eq!(
            parsed.command,
            Command::SetTracking {
                enabled: false,
                addr: "udp://127.0.0.1:4242".to_string(),
                stale_ms: 250,
            }
        );
        for line in [
            r#"{"v":1,"cmd":"set_tracking","enabled":true,"addr":"ws://127.0.0.1:4242","stale_ms":250}"#,
            r#"{"v":1,"cmd":"set_tracking","enabled":true,"addr":"tcp://not an addr","stale_ms":250}"#,
        ] {
            assert!(
                matches!(parse_request(line), Err(ParseError::Malformed(_))),
                "{line} must be refused"
            );
        }
    }

    #[test]
    fn enabling_tracking_was_not_bound_at_startup_is_refused() {
        let control = ControlState::new(DaemonState::default());
        assert_eq!(
            control
                .set_tracking(true, "127.0.0.1:4242", 250)
                .unwrap_err(),
            "tracking was not enabled at startup; restart with --tracking"
        );
        // Disabling an unbound daemon is a no-op, whatever endpoint was echoed.
        control
            .set_tracking(false, "127.0.0.1:9", 999)
            .expect("nothing is bound, so disabling is already in force");
        assert!(!control.tracking_enabled());
    }

    #[test]
    fn a_pose_racing_the_tracker_taking_over_is_refused_not_relabelled() {
        // Deterministic interleaving: the test-only hook fires inside
        // `set_pose` at the ownership decision and enables tracking exactly
        // there. The coherent outcome is a refusal — the tracker owns the
        // pose — never an accepted IPC pose that leaves `source` saying
        // "ipc" while OpenTrack is enabled.
        // Bound at startup but initially disabled, so the hook — not the
        // constructor — is what turns the tracker on mid-`set_pose`.
        let settings = TrackingSettings {
            bound: true,
            enabled: false,
            addr: OPENTRACK_DEFAULT_ADDR.to_string(),
            stale_ms: DEFAULT_TRACKING_STALE_MS,
            transport: TrackingTransport::Udp,
            ready: TrackingReady {
                bound: true,
                ..TrackingReady::default()
            },
        };
        let control = Arc::new(ControlState::new_with_tracking(
            DaemonState::default(),
            settings,
        ));
        assert!(!control.tracking_enabled(), "the race starts disabled");
        let enabler = control.clone();
        control.set_stage_pose_hook(Box::new(move || {
            enabler
                .set_tracking(true, OPENTRACK_DEFAULT_ADDR, DEFAULT_TRACKING_STALE_MS)
                .expect("enabling the bound tracker");
        }));
        let result = control.set_pose(PoseState {
            yaw_deg: 12.0,
            ..PoseState::default()
        });
        let state = control.snapshot();
        assert!(state.tracking.enabled, "the hook enabled tracking");
        assert_eq!(state.tracking.source, "opentrack");
        assert!(
            result.is_err(),
            "a pose that loses the race with enabling tracking must be refused"
        );
        assert!(
            control.take_pose().is_none(),
            "no IPC pose may outlive the tracker taking over"
        );
    }

    #[test]
    fn a_pose_staged_during_a_bound_disable_keeps_the_ipc_label() {
        // Deterministic interleaving: the hook fires inside
        // `set_tracking(false)` after the ownership flag is stored, exactly in
        // the window where the state mirror is published. A pose accepted
        // there belongs to IPC, so the disable must not relabel it.
        let settings = TrackingSettings::bound(OPENTRACK_DEFAULT_ADDR, DEFAULT_TRACKING_STALE_MS);
        let control = Arc::new(ControlState::new_with_tracking(
            DaemonState::default(),
            settings,
        ));
        assert!(control.tracking_enabled());
        let poser = control.clone();
        control.set_stage_tracking_hook(Box::new(move || {
            poser
                .set_pose(PoseState {
                    yaw_deg: 33.0,
                    ..PoseState::default()
                })
                .expect("tracking is already off in this window");
        }));
        control
            .set_tracking(false, OPENTRACK_DEFAULT_ADDR, DEFAULT_TRACKING_STALE_MS)
            .expect("disabling the bound tracker");
        let state = control.snapshot();
        assert!(!state.tracking.enabled);
        assert_eq!(
            state.tracking.source, "ipc",
            "a pose accepted during the disable must keep the ipc label"
        );
        assert!(
            control.take_pose().is_some(),
            "the accepted pose is staged for the next block"
        );
    }

    #[test]
    fn a_pose_staged_during_an_unbound_disable_keeps_the_ipc_label() {
        let control = Arc::new(ControlState::new(DaemonState::default()));
        assert!(!control.tracking_enabled());
        let poser = control.clone();
        control.set_stage_tracking_hook(Box::new(move || {
            poser
                .set_pose(PoseState {
                    yaw_deg: -45.0,
                    ..PoseState::default()
                })
                .expect("nothing is bound, so the pose writer is open");
        }));
        control
            .set_tracking(false, "127.0.0.1:9", 999)
            .expect("nothing is bound, so disabling is already in force");
        assert!(!control.tracking_enabled());
        assert_eq!(control.snapshot().tracking.source, "ipc");
        assert!(control.take_pose().is_some());
    }

    #[test]
    fn snapshot_merges_lock_free_telemetry() {
        let control = ControlState::new(DaemonState::default());
        let pose = Pose {
            x_cm: 1.5,
            y_cm: -2.0,
            z_cm: 3.0,
            yaw_deg: 90.0,
            pitch_deg: -10.0,
            roll_deg: 4.0,
        };
        let telemetry = PoseTelemetry {
            pose: Some(pose),
            accepted: 11,
            rejected: 12,
            io_errors: 13,
            outliers: 14,
            speed_rejected: 15,
            low_confidence: 16,
            changed: 17,
            unchanged: 18,
            dropped_stale: 19,
            stale_clears: 20,
            submit_errors: 21,
            stage: Some(StaleStage::Hold),
            confidence: Some(0.75),
            connected: true,
            transport: Some(TrackingTransport::Tcp),
            error: PoseError::StaleClearRejected,
        };
        let blocks = BlockTelemetry {
            blocks: 31,
            input_frames: 32,
            output_frames: 33,
            overrun_frames: 34,
            underrun_frames: 35,
            format_errors: 36,
            peak_l: 0.5,
            peak_r: 0.25,
            integrated_lufs: Some(-14.5),
            level_match_db: Some(-3.25),
            rendered_blocks: 37,
            crossfade_samples: 38,
        };
        control.publish_chain_latency(432, 304);
        control.publish_pose_telemetry(&telemetry);
        control.publish_block_telemetry(&blocks);

        let state = control.snapshot();
        assert_eq!(state.latency_samples, 432);
        assert_eq!(state.bypass_delay_samples, 304);
        assert_eq!(state.pose, PoseState::from_pose(pose));
        assert_eq!(state.tracking.accepted, 11);
        assert_eq!(state.tracking.rejected, 12);
        assert_eq!(state.tracking.io_errors, 13);
        assert_eq!(state.tracking.outliers, 14);
        assert_eq!(state.tracking.speed_rejected, 15);
        assert_eq!(state.tracking.low_confidence, 16);
        assert_eq!(state.tracking.changed, 17);
        assert_eq!(state.tracking.unchanged, 18);
        assert_eq!(state.tracking.dropped_stale, 19);
        assert_eq!(state.tracking.stale_clears, 20);
        assert_eq!(state.tracking.submit_errors, 21);
        assert_eq!(state.tracking.stage, Some(StaleStage::Hold));
        assert_eq!(state.tracking.confidence, Some(0.75));
        assert!(state.tracking.connected);
        assert_eq!(state.tracking.transport.as_deref(), Some("tcp"));
        assert_eq!(
            state.tracking.last_error.as_deref(),
            Some("renderer stale clear failed")
        );
        assert_eq!(state.blocks, 31);
        assert_eq!(state.input_frames, 32);
        assert_eq!(state.output_frames, 33);
        assert_eq!(state.overrun_frames, 34);
        assert_eq!(state.underrun_frames, 35);
        assert_eq!(state.format_errors, 36);
        assert_eq!(state.peak_l, 0.5);
        assert_eq!(state.peak_r, 0.25);
        assert_eq!(state.integrated_lufs, Some(-14.5));
        assert_eq!(state.level_match_db, Some(-3.25));
        assert_eq!(state.rendered_blocks, 37);
        assert_eq!(state.crossfade_samples, 38);

        // The mirror under the state lock is untouched: the snapshot merged
        // the atomics, the callback never wrote DaemonState.
        {
            let mirror = control
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            assert_eq!(mirror.blocks, 0);
            assert_eq!(mirror.latency_samples, 0);
            assert_eq!(mirror.pose, PoseState::default());
        }

        // A second publication replaces every field; the Option slots clear
        // through the NaN sentinel rather than keeping stale values, and a
        // `None` pose leaves the last rendered pose in place.
        let cleared = PoseTelemetry {
            pose: None,
            stage: None,
            confidence: None,
            transport: None,
            error: PoseError::None,
            ..telemetry
        };
        control.publish_pose_telemetry(&cleared);
        let state = control.snapshot();
        assert_eq!(state.pose.yaw_deg, 90.0);
        assert_eq!(state.tracking.stage, None);
        assert_eq!(state.tracking.confidence, None);
        assert_eq!(state.tracking.transport, None);
        assert_eq!(state.tracking.last_error, None);
        assert_eq!(state.tracking.accepted, 11);

        let cleared_blocks = BlockTelemetry {
            integrated_lufs: None,
            level_match_db: None,
            ..blocks
        };
        control.publish_block_telemetry(&cleared_blocks);
        let state = control.snapshot();
        assert_eq!(state.integrated_lufs, None);
        assert_eq!(state.level_match_db, None);
        assert_eq!(state.blocks, 31);
    }

    #[test]
    fn telemetry_publish_never_waits_for_the_state_lock() {
        // Hold the two locks the pre-A2 callback path took (the state lock for
        // the publish, the mailbox lock for a pose drain) and prove every
        // publish path still completes. `ABRAS_SABOTAGE_POSE_PUBLISH_LOCK=1`
        // restores the pre-A2 state-lock publish, so this reds.
        let control = Arc::new(ControlState::new(DaemonState::default()));
        let state_guard = control
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mailbox_guard = control
            .pending_pose
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (tx, rx) = std::sync::mpsc::channel();
        let publisher = {
            let control = control.clone();
            thread::spawn(move || {
                control.publish_chain_latency(432, 304);
                control.publish_pose_telemetry(&PoseTelemetry::default());
                control.publish_block_telemetry(&BlockTelemetry::default());
                let _ = tx.send(());
            })
        };
        let finished = rx.recv_timeout(Duration::from_secs(2)).is_ok();
        drop(mailbox_guard);
        drop(state_guard);
        assert!(
            finished,
            "a telemetry publish waited for the DaemonState lock; the callback must never take it \
             (ABRAS_SABOTAGE_POSE_PUBLISH_LOCK restores the pre-A2 publish and reds this)"
        );
        publisher
            .join()
            .expect("the publisher thread did not panic");
    }

    #[test]
    fn render_drain_never_blocks_more_than_one_quantum() {
        // The render callback reaches the pose mailbox once per block through
        // `take_pose`, which never blocks: while a writer holds the mailbox
        // the drain skips the block and retries next time. One 1024-frame
        // quantum at 48 kHz is 21.333 ms. `ABRAS_SABOTAGE_POSE_HOLD_US`
        // restores the pre-A2 blocking drain and a 50 ms critical section, so
        // the sabotage run must red the bound.
        let control = Arc::new(ControlState::new(DaemonState::default()));
        let budget = Duration::from_micros(21_333);
        let writer_calls = if pose_hold_sabotage_us().is_some() {
            1
        } else {
            256
        };
        let writer = {
            let control = control.clone();
            thread::spawn(move || {
                for step in 0..writer_calls {
                    control
                        .set_pose(PoseState {
                            yaw_deg: step as f64,
                            ..PoseState::default()
                        })
                        .expect("tracking is disabled, so the pose writer is open");
                }
            })
        };
        let mut samples: Vec<Duration> = Vec::new();
        let mut max = Duration::ZERO;
        while !writer.is_finished() || samples.len() < 256 {
            let at = Instant::now();
            let _ = control.take_pose();
            let elapsed = at.elapsed();
            max = max.max(elapsed);
            samples.push(elapsed);
            if samples.len() >= (1 << 18) {
                break;
            }
        }
        writer.join().expect("the pose writer did not panic");
        samples.sort_unstable();
        let p99 = samples[(samples.len() - 1) * 99 / 100];
        println!(
            "pose mailbox gate: n={} max={max:?} p99={p99:?} budget={budget:?} sabotage_hold={:?}",
            samples.len(),
            pose_hold_sabotage_us()
        );
        assert!(
            max <= budget,
            "a render-block pose drain took {max:?}, over the one-quantum bound {budget:?}; \
             take_pose must try_lock and retry next block, never block on a writer \
             (ABRAS_SABOTAGE_POSE_HOLD_US restores the pre-A2 blocking drain and reds this)"
        );
    }

    #[test]
    fn replies_and_events_carry_the_documented_fields() {
        let state = state();
        let line = ok_reply(Some(9), &state);
        let value: Value = serde_json::from_str(line.trim_end()).unwrap();
        assert_eq!(value["v"], 1);
        assert_eq!(value["id"], 9);
        assert_eq!(value["ok"], true);
        assert_eq!(value["state"]["sample_rate"], 48_000);
        assert_eq!(value["state"]["pose"]["yaw_deg"], 0.0);
        assert_eq!(value["state"]["integrated_lufs"], Value::Null);
        assert_eq!(value["state"]["tracking"]["enabled"], false);
        assert_eq!(value["state"]["tracking"]["source"], "none");
        assert_eq!(value["state"]["tracking"]["addr"], "");
        assert_eq!(value["state"]["tracking"]["accepted"], 0);
        assert_eq!(value["state"]["tracking"]["last_error"], Value::Null);

        let line = error_reply(None, "boom");
        let value: Value = serde_json::from_str(line.trim_end()).unwrap();
        assert_eq!(value["ok"], false);
        assert_eq!(value["error"], "boom");

        let line = telemetry_event(&state);
        let value: Value = serde_json::from_str(line.trim_end()).unwrap();
        assert_eq!(value["event"], "telemetry");
        assert_eq!(value["state"]["nupola_active"], true);
    }

    /// One refusal per oversized line, and the line's tail is discarded through
    /// its newline instead of being framed as lines of its own. Regression: the
    /// old code cleared `pending` mid-line, so the remainder of the refused line
    /// was parsed as fresh requests and every further chunk produced another
    /// error reply.
    #[test]
    fn an_oversized_line_is_refused_once_and_its_tail_never_reaches_the_parser() {
        use std::io::{ErrorKind, Read, Write};
        use std::os::unix::net::UnixStream;

        fn read_reply(
            client: &mut UnixStream,
            pending: &mut Vec<u8>,
            timeout: Duration,
        ) -> Result<Value, ErrorKind> {
            client.set_read_timeout(Some(timeout)).unwrap();
            loop {
                if let Some(position) = pending.iter().position(|&byte| byte == b'\n') {
                    let line: Vec<u8> = pending.drain(..=position).collect();
                    return Ok(serde_json::from_slice(&line[..line.len() - 1]).unwrap());
                }
                let mut buf = [0u8; 4096];
                match client.read(&mut buf) {
                    Ok(0) => return Err(ErrorKind::UnexpectedEof),
                    Ok(n) => pending.extend_from_slice(&buf[..n]),
                    Err(error) => return Err(error.kind()),
                }
            }
        }

        let control = Arc::new(ControlState::new(state()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let (client, server) = UnixStream::pair().unwrap();
        let handle = {
            let control = control.clone();
            let shutdown = shutdown.clone();
            std::thread::spawn(move || {
                handle_client(
                    LocalStream::from_unix(server),
                    control,
                    test_relay(),
                    shutdown,
                )
            })
        };

        let mut writer = client.try_clone().unwrap();
        let mut reader = client;
        let mut pending = Vec::new();

        // The first chunk passes the limit with no newline in sight, so the
        // refusal happens while the rest of the line is still unwritten.
        writer.write_all(&vec![b'x'; MAX_LINE_BYTES + 64]).unwrap();
        writer.flush().unwrap();
        let first = read_reply(&mut reader, &mut pending, Duration::from_secs(2))
            .expect("the oversized line must be refused");
        assert_eq!(first["ok"], false);
        assert!(first["error"].as_str().unwrap().contains("exceeds"));

        // The rest of the refused line, its terminating newline, and a valid
        // request behind it.
        writer.write_all(&vec![b'x'; MAX_LINE_BYTES + 64]).unwrap();
        writer.write_all(b"\n").unwrap();
        writer
            .write_all(br#"{"v":1,"id":42,"cmd":"state"}"#)
            .unwrap();
        writer.write_all(b"\n").unwrap();
        writer.flush().unwrap();

        let mut errors = 1;
        let answer = loop {
            let reply = read_reply(&mut reader, &mut pending, Duration::from_secs(2))
                .expect("the valid request must still be answered");
            if reply["ok"] == false {
                errors += 1;
            }
            if reply["id"] == 42 {
                break reply;
            }
        };
        assert_eq!(answer["ok"], true);
        assert_eq!(
            errors, 1,
            "the tail of the refused line must not be parsed as requests"
        );

        shutdown.store(true, Ordering::SeqCst);
        drop(writer);
        drop(reader);
        let _ = handle.join();
    }

    /// A state with every field set to a distinctive value: no `Option` is
    /// null and no counter is zero, so a swapped or defaulted wire key is
    /// caught by name.
    fn fully_populated_state() -> DaemonState {
        DaemonState {
            ab_side: AbSide::B,
            match_gain_db: -6.5,
            output_gain_db: -3.25,
            pose: PoseState {
                x_cm: 1.5,
                y_cm: -2.5,
                z_cm: 3.5,
                yaw_deg: 12.0,
                pitch_deg: -3.0,
                roll_deg: 0.5,
            },
            tracking: DaemonTracking {
                enabled: true,
                source: "opentrack".to_string(),
                addr: "127.0.0.1:4242".to_string(),
                stale_ms: 250,
                stage: Some(StaleStage::Decay),
                confidence: Some(0.5),
                accepted: 11,
                rejected: 12,
                io_errors: 13,
                outliers: 18,
                speed_rejected: 19,
                low_confidence: 20,
                changed: 14,
                unchanged: 15,
                dropped_stale: 16,
                stale_clears: 17,
                submit_errors: 31,
                connected: true,
                transport: Some("tcp".to_string()),
                ready: TrackingReady {
                    bound: true,
                    plus_renderer: true,
                    room: true,
                    rate_48k: true,
                },
                last_error: Some("pump stalled".to_string()),
            },
            blocks: 21,
            input_frames: 22,
            output_frames: 23,
            overrun_frames: 24,
            underrun_frames: 25,
            format_errors: 26,
            peak_l: 0.25,
            peak_r: 0.5,
            integrated_lufs: Some(-18.5),
            level_match_db: Some(3.25),
            bypass_delay_samples: 27,
            rendered_blocks: 28,
            crossfade_samples: 29,
            latency_samples: 30,
            sample_rate: 48_000,
            quantum: 1_024,
            renderer: "plus".to_string(),
            profile: "studio".to_string(),
            transducer: Some(abras_core::transducer::TransducerAssessment {
                profile: "headphone-dynamic".to_string(),
                peak_excursion_mm: 0.123,
                peak_excursion_pct_xmax: 15.375,
                thermal_rise_c: 0.42,
                peak_power_w: 0.031,
                min_bl_ratio: 0.97,
                est_thd_pct: 0.25,
                excursion_headroom_db: 16.25,
            }),
            xtc: Some(DaemonXtc {
                span_deg: 25.0,
                dist_m: 1.25,
                reg_beta: 0.05,
                bass_hz: 90.0,
                latency_samples: 1_122,
                generation: 3,
            }),
            nupola_active: true,
            capture_state: "streaming".to_string(),
            playback_state: "paused".to_string(),
        }
    }

    fn path_value<'a>(value: &'a Value, path: &str) -> Option<&'a Value> {
        let mut current = value;
        for part in path.split('.') {
            current = current.get(part)?;
        }
        Some(current)
    }

    fn keys_of(value: &Value) -> Vec<&str> {
        let mut keys: Vec<&str> = value
            .as_object()
            .expect("state objects are JSON objects")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        keys
    }

    #[test]
    fn every_state_key_crosses_the_wire_with_its_own_value() {
        let state = fully_populated_state();
        let value = state_value(&state);
        // One distinctive value per emitted leaf, so a dropped, renamed or
        // swapped key fails by name. `ABRAS_SABOTAGE_PIPEWIRE_WIRE_KEY=<key>`
        // drops a key here and must turn this test red.
        let expected = [
            ("ab_side", json!("b")),
            ("match_gain_db", json!(-6.5)),
            ("output_gain_db", json!(-3.25)),
            ("pose.x_cm", json!(1.5)),
            ("pose.y_cm", json!(-2.5)),
            ("pose.z_cm", json!(3.5)),
            ("pose.yaw_deg", json!(12.0)),
            ("pose.pitch_deg", json!(-3.0)),
            ("pose.roll_deg", json!(0.5)),
            ("tracking.enabled", json!(true)),
            ("tracking.source", json!("opentrack")),
            ("tracking.addr", json!("127.0.0.1:4242")),
            ("tracking.stale_ms", json!(250)),
            ("tracking.stage", json!("decay")),
            ("tracking.confidence", json!(0.5)),
            ("tracking.accepted", json!(11)),
            ("tracking.rejected", json!(12)),
            ("tracking.io_errors", json!(13)),
            ("tracking.outliers", json!(18)),
            ("tracking.speed_rejected", json!(19)),
            ("tracking.low_confidence", json!(20)),
            ("tracking.changed", json!(14)),
            ("tracking.unchanged", json!(15)),
            ("tracking.dropped_stale", json!(16)),
            ("tracking.stale_clears", json!(17)),
            ("tracking.submit_errors", json!(31)),
            ("tracking.connected", json!(true)),
            ("tracking.transport", json!("tcp")),
            ("tracking.ready.bound", json!(true)),
            ("tracking.ready.plus_renderer", json!(true)),
            ("tracking.ready.room", json!(true)),
            ("tracking.ready.rate_48k", json!(true)),
            ("tracking.last_error", json!("pump stalled")),
            ("blocks", json!(21)),
            ("input_frames", json!(22)),
            ("output_frames", json!(23)),
            ("overrun_frames", json!(24)),
            ("underrun_frames", json!(25)),
            ("format_errors", json!(26)),
            ("peak_l", json!(0.25)),
            ("peak_r", json!(0.5)),
            ("integrated_lufs", json!(-18.5)),
            ("level_match_db", json!(3.25)),
            ("bypass_delay_samples", json!(27)),
            ("rendered_blocks", json!(28)),
            ("crossfade_samples", json!(29)),
            ("latency_samples", json!(30)),
            ("sample_rate", json!(48_000)),
            ("quantum", json!(1_024)),
            ("renderer", json!("plus")),
            ("profile", json!("studio")),
            ("transducer.profile", json!("headphone-dynamic")),
            ("transducer.peak_excursion_mm", json!(0.123)),
            ("transducer.peak_excursion_pct_xmax", json!(15.375)),
            ("transducer.thermal_rise_c", json!(0.42)),
            ("transducer.peak_power_w", json!(0.031)),
            ("transducer.min_bl_ratio", json!(0.97)),
            ("transducer.est_thd_pct", json!(0.25)),
            ("transducer.excursion_headroom_db", json!(16.25)),
            ("xtc.span_deg", json!(25.0)),
            ("xtc.dist_m", json!(1.25)),
            ("xtc.reg_beta", json!(0.05)),
            ("xtc.bass_hz", json!(90.0)),
            ("xtc.latency_samples", json!(1_122)),
            ("xtc.generation", json!(3)),
            ("nupola_active", json!(true)),
            ("capture_state", json!("streaming")),
            ("playback_state", json!("paused")),
        ];
        for (path, want) in &expected {
            assert_eq!(
                path_value(&value, path),
                Some(want),
                "wire key `{path}` must carry the state's own value"
            );
        }
        // The emitted surface is exactly the pinned set: a new key without a
        // pin, or a dropped one, fails here even if the table goes stale.
        let mut top: Vec<&str> = expected
            .iter()
            .map(|(path, _)| *path)
            .filter(|path| !path.contains('.'))
            .chain(["pose", "tracking", "transducer", "xtc"])
            .collect();
        top.sort_unstable();
        assert_eq!(keys_of(&value), top, "top-level state keys");
        let mut pose_keys: Vec<&str> = expected
            .iter()
            .filter_map(|(path, _)| path.strip_prefix("pose."))
            .collect();
        pose_keys.sort_unstable();
        assert_eq!(keys_of(&value["pose"]), pose_keys, "pose keys");
        let mut tracking_keys: Vec<&str> = expected
            .iter()
            .filter_map(|(path, _)| path.strip_prefix("tracking."))
            .filter(|key| !key.contains('.'))
            .chain(["ready"])
            .collect();
        tracking_keys.sort_unstable();
        assert_eq!(keys_of(&value["tracking"]), tracking_keys, "tracking keys");

        // Both reply shapes carry the identical state object; neither can
        // drift from the emitter above.
        let ok: Value = serde_json::from_str(ok_reply(Some(9), &state).trim_end()).unwrap();
        assert_eq!(ok["state"], value, "the ok reply carries the whole state");
        let event: Value = serde_json::from_str(telemetry_event(&state).trim_end()).unwrap();
        assert_eq!(
            event["state"], value,
            "the telemetry event carries the whole state"
        );
    }

    /// I-14 §3.4: the transducer assessment is additive. It is absent while
    /// the monitor is off (`None`) and present with the profile and every
    /// finite number when it exists.
    #[test]
    fn state_json_names_the_transducer_assessment() {
        let off = state_value(&DaemonState::default());
        assert!(off.get("transducer").is_none(), "no monitor, no key: {off}");

        let mut monitor = abras_core::transducer::TransducerMonitor::new(
            abras_core::transducer::TransducerProfile::HeadphoneDynamic32,
            48_000,
        )
        .expect("the dynamic profile builds a monitor");
        let mut left = vec![0.0f64; 1024];
        let mut right = vec![0.0f64; 1024];
        for (index, sample) in left.iter_mut().enumerate() {
            *sample = (index as f64 * 0.05).sin() * 0.2;
        }
        for (index, sample) in right.iter_mut().enumerate() {
            *sample = (index as f64 * 0.07).sin() * 0.2;
        }
        monitor.push(&left, &right);
        let state = DaemonState {
            transducer: Some(monitor.summarize()),
            ..DaemonState::default()
        };
        let value = state_value(&state);
        let transducer = value
            .get("transducer")
            .expect("an assessment must cross the wire");
        assert_eq!(transducer["profile"], json!("headphone-dynamic"));
        for key in [
            "peak_excursion_mm",
            "peak_excursion_pct_xmax",
            "thermal_rise_c",
            "peak_power_w",
            "min_bl_ratio",
            "est_thd_pct",
            "excursion_headroom_db",
        ] {
            let leaf = transducer
                .get(key)
                .unwrap_or_else(|| panic!("missing `{key}` in {transducer}"));
            assert!(
                leaf.is_number() || leaf.is_string(),
                "`{key}` must be a JSON number (or `unbounded`): {leaf}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn socket_path_resolution_prefers_the_pipewire_runtime_dir() {
        // The resolver is pure over its inputs; this test does not touch the
        // process environment or either socket. `set_var` is unsafe since
        // edition 2024, and this crate forbids unsafe code, so the precedence
        // is exercised through the explicit-input form.
        let pipewire = std::ffi::OsStr::new("/run/abras-test-a");
        let xdg = std::ffi::OsStr::new("/run/abras-test-b");
        assert_eq!(
            default_socket_path_from(Some(pipewire), Some(xdg)).unwrap(),
            PathBuf::from("/run/abras-test-a").join(DEFAULT_SOCKET_FILE)
        );
        assert_eq!(
            default_socket_path_from(None, Some(xdg)).unwrap(),
            PathBuf::from("/run/abras-test-b").join(DEFAULT_SOCKET_FILE)
        );
        assert_eq!(
            default_socket_path_from(None, None),
            None,
            "neither runtime directory set is a reportable `None`, not a guess"
        );
    }

    // --- PCM data plane -----------------------------------------------------

    static PCM_TEMP_COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    #[test]
    fn pcm_handshake_parses_and_refuses_bad_shapes() {
        let open = parse_pcm_open(
            r#"{"v":1,"cmd":"pcm_open","rate":48000,"channels":2,"format":"f32le"}"#,
        )
        .unwrap();
        assert_eq!(
            open,
            PcmOpen {
                rate: 48_000,
                channels: 2
            }
        );
        let reply: Value = serde_json::from_str(pcm_open_reply(open).trim_end()).unwrap();
        assert_eq!(reply["v"], 1);
        assert_eq!(reply["ok"], true);
        assert_eq!(reply["pcm"]["rate"], 48_000);
        assert_eq!(reply["pcm"]["channels"], 2);
        assert_eq!(reply["pcm"]["format"], PCM_FORMAT_F32LE);
        assert_eq!(reply["pcm"]["max_payload_bytes"], PCM_MAX_PAYLOAD_BYTES);
        assert_eq!(reply["pcm"]["queue_frames"], PCM_FEED_FRAMES);

        let error = parse_pcm_open(
            r#"{"v":2,"cmd":"pcm_open","rate":48000,"channels":2,"format":"f32le"}"#,
        )
        .unwrap_err();
        assert_eq!(
            error,
            ParseError::UnsupportedVersion {
                got: 2,
                expected: 1
            }
        );
        for line in [
            "not json",
            r#"{"cmd":"pcm_open","rate":48000,"channels":2,"format":"f32le"}"#,
            r#"{"v":1,"cmd":"state","rate":48000,"channels":2,"format":"f32le"}"#,
            r#"{"v":1,"cmd":"pcm_open","rate":48000,"channels":2,"format":"s16le"}"#,
            r#"{"v":1,"cmd":"pcm_open","rate":0,"channels":2,"format":"f32le"}"#,
            r#"{"v":1,"cmd":"pcm_open","rate":"48000","channels":2,"format":"f32le"}"#,
            r#"{"v":1,"cmd":"pcm_open","rate":48000,"channels":1,"format":"f32le"}"#,
            r#"{"v":1,"cmd":"pcm_open","rate":48000,"format":"f32le"}"#,
        ] {
            assert!(
                matches!(parse_pcm_open(line), Err(ParseError::Malformed(_))),
                "{line} must be refused"
            );
        }
    }

    #[test]
    fn pcm_frame_header_round_trips_and_the_wire_is_pinned() {
        // This byte sequence is the shared pin: the GUI playback encoder
        // (`abras-gui/src/playback.rs`) asserts the same 28 bytes.
        let audio = PcmFrameHeader::audio(48_000, 2, 0x0102_0304_0506_0708);
        let bytes = audio.to_bytes().unwrap();
        let expected: [u8; PCM_HEADER_BYTES] = [
            0x41, 0x42, 0x52, 0x31, // "ABR1"
            0x00, // kind: audio
            0x00, // flags
            0x00, 0x00, // reserved
            0x80, 0xBB, 0x00, 0x00, // 48 000 Hz
            0x02, 0x00, 0x00, 0x00, // 2 frames
            0x10, 0x00, 0x00, 0x00, // 16 payload bytes
            0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, // position
        ];
        assert_eq!(
            bytes, expected,
            "the 28-byte frame layout is pinned on both sides of the socket"
        );
        assert_eq!(PcmFrameHeader::from_bytes(&bytes).unwrap(), audio);
        assert_eq!(
            PcmFrameHeader::from_bytes(&bytes[..PCM_HEADER_BYTES - 1]),
            Err(PcmFrameError::ShortHeader {
                got: PCM_HEADER_BYTES - 1
            })
        );

        let flush = PcmFrameHeader::flush(48_000, 100);
        let flush_bytes = flush.to_bytes().unwrap();
        assert_eq!(
            &flush_bytes[..8],
            &[0x41, 0x42, 0x52, 0x31, 0x01, 0x00, 0x00, 0x00],
            "flush is kind 1 and carries no samples"
        );
        assert_eq!(flush.payload_bytes(), 0);
        assert_eq!(PcmFrameHeader::from_bytes(&flush_bytes).unwrap(), flush);

        let mut bad = bytes;
        bad[0] = 0;
        assert_eq!(
            PcmFrameHeader::from_bytes(&bad),
            Err(PcmFrameError::BadMagic)
        );
        let mut bad = bytes;
        bad[4] = 9;
        assert_eq!(
            PcmFrameHeader::from_bytes(&bad),
            Err(PcmFrameError::UnknownKind(9))
        );
        let mut bad = bytes;
        bad[5] = 1;
        assert!(matches!(
            PcmFrameHeader::from_bytes(&bad),
            Err(PcmFrameError::NonZeroFlags { .. })
        ));
        let mut bad = bytes;
        bad[8..12].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            PcmFrameHeader::from_bytes(&bad),
            Err(PcmFrameError::ZeroRate)
        );
        let mut bad = bytes;
        bad[12..16].copy_from_slice(&0u32.to_le_bytes());
        bad[16..20].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            PcmFrameHeader::from_bytes(&bad),
            Err(PcmFrameError::ZeroFrames)
        );
        let mut bad = bytes;
        bad[16..20].copy_from_slice(&8u32.to_le_bytes());
        assert!(matches!(
            PcmFrameHeader::from_bytes(&bad),
            Err(PcmFrameError::PayloadSize { .. })
        ));
        let mut oversized = PcmFrameHeader::audio(48_000, 8193, 0).to_bytes().unwrap();
        let payload = 8193u32 * 8;
        oversized[16..20].copy_from_slice(&payload.to_le_bytes());
        assert_eq!(
            PcmFrameHeader::from_bytes(&oversized),
            Err(PcmFrameError::PayloadTooLarge(payload as usize))
        );
        let mut bad = flush_bytes;
        bad[12..16].copy_from_slice(&1u32.to_le_bytes());
        bad[16..20].copy_from_slice(&8u32.to_le_bytes());
        assert!(matches!(
            PcmFrameHeader::from_bytes(&bad),
            Err(PcmFrameError::FlushHasPayload { .. })
        ));
    }

    #[test]
    fn pcm_socket_path_is_the_control_socket_sibling() {
        assert_eq!(
            pcm_socket_path(Path::new("/run/user/1000/abras-pipewire.sock")),
            PathBuf::from("/run/user/1000/abras-pipewire.pcm.sock")
        );
        assert_eq!(
            pcm_socket_path(Path::new("/tmp/custom.sock")),
            PathBuf::from("/tmp/custom.pcm.sock")
        );
        assert_eq!(
            pcm_socket_path(Path::new("/tmp/custom")),
            PathBuf::from("/tmp/custom.pcm")
        );
    }

    #[test]
    fn pcm_feed_enforces_the_bound_and_flush_clears_it() {
        let feed = PcmFeed::new(8);
        assert!(matches!(
            feed.push(&[0.0; 16], 0),
            Err(PcmFeedError::SessionClosed)
        ));
        feed.begin_session().unwrap();
        assert_eq!(feed.push(&[0.0; 17], 0), Err(PcmFeedError::OddSamples(17)));
        assert_eq!(
            feed.push(&[0.0; 20], 0),
            Err(PcmFeedError::FrameTooLarge {
                frames: 10,
                capacity: 8
            })
        );
        let block: Vec<f32> = (0..16).map(|sample| sample as f32).collect();
        feed.push(&block, 100).unwrap();
        assert!(feed.is_active(), "delivered audio claims the sink");
        let stats = feed.stats();
        assert_eq!(stats.queued_frames, 8);
        assert_eq!(stats.base_position, 100);
        assert_eq!(stats.pushed_frames, 8);

        // The bound blocks a second producer until the render pulls; with
        // `ABRAS_SABOTAGE_PIPEWIRE_PCM_FEED=1` the queue is unbounded and this
        // assertion fails (the red leg).
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let pusher = feed.clone();
        let handle = thread::spawn(move || {
            let result = pusher.push(&[7.0f32; 8], 108);
            done_tx.send(result).unwrap();
        });
        thread::sleep(Duration::from_millis(80));
        assert!(
            done_rx.try_recv().is_err(),
            "a full feed must block the pusher, not grow without bound"
        );
        let (mut left, mut right) = ([0.0f32; 4], [0.0f32; 4]);
        assert_eq!(feed.pop_into(&mut left, &mut right), 4);
        assert_eq!(left, [0.0, 2.0, 4.0, 6.0]);
        assert_eq!(right, [1.0, 3.0, 5.0, 7.0]);
        match done_rx.recv_timeout(Duration::from_secs(1)) {
            Ok(Ok(())) => {}
            other => panic!("the blocked pusher did not complete: {other:?}"),
        }
        handle.join().unwrap();
        let stats = feed.stats();
        assert_eq!(stats.queued_frames, 8, "4 left + 4 pushed");
        assert_eq!(stats.base_position, 104);

        // Flush drops queued audio and re-bases the timeline.
        feed.flush(500);
        let stats = feed.stats();
        assert_eq!(stats.queued_frames, 0);
        assert_eq!(stats.base_position, 500);
        assert_eq!(stats.flush_count, 1);
        let (mut left, mut right) = ([9.0f32; 2], [9.0f32; 2]);
        assert_eq!(feed.pop_into(&mut left, &mut right), 0);
        assert_eq!(left, [0.0, 0.0], "a short pull is silence, not stale audio");
        assert_eq!(feed.stats().underrun_frames, 2);
        feed.end_session();
        assert!(!feed.is_active());
        assert!(!feed.stats().session_open);
    }

    /// The feed's timeline rule: a jump while frames are queued is counted
    /// and re-based so `base_position + queued_frames` still names the
    /// producer's next position, while an empty queue re-bases silently
    /// (the seek/restart path).
    #[test]
    fn pcm_feed_counts_a_position_jump_and_rebases_the_timeline() {
        let feed = PcmFeed::new(8);
        feed.begin_session().unwrap();
        feed.push(&[1.0f32; 4], 100).unwrap();
        assert_eq!(feed.stats().base_position, 100);

        feed.push(&[2.0f32; 4], 1_000).unwrap();
        let stats = feed.stats();
        assert_eq!(stats.discontinuities, 1);
        assert_eq!(stats.queued_frames, 4);
        assert_eq!(stats.base_position, 998);
        assert_eq!(stats.base_position + stats.queued_frames as u64, 1_002);

        let (mut left, mut right) = ([0.0f32; 4], [0.0f32; 4]);
        assert_eq!(feed.pop_into(&mut left, &mut right), 4);
        feed.push(&[3.0f32; 2], 50_000).unwrap();
        let stats = feed.stats();
        assert_eq!(stats.discontinuities, 1, "an empty queue re-bases silently");
        assert_eq!(stats.base_position, 50_000);
        assert_eq!(stats.queued_frames, 1);
        feed.end_session();
    }

    /// D2: the two PCM planes share one session slot. A relay `pcm_open`
    /// while a v1 player session is open must answer `session_busy`, and the
    /// reverse order must refuse the player the same way.
    #[test]
    fn the_two_pcm_planes_share_one_session_slot() {
        fn connection(
            feed: Arc<PcmFeed>,
            relay: Arc<RelayState>,
            shutdown: Arc<AtomicBool>,
        ) -> (UnixStream, thread::JoinHandle<()>) {
            let (client, server) = UnixStream::pair().unwrap();
            let handle = thread::spawn(move || {
                handle_pcm_client_with(
                    LocalStream::from_unix(server),
                    feed,
                    48_000,
                    relay,
                    shutdown,
                    Duration::from_secs(5),
                    Duration::from_secs(5),
                )
            });
            (client, handle)
        }
        fn send(client: &mut UnixStream, line: &str) {
            client.write_all(line.as_bytes()).unwrap();
            client.write_all(b"\n").unwrap();
        }
        const PLAYER: &str =
            r#"{"v":1,"cmd":"pcm_open","rate":48000,"channels":2,"format":"f32le"}"#;
        const RELAY: &str = r#"{"v":2,"cmd":"pcm_open","mode":"relay","rate":48000,"channels":2,"format":"f32le","pre_roll_frames":960,"block_frames":512}"#;

        // Player first, relay second.
        {
            let feed = PcmFeed::new(PCM_FEED_FRAMES);
            let relay = test_relay();
            let shutdown = Arc::new(AtomicBool::new(false));
            let (mut player, player_handle) =
                connection(feed.clone(), relay.clone(), shutdown.clone());
            send(&mut player, PLAYER);
            let mut pending = Vec::new();
            let reply = read_json_line(&mut player, &mut pending, Duration::from_secs(2)).unwrap();
            assert_eq!(reply["ok"], true, "the player opens first: {reply}");

            let (mut relay_client, relay_handle) =
                connection(feed.clone(), relay.clone(), shutdown.clone());
            send(&mut relay_client, RELAY);
            let mut pending = Vec::new();
            let reply =
                read_json_line(&mut relay_client, &mut pending, Duration::from_secs(2)).unwrap();
            assert_eq!(
                reply["ok"], false,
                "a relay session must not open over a player session: {reply}"
            );
            assert_eq!(reply["code"], "session_busy", "{reply}");

            shutdown.store(true, Ordering::SeqCst);
            drop(player);
            drop(relay_client);
            let _ = player_handle.join();
            let _ = relay_handle.join();
        }

        // Relay first, player second.
        {
            let feed = PcmFeed::new(PCM_FEED_FRAMES);
            let relay = test_relay();
            let shutdown = Arc::new(AtomicBool::new(false));
            let (mut relay_client, relay_handle) =
                connection(feed.clone(), relay.clone(), shutdown.clone());
            send(&mut relay_client, RELAY);
            let mut pending = Vec::new();
            let reply =
                read_json_line(&mut relay_client, &mut pending, Duration::from_secs(2)).unwrap();
            assert_eq!(reply["ok"], true, "the relay opens first: {reply}");

            let (mut player, player_handle) =
                connection(feed.clone(), relay.clone(), shutdown.clone());
            send(&mut player, PLAYER);
            let mut pending = Vec::new();
            let reply = read_json_line(&mut player, &mut pending, Duration::from_secs(2)).unwrap();
            assert_eq!(
                reply["ok"], false,
                "a player session must not open over a relay session: {reply}"
            );
            assert_eq!(reply["code"], "session_busy", "{reply}");

            shutdown.store(true, Ordering::SeqCst);
            drop(player);
            drop(relay_client);
            let _ = player_handle.join();
            let _ = relay_handle.join();
        }
    }

    /// §2.3: a mid-session violation closes the session with a named error,
    /// not a silent EOF. A malformed header answers `protocol_error`, a header
    /// at the wrong rate answers `rate_unsupported`, and both release the
    /// one-session slot.
    #[test]
    fn relay_protocol_violations_answer_a_named_error_before_closing() {
        fn connection(
            feed: Arc<PcmFeed>,
            relay: Arc<RelayState>,
            shutdown: Arc<AtomicBool>,
        ) -> (UnixStream, thread::JoinHandle<()>) {
            let (client, server) = UnixStream::pair().unwrap();
            let handle = thread::spawn(move || {
                handle_pcm_client_with(
                    LocalStream::from_unix(server),
                    feed,
                    48_000,
                    relay,
                    shutdown,
                    Duration::from_secs(5),
                    Duration::from_secs(5),
                )
            });
            (client, handle)
        }
        const RELAY: &str = r#"{"v":2,"cmd":"pcm_open","mode":"relay","rate":48000,"channels":2,"format":"f32le","pre_roll_frames":960,"block_frames":512}"#;

        // A malformed header (bad magic) after the session is open.
        {
            let feed = PcmFeed::new(PCM_FEED_FRAMES);
            let relay = test_relay();
            let shutdown = Arc::new(AtomicBool::new(false));
            let (mut client, handle) = connection(feed, relay.clone(), shutdown.clone());
            client.write_all(RELAY.as_bytes()).unwrap();
            client.write_all(b"\n").unwrap();
            let mut pending = Vec::new();
            let opened = read_json_line(&mut client, &mut pending, Duration::from_secs(2)).unwrap();
            assert_eq!(opened["ok"], true, "the relay opens: {opened}");
            let session_id = opened["session_id"].as_u64().unwrap();
            client
                .write_all(&[0u8; abras_relay_protocol::frame::HEADER_BYTES])
                .unwrap();
            let error = read_json_line(&mut client, &mut pending, Duration::from_secs(2))
                .expect("a named error reply, not a silent close");
            assert_eq!(error["ok"], false, "{error}");
            assert_eq!(error["code"], "protocol_error", "{error}");
            assert_eq!(error["id"], session_id, "{error}");
            assert!(
                read_json_line(&mut client, &mut pending, Duration::from_secs(2)).is_err(),
                "the named error is followed by the close"
            );
            shutdown.store(true, Ordering::SeqCst);
            drop(client);
            let _ = handle.join();
            assert!(
                !relay.session_busy(),
                "the refused session released the one-session slot"
            );
        }

        // A well-formed header whose rate does not match the negotiated rate.
        {
            let feed = PcmFeed::new(PCM_FEED_FRAMES);
            let relay = test_relay();
            let shutdown = Arc::new(AtomicBool::new(false));
            let (mut client, handle) = connection(feed, relay.clone(), shutdown.clone());
            client.write_all(RELAY.as_bytes()).unwrap();
            client.write_all(b"\n").unwrap();
            let mut pending = Vec::new();
            let opened = read_json_line(&mut client, &mut pending, Duration::from_secs(2)).unwrap();
            assert_eq!(opened["ok"], true, "the relay opens: {opened}");
            let header = FrameHeader::keepalive(44_100, 0).to_bytes().unwrap();
            client.write_all(&header).unwrap();
            let error = read_json_line(&mut client, &mut pending, Duration::from_secs(2))
                .expect("a named error reply, not a silent close");
            assert_eq!(error["ok"], false, "{error}");
            assert_eq!(error["code"], "rate_unsupported", "{error}");
            shutdown.store(true, Ordering::SeqCst);
            drop(client);
            let _ = handle.join();
            assert!(
                !relay.session_busy(),
                "the rate-refused session released the one-session slot"
            );
        }
    }

    #[test]
    fn pcm_server_streams_a_session_over_the_binary_socket() {
        use std::io::BufRead;
        let dir = std::env::temp_dir().join(format!(
            "abras-pw-pcm-{}-{}",
            std::process::id(),
            PCM_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("abras-pipewire.pcm.sock");
        let feed = PcmFeed::new(64);
        let server = PcmServer::start(&path, feed.clone(), 48_000).unwrap();

        let mut stream = UnixStream::connect(&path).expect("connect to the PCM socket");
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        stream
            .write_all(br#"{"v":1,"cmd":"pcm_open","rate":48000,"channels":2,"format":"f32le"}"#)
            .unwrap();
        stream.write_all(b"\n").unwrap();
        let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let reply: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(reply["ok"], true, "handshake reply: {reply}");
        assert_eq!(reply["pcm"]["rate"], 48_000);

        // Audio frame at position 0: four frames, values distinct per channel.
        stream
            .write_all(&PcmFrameHeader::audio(48_000, 4, 0).to_bytes().unwrap())
            .unwrap();
        let mut payload = Vec::new();
        for sample in [0.5f32, -0.5, 0.25, -0.25, 0.125, -0.125, 0.0625, -0.0625] {
            payload.extend_from_slice(&sample.to_le_bytes());
        }
        stream.write_all(&payload).unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while feed.stats().queued_frames < 4 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        let stats = feed.stats();
        assert_eq!(stats.queued_frames, 4, "the server forwarded the frame");
        assert_eq!(stats.base_position, 0);
        assert!(feed.is_active());
        let (mut left, mut right) = ([0.0f32; 4], [0.0f32; 4]);
        assert_eq!(feed.pop_into(&mut left, &mut right), 4);
        assert_eq!(left, [0.5, 0.25, 0.125, 0.0625]);
        assert_eq!(right, [-0.5, -0.25, -0.125, -0.0625]);

        // A flush is the seek/pause primitive: queued audio is dropped and the
        // timeline re-bases.
        stream
            .write_all(&PcmFrameHeader::flush(48_000, 100).to_bytes().unwrap())
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while feed.stats().flush_count == 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        let stats = feed.stats();
        assert_eq!(stats.flush_count, 1);
        assert_eq!(stats.base_position, 100);
        assert_eq!(stats.queued_frames, 0);

        drop(reader);
        drop(stream);
        let deadline = Instant::now() + Duration::from_secs(3);
        while feed.stats().session_open && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            !feed.stats().session_open,
            "closing the socket ends the session"
        );
        server.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression (audit #1): `next_push` was reset on every complete request
    /// line, so a subscribed client received one extra telemetry event per
    /// request — `max(hz, request rate)` instead of `hz`.
    #[test]
    fn a_subscribed_client_keeps_its_hz_when_it_also_sends_requests() {
        let control = Arc::new(ControlState::new(state()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let (client, server) = UnixStream::pair().unwrap();
        let handle = {
            let control = control.clone();
            let shutdown = shutdown.clone();
            thread::spawn(move || {
                handle_client(
                    LocalStream::from_unix(server),
                    control,
                    test_relay(),
                    shutdown,
                )
            })
        };
        let mut writer = client.try_clone().unwrap();
        let mut reader = client;
        let mut pending = Vec::new();

        writer
            .write_all(b"{\"v\":1,\"id\":1,\"cmd\":\"subscribe\",\"hz\":1}\n")
            .unwrap();
        writer.flush().unwrap();

        // Drain the ok reply and the one event the fresh schedule pushes now.
        let mut saw_telemetry = false;
        let deadline = Instant::now() + Duration::from_secs(2);
        while !saw_telemetry && Instant::now() < deadline {
            let value = read_json_line(&mut reader, &mut pending, Duration::from_millis(500))
                .expect("subscribe reply and its first telemetry event");
            if value["event"] == "telemetry" {
                saw_telemetry = true;
            }
        }
        assert!(saw_telemetry, "a subscription pushes immediately");

        // At 1 Hz the next event is a second away. Five request lines inside a
        // 300 ms window must be answered without a single telemetry push.
        for id in 10..15 {
            writer
                .write_all(format!("{{\"v\":1,\"id\":{id},\"cmd\":\"state\"}}\n").as_bytes())
                .unwrap();
        }
        writer.flush().unwrap();
        let deadline = Instant::now() + Duration::from_millis(300);
        let mut ids = Vec::new();
        let mut telemetry = 0usize;
        while Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            match read_json_line(&mut reader, &mut pending, remaining) {
                Ok(value) => {
                    if value["event"] == "telemetry" {
                        telemetry += 1;
                    } else if let Some(id) = value["id"].as_u64() {
                        ids.push(id);
                    }
                }
                Err(_) => break,
            }
        }
        ids.sort_unstable();
        assert_eq!(ids, vec![10, 11, 12, 13, 14]);
        assert_eq!(
            telemetry, 0,
            "request lines must not reset the push schedule"
        );

        shutdown.store(true, Ordering::SeqCst);
        drop(writer);
        drop(reader);
        let _ = handle.join();
    }

    /// Regression (audit #2): every parse refusal answered with `"id":null`,
    /// even when the line already carried a valid id.
    #[test]
    fn refusals_echo_the_request_id_when_the_line_carried_one() {
        let control = Arc::new(ControlState::new(state()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let (client, server) = UnixStream::pair().unwrap();
        let handle = {
            let control = control.clone();
            let shutdown = shutdown.clone();
            thread::spawn(move || {
                handle_client(
                    LocalStream::from_unix(server),
                    control,
                    test_relay(),
                    shutdown,
                )
            })
        };
        let mut writer = client.try_clone().unwrap();
        let mut reader = client;
        let mut pending = Vec::new();

        let cases: &[(&str, Option<u64>)] = &[
            // Refused after the id was already parsed.
            (r#"{"v":1,"id":9,"cmd":"nope"}"#, Some(9)),
            (r#"{"v":1,"id":11}"#, Some(11)),
            // Version refusal also carries the id that was on the wire.
            (r#"{"v":2,"id":12,"cmd":"state"}"#, Some(12)),
            // Not JSON: there is no id to echo.
            ("not json", None),
        ];
        for (line, expected) in cases {
            writer.write_all(line.as_bytes()).unwrap();
            writer.write_all(b"\n").unwrap();
            writer.flush().unwrap();
            let reply = read_json_line(&mut reader, &mut pending, Duration::from_secs(2))
                .expect("refusal reply");
            assert_eq!(reply["ok"], false, "{line}");
            assert_eq!(reply["id"].as_u64(), *expected, "{line}");
        }

        shutdown.store(true, Ordering::SeqCst);
        drop(writer);
        drop(reader);
        let _ = handle.join();
    }

    /// Regression (audit #3): the probe-clear-bind sequence was unsynchronized,
    /// so two daemons could interleave and one could bind over the other.
    #[test]
    fn binding_waits_for_the_lock_file_a_peer_holds() {
        let dir = unique_temp_dir("bind-lock");
        let path = dir.join("abras-pipewire.sock");
        let held = acquire_bind_lock(&path).expect("take the bind lock");

        let (tx, rx) = std::sync::mpsc::channel();
        let thread_path = path.clone();
        let handle = thread::spawn(move || {
            let result = bind_listener(&thread_path).map(|_| ());
            let _ = tx.send(result);
        });
        assert!(
            matches!(
                rx.recv_timeout(Duration::from_millis(250)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ),
            "bind_listener must wait while a peer holds the bind lock"
        );
        drop(held);
        rx.recv_timeout(Duration::from_secs(2))
            .expect("bind finishes once the lock is released")
            .expect("the fresh path binds");
        handle.join().unwrap();

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(bind_lock_path(&path));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression (audit #3): `stop()`/`Drop` unlinked the path
    /// unconditionally, so a server that had lost the path to a replacement
    /// removed the replacement's live socket.
    #[test]
    fn a_server_never_unlinks_a_socket_a_later_bind_replaced() {
        let dir = unique_temp_dir("bind-replaced");
        let path = dir.join("abras-pipewire.sock");
        let control = Arc::new(ControlState::new(state()));
        let server = IpcServer::start(&path, control).unwrap();

        // Another daemon takes the path while the first server still runs; the
        // first server's inode is now orphaned.
        std::fs::remove_file(&path).unwrap();
        let replacement = UnixListener::bind(&path).unwrap();

        server.stop();

        let meta = std::fs::symlink_metadata(&path)
            .expect("the old server must leave the replacement socket in place");
        assert!(meta.file_type().is_socket());
        assert!(
            UnixStream::connect(&path).is_ok(),
            "the replacement must still be reachable"
        );

        drop(replacement);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(bind_lock_path(&path));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The Easy-Mode start probe is a plain `UnixStream::connect`: a reserved
    /// socket must accept connections (into the backlog) before any state is
    /// served, and the queued connection must be answered once the server
    /// starts.
    #[test]
    fn a_reserved_control_socket_takes_connections_before_it_serves() {
        use std::io::{BufRead, Write};

        let dir = unique_temp_dir("reserve-control");
        let path = dir.join("abras-pipewire.sock");
        let reservation = reserve_socket(&path).expect("reserve the control socket");
        let mut pending = UnixStream::connect(&path).expect("the reservation is listening");

        let control = Arc::new(ControlState::new(state()));
        let server = IpcServer::start_on(reservation, control).unwrap();

        pending
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        pending
            .write_all(b"{\"v\":1,\"id\":1,\"cmd\":\"state\"}\n")
            .unwrap();
        let mut reader = std::io::BufReader::new(pending.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let reply: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(
            reply["ok"], true,
            "the backlogged connection is served: {reply}"
        );
        assert_eq!(reply["id"], 1);

        server.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Dropping a reservation that was never handed to a server releases its
    /// socket, but a path a later bind replaced is left alone (the inode
    /// identity rule every other unlink site follows).
    #[test]
    fn an_unused_reservation_unlinks_only_the_socket_it_bound() {
        let dir = unique_temp_dir("reserve-drop");
        let path = dir.join("abras-pipewire.sock");

        drop(reserve_socket(&path).unwrap());
        assert!(
            std::fs::symlink_metadata(&path).is_err(),
            "an unserved reservation must not leave a stale socket"
        );

        let reservation = reserve_socket(&path).unwrap();
        // A later bind takes the path while the reservation still exists,
        // exactly as a second daemon's check-clear-bind would.
        std::fs::remove_file(&path).unwrap();
        let replacement = UnixListener::bind(&path).unwrap();
        drop(reservation);
        let meta = std::fs::symlink_metadata(&path)
            .expect("the replacement must survive the reservation's drop");
        assert!(meta.file_type().is_socket());
        assert!(UnixStream::connect(&path).is_ok());

        drop(replacement);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(bind_lock_path(&path));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A failed accept-thread spawn happens after the reservation handed its
    /// socket to the server, so the reservation's `Drop` no longer runs. The
    /// start path must unlink by inode identity instead of leaving a stale
    /// socket that blocks the next daemon start.
    #[test]
    fn a_failed_accept_thread_spawn_unlinks_the_reserved_socket() {
        let dir = unique_temp_dir("reserve-spawn-fail");
        let path = dir.join("abras-pipewire.sock");
        let reservation = reserve_socket(&path).unwrap();
        let (listener, path, id) = reservation.into_serving_parts();
        let result = spawn_accept_thread(&path, id, move || {
            drop(listener);
            Err(std::io::Error::other("synthetic thread spawn failure"))
        });
        assert!(
            matches!(result, Err(IpcError::Io(_))),
            "a spawn failure is reported as an I/O error"
        );
        assert!(
            std::fs::symlink_metadata(&path).is_err(),
            "a failed spawn must unlink the socket the reservation handed over"
        );
        let _ = std::fs::remove_file(bind_lock_path(&path));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The stale-clear removes a dead socket, but a peer can win the race
    /// between the metadata probe and the unlink. `NotFound` is the desired
    /// end state and must not abort the bind; a real I/O error still does.
    #[test]
    fn a_stale_socket_clear_tolerates_a_concurrent_removal() {
        let dir = unique_temp_dir("stale-clear-enoent");
        let path = dir.join("abras-pipewire.sock");

        // The path vanished after the probe: the race the bind must absorb.
        assert!(
            clear_stale_socket(&path).is_ok(),
            "ENOENT means the stale socket is already gone"
        );

        // A real stale socket is still cleared.
        let stale = UnixListener::bind(&path).unwrap();
        drop(stale);
        clear_stale_socket(&path).unwrap();
        assert!(std::fs::symlink_metadata(&path).is_err());

        // Only NotFound is forgiven: a directory in the way is an I/O error.
        let blocked = dir.join("blocked");
        std::fs::create_dir(&blocked).unwrap();
        assert!(matches!(clear_stale_socket(&blocked), Err(IpcError::Io(_))));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A reservation must never delete an operator's file that happens to sit
    /// on the socket path: it reports `PathInUse` and leaves the bytes intact.
    #[test]
    fn a_reservation_refuses_a_non_socket_path_and_keeps_it() {
        let dir = unique_temp_dir("reserve-path-in-use");
        let path = dir.join("abras-pipewire.sock");
        std::fs::write(&path, b"operator data").unwrap();

        match reserve_socket(&path) {
            Err(IpcError::PathInUse(reported)) => {
                assert_eq!(reported, path.display().to_string())
            }
            Err(other) => panic!("expected PathInUse, got {other}"),
            Ok(_) => panic!("a reservation replaced a regular file"),
        }
        assert_eq!(std::fs::read(&path).unwrap(), b"operator data");

        let _ = std::fs::remove_file(bind_lock_path(&path));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Reserving a path runs the same check-clear-bind as serving it: a dead
    /// socket file is replaced, and a live listener is refused and untouched.
    #[test]
    fn a_reservation_replaces_a_stale_socket_and_refuses_a_live_one() {
        let dir = unique_temp_dir("reserve-replace");
        let path = dir.join("abras-pipewire.sock");

        let stale = UnixListener::bind(&path).unwrap();
        drop(stale);
        let reservation = reserve_socket(&path).expect("a stale socket is replaceable");
        assert!(
            UnixStream::connect(&path).is_ok(),
            "the reservation must already be listening"
        );
        drop(reservation);

        let live = UnixListener::bind(&path).unwrap();
        match reserve_socket(&path) {
            Err(IpcError::AlreadyRunning(reported)) => {
                assert_eq!(reported, path.display().to_string())
            }
            Err(other) => panic!("expected AlreadyRunning, got {other}"),
            Ok(_) => panic!("a reservation replaced a live listener"),
        }
        assert!(
            UnixStream::connect(&path).is_ok(),
            "the live listener must survive the refused reservation"
        );

        drop(live);
        let _ = std::fs::remove_file(bind_lock_path(&path));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The PCM socket gets the same reserve-then-serve shape: a handshake
    /// queued during a long build completes once the feed exists.
    #[test]
    fn a_reserved_pcm_socket_serves_a_backlogged_handshake_after_start() {
        use std::io::{BufRead, Write};

        let dir = unique_temp_dir("reserve-pcm");
        let path = dir.join("abras-pipewire.pcm.sock");
        let reservation = reserve_socket(&path).expect("reserve the PCM socket");
        let mut pending = UnixStream::connect(&path).expect("the reservation is listening");

        let feed = PcmFeed::new(64);
        let relay = RelayState::from_snapshot(48_000, 0, 0);
        let server =
            PcmServer::start_with_relay_on(reservation, feed.clone(), 48_000, relay).unwrap();

        pending
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        pending
            .write_all(br#"{"v":1,"cmd":"pcm_open","rate":48000,"channels":2,"format":"f32le"}"#)
            .unwrap();
        pending.write_all(b"\n").unwrap();
        let mut reader = std::io::BufReader::new(pending.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let reply: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(reply["ok"], true, "handshake reply: {reply}");
        assert_eq!(reply["pcm"]["rate"], 48_000);

        server.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression (audit #4): the accept loop spawned a thread per connection
    /// with no cap, so a flood of clients could exhaust the process.
    #[test]
    fn the_accept_loop_refuses_connections_past_the_cap() {
        let dir = unique_temp_dir("conn-cap");
        let path = dir.join("abras-pipewire.sock");
        let listener = UnixListener::bind(&path).unwrap();
        listener.set_nonblocking(true).unwrap();
        let control = Arc::new(ControlState::new(state()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let gauge = Arc::new(AtomicUsize::new(0));
        let accept = {
            let shutdown = shutdown.clone();
            let gauge = gauge.clone();
            thread::spawn(move || {
                accept_loop_capped(
                    LocalListener::from_unix(listener),
                    control,
                    test_relay(),
                    shutdown,
                    1,
                    gauge,
                )
            })
        };

        // One idle client consumes the only slot.
        let first = UnixStream::connect(&path).unwrap();
        assert!(
            wait_for_gauge(&gauge, 1, Duration::from_secs(2)),
            "the served client must hold the one slot"
        );

        let mut second = UnixStream::connect(&path).unwrap();
        second
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut pending = Vec::new();
        let reply = read_json_line(&mut second, &mut pending, Duration::from_secs(2))
            .expect("a connection past the cap must be answered, not served");
        assert_eq!(reply["ok"], false);
        assert!(reply["error"].as_str().unwrap().contains("too many"));
        assert_eq!(
            gauge.load(Ordering::SeqCst),
            1,
            "the refused connection must not take a slot"
        );

        shutdown.store(true, Ordering::SeqCst);
        drop(first);
        drop(second);
        assert!(
            wait_for_gauge(&gauge, 0, Duration::from_secs(2)),
            "both the normal exit and the shutdown flag must release the slot"
        );
        accept.join().unwrap();
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Roadmap row 21 / daemon-lifecycle design §1.3: the run loop's idle-exit
    /// predicate needs the number of accepted control connections to be
    /// observable, so a deployed daemon can be reaped only when no client can
    /// still send a command. The gauge must rise before the handler runs and
    /// fall when it returns. `ABRAS_SABOTAGE_PIPEWIRE_GAUGE=1` serves without
    /// counting, so the first wait times out and this test reds.
    #[test]
    fn the_connection_gauge_tracks_accepted_control_clients() {
        let dir = unique_temp_dir("conn-gauge");
        let path = dir.join("abras-pipewire.sock");
        let control = Arc::new(ControlState::new(state()));
        let server = IpcServer::start(&path, control).unwrap();
        let gauge = server.connection_gauge();
        assert_eq!(
            gauge.load(Ordering::SeqCst),
            0,
            "a freshly bound server has no clients"
        );

        let mut client = UnixStream::connect(&path).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        client
            .write_all(b"{\"v\":1,\"id\":1,\"cmd\":\"state\"}\n")
            .unwrap();
        let mut pending = Vec::new();
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5)).unwrap();
        assert_eq!(reply["ok"], json!(true), "{reply}");
        assert!(
            wait_for_gauge(&gauge, 1, Duration::from_secs(2)),
            "an accepted, serving client must be counted"
        );

        drop(client);
        assert!(
            wait_for_gauge(&gauge, 0, Duration::from_secs(2)),
            "the gauge must fall when the client handler exits"
        );

        server.stop();
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(bind_lock_path(&path));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Row 21 / daemon-lifecycle design §1.1: the server's shutdown flag is
    /// honored by both halves of the connection machinery — the accept loop
    /// returns (the structural join in `stop`, which a flag-ignoring loop would
    /// wedge for every start/stop test) and the socket is unlinked, while the
    /// live client handler closes its connection instead of serving on.
    /// `ABRAS_SABOTAGE_PIPEWIRE_HANDLER_IGNORES_SHUTDOWN=1` keeps the handler
    /// serving after `stop`, reddening the EOF assertion.
    #[test]
    fn stopping_the_server_ends_the_accept_loop_and_its_handlers() {
        let dir = unique_temp_dir("server-stop");
        let path = dir.join("abras-pipewire.sock");
        let control = Arc::new(ControlState::new(state()));
        let server = IpcServer::start(&path, control).unwrap();
        let gauge = server.connection_gauge();
        let mut client = UnixStream::connect(&path).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        client
            .write_all(b"{\"v\":1,\"id\":1,\"cmd\":\"state\"}\n")
            .unwrap();
        let mut pending = Vec::new();
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5)).unwrap();
        assert_eq!(reply["ok"], json!(true), "{reply}");
        assert!(wait_for_gauge(&gauge, 1, Duration::from_secs(2)));

        server.stop();
        assert!(
            UnixStream::connect(&path).is_err(),
            "a stopped server must unlink its control socket"
        );
        let mut buf = [0u8; 64];
        let observed = loop {
            match client.read(&mut buf) {
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                other => break other,
            }
        };
        assert!(
            matches!(observed, Ok(0)),
            "the handler must close a live client when the server stops, got {observed:?}"
        );
        assert!(
            wait_for_gauge(&gauge, 0, Duration::from_secs(2)),
            "the handler slot must be released when the client closes"
        );

        let _ = std::fs::remove_file(bind_lock_path(&path));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression (audit #4): an idle control client kept a handler thread
    /// alive forever.
    #[test]
    fn an_idle_control_client_is_closed_after_the_idle_timeout() {
        let control = Arc::new(ControlState::new(state()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let (mut client, server) = UnixStream::pair().unwrap();
        let handle = {
            let shutdown = shutdown.clone();
            thread::spawn(move || {
                handle_client_with(
                    LocalStream::from_unix(server),
                    control,
                    test_relay(),
                    shutdown,
                    Duration::from_millis(80),
                )
            })
        };
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut buf = [0u8; 64];
        let observed = client.read(&mut buf);
        shutdown.store(true, Ordering::SeqCst);
        let _ = handle.join();
        assert!(
            matches!(observed, Ok(0)),
            "the idle predicate must close the connection, got {observed:?}"
        );
    }

    /// Live control (v1): a PCM playback client can enumerate sources, select a
    /// room/head, and trim the output without stopping the stream. This is the
    /// protocol round-trip plus daemon application in one connection:
    /// `ABRAS_SABOTAGE_PIPEWIRE_LIVE_COMMAND=1` acknowledges the gain without
    /// publishing it, so the `output_gain_db` assertions go red.
    #[test]
    fn live_control_commands_round_trip_and_apply() {
        let (mut client, server) = UnixStream::pair().unwrap();
        let control = Arc::new(ControlState::new(state()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let handle = {
            let shutdown = shutdown.clone();
            let control = control.clone();
            thread::spawn(move || {
                handle_client_with(
                    LocalStream::from_unix(server),
                    control,
                    selector_relay(),
                    shutdown,
                    Duration::from_secs(5),
                )
            })
        };
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut pending = Vec::new();
        let send = |client: &mut UnixStream, line: &str| {
            client.write_all(line.as_bytes()).unwrap();
            client.write_all(b"\n").unwrap();
        };

        send(
            &mut client,
            r#"{"v":1,"id":1,"cmd":"set_output_gain_db","db":-6.0}"#,
        );
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5)).unwrap();
        assert_eq!(reply["ok"], json!(true), "{reply}");
        assert_eq!(
            reply["state"]["output_gain_db"],
            json!(-6.0),
            "the applied trim must come back in the same reply's state: {reply}"
        );
        assert_eq!(
            control.output_gain_db(),
            -6.0,
            "the render callback's lock-free read must see the new trim"
        );

        send(
            &mut client,
            r#"{"v":1,"id":2,"cmd":"set_output_gain_db","db":1000.0}"#,
        );
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5)).unwrap();
        assert_eq!(reply["ok"], json!(false), "out-of-range trim: {reply}");
        assert!(
            reply["error"].as_str().unwrap().contains("output gain"),
            "the refusal must name the gain range: {reply}"
        );
        assert_eq!(control.output_gain_db(), -6.0, "a refused trim changed it");

        send(&mut client, r#"{"v":1,"id":3,"cmd":"list_sources"}"#);
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5)).unwrap();
        assert_eq!(reply["ok"], json!(true), "{reply}");
        assert!(
            reply["state"].is_object(),
            "list_sources keeps the state: {reply}"
        );
        let rooms = reply["sources"]["rooms"].as_array().unwrap();
        assert!(
            rooms.iter().any(|room| room["id"] == "anechoic"),
            "the v1 source list lost the anechoic room: {reply}"
        );
        let heads = reply["sources"]["heads"].as_array().unwrap();
        assert!(
            heads.iter().any(|head| head["id"] == "synthesized"),
            "the v1 source list lost the synthesized head: {reply}"
        );

        // The version decides the half: a version-less relay command still
        // reaches the relay plane and keeps its typed v2 refusal. If the
        // dispatcher routed every `list_sources` to the v1 parser this reply
        // would be `ok:true` instead.
        send(&mut client, r#"{"id":8,"cmd":"list_sources"}"#);
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5)).unwrap();
        assert_eq!(reply["ok"], json!(false), "{reply}");
        assert!(
            reply["error"]
                .as_str()
                .unwrap()
                .contains("relay commands require"),
            "a version-less relay command must keep the v2 refusal: {reply}"
        );

        send(
            &mut client,
            r#"{"v":1,"id":4,"cmd":"set_room","target":"no-such-room"}"#,
        );
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5)).unwrap();
        assert_eq!(reply["ok"], json!(false), "{reply}");
        assert_eq!(reply["code"], json!("unknown_room"), "{reply}");

        send(
            &mut client,
            r#"{"v":1,"id":5,"cmd":"set_head","target":"no-such-head"}"#,
        );
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5)).unwrap();
        assert_eq!(reply["ok"], json!(false), "{reply}");
        assert_eq!(reply["code"], json!("unknown_head"), "{reply}");

        // The only renderer is Plus; anything else is refused by name rather
        // than accepted as a no-op.
        send(
            &mut client,
            r#"{"v":1,"id":6,"cmd":"set_renderer","renderer":"hoa"}"#,
        );
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5)).unwrap();
        assert_eq!(reply["ok"], json!(false), "{reply}");
        assert!(
            reply["error"].as_str().unwrap().contains("not available"),
            "the renderer refusal must be typed: {reply}"
        );
        send(
            &mut client,
            r#"{"v":1,"id":7,"cmd":"set_renderer","renderer":"plus"}"#,
        );
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5)).unwrap();
        assert_eq!(reply["ok"], json!(true), "{reply}");

        shutdown.store(true, Ordering::SeqCst);
        drop(client);
        let _ = handle.join();
    }

    /// A relay shell that subscribes to stats/meters and then only reads is not
    /// idle: the daemon is pushing events to it. The idle rule used to count
    /// only the v1 telemetry push, so it closed a live relay control
    /// connection after 60 s. `..._IDLE_SUBSCRIPTION=1` restores that
    /// predicate and reds this test.
    #[test]
    fn a_relay_subscription_keeps_the_control_connection_open() {
        fn send_line(client: &mut UnixStream, line: &str) {
            client.write_all(line.as_bytes()).unwrap();
            client.write_all(b"\n").unwrap();
        }

        let (mut client, server) = UnixStream::pair().unwrap();
        let control = Arc::new(ControlState::new(state()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let handle = {
            let shutdown = shutdown.clone();
            thread::spawn(move || {
                handle_client_with(
                    LocalStream::from_unix(server),
                    control,
                    test_relay(),
                    shutdown,
                    Duration::from_millis(80),
                )
            })
        };
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut pending = Vec::new();

        send_line(
            &mut client,
            r#"{"v":2,"id":1,"cmd":"relay_hello","protocol":2}"#,
        );
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(2))
            .expect("the hello must be answered");
        assert_eq!(reply["ok"], true, "{reply}");

        send_line(&mut client, r#"{"v":2,"id":2,"cmd":"relay_stats","hz":10}"#);
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(2))
            .expect("the stats subscription must be answered");
        assert_eq!(reply["id"], 2, "{reply}");
        assert_eq!(reply["ok"], true, "{reply}");

        // Longer than the 80 ms idle window: the old predicate closed the
        // connection here because the client sent no further request line.
        thread::sleep(Duration::from_millis(240));

        // The connection is still served: this hello is answered.
        send_line(
            &mut client,
            r#"{"v":2,"id":3,"cmd":"relay_hello","protocol":2}"#,
        );
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(2))
            .expect("a subscribed relay connection must not be closed as idle");
        assert_eq!(reply["id"], 3, "{reply}");
        assert_eq!(reply["ok"], true, "{reply}");

        shutdown.store(true, Ordering::SeqCst);
        drop(client);
        let _ = handle.join();
    }

    /// `meter_subscribe` documents 30 Hz by default and accepts up to 60, but
    /// the handler used one fixed 50 ms read timeout, so no push subscription
    /// could deliver more than 20 Hz. The wake now follows the earliest due
    /// event. `ABRAS_SABOTAGE_PIPEWIRE_PUSH_WAKE=1` restores the fixed timeout
    /// and reds this test; `..._PUSH_INTERVAL=1` restores the truncating
    /// millisecond interval (62.5 Hz at a 60 Hz request) and reds the
    /// interval bound below.
    #[test]
    fn the_control_wake_follows_the_earliest_due_push() {
        let now = Instant::now();
        let far = now + Duration::from_secs(10);
        // No push subscription: the pre-existing 50 ms ceiling.
        assert_eq!(
            push_wake(now, 0, far, 0, far, 0, far),
            Duration::from_millis(50)
        );
        // A 60 Hz meter subscription must wake at its own interval.
        let due = now + push_interval(60);
        assert_eq!(push_wake(now, 0, far, 60, due, 0, far), push_interval(60));
        // An event already due wakes on the 1 ms floor, never a negative wait.
        assert_eq!(
            push_wake(now, 0, far, 60, now - Duration::from_millis(5), 0, far),
            Duration::from_millis(1)
        );
        // The earliest of several schedules wins.
        assert_eq!(
            push_wake(
                now,
                10,
                now + Duration::from_millis(50),
                0,
                far,
                60,
                now + push_interval(60),
            ),
            push_interval(60)
        );
    }

    /// A push interval is rounded up, never down: truncating 1_000 / 60 to
    /// 16 ms runs a 60 Hz subscription at 62.5 Hz, past `METER_MAX_HZ`.
    /// `ABRAS_SABOTAGE_PIPEWIRE_PUSH_INTERVAL=1` restores the truncating
    /// division and reds this test.
    #[test]
    fn the_push_interval_never_runs_faster_than_requested() {
        for hz in [1u32, 7, 10, 30, 60] {
            let interval = push_interval(hz);
            assert!(
                interval.as_secs_f64() >= 1.0 / f64::from(hz),
                "{hz} Hz interval {interval:?} is faster than requested"
            );
            assert!(
                interval.as_secs_f64() <= 1.001 / f64::from(hz),
                "{hz} Hz interval {interval:?} is more than 0.1% slow"
            );
        }
    }

    /// End to end: a 60 Hz meter subscription must actually receive events at
    /// its requested rate. The fixed 50 ms read timeout delivered at most 12
    /// in a 600 ms window; the schedule-aware wake delivers about 37.
    #[test]
    fn a_meter_subscription_delivers_its_requested_rate() {
        fn send_line(client: &mut UnixStream, line: &str) {
            client.write_all(line.as_bytes()).unwrap();
            client.write_all(b"\n").unwrap();
        }

        let (mut client, server) = UnixStream::pair().unwrap();
        let control = Arc::new(ControlState::new(state()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let handle = {
            let shutdown = shutdown.clone();
            thread::spawn(move || {
                handle_client_with(
                    LocalStream::from_unix(server),
                    control,
                    test_relay(),
                    shutdown,
                    Duration::from_secs(60),
                )
            })
        };
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut pending = Vec::new();

        send_line(
            &mut client,
            r#"{"v":2,"id":1,"cmd":"relay_hello","protocol":2}"#,
        );
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(2))
            .expect("the hello must be answered");
        assert_eq!(reply["ok"], true, "{reply}");
        send_line(
            &mut client,
            r#"{"v":2,"id":2,"cmd":"meter_subscribe","hz":60}"#,
        );
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(2))
            .expect("the meter subscription must be answered");
        assert_eq!(reply["id"], 2, "{reply}");
        assert_eq!(reply["ok"], true, "{reply}");

        let started = Instant::now();
        let mut events = 0u32;
        while started.elapsed() < Duration::from_millis(600) {
            if let Ok(value) = read_json_line(&mut client, &mut pending, Duration::from_millis(200))
                && value["event"] == "meter"
            {
                events += 1;
            }
        }
        shutdown.store(true, Ordering::SeqCst);
        drop(client);
        let _ = handle.join();

        // 600 ms at 60 Hz is ~37 events; the 50 ms wake cap allowed at most 12.
        // The 24-event floor tolerates a 40% slowdown under a loaded suite.
        assert!(
            events >= 24,
            "a 60 Hz meter subscription delivered only {events} events in 600 ms"
        );
    }

    /// Regression (R2 relay path): the idle timer was stamped only when the
    /// request bytes were read. A handler that ran longer than the idle timeout
    /// (a Plus room switch bakes the late field) therefore made the connection
    /// look idle, and the server closed it immediately after replying: the
    /// client's next request got EPIPE. The clock is injected and the handler
    /// is gated, so fake time passes through the handler with no real bake and
    /// no sleep. `ABRAS_SABOTAGE_PIPEWIRE_IDLE_ACTIVITY=1` restores the
    /// read-only timestamp and turns this test red.
    #[test]
    fn a_handler_longer_than_the_idle_timeout_keeps_the_connection_open() {
        fn send_line(client: &mut UnixStream, line: &str) {
            client.write_all(line.as_bytes()).unwrap();
            client.write_all(b"\n").unwrap();
        }

        let (mut client, server) = UnixStream::pair().unwrap();
        let control = Arc::new(ControlState::new(state()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let base = Instant::now();
        let clock = Arc::new(AtomicU64::new(0));
        let handle = {
            let shutdown = shutdown.clone();
            let clock = clock.clone();
            thread::spawn(move || {
                handle_client_with_now(
                    LocalStream::from_unix(server),
                    control,
                    selector_relay(),
                    shutdown,
                    Duration::from_millis(500),
                    move || base + Duration::from_nanos(clock.load(Ordering::SeqCst)),
                )
            })
        };
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut pending = Vec::new();

        send_line(
            &mut client,
            r#"{"v":2,"id":1,"cmd":"relay_hello","protocol":2}"#,
        );
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5))
            .expect("the hello must be answered");
        assert_eq!(reply["ok"], true, "{reply}");

        // Gate the next handler, let 2 s of fake time pass while it runs (far
        // beyond the 500 ms idle timeout), then release it. The handler is a
        // cheap `list_sources`, so no assertion depends on machine speed.
        let (entered, release) = super::handler_gate::install(r#""id":777"#);
        send_line(&mut client, r#"{"v":2,"id":777,"cmd":"list_sources"}"#);
        entered
            .recv_timeout(Duration::from_secs(5))
            .expect("the gated handler must be entered");
        clock.store(2_000_000_000, Ordering::SeqCst);
        release.send(()).expect("the handler must still be waiting");
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5))
            .expect("the gated handler must still answer");
        assert_eq!(reply["id"], 777, "{reply}");
        assert_eq!(reply["ok"], true, "{reply}");

        // The old timestamp closed the connection right after the slow reply:
        // this write failed or the read returned EOF instead of a reply.
        send_line(&mut client, r#"{"v":2,"id":3,"cmd":"list_sources"}"#);
        let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(5))
            .expect("a connection is not idle just because its handler was slow");
        assert_eq!(reply["ok"], true, "{reply}");

        super::handler_gate::clear();
        shutdown.store(true, Ordering::SeqCst);
        drop(client);
        let _ = handle.join();
    }

    /// Regression (audit #5): an oversized, non-UTF-8, or absent PCM handshake
    /// closed the connection with no reply, unlike every other refusal.
    #[test]
    fn a_refused_pcm_handshake_is_answered_like_any_other_refusal() {
        fn refusal(payload: &[u8], handshake_timeout: Duration) -> Value {
            let (mut client, server) = UnixStream::pair().unwrap();
            let feed = PcmFeed::new(PCM_FEED_FRAMES);
            let shutdown = Arc::new(AtomicBool::new(false));
            let handle = {
                let shutdown = shutdown.clone();
                thread::spawn(move || {
                    handle_pcm_client_with(
                        LocalStream::from_unix(server),
                        feed,
                        48_000,
                        test_relay(),
                        shutdown,
                        handshake_timeout,
                        Duration::from_secs(1),
                    )
                })
            };
            if !payload.is_empty() {
                client.write_all(payload).unwrap();
            }
            let mut pending = Vec::new();
            let reply = read_json_line(&mut client, &mut pending, Duration::from_secs(2))
                .expect("a refused PCM handshake must be answered");
            shutdown.store(true, Ordering::SeqCst);
            let _ = handle.join();
            reply
        }

        let mut oversized = vec![b'x'; MAX_LINE_BYTES + 64];
        oversized.push(b'\n');
        let reply = refusal(&oversized, Duration::from_secs(1));
        assert_eq!(reply["ok"], false);
        assert!(
            reply["error"].as_str().unwrap().contains("exceeds"),
            "{reply}"
        );

        let mut not_utf8 = vec![b'a'; 4];
        not_utf8.push(0xff);
        not_utf8.push(b'\n');
        let reply = refusal(&not_utf8, Duration::from_secs(1));
        assert_eq!(reply["ok"], false);
        assert!(
            reply["error"].as_str().unwrap().contains("UTF-8"),
            "{reply}"
        );

        // An unterminated handshake is a timeout, and it is answered too.
        let reply = refusal(&[], Duration::from_millis(80));
        assert_eq!(reply["ok"], false);
        assert!(
            reply["error"].as_str().unwrap().contains("not received"),
            "{reply}"
        );
    }

    /// Regression (audit #6): the payload field was written with an unchecked
    /// `as u32`, so frames above 536,870,911 wrapped while `frame_count` was
    /// written untruncated.
    #[test]
    fn a_frame_header_refuses_a_payload_that_overflows_the_u32_field() {
        let last = 536_870_911u32;
        let bytes = PcmFrameHeader::audio(48_000, last, 0).to_bytes().unwrap();
        assert_eq!(
            u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
            (u64::from(last) * 8) as u32
        );
        assert_eq!(
            PcmFrameHeader::audio(48_000, last + 1, 0).to_bytes(),
            Err(PcmFrameError::PayloadOverflow {
                frames: last + 1,
                bytes: u64::from(last + 1) * 8,
            })
        );
    }

    /// A live-XTC builder for the control-plane tests: a real processor from
    /// the rigid-sphere model, with only the four wire knobs taken from the
    /// document. The sample rate is fixed per builder so a test can make a
    /// legal spec land on a different adaptive modeling delay.
    struct StubXtcBuilder {
        sample_rate: f64,
        builds: AtomicUsize,
    }

    impl StubXtcBuilder {
        fn new(sample_rate: f64) -> Arc<Self> {
            Arc::new(Self {
                sample_rate,
                builds: AtomicUsize::new(0),
            })
        }
    }

    impl XtcBuilder for StubXtcBuilder {
        fn build(&self, spec: &XtcSpec) -> Result<abras_core::xtc::XtcProcessor, String> {
            self.builds.fetch_add(1, Ordering::Relaxed);
            let config = abras_core::xtc::XtcConfig {
                sample_rate: self.sample_rate,
                span_deg: spec.span_deg,
                dist_m: spec.dist_m,
                reg_beta: spec.reg_beta,
                bass_hz: spec.bass_hz,
                ..abras_core::xtc::XtcConfig::default()
            };
            abras_core::xtc::XtcProcessor::from_sphere(&config).map_err(|error| error.to_string())
        }
    }

    fn startup_spec() -> XtcSpec {
        XtcSpec {
            span_deg: 20.0,
            dist_m: 0.9,
            reg_beta: 0.02,
            bass_hz: 120.0,
        }
    }

    fn live_spec() -> XtcSpec {
        XtcSpec {
            span_deg: 25.0,
            dist_m: 1.0,
            reg_beta: 0.05,
            bass_hz: 90.0,
        }
    }

    fn daemon_xtc(spec: &XtcSpec, latency_samples: usize, generation: u64) -> DaemonXtc {
        DaemonXtc {
            span_deg: spec.span_deg,
            dist_m: spec.dist_m,
            reg_beta: spec.reg_beta,
            bass_hz: spec.bass_hz,
            latency_samples,
            generation,
        }
    }

    /// An armed daemon on a 48 kHz stub builder. Every legal spec at 48 kHz
    /// keeps the default `taps / 2` modeling delay (1024), so tests that are
    /// not about latency only ever see a staged design.
    fn armed_control() -> (ControlState, Arc<StubXtcBuilder>) {
        let control = ControlState::new(state());
        let builder = StubXtcBuilder::new(48_000.0);
        control.attach_xtc(
            builder.clone(),
            abras_core::profile_bundle::ExplicitSources::new(),
            Some(startup_spec()),
            1024,
        );
        (control, builder)
    }

    /// X1: a typed `--xtc*` flag outranks a live value, so a `set_xtc` that
    /// contradicts it is refused before any design runs. Red under
    /// `ABRAS_SABOTAGE_PIPEWIRE_XTC_IGNORE_EXPLICIT=1`.
    #[test]
    fn a_live_xtc_value_that_fights_a_typed_flag_is_refused() {
        let control = ControlState::new(state());
        let builder = StubXtcBuilder::new(48_000.0);
        let explicit = abras_core::profile_bundle::ExplicitSources::new()
            .with("xtc_span_deg", "--xtc-span-deg");
        control.attach_xtc(builder.clone(), explicit, Some(startup_spec()), 1024);

        let refusal = control
            .set_xtc(&live_spec())
            .expect_err("a live span that differs from the typed flag must be refused");
        assert_eq!(
            refusal.code, None,
            "a flag conflict is prose, not a relay code"
        );
        assert!(
            refusal.message.contains("--xtc-span-deg"),
            "{}",
            refusal.message
        );
        assert!(
            refusal.message.contains("authoritative"),
            "{}",
            refusal.message
        );
        assert_eq!(
            builder.builds.load(Ordering::Relaxed),
            0,
            "the conflict is checked before the design"
        );
        assert_eq!(control.xtc_generation(), 0);
        assert!(control.take_xtc().is_none());

        // A knob without a typed flag may still be edited; only the flagged
        // span is pinned to its startup value.
        let aligned = XtcSpec {
            dist_m: 1.0,
            ..startup_spec()
        };
        control
            .set_xtc(&aligned)
            .expect("only the flagged knob is pinned");
        assert_eq!(control.xtc_generation(), 1);
    }

    /// X2: a rebuild that would move the modeling delay is refused with the
    /// relay plane's `latency_change_requires_reactivate`. Red under
    /// `ABRAS_SABOTAGE_PIPEWIRE_XTC_ALLOW_LATENCY=1`.
    #[test]
    fn a_live_xtc_change_that_moves_the_modeling_delay_is_refused_with_a_code() {
        let control = ControlState::new(state());
        // 96 kHz and a far, wide stage: the longest path crosses `taps / 2`,
        // so the adaptive delay moves off the startup 1024.
        let builder = StubXtcBuilder::new(96_000.0);
        control.attach_xtc(
            builder.clone(),
            abras_core::profile_bundle::ExplicitSources::new(),
            Some(startup_spec()),
            1024,
        );
        let far = XtcSpec {
            span_deg: 60.0,
            dist_m: 4.0,
            ..startup_spec()
        };
        let moved = builder
            .build(&far)
            .expect("the far stage designs")
            .latency_samples();
        assert_ne!(moved, 1024, "the fixture must actually move the delay");

        let refusal = control
            .set_xtc(&far)
            .expect_err("a PDC change is refused without reactivation");
        assert_eq!(
            refusal.code,
            Some(relay_wire::ErrorCode::LatencyChangeRequiresReactivate)
        );
        assert!(refusal.message.contains("1024"), "{}", refusal.message);
        assert!(
            refusal.message.contains(&moved.to_string()),
            "{}",
            refusal.message
        );
        assert_eq!(control.xtc_generation(), 0);
        assert!(control.take_xtc().is_none());
    }

    /// X3: `ok` means "staged", not "rendered": the wire state keeps
    /// reporting the startup design until the render block publishes the
    /// installed one. Red under
    /// `ABRAS_SABOTAGE_PIPEWIRE_XTC_PUBLISH_EARLY=1`.
    #[test]
    fn a_staged_xtc_design_is_not_reported_until_the_render_block_installs_it() {
        let (control, _builder) = armed_control();
        assert_eq!(
            control.snapshot().xtc,
            Some(daemon_xtc(&startup_spec(), 1024, 0)),
            "attach publishes the design that is actually rendering"
        );

        control.set_xtc(&live_spec()).expect("the staged design");
        assert_eq!(control.xtc_generation(), 1);
        assert_eq!(
            control.snapshot().xtc,
            Some(daemon_xtc(&startup_spec(), 1024, 0)),
            "the staged design must not be reported before it renders"
        );
        assert!(
            control.take_xtc().is_some(),
            "the candidate is in the mailbox"
        );
    }

    /// X4: a live edit cannot arm a canceller the daemon did not start with;
    /// arm/disarm is a restart. Red under
    /// `ABRAS_SABOTAGE_PIPEWIRE_XTC_ALLOW_UNARMED=1`.
    #[test]
    fn a_live_xtc_edit_cannot_arm_an_unarmed_canceller() {
        let control = ControlState::new(state());
        let builder = StubXtcBuilder::new(48_000.0);
        control.attach_xtc(
            builder.clone(),
            abras_core::profile_bundle::ExplicitSources::new(),
            None,
            1024,
        );
        assert_eq!(control.snapshot().xtc, None, "nothing is rendering");
        let refusal = control
            .set_xtc(&startup_spec())
            .expect_err("an unarmed canceller cannot be armed live");
        assert!(refusal.message.contains("not armed"), "{}", refusal.message);
        assert_eq!(
            builder.builds.load(Ordering::Relaxed),
            0,
            "the arm state is checked before the design"
        );
        assert_eq!(control.xtc_generation(), 0);
        assert!(control.take_xtc().is_none());
    }

    /// X5: a live rebuild resets the canceller history, so it is refused with
    /// `session_busy` while a relay session is open. Red under
    /// `ABRAS_SABOTAGE_PIPEWIRE_XTC_ALLOW_BUSY=1`.
    #[test]
    fn set_xtc_is_refused_while_a_relay_session_is_open() {
        let (control, _builder) = armed_control();
        let relay = RelayState::from_snapshot(48_000, 1024, 0);
        relay
            .open_session(&relay_wire::PcmOpenRequest {
                version: 2,
                mode: relay_wire::PcmMode::Relay,
                rate: 48_000,
                channels: 2,
                pre_roll_frames: 960,
                block_frames: 512,
            })
            .expect("the relay session opens");
        assert!(relay.session_busy());

        let reply: Value =
            serde_json::from_str(set_xtc_reply(Some(9), &live_spec(), &control, &relay).trim())
                .expect("the refusal is JSON");
        assert_eq!(reply["ok"], false);
        assert_eq!(reply["code"], "session_busy");
        assert!(
            reply["error"].as_str().unwrap().contains("relay session"),
            "{reply}"
        );
        assert_eq!(
            control.xtc_generation(),
            0,
            "the relay guard runs before the design"
        );
        assert!(control.take_xtc().is_none());
    }

    /// X6: once the render block drains and publishes the candidate, the wire
    /// state names the installed design and its generation. Red under
    /// `ABRAS_SABOTAGE_PIPEWIRE_XTC_NO_PUBLISH=1`.
    #[test]
    fn the_drained_xtc_design_is_published_with_its_generation() {
        let (control, _builder) = armed_control();
        control.set_xtc(&live_spec()).expect("the staged design");
        let installed = control.take_xtc().expect("the render block drains it");
        assert_eq!(installed.config().span_deg, live_spec().span_deg);
        control.publish_xtc(&installed);
        assert_eq!(
            control.snapshot().xtc,
            Some(daemon_xtc(&live_spec(), 1024, 1)),
            "the published design is the one the render block installed"
        );
        assert!(control.take_xtc().is_none(), "the mailbox is one-shot");
    }

    /// The `set_xtc` document: all four numbers required, ranges enforced
    /// before any design. Red under `ABRAS_SABOTAGE_PIPEWIRE_XTC_RANGE=1`
    /// (the out-of-range documents then parse).
    #[test]
    fn set_xtc_parses_a_full_document_and_rejects_bad_knobs() {
        let parsed = parse_request(
            r#"{"v":1,"id":4,"cmd":"set_xtc","span_deg":20.0,"dist_m":0.9,"reg_beta":0.02,"bass_hz":120.0}"#,
        )
        .expect("the documented document parses");
        assert_eq!(parsed.id, Some(4));
        assert_eq!(parsed.command, Command::SetXtc(startup_spec()));

        // `0` disables the bass bypass and arrives as an integer.
        let disabled = parse_request(
            r#"{"v":1,"id":5,"cmd":"set_xtc","span_deg":20,"dist_m":0.9,"reg_beta":0.02,"bass_hz":0}"#,
        )
        .expect("a disabled bypass parses");
        assert_eq!(
            disabled.command,
            Command::SetXtc(XtcSpec {
                bass_hz: 0.0,
                ..startup_spec()
            })
        );

        for (field, line) in [
            (
                "span_deg",
                r#"{"v":1,"cmd":"set_xtc","span_deg":0.5,"dist_m":0.9,"reg_beta":0.02,"bass_hz":120}"#,
            ),
            (
                "span_deg",
                r#"{"v":1,"cmd":"set_xtc","span_deg":60.1,"dist_m":0.9,"reg_beta":0.02,"bass_hz":120}"#,
            ),
            (
                "dist_m",
                r#"{"v":1,"cmd":"set_xtc","span_deg":20,"dist_m":0.1,"reg_beta":0.02,"bass_hz":120}"#,
            ),
            (
                "reg_beta",
                r#"{"v":1,"cmd":"set_xtc","span_deg":20,"dist_m":0.9,"reg_beta":-0.5,"bass_hz":120}"#,
            ),
            (
                "bass_hz",
                r#"{"v":1,"cmd":"set_xtc","span_deg":20,"dist_m":0.9,"reg_beta":0.02,"bass_hz":-1}"#,
            ),
        ] {
            let error = parse_request(line).expect_err("an out-of-range knob must be refused");
            let ParseError::Malformed(message) = error else {
                panic!("expected Malformed, got {error:?}");
            };
            assert!(message.contains(field), "{field}: {message}");
        }

        let error =
            parse_request(r#"{"v":1,"cmd":"set_xtc","span_deg":20,"reg_beta":0.02,"bass_hz":120}"#)
                .expect_err("a missing knob is an error, never a default");
        assert!(error.to_string().contains("dist_m"), "{error}");
    }

    /// `state.xtc` is present exactly when a design has been published, and
    /// carries the six named fields. (The wire-pin test owns the values.)
    #[test]
    fn the_xtc_state_object_appears_only_when_a_design_is_published() {
        assert!(
            state_value(&DaemonState::default()).get("xtc").is_none(),
            "an unarmed daemon must not invent an XTC stage"
        );
        let (control, _builder) = armed_control();
        let value = state_value(&control.snapshot());
        let xtc = value.get("xtc").expect("the startup design is reported");
        assert_eq!(xtc["span_deg"], 20.0);
        assert_eq!(xtc["latency_samples"], 1024);
        assert_eq!(xtc["generation"], 0);
        assert_eq!(
            keys_of(xtc),
            [
                "bass_hz",
                "dist_m",
                "generation",
                "latency_samples",
                "reg_beta",
                "span_deg"
            ]
        );
    }
}
