//! Client for the `abras-pipewire` control socket.
//!
//! The GUI never opens an audio device: this module speaks one local Unix
//! stream socket to a daemon that is already rendering. It is the client half
//! of a versioned newline-JSON protocol; the server half and the message table
//! live in `abras-pipewire/src/ipc.rs`. The wire shapes are pinned by tests on
//! both sides.
//!
//! Absence is a state, not an error to hide: [`Client::connect`] always
//! returns, [`Client::is_connected`] stays false, and [`Client::error`] names
//! the socket it could not reach. Callers never read a live number from a
//! disconnected client; [`Client::state`] is `None` until a real telemetry
//! snapshot or reply arrives.
//!
//! The socket is not a one-shot: when the daemon exits (a restart, a crash),
//! the worker flips [`ConnectionPhase`] to `Reconnecting` and re-`connect`s
//! the same path on its own, so a daemon that rebinds a fresh socket inode is
//! picked up. Delays double from [`RECONNECT_INITIAL`] to [`RECONNECT_MAX`]
//! and reset on success; [`Client::connection_status`] reports the phase,
//! attempt and pending delay without blocking the render loop. With
//! [`AUTOSTART_ENV`] (or `--autostart-daemon`) the GUI may start
//! `abras-pipewire --connect` once per outage; that is off by default, and the
//! GUI itself never opens an audio device.

// The wire tables and the client's parse helpers stay compiled on every target
// so they are type-checked everywhere, but only the Unix client can drive them:
// there is no `AF_UNIX` client on a non-Unix host and the daemon is a Linux
// program. That deliberate unreachability is the only reason any of it reads
// as dead code on those targets.
#![cfg_attr(not(unix), allow(dead_code))]

use serde_json::{Value, json};
use std::collections::HashMap;
use std::fmt;
#[cfg(unix)]
use std::io::{ErrorKind, Read, Write};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(unix)]
use std::sync::mpsc::TryRecvError;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
#[cfg(unix)]
use std::time::{Duration, Instant};

/// Wire version this GUI speaks.
pub const PROTOCOL_VERSION: u64 = 1;

/// Socket file name inside the runtime directory.
pub const DEFAULT_SOCKET_FILE: &str = "abras-pipewire.sock";

/// Highest telemetry rate the server accepts.
pub const MAX_PUSH_HZ: u32 = 60;

/// Longest accepted protocol line, in bytes.
///
/// A telemetry snapshot is a few KiB; the limit exists so a peer that streams
/// bytes without ever sending a newline cannot grow the client's line buffer
/// without bound. An oversized line is dropped whole; the stream resynchronizes
/// at its terminating newline, so a bad line costs one diagnostic, not the link.
pub const MAX_LINE_BYTES: usize = 1 << 20;

/// Largest accepted match trim magnitude, dB.
pub const MAX_GAIN_DB: f64 = 60.0;

/// The line cap in force. Sabotage (`1`/`true`) removes the cap so its test
/// can be shown red without editing the tree.
fn max_line_bytes() -> usize {
    if gui_sabotage("ABRAS_SABOTAGE_GUI_IPC_LINE_CAP") {
        usize::MAX
    } else {
        MAX_LINE_BYTES
    }
}

/// Environment variable that overrides the daemon socket path.
pub const SOCKET_ENV: &str = "ABRAS_DAEMON_SOCKET";

/// Environment variable that opts the GUI into starting the daemon when the
/// control socket has no listener. Only the exact strings `1`/`true` enable
/// it; the default is off. The GUI starts [`PIPEWIRE_BIN_ENV`]'s program with
/// `--connect` — it never opens an audio device itself.
pub const AUTOSTART_ENV: &str = "ABRAS_GUI_AUTOSTART_DAEMON";

/// Program run by autostart. Overridable so a wrapped install can point at
/// its own `abras-pipewire`.
pub const PIPEWIRE_BIN_ENV: &str = "ABRAS_PIPEWIRE_BIN";

/// Delay before the first reconnect attempt after the daemon drops.
#[cfg(unix)]
pub(crate) const RECONNECT_INITIAL: Duration = Duration::from_millis(100);

/// Ceiling on the reconnect delay. The client keeps retrying at this cadence
/// while the daemon is away; a GUI that gave up could never recover.
#[cfg(unix)]
pub(crate) const RECONNECT_MAX: Duration = Duration::from_millis(2_000);

/// Test-only perturbation switches for the GUI's live paths (the sabotage
/// rule). Unset, empty, `0` or any other value but an explicit `1`/`true`
/// keeps the real behavior. Each switch is read at most once per process and
/// cached; a sabotage leg runs in a fresh process by design. The read is
/// `#[cfg(test)]`-gated: every exercising test is this crate's unit tests
/// (including `tests/playback.rs`, which includes this file by path with
/// `cfg(test)` active), so production builds compile it out and return
/// `false`. Switches: `ABRAS_SABOTAGE_GUI_TRACKING_PARSE` (drop the tracking
/// block), `..._SET` (corrupt the `set_tracking` request), `..._PANEL` (hide
/// the panel summary and disable the toggle), `..._GATE` (never gate the pose
/// sliders), `..._ERROR` (drop a refused command's error), `..._HUD` (omit the
/// tracking/pose HUD rows), `..._TRACKING_V2` (drop the v2 tracking extension
/// while parsing), `ABRAS_SABOTAGE_GUI_STATE_ERROR` (keep an unparseable state
/// payload silent), `ABRAS_SABOTAGE_GUI_SOCKET_ARG` (ignore
/// `--socket`/`ABRAS_DAEMON_SOCKET`), `ABRAS_SABOTAGE_GUI_IPC_LINE_CAP` (buffer
/// protocol lines without a size limit), `ABRAS_SABOTAGE_GUI_RECONNECT` (return
/// on the first socket loss instead of retrying), `ABRAS_SABOTAGE_GUI_XTC_FIELDS`
/// (drop `bass_hz` from the live `set_xtc` document),
/// `ABRAS_SABOTAGE_GUI_XTC_REFUSAL` (hide the latched `set_xtc` refusal line),
/// the playback transport's
/// `ABRAS_SABOTAGE_GUI_PCM_PATH_LOSSY` (derive the PCM sibling through
/// `to_string_lossy`), `ABRAS_SABOTAGE_GUI_PCM_REPLY_LENIENT` (accept a
/// handshake reply on version/ok/rate alone) and
/// `ABRAS_SABOTAGE_GUI_PLAYBACK_KEEPALIVE` (stop the paused-session flush
/// repeat), plus the widget and lane switches read in `main.rs`, `hud.rs`,
/// `widgets.rs` and `ab.rs`, and `ABRAS_SABOTAGE_RACK_WFX_ONLY` (filter the
/// rack and display slot tables through the WFX eighteen, dropping the
/// BS.2051 extensions) read in `main.rs` and `channels.rs`.
pub(crate) fn gui_sabotage(name: &str) -> bool {
    #[cfg(test)]
    {
        static FLAGS: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashMap<String, bool>>,
        > = std::sync::OnceLock::new();
        let flags = FLAGS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        let mut flags = flags.lock().unwrap_or_else(|poison| poison.into_inner());
        *flags
            .entry(name.to_string())
            .or_insert_with(|| sabotage_flag_enabled(std::env::var(name).ok().as_deref()))
    }
    #[cfg(not(test))]
    {
        let _ = name;
        false
    }
}

/// Pure predicate shared by [`gui_sabotage`]'s switches: only the exact
/// strings `1` and `true` enable a leg. `0`, empty, padded or any other value
/// is disabled, so a gate or profiling matrix that exports every sabotage flag
/// as `0` cannot perturb the live paths.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Resolve the same path the daemon binds.
pub fn default_socket_path() -> Option<PathBuf> {
    std::env::var_os("PIPEWIRE_RUNTIME_DIR")
        .or_else(|| std::env::var_os("XDG_RUNTIME_DIR"))
        .map(|dir| PathBuf::from(dir).join(DEFAULT_SOCKET_FILE))
}

/// The value of a `--socket=<path>` argument, keeping the path's own bytes: a
/// socket path is a filesystem path and need not be Unicode, so the prefix is
/// split on bytes where the platform exposes them, never through `to_str`.
/// `None` for any other argument and for an empty value.
fn socket_equals_value(arg: &std::ffi::OsStr) -> Option<std::ffi::OsString> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::{OsStrExt, OsStringExt};
        let value = arg.as_bytes().strip_prefix(b"--socket=")?;
        (!value.is_empty()).then(|| std::ffi::OsString::from_vec(value.to_vec()))
    }
    #[cfg(not(unix))]
    {
        arg.to_str()
            .and_then(|arg| arg.strip_prefix("--socket="))
            .filter(|value| !value.is_empty())
            .map(std::ffi::OsString::from)
    }
}

/// Resolve the daemon socket: a `--socket <path>` (or `--socket=<path>`)
/// argument wins over [`SOCKET_ENV`], which wins over the runtime-directory
/// default.
///
/// Arguments are `OsString`s, not `String`s: a socket path is a filesystem
/// path and may not be valid Unicode, and `std::env::args()` panics on such an
/// argument instead of letting this function decide.
pub fn resolve_socket_path<A: Into<std::ffi::OsString>>(
    args: impl IntoIterator<Item = A>,
    env: Option<std::ffi::OsString>,
) -> Option<PathBuf> {
    if gui_sabotage("ABRAS_SABOTAGE_GUI_SOCKET_ARG") {
        return default_socket_path();
    }
    let mut args = args.into_iter().map(Into::into);
    while let Some(arg) = args.next() {
        if let Some(value) = socket_equals_value(&arg) {
            return Some(PathBuf::from(value));
        }
        if arg.as_os_str() == std::ffi::OsStr::new("--socket") {
            // A following token that is another flag is not the path; treating
            // `--socket --foo` as the path `--foo` would silently connect
            // somewhere the operator never named.
            if let Some(value) = args
                .next()
                .filter(|value| !value.is_empty())
                .filter(|value| !value.to_string_lossy().starts_with("--"))
            {
                return Some(PathBuf::from(value));
            }
        }
    }
    env.filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(default_socket_path)
}

/// Which side of the level-matched comparison the daemon is rendering.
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
            Self::B => "B (bypass)",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "a" => Some(Self::A),
            "b" => Some(Self::B),
            _ => None,
        }
    }
}

/// The six OpenTrack fields as they cross the wire.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoseState {
    pub x_cm: f64,
    pub y_cm: f64,
    pub z_cm: f64,
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    pub roll_deg: f64,
}

/// Live tracking telemetry from `abras-pipewire` (`state.tracking`).
///
/// Mirrors the v2 daemon block: the legacy twelve keys plus the smart-stale
/// extension (`stage`, `confidence`, filter counters, `connected`, `transport`,
/// readiness). The extension is all-or-nothing on the wire; a pre-v2 daemon
/// (or the daemon's telemetry-omit mode) drops its keys and the block still
/// parses with the extension defaulted.
#[derive(Clone, Debug, PartialEq)]
pub struct DaemonTracking {
    /// Tracking owns the pose right now.
    pub enabled: bool,
    /// `none`, `opentrack` or `ipc`.
    pub source: String,
    /// The endpoint bound at startup; empty when tracking was never bound.
    pub addr: String,
    /// The configured startup freshness window, in ms. The daemon reports the
    /// configured window even while tracking is off (default 250), so the value
    /// carries no meaning while `addr` is empty.
    pub stale_ms: u64,
    /// Smart-stale stage of the last staged output: `"none"`, `"active"`,
    /// `"hold"` or `"decay"`. `"none"` from a pre-v2 daemon.
    pub stage: String,
    /// Confidence of the last accepted sample; `None` before the first, while
    /// disabled, or from a pre-v2 daemon.
    pub confidence: Option<f64>,
    pub accepted: u64,
    pub rejected: u64,
    pub io_errors: u64,
    /// Samples dropped by the 3-tap geodesic median gate.
    pub outliers: u64,
    /// Samples dropped by the angular-speed cap.
    pub speed_rejected: u64,
    /// Samples whose confidence tightened the filter cutoff.
    pub low_confidence: u64,
    pub changed: u64,
    pub unchanged: u64,
    pub dropped_stale: u64,
    pub stale_clears: u64,
    /// Renderer `set_pose` refusals.
    pub submit_errors: u64,
    /// Tracker link state: bound UDP, or a live TCP stream. `false` from a
    /// pre-v2 daemon.
    pub connected: bool,
    /// `"udp"` / `"tcp"` once bound, `null` when tracking was never bound.
    pub transport: Option<String>,
    /// Startup readiness; all `false` from a pre-v2 daemon.
    pub ready: TrackingReady,
    pub last_error: Option<String>,
}

/// Startup readiness for live tracking; fixed for the daemon's process lifetime.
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

impl Default for DaemonTracking {
    fn default() -> Self {
        Self {
            enabled: false,
            source: String::new(),
            addr: String::new(),
            stale_ms: 0,
            stage: "none".to_string(),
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

impl DaemonTracking {
    /// Parse a `state.tracking` object. A present block is strict for every
    /// key it carries: a missing or ill-typed always-present field returns
    /// `None` rather than a plausible default. The v2 extension is a block:
    /// when `stage` is absent the daemon predates it (or telemetry is
    /// omitted), the legacy keys still parse, and the extension fields take
    /// their defaults. `confidence`, `transport` and `last_error` are
    /// nullable: missing or `null` maps to `None`, any other type rejects the
    /// block.
    ///
    /// SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_GUI_TRACKING_V2=1`
    /// drops the v2 extension while parsing; the v2 parse test must go red.
    pub fn from_json(value: &Value) -> Option<Self> {
        let object = value.as_object()?;
        let text = |key: &str| object.get(key).and_then(Value::as_str);
        let count = |key: &str| object.get(key).and_then(Value::as_u64);
        let v2 = !gui_sabotage("ABRAS_SABOTAGE_GUI_TRACKING_V2") && object.contains_key("stage");
        let stage: String;
        let confidence: Option<f64>;
        let outliers: u64;
        let speed_rejected: u64;
        let low_confidence: u64;
        let submit_errors: u64;
        let connected: bool;
        let transport: Option<String>;
        let ready: TrackingReady;
        if v2 {
            stage = text("stage")?.to_string();
            confidence = match object.get("confidence") {
                None | Some(Value::Null) => None,
                Some(Value::Number(number)) => Some(number.as_f64()?),
                Some(_) => return None,
            };
            outliers = count("outliers")?;
            speed_rejected = count("speed_rejected")?;
            low_confidence = count("low_confidence")?;
            submit_errors = count("submit_errors")?;
            connected = object.get("connected").and_then(Value::as_bool)?;
            transport = match object.get("transport") {
                None | Some(Value::Null) => None,
                Some(Value::String(link)) => Some(link.clone()),
                Some(_) => return None,
            };
            let ready_object = object.get("ready").and_then(Value::as_object)?;
            ready = TrackingReady {
                bound: ready_object.get("bound").and_then(Value::as_bool)?,
                plus_renderer: ready_object.get("plus_renderer").and_then(Value::as_bool)?,
                room: ready_object.get("room").and_then(Value::as_bool)?,
                rate_48k: ready_object.get("rate_48k").and_then(Value::as_bool)?,
            };
        } else {
            stage = "none".to_string();
            confidence = None;
            outliers = 0;
            speed_rejected = 0;
            low_confidence = 0;
            submit_errors = 0;
            connected = false;
            transport = None;
            ready = TrackingReady::default();
        }
        Some(Self {
            enabled: object.get("enabled").and_then(Value::as_bool)?,
            source: text("source")?.to_string(),
            addr: text("addr")?.to_string(),
            stale_ms: count("stale_ms")?,
            stage,
            confidence,
            accepted: count("accepted")?,
            rejected: count("rejected")?,
            io_errors: count("io_errors")?,
            outliers,
            speed_rejected,
            low_confidence,
            changed: count("changed")?,
            unchanged: count("unchanged")?,
            dropped_stale: count("dropped_stale")?,
            stale_clears: count("stale_clears")?,
            submit_errors,
            connected,
            transport,
            ready,
            last_error: match object.get("last_error") {
                None | Some(Value::Null) => None,
                Some(Value::String(message)) => Some(message.clone()),
                Some(_) => return None,
            },
        })
    }
}

/// A telemetry snapshot. `Option` fields stay `None` until the daemon has a
/// real measurement; they are never defaulted to zero here.
#[derive(Clone, Debug, PartialEq)]
pub struct DaemonState {
    pub ab_side: AbSide,
    pub match_gain_db: f64,
    /// Live output trim in dB (post-limiter). Optional on the wire so a daemon
    /// built before the command existed still parses; `0.0` is unity.
    pub output_gain_db: f64,
    pub pose: PoseState,
    /// Live tracking telemetry, `None` when the daemon reports no block.
    pub tracking: Option<DaemonTracking>,
    pub blocks: u64,
    pub input_frames: u64,
    pub output_frames: u64,
    pub overrun_frames: u64,
    pub underrun_frames: u64,
    pub format_errors: u64,
    pub peak_l: f64,
    pub peak_r: f64,
    pub integrated_lufs: Option<f64>,
    /// Automatic B-vs-A loudness match, `None` until the daemon has measured
    /// both sides. Never defaulted to 0 dB here.
    pub level_match_db: Option<f64>,
    /// Samples B is delayed to meet the renderer's algorithm latency.
    pub bypass_delay_samples: u64,
    /// Blocks that entered the renderer; does not advance while B is selected.
    pub rendered_blocks: u64,
    /// Length in samples of the wet/dry ramp used on every side switch.
    pub crossfade_samples: u64,
    pub latency_samples: usize,
    pub sample_rate: u32,
    pub quantum: u32,
    pub renderer: String,
    pub profile: String,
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
            tracking: None,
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
            nupola_active: false,
            capture_state: "unconnected".to_string(),
            playback_state: "unconnected".to_string(),
        }
    }
}

impl DaemonState {
    /// Parse a full state object. Any missing or ill-typed required field
    /// returns `None`; a partial object is not turned into a plausible one.
    pub fn from_json(value: &Value) -> Option<Self> {
        let object = value.as_object()?;
        let pose = object.get("pose")?.as_object()?;
        // The tracking block is optional and its shape is the one daemon
        // surface most likely to move first, so a malformed block costs the
        // tracking rows only: the render telemetry in the same snapshot is
        // still usable and must not be dropped with it.
        let tracking = match object.get("tracking") {
            None | Some(Value::Null) => None,
            Some(_) if gui_sabotage("ABRAS_SABOTAGE_GUI_TRACKING_PARSE") => None,
            Some(value) => DaemonTracking::from_json(value),
        };
        let number = |key: &str| object.get(key).and_then(Value::as_f64);
        let count = |key: &str| object.get(key).and_then(Value::as_u64);
        let text = |key: &str| object.get(key).and_then(Value::as_str);
        let pose_number = |key: &str| pose.get(key).and_then(Value::as_f64);
        Some(Self {
            ab_side: AbSide::parse(text("ab_side")?)?,
            match_gain_db: number("match_gain_db")?,
            output_gain_db: number("output_gain_db").unwrap_or(0.0),
            pose: PoseState {
                x_cm: pose_number("x_cm")?,
                y_cm: pose_number("y_cm")?,
                z_cm: pose_number("z_cm")?,
                yaw_deg: pose_number("yaw_deg")?,
                pitch_deg: pose_number("pitch_deg")?,
                roll_deg: pose_number("roll_deg")?,
            },
            tracking,
            blocks: count("blocks")?,
            input_frames: count("input_frames")?,
            output_frames: count("output_frames")?,
            overrun_frames: count("overrun_frames")?,
            underrun_frames: count("underrun_frames")?,
            format_errors: count("format_errors")?,
            peak_l: number("peak_l")?,
            peak_r: number("peak_r")?,
            integrated_lufs: object
                .get("integrated_lufs")
                .and_then(Value::as_f64)
                .filter(|value| value.is_finite()),
            level_match_db: object
                .get("level_match_db")
                .and_then(Value::as_f64)
                .filter(|value| value.is_finite()),
            bypass_delay_samples: count("bypass_delay_samples")?,
            rendered_blocks: count("rendered_blocks")?,
            crossfade_samples: count("crossfade_samples")?,
            latency_samples: usize::try_from(count("latency_samples")?).ok()?,
            sample_rate: u32::try_from(count("sample_rate")?).ok()?,
            quantum: u32::try_from(count("quantum")?).ok()?,
            renderer: text("renderer")?.to_string(),
            profile: text("profile")?.to_string(),
            nupola_active: object.get("nupola_active").and_then(Value::as_bool)?,
            capture_state: text("capture_state")?.to_string(),
            playback_state: text("playback_state")?.to_string(),
        })
    }
}

/// One selectable room, as `list_sources` reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoomEntry {
    pub id: String,
    pub label: String,
}

/// One selectable head: `kind` is `synth`, `sofa`, `mesh` or `profile`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadEntry {
    pub id: String,
    pub kind: String,
}

/// The `list_sources` payload.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sources {
    pub rooms: Vec<RoomEntry>,
    pub heads: Vec<HeadEntry>,
}

impl Sources {
    fn from_json(value: &Value) -> Option<Self> {
        let object = value.as_object()?;
        let rooms = object
            .get("rooms")?
            .as_array()?
            .iter()
            .map(|room| {
                Some(RoomEntry {
                    id: room.get("id")?.as_str()?.to_string(),
                    label: room.get("label")?.as_str()?.to_string(),
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let heads = object
            .get("heads")?
            .as_array()?
            .iter()
            .map(|head| {
                Some(HeadEntry {
                    id: head.get("id")?.as_str()?.to_string(),
                    kind: head.get("kind")?.as_str()?.to_string(),
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self { rooms, heads })
    }
}

/// An applied room/head selection from `set_room`/`set_head`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveChain {
    /// `"room"` or `"head"`.
    pub kind: String,
    pub id: String,
    pub generation: u64,
    pub latency_samples: u32,
}

impl ActiveChain {
    fn from_json(value: &Value) -> Option<Self> {
        let object = value.as_object()?;
        let (kind, id) = if let Some(id) = object.get("room").and_then(Value::as_str) {
            ("room".to_string(), id.to_string())
        } else {
            let id = object.get("head").and_then(Value::as_str)?;
            ("head".to_string(), id.to_string())
        };
        Some(Self {
            kind,
            id,
            generation: object.get("generation")?.as_u64()?,
            latency_samples: u32::try_from(object.get("latency_samples")?.as_u64()?).ok()?,
        })
    }
}

// --- request builders -------------------------------------------------------
//
// One builder per command keeps the wire keys in one place and lets the GUI
// tests compare them with the server's parser without a socket.

pub fn state_request(id: u64) -> Value {
    json!({"v": PROTOCOL_VERSION, "id": id, "cmd": "state"})
}

pub fn set_ab_side_request(id: u64, side: AbSide) -> Value {
    json!({"v": PROTOCOL_VERSION, "id": id, "cmd": "set_ab_side", "side": side.as_str()})
}

pub fn set_match_gain_db_request(id: u64, db: f64) -> Value {
    json!({"v": PROTOCOL_VERSION, "id": id, "cmd": "set_match_gain_db", "db": db})
}

/// Live control-plane requests. `target`/`renderer` are named keys, never the
/// correlation `id`, matching the daemon's v1 parser.
pub fn set_output_gain_db_request(id: u64, db: f64) -> Value {
    json!({"v": PROTOCOL_VERSION, "id": id, "cmd": "set_output_gain_db", "db": db})
}

pub fn list_sources_request(id: u64) -> Value {
    json!({"v": PROTOCOL_VERSION, "id": id, "cmd": "list_sources"})
}

pub fn set_room_request(id: u64, target: &str) -> Value {
    json!({"v": PROTOCOL_VERSION, "id": id, "cmd": "set_room", "target": target})
}

pub fn set_head_request(id: u64, target: &str) -> Value {
    json!({"v": PROTOCOL_VERSION, "id": id, "cmd": "set_head", "target": target})
}

pub fn set_renderer_request(id: u64, renderer: &str) -> Value {
    json!({"v": PROTOCOL_VERSION, "id": id, "cmd": "set_renderer", "renderer": renderer})
}

pub fn set_pose_request(id: u64, pose: PoseState) -> Value {
    json!({
        "v": PROTOCOL_VERSION,
        "id": id,
        "cmd": "set_pose",
        "x_cm": pose.x_cm,
        "y_cm": pose.y_cm,
        "z_cm": pose.z_cm,
        "yaw_deg": pose.yaw_deg,
        "pitch_deg": pose.pitch_deg,
        "roll_deg": pose.roll_deg,
    })
}

/// `set_tracking` echoes the endpoint and window the daemon bound at startup:
/// the daemon refuses a differing value (`pipewire/ipc.rs`), so the caller
/// reads them from `state.tracking.{addr, stale_ms}`.
pub fn set_tracking_request(id: u64, enabled: bool, addr: &str, stale_ms: u64) -> Value {
    let stale_ms = if gui_sabotage("ABRAS_SABOTAGE_GUI_TRACKING_SET") {
        0
    } else {
        stale_ms
    };
    json!({
        "v": PROTOCOL_VERSION,
        "id": id,
        "cmd": "set_tracking",
        "enabled": enabled,
        "addr": addr,
        "stale_ms": stale_ms,
    })
}

/// The four knobs a live `set_xtc` document carries. A document, not a delta:
/// the daemon requires every field, so a lost or duplicated line cannot leave
/// a half-applied canceller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveXtcSpec {
    /// Speaker half-span, degrees: speakers sit at `±span_deg`.
    pub span_deg: f64,
    /// Head-centre-to-speaker distance, metres.
    pub dist_m: f64,
    /// Tikhonov regularization relative to the largest singular value.
    pub reg_beta: f64,
    /// LR4 bass-bypass crossover in Hz; `0` disables the bypass.
    pub bass_hz: f64,
}

impl LiveXtcSpec {
    /// The daemon's parse-time bounds (`XtcSpec::validate` in
    /// `abras-daemon-core/src/ipc.rs`), mirrored so an out-of-range value is
    /// refused locally instead of costing a round trip. The sample-rate rule
    /// (`bass < 0.45 * rate`) belongs to the daemon's builder: only it knows
    /// the running rate.
    pub fn validate(&self) -> Result<(), String> {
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

/// The live `set_xtc` request. The keys are the daemon's own (`span_deg`,
/// `dist_m`, `reg_beta`, `bass_hz`), never the correlation `id`.
///
/// SABOTAGE: `ABRAS_SABOTAGE_GUI_XTC_FIELDS=1` drops `bass_hz`, so the daemon
/// would reject the incomplete document; the builder test goes red.
pub fn set_xtc_request(id: u64, spec: &LiveXtcSpec) -> Value {
    let mut value = json!({
        "v": PROTOCOL_VERSION,
        "id": id,
        "cmd": "set_xtc",
        "span_deg": spec.span_deg,
        "dist_m": spec.dist_m,
        "reg_beta": spec.reg_beta,
        "bass_hz": spec.bass_hz,
    });
    if gui_sabotage("ABRAS_SABOTAGE_GUI_XTC_FIELDS")
        && let Some(object) = value.as_object_mut()
    {
        object.remove("bass_hz");
    }
    value
}

pub fn subscribe_request(id: u64, hz: u32) -> Value {
    json!({"v": PROTOCOL_VERSION, "id": id, "cmd": "subscribe", "hz": hz})
}

pub fn unsubscribe_request(id: u64) -> Value {
    json!({"v": PROTOCOL_VERSION, "id": id, "cmd": "unsubscribe"})
}

/// Where the control client is in its connection life cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnectionPhase {
    /// The socket is up and the worker is pumping it.
    Connected,
    /// The socket is down (never reached, closed, or failed mid-write) and the
    /// worker is waiting out a bounded backoff before the next attempt.
    Reconnecting,
}

/// A snapshot of the client's connection state, refreshed by the worker
/// thread. The GUI reads this once per frame and never waits on socket I/O.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConnectionStatus {
    pub phase: ConnectionPhase,
    /// 1-based retry counter while reconnecting; `0` before the first retry.
    pub attempt: u32,
    /// Delay before the next attempt in milliseconds; `0` while connected.
    pub retry_delay_ms: u64,
}

impl Default for ConnectionStatus {
    fn default() -> Self {
        Self::reconnecting(0, 0)
    }
}

impl ConnectionStatus {
    fn connected() -> Self {
        Self {
            phase: ConnectionPhase::Connected,
            attempt: 0,
            retry_delay_ms: 0,
        }
    }

    fn reconnecting(attempt: u32, retry_delay_ms: u64) -> Self {
        Self {
            phase: ConnectionPhase::Reconnecting,
            attempt,
            retry_delay_ms,
        }
    }

    /// One line for the GUI chrome, or `None` while the link is up or no
    /// retry has been measured yet.
    ///
    /// This is the only number the GUI shows for a link that is down: the
    /// attempt counter and the wait, both measured by the worker, never a
    /// fabricated "live" reading. `attempt == 0` means the worker has not
    /// failed a connection yet (or there is no worker at all, e.g. no runtime
    /// directory resolved), so there is no retry to report.
    pub fn status_line(&self) -> Option<String> {
        match self.phase {
            ConnectionPhase::Connected => None,
            ConnectionPhase::Reconnecting if self.attempt == 0 => None,
            ConnectionPhase::Reconnecting => Some(format!(
                "daemon: reconnecting — attempt {}, next retry in {} ms",
                self.attempt, self.retry_delay_ms
            )),
        }
    }
}

/// Bounded exponential backoff for the control link.
///
/// The delay doubles from `initial` to `max`; `attempt` counts the retries
/// since the last successful connection and resets to zero on success. The
/// sequence for the production policy is 100, 200, 400, 800, 1600, 2000,
/// 2000, … ms.
#[cfg(unix)]
#[derive(Clone, Debug)]
pub(crate) struct Backoff {
    initial: Duration,
    max: Duration,
    attempt: u32,
}

#[cfg(unix)]
impl Backoff {
    pub(crate) fn new(initial: Duration, max: Duration) -> Self {
        Self {
            initial,
            max,
            attempt: 0,
        }
    }

    pub(crate) fn attempt(&self) -> u32 {
        self.attempt
    }

    /// Delay before the next attempt. The counter is incremented here so the
    /// status line reports the attempt the delay belongs to.
    pub(crate) fn next_delay(&mut self) -> Duration {
        self.attempt = self.attempt.saturating_add(1);
        let shift = self.attempt.saturating_sub(1).min(16);
        self.initial
            .checked_mul(1u32 << shift)
            .unwrap_or(self.max)
            .min(self.max)
    }

    pub(crate) fn reset(&mut self) {
        self.attempt = 0;
    }
}

/// Timing policy for the reconnect loop; tests shrink it, production uses
/// [`BackoffPolicy::DEFAULT`].
#[cfg(unix)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BackoffPolicy {
    pub(crate) initial: Duration,
    pub(crate) max: Duration,
}

#[cfg(unix)]
impl BackoffPolicy {
    pub(crate) const DEFAULT: Self = Self {
        initial: RECONNECT_INITIAL,
        max: RECONNECT_MAX,
    };
}

/// Whether daemon autostart was requested: `--autostart-daemon`, then
/// [`AUTOSTART_ENV`] (`1`/`true`). Off unless explicitly asked for.
fn autostart_enabled(
    args: impl IntoIterator<Item = std::ffi::OsString>,
    env: Option<&std::ffi::OsStr>,
) -> bool {
    let env_on =
        env.is_some_and(|value| value.to_str() == Some("1") || value.to_str() == Some("true"));
    env_on
        || args
            .into_iter()
            .any(|arg| arg.to_str() == Some("--autostart-daemon"))
}

/// Start the daemon once. `--connect` is what makes `abras-pipewire` serve
/// rather than print a dry-run plan, and `--ipc-socket` pins the daemon to the
/// exact path the client is retrying (including a `--socket` override rather
/// than only the runtime-directory default). The child is detached and
/// inherits the operator's environment.
#[cfg(unix)]
fn spawn_daemon(socket: &Path) -> std::io::Result<()> {
    use std::process::{Command, Stdio};
    let program = std::env::var_os(PIPEWIRE_BIN_ENV)
        .unwrap_or_else(|| std::ffi::OsString::from("abras-pipewire"));
    Command::new(program)
        .arg("--connect")
        .arg("--ipc-socket")
        .arg(socket)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(|_| ())
}

/// One refused command (`ok:false`), with the daemon's typed error name and
/// its one-line reason.
///
/// `set_room`, `set_head` and `set_xtc` refusals carry a `code` string from the
/// daemon's error table; the other commands carry only a message. The command
/// name is recovered from the request id, so the chrome can name the control
/// that was refused instead of showing a sentence that looks unrelated to the
/// button just pressed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandRefusal {
    /// The command that was refused (`set_room`, `set_head`, …), when its id
    /// is known.
    pub command: Option<String>,
    /// The daemon's typed error code (`unknown_room`, `session_busy`, …).
    pub code: Option<String>,
    /// The daemon's one-line reason.
    pub message: String,
}

impl fmt::Display for CommandRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (&self.command, &self.code) {
            (Some(command), Some(code)) => {
                write!(f, "{command} refused ({code}): {}", self.message)
            }
            (Some(command), None) => write!(f, "{command} refused: {}", self.message),
            (None, Some(code)) => write!(f, "refused ({code}): {}", self.message),
            (None, None) => write!(f, "refused: {}", self.message),
        }
    }
}

/// Stage one live `set_xtc` document and return the line the panel or wizard
/// shows: the staged knobs, or the local bounds refusal. The daemon's own
/// `ok:false` is latched in the client a frame later; callers draw it with
/// [`live_xtc_refusal_line`], so one formatting point feeds both the XTC tab
/// and the Easy wizard. Callers build the document with
/// `xtc_ui::live_spec`, which owns the settings-to-document mapping.
pub fn stage_live_xtc(ipc: &Client, spec: &LiveXtcSpec) -> String {
    match ipc.set_xtc(spec) {
        Ok(()) => format!(
            "staged ±{:.1}°, {:.2} m, β {:.3}, bass {}: the daemon installs it on the next \
             render block",
            spec.span_deg,
            spec.dist_m,
            spec.reg_beta,
            if spec.bass_hz > 0.0 {
                format!("{:.0} Hz", spec.bass_hz)
            } else {
                "bypass off".to_string()
            }
        ),
        Err(error) => format!("not staged: {error}"),
    }
}

/// The latched `set_xtc` refusal as one display line (`set_xtc refused
/// (session_busy): …`), or `None` when the last refusal belongs to another
/// control. The panel and the Easy wizard both draw this exact string, so the
/// daemon's typed name and reason appear where the canceller was edited.
///
/// SABOTAGE: `ABRAS_SABOTAGE_GUI_XTC_REFUSAL=1` hides the line, so the live
/// XTC refusal test goes red.
pub fn live_xtc_refusal_line(refusal: Option<&CommandRefusal>) -> Option<String> {
    if gui_sabotage("ABRAS_SABOTAGE_GUI_XTC_REFUSAL") {
        return None;
    }
    refusal
        .filter(|refusal| refusal.command.as_deref() == Some("set_xtc"))
        .map(ToString::to_string)
}

struct Shared {
    connected: AtomicBool,
    /// Connection phase and retry counter, written only by the worker thread.
    status: Mutex<ConnectionStatus>,
    next_id: AtomicU64,
    state: Mutex<Option<DaemonState>>,
    /// Connection/protocol errors, cleared by the next successful state.
    error: Mutex<Option<String>>,
    /// The last refused command (`ok:false`), with its typed name and reason;
    /// latched until a later command succeeds. Telemetry pushes do not clear
    /// it, so a refusal stays readable instead of flashing for one 20 Hz frame.
    command_refusal: Mutex<Option<CommandRefusal>>,
    /// Command names of in-flight requests, keyed by wire id, so an `ok:false`
    /// reply can name the control that was refused. Bounded; dropped with the
    /// connection whose replies can no longer match.
    pending: Mutex<HashMap<u64, String>>,
    /// Latest `list_sources` answer, when a window has asked for one.
    sources: Mutex<Option<Sources>>,
    /// Latest applied `set_room`/`set_head` selection.
    active: Mutex<Option<ActiveChain>>,
}

impl Shared {
    fn new() -> Self {
        Self {
            connected: AtomicBool::new(false),
            status: Mutex::new(ConnectionStatus::default()),
            next_id: AtomicU64::new(1),
            state: Mutex::new(None),
            error: Mutex::new(None),
            command_refusal: Mutex::new(None),
            pending: Mutex::new(HashMap::new()),
            sources: Mutex::new(None),
            active: Mutex::new(None),
        }
    }

    fn connection_status(&self) -> ConnectionStatus {
        self.status
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn mark_connected(&self) {
        self.connected.store(true, Ordering::SeqCst);
        *self
            .status
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = ConnectionStatus::connected();
    }

    fn mark_lost(&self) {
        self.connected.store(false, Ordering::SeqCst);
        // Replies from a new connection can never match the requests of the
        // one that just ended; keeping them would label a fresh refusal with
        // an unrelated old command.
        self.pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }

    /// Record the retry that is about to be waited out. `delay_ms` is the
    /// worker's measured backoff, not an estimate made by the UI.
    fn mark_reconnecting(&self, attempt: u32, delay_ms: u64) {
        self.connected.store(false, Ordering::SeqCst);
        *self
            .status
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
            ConnectionStatus::reconnecting(attempt, delay_ms);
    }

    fn set_error(&self, message: String) {
        *self
            .error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(message);
    }

    /// Keep the first, most specific error: a daemon that closes the socket
    /// right after sending a version-mismatch line did not fail because the
    /// socket closed.
    fn note_error(&self, message: String) {
        let mut slot = self
            .error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.is_none() {
            *slot = Some(message);
        }
    }

    fn clear_error(&self) {
        *self
            .error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    }

    /// Record the command name of a request that is about to be written, so a
    /// later `ok:false` reply with that id can name it. The map is small (one
    /// entry per outstanding request) and cleared on socket loss; the cap is a
    /// backstop against a peer that never replies.
    fn note_pending(&self, id: u64, command: &str) {
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if pending.len() >= 256 {
            pending.clear();
        }
        pending.insert(id, command.to_string());
    }

    fn set_command_refusal(&self, refusal: CommandRefusal) {
        if gui_sabotage("ABRAS_SABOTAGE_GUI_TRACKING_ERROR") {
            return;
        }
        *self
            .command_refusal
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(refusal);
    }

    fn clear_command_error(&self) {
        *self
            .command_refusal
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    }

    fn absorb(&self, line: &str) {
        let Ok(value) = serde_json::from_str::<Value>(line) else {
            self.set_error("daemon sent a line that is not JSON".to_string());
            return;
        };
        let version = value.get("v").and_then(Value::as_u64).unwrap_or(0);
        if version != PROTOCOL_VERSION {
            self.set_error(format!(
                "daemon speaks protocol version {version}; this GUI speaks {PROTOCOL_VERSION}"
            ));
            return;
        }
        let is_telemetry = value.get("event").and_then(Value::as_str) == Some("telemetry");
        let ok = value.get("ok").and_then(Value::as_bool);
        if is_telemetry {
            self.absorb_state(&value);
        } else if ok == Some(true) {
            self.absorb_state(&value);
            if let Some(sources) = value.get("sources").and_then(Sources::from_json) {
                *self
                    .sources
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(sources);
            }
            if let Some(active) = value.get("active").and_then(ActiveChain::from_json) {
                *self
                    .active
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(active);
            }
            self.clear_command_error();
        } else if ok == Some(false) {
            let command = value.get("id").and_then(Value::as_u64).and_then(|id| {
                self.pending
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .remove(&id)
            });
            let code = value
                .get("code")
                .and_then(Value::as_str)
                .map(str::to_string);
            let message = value
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("daemon refused the request")
                .to_string();
            self.set_command_refusal(CommandRefusal {
                command,
                code,
                message,
            });
        }
    }

    /// Store one snapshot, or record why it could not be used. A payload that
    /// stops parsing must not leave the last good numbers on screen with no
    /// diagnostic while the socket still says "connected": the stale snapshot
    /// stays (it is labelled by this error), and the next good payload clears
    /// the message.
    fn absorb_state(&self, value: &Value) {
        match value.get("state").and_then(DaemonState::from_json) {
            Some(state) => {
                self.clear_error();
                *self
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(state);
            }
            None => {
                if !gui_sabotage("ABRAS_SABOTAGE_GUI_STATE_ERROR") {
                    self.set_error(
                        "daemon state payload did not parse; live numbers did not update"
                            .to_string(),
                    );
                }
            }
        }
    }
}

/// A non-blocking control client. All socket I/O happens on a worker thread,
/// so the egui loop never blocks on a missing or slow daemon.
pub struct Client {
    tx: Sender<Value>,
    shared: Arc<Shared>,
    shutdown: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Client {
    /// Connect to `path` on a worker thread. Connection failure is reported
    /// through [`Client::error`]; it is not a panic and not a hang. The worker
    /// keeps retrying with bounded backoff, and reconnects by itself when a
    /// restarted daemon binds a fresh socket at the same path.
    pub fn connect(path: &Path) -> Self {
        #[cfg(unix)]
        {
            Self::connect_configured(path, BackoffPolicy::DEFAULT, false)
        }
        #[cfg(not(unix))]
        {
            Self::connect_configured(path, false)
        }
    }

    /// Connect with an explicit backoff policy (tests shrink the delays) and
    /// an optional autostart. `autostart` is a no-op on non-Unix hosts, where
    /// there is no daemon to start.
    #[cfg(unix)]
    pub(crate) fn connect_configured(path: &Path, policy: BackoffPolicy, autostart: bool) -> Self {
        let shared = Arc::new(Shared::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let thread = {
            let worker_shared = shared.clone();
            let error_slot = shared.clone();
            let shutdown = shutdown.clone();
            let path = path.to_path_buf();
            thread::Builder::new()
                .name("abras-ipc-client".to_string())
                .spawn(move || run_client(&path, rx, worker_shared, shutdown, policy, autostart))
                .map_err(|error| {
                    // No worker exists to retry or report: without this the
                    // client would look merely disconnected and the reason
                    // would be dropped on the floor.
                    error_slot.set_error(format!("IPC worker thread failed to start: {error}"));
                })
                .ok()
        };
        Self {
            tx,
            shared,
            shutdown,
            thread,
        }
    }

    #[cfg(not(unix))]
    fn connect_configured(path: &Path, autostart: bool) -> Self {
        let shared = Arc::new(Shared::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let thread = {
            let worker_shared = shared.clone();
            let error_slot = shared.clone();
            let shutdown = shutdown.clone();
            let path = path.to_path_buf();
            thread::Builder::new()
                .name("abras-ipc-client".to_string())
                .spawn(move || run_client(&path, rx, worker_shared, shutdown, autostart))
                .map_err(|error| {
                    error_slot.set_error(format!("IPC worker thread failed to start: {error}"));
                })
                .ok()
        };
        Self {
            tx,
            shared,
            shutdown,
            thread,
        }
    }

    /// Connect to the resolved socket (`--socket`, then [`SOCKET_ENV`], then the
    /// runtime-directory default). With no path the client stays disconnected
    /// and says why. Autostart follows `--autostart-daemon` and
    /// [`AUTOSTART_ENV`]; it is off unless one of them asks for it.
    pub fn connect_default() -> Self {
        match resolve_socket_path(std::env::args_os().skip(1), std::env::var_os(SOCKET_ENV)) {
            Some(path) => {
                #[cfg(unix)]
                {
                    let autostart = autostart_enabled(
                        std::env::args_os().skip(1),
                        std::env::var_os(AUTOSTART_ENV).as_deref(),
                    );
                    if autostart {
                        Self::connect_configured(&path, BackoffPolicy::DEFAULT, true)
                    } else {
                        Self::connect(&path)
                    }
                }
                #[cfg(not(unix))]
                {
                    Self::connect_configured(&path, false)
                }
            }
            None => {
                let shared = Arc::new(Shared::new());
                shared.set_error(
                    "no runtime dir for the control socket; set PIPEWIRE_RUNTIME_DIR, XDG_RUNTIME_DIR, ABRAS_DAEMON_SOCKET or pass --socket"
                        .to_string(),
                );
                let (tx, _rx) = mpsc::channel();
                Self {
                    tx,
                    shared,
                    shutdown: Arc::new(AtomicBool::new(true)),
                    thread: None,
                }
            }
        }
    }

    pub fn is_connected(&self) -> bool {
        self.shared.connected.load(Ordering::SeqCst)
    }

    /// Connection phase, retry attempt and pending backoff. Cheap to call
    /// every frame: it takes a short mutex and never touches the socket.
    pub fn connection_status(&self) -> ConnectionStatus {
        self.shared.connection_status()
    }

    pub fn error(&self) -> Option<String> {
        self.shared
            .error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// The last refused command (`ok:false`) with its typed name and reason.
    /// Telemetry pushes do not clear it; the next successful reply does.
    pub fn command_refusal(&self) -> Option<CommandRefusal> {
        self.shared
            .command_refusal
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// The last refused command as one display line (`name (code): reason`).
    /// Telemetry pushes do not clear it; the next successful reply does.
    pub fn command_error(&self) -> Option<String> {
        self.command_refusal().map(|refusal| refusal.to_string())
    }

    /// Latest telemetry snapshot, or `None` if the daemon has never answered.
    pub fn state(&self) -> Option<DaemonState> {
        self.shared
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Latest `list_sources` answer, or `None` before the daemon replied.
    pub fn sources(&self) -> Option<Sources> {
        self.shared
            .sources
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Latest applied room/head selection.
    pub fn active_chain(&self) -> Option<ActiveChain> {
        self.shared
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub fn request_state(&self) {
        self.send(state_request(self.next_id()));
    }

    pub fn list_sources(&self) {
        self.send(list_sources_request(self.next_id()));
    }

    pub fn set_room(&self, target: &str) {
        self.send(set_room_request(self.next_id(), target));
    }

    pub fn set_head(&self, target: &str) {
        self.send(set_head_request(self.next_id(), target));
    }

    pub fn set_output_gain_db(&self, db: f64) {
        self.send(set_output_gain_db_request(self.next_id(), db));
    }

    pub fn set_renderer(&self, renderer: &str) {
        self.send(set_renderer_request(self.next_id(), renderer));
    }

    pub fn set_ab_side(&self, side: AbSide) {
        self.send(set_ab_side_request(self.next_id(), side));
    }

    pub fn set_match_gain_db(&self, db: f64) {
        self.send(set_match_gain_db_request(self.next_id(), db));
    }

    pub fn set_pose(&self, pose: PoseState) {
        self.send(set_pose_request(self.next_id(), pose));
    }

    pub fn set_tracking(&self, enabled: bool, addr: &str, stale_ms: u64) {
        self.send(set_tracking_request(
            self.next_id(),
            enabled,
            addr,
            stale_ms,
        ));
    }

    /// Stage the four canceller knobs on the live daemon. An out-of-range
    /// document is refused here and never written: the daemon would answer
    /// with a parse error that names no control, while the caller can say
    /// exactly which knob is wrong before anything touches the wire.
    pub fn set_xtc(&self, spec: &LiveXtcSpec) -> Result<(), String> {
        spec.validate()?;
        self.send(set_xtc_request(self.next_id(), spec));
        Ok(())
    }

    /// The latched live-`set_xtc` refusal, if that is the control the daemon
    /// refused last. See [`live_xtc_refusal_line`].
    pub fn xtc_refusal_line(&self) -> Option<String> {
        live_xtc_refusal_line(self.command_refusal().as_ref())
    }

    pub fn subscribe(&self, hz: u32) {
        self.send(subscribe_request(self.next_id(), hz.clamp(1, MAX_PUSH_HZ)));
    }

    /// Protocol-complete, but the GUI keeps its one subscription for the HUD;
    /// no window owns the socket exclusively.
    #[allow(dead_code)]
    pub fn unsubscribe(&self) {
        self.send(unsubscribe_request(self.next_id()));
    }

    fn next_id(&self) -> u64 {
        self.shared.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Release the worker without waiting for it: the shutdown flag is set and
    /// the join handle is dropped (detached). Use on the egui thread when a
    /// client is replaced: the worker can be blocked in an untimed
    /// `UnixStream::connect`, and a join there would stall a frame for as long
    /// as the peer's listen backlog stays full. The worker sees the flag at its
    /// next poll and exits; `Drop` joins only when a handle is still present.
    pub fn detach(mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.thread.take();
    }

    /// Queue one request. A disconnected client drops it silently; the error
    /// field already says why, and there is no live number to fabricate.
    fn send(&self, value: Value) {
        if let (Some(id), Some(command)) = (
            value.get("id").and_then(Value::as_u64),
            value.get("cmd").and_then(Value::as_str),
        ) {
            self.shared.note_pending(id, command);
        }
        let _ = self.tx.send(value);
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The daemon refuses `set_pose` while its tracking flag is set
/// (`abras-pipewire/src/ipc.rs`), so the GUI mirrors exactly that flag — not
/// `source`, `connected`, or the smart-stale stage. `requested_on` covers the
/// interval between the toggle click and the daemon's snapshot.
pub fn tracking_owns_pose(snapshot: Option<&DaemonTracking>, requested_on: bool) -> bool {
    if gui_sabotage("ABRAS_SABOTAGE_GUI_TRACKING_GATE") {
        return false;
    }
    requested_on || snapshot.is_some_and(|tracking| tracking.enabled)
}

/// Whether the toggle may be clicked: a pump was bound at startup (a non-empty
/// endpoint) and the control socket is connected.
pub fn tracking_toggle_available(tracking: Option<&DaemonTracking>, connected: bool) -> bool {
    if gui_sabotage("ABRAS_SABOTAGE_GUI_TRACKING_PANEL") {
        return false;
    }
    connected && tracking.is_some_and(|tracking| !tracking.addr.is_empty())
}

/// One-line status for the live tracking panel.
pub fn tracking_summary(tracking: &DaemonTracking) -> String {
    if gui_sabotage("ABRAS_SABOTAGE_GUI_TRACKING_PANEL") {
        return String::new();
    }
    format!(
        "{} {} · stale window {} ms · {} accepted / {} rejected / {} io · {} changed / {} unchanged · \
         {} dropped / {} stale clears",
        tracking.source,
        if tracking.addr.is_empty() {
            "(not bound)"
        } else {
            tracking.addr.as_str()
        },
        tracking.stale_ms,
        tracking.accepted,
        tracking.rejected,
        tracking.io_errors,
        tracking.changed,
        tracking.unchanged,
        tracking.dropped_stale,
        tracking.stale_clears,
    )
}

/// Reconnect loop: connect, pump until the link drops, back off, repeat.
/// Runs on its own thread, so a daemon restart never blocks a GUI frame.
#[cfg(unix)]
fn run_client(
    path: &Path,
    rx: Receiver<Value>,
    shared: Arc<Shared>,
    shutdown: Arc<AtomicBool>,
    policy: BackoffPolicy,
    autostart: bool,
) {
    let mut backoff = Backoff::new(policy.initial, policy.max);
    // At most one autostart per outage: a missing binary must not be spawned
    // on every retry. A successful connection re-arms it.
    let mut spawned = false;
    loop {
        if shutdown.load(Ordering::SeqCst) {
            break;
        }
        match UnixStream::connect(path) {
            Ok(stream) => {
                shared.clear_error();
                shared.mark_connected();
                backoff.reset();
                spawned = false;
                serve_control(stream, &rx, &shared, &shutdown);
                if shutdown.load(Ordering::SeqCst) {
                    break;
                }
                // The session ended without a shutdown request: the daemon
                // closed the socket or a write failed. Fall through to the
                // bounded retry, which re-`connect`s the path and therefore
                // reaches a restarted daemon's newly bound socket file.
            }
            Err(error) => {
                shared.note_error(format!(
                    "cannot connect to control socket `{}`: {error}",
                    path.display()
                ));
                if autostart && !spawned {
                    spawned = true;
                    if let Err(error) = spawn_daemon(path) {
                        shared.note_error(format!("daemon autostart failed: {error}"));
                    }
                }
            }
        }
        let delay = backoff.next_delay();
        shared.mark_reconnecting(backoff.attempt(), delay.as_millis() as u64);
        if gui_sabotage("ABRAS_SABOTAGE_GUI_RECONNECT") {
            // Old one-shot behavior: give up on the first loss. The sabotage
            // leg's restart test must go red on it.
            return;
        }
        sleep_sliced(delay, &shutdown);
    }
    shared.mark_lost();
}

/// Sleep out a backoff without making shutdown wait for the whole delay.
#[cfg(unix)]
fn sleep_sliced(delay: Duration, shutdown: &AtomicBool) {
    let deadline = Instant::now() + delay;
    loop {
        if shutdown.load(Ordering::SeqCst) {
            return;
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return;
        }
        thread::sleep(left.min(Duration::from_millis(25)));
    }
}

/// Pump one control connection. Returns when the peer closes, a write fails,
/// or shutdown is requested; the caller owns the retry.
#[cfg(unix)]
fn serve_control(
    mut stream: UnixStream,
    rx: &Receiver<Value>,
    shared: &Shared,
    shutdown: &AtomicBool,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));

    let max_line = max_line_bytes();
    let mut pending: Vec<u8> = Vec::new();
    // True after an oversized line was dropped: bytes are skipped until the
    // newline that ends it, so its tail is not parsed as a line of its own.
    let mut discarding = false;
    // Bytes of `pending` already searched for a newline.
    let mut scanned = 0usize;
    let mut buf = [0u8; 1024];
    loop {
        if shutdown.load(Ordering::SeqCst) {
            break;
        }
        loop {
            match rx.try_recv() {
                Ok(value) => {
                    let mut line = value.to_string();
                    line.push('\n');
                    if stream.write_all(line.as_bytes()).is_err() {
                        shared.set_error("control socket write failed".to_string());
                        shared.mark_lost();
                        return;
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    shared.mark_lost();
                    return;
                }
            }
        }
        match stream.read(&mut buf) {
            Ok(0) => {
                shared.note_error("daemon closed the control socket".to_string());
                shared.mark_lost();
                return;
            }
            Ok(n) => {
                pending.extend_from_slice(&buf[..n]);
                loop {
                    // `scanned` is the prefix already known to hold no newline,
                    // so a peer that streams without one costs one pass over the
                    // new bytes, not a rescan of the whole buffer. The search is
                    // bound before the pattern so the body can drain `pending`.
                    let found = pending[scanned..].iter().position(|&byte| byte == b'\n');
                    let Some(relative) = found else {
                        break;
                    };
                    let position = scanned + relative;
                    if discarding {
                        pending.drain(..=position);
                        discarding = false;
                        scanned = 0;
                        continue;
                    }
                    if position > max_line {
                        pending.drain(..=position);
                        scanned = 0;
                        shared.note_error(
                            "daemon sent a protocol line over the size limit; dropped it"
                                .to_string(),
                        );
                        continue;
                    }
                    // Parse from the buffer, not a copy: a protocol line is
                    // ASCII, so `from_utf8_lossy` borrows instead of allocating.
                    let text = String::from_utf8_lossy(&pending[..position]);
                    shared.absorb(&text);
                    pending.drain(..=position);
                    scanned = 0;
                }
                scanned = pending.len();
                if pending.len() > max_line {
                    // No newline in what has arrived and the buffer is already
                    // over the cap: release the bytes and skip the rest of the
                    // line. The line cannot be a valid snapshot at this size.
                    pending.clear();
                    discarding = true;
                    scanned = 0;
                    shared.note_error(
                        "daemon sent a protocol line over the size limit; resynchronizing"
                            .to_string(),
                    );
                }
            }
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => {
                shared.note_error(format!("control socket read failed: {error}"));
                shared.mark_lost();
                return;
            }
        }
    }
    shared.mark_lost();
}

/// Non-Unix build: the daemon (`abras-pipewire`) is a Linux program and the
/// control socket is an `AF_UNIX` stream, so there is no client half to run on
/// this host. The connect attempt reports the socket as unreachable — which is
/// the truth — and the GUI's daemon panel shows a disconnected client rather
/// than failing to build or fabricating live numbers.
#[cfg(not(unix))]
fn run_client(
    path: &Path,
    _rx: Receiver<Value>,
    shared: Arc<Shared>,
    _shutdown: Arc<AtomicBool>,
    _autostart: bool,
) {
    shared.set_error(format!(
        "control socket `{}` is unavailable: this build targets a non-Unix host, where \
         the abras-pipewire daemon does not exist",
        path.display()
    ));
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::os::unix::net::UnixListener;
    use std::sync::atomic::AtomicU32;
    use std::time::{Duration, Instant};

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    struct TempSocket(PathBuf);

    impl TempSocket {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "abras-gui-ipc-{tag}-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_file(&path);
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempSocket {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn wait_for<T>(mut probe: impl FnMut() -> Option<T>, limit: Duration) -> Option<T> {
        let start = Instant::now();
        loop {
            if let Some(value) = probe() {
                return Some(value);
            }
            if start.elapsed() >= limit {
                return None;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn tracking_value() -> Value {
        json!({
            "enabled": true,
            "source": "opentrack",
            "addr": "127.0.0.1:4242",
            "stale_ms": 250,
            "accepted": 1204,
            "rejected": 3,
            "io_errors": 0,
            "changed": 233,
            "unchanged": 971,
            "dropped_stale": 0,
            "stale_clears": 1,
            "last_error": null
        })
    }

    /// The full v2 `state.tracking` object as `abras-pipewire`'s
    /// `tracking_value` emits it: the legacy twelve keys plus the nine-key
    /// smart-stale extension.
    fn tracking_v2_value() -> Value {
        json!({
            "enabled": true,
            "source": "opentrack",
            "addr": "127.0.0.1:4242",
            "stale_ms": 250,
            "stage": "hold",
            "confidence": 0.8125,
            "accepted": 1204,
            "rejected": 3,
            "io_errors": 0,
            "outliers": 5,
            "speed_rejected": 6,
            "low_confidence": 7,
            "changed": 233,
            "unchanged": 971,
            "dropped_stale": 0,
            "stale_clears": 1,
            "submit_errors": 2,
            "connected": true,
            "transport": "tcp",
            "ready": {
                "bound": true,
                "plus_renderer": true,
                "room": false,
                "rate_48k": true
            },
            "last_error": null
        })
    }

    fn full_state_value() -> Value {
        json!({
            "ab_side": "b",
            "match_gain_db": -6.5,
            "output_gain_db": -3.25,
            "pose": {
                "x_cm": 1.0,
                "y_cm": 2.0,
                "z_cm": 3.0,
                "yaw_deg": 12.0,
                "pitch_deg": -3.0,
                "roll_deg": 0.5
            },
            "tracking": tracking_value(),
            "blocks": 42,
            "input_frames": 43008,
            "output_frames": 43008,
            "overrun_frames": 1,
            "underrun_frames": 2,
            "format_errors": 0,
            "peak_l": 0.5,
            "peak_r": 0.25,
            "integrated_lufs": -18.5,
            "level_match_db": 3.25,
            "bypass_delay_samples": 48,
            "rendered_blocks": 40,
            "crossfade_samples": 240,
            "latency_samples": 48,
            "sample_rate": 48000,
            "quantum": 1024,
            "renderer": "plus",
            "profile": "studio",
            "nupola_active": true,
            "capture_state": "streaming",
            "playback_state": "streaming"
        })
    }

    fn full_state_line() -> String {
        json!({
            "v": 1,
            "event": "telemetry",
            "state": full_state_value(),
        })
        .to_string()
            + "\n"
    }

    fn ok_state_line(id: u64) -> String {
        json!({
            "v": 1,
            "id": id,
            "ok": true,
            "state": full_state_value(),
        })
        .to_string()
            + "\n"
    }

    #[test]
    fn request_builders_pin_the_versioned_wire_keys() {
        let value = state_request(3);
        assert_eq!(value["v"], 1);
        assert_eq!(value["id"], 3);
        assert_eq!(value["cmd"], "state");

        let value = set_ab_side_request(4, AbSide::B);
        assert_eq!(value["cmd"], "set_ab_side");
        assert_eq!(value["side"], "b");

        let value = set_match_gain_db_request(5, -6.5);
        assert_eq!(value["cmd"], "set_match_gain_db");
        assert_eq!(value["db"], -6.5);

        let value = set_pose_request(
            6,
            PoseState {
                yaw_deg: 12.0,
                ..PoseState::default()
            },
        );
        assert_eq!(value["cmd"], "set_pose");
        assert_eq!(value["yaw_deg"], 12.0);
        for key in ["x_cm", "y_cm", "z_cm", "pitch_deg", "roll_deg"] {
            assert_eq!(value[key], 0.0, "{key}");
        }

        assert_eq!(subscribe_request(7, 20)["hz"], 20);
        assert_eq!(unsubscribe_request(8)["cmd"], "unsubscribe");

        // Live control plane: the target and renderer are named keys, never
        // the correlation `id` (the daemon keys them separately).
        let value = set_output_gain_db_request(9, -6.0);
        assert_eq!(value["cmd"], "set_output_gain_db");
        assert_eq!(value["db"], -6.0);
        assert_eq!(value["id"], 9);
        assert_eq!(list_sources_request(10)["cmd"], "list_sources");
        let value = set_room_request(11, "anechoic");
        assert_eq!(value["cmd"], "set_room");
        assert_eq!(value["target"], "anechoic");
        assert_eq!(value["id"], 11);
        let value = set_head_request(12, "synthesized");
        assert_eq!(value["cmd"], "set_head");
        assert_eq!(value["target"], "synthesized");
        let value = set_renderer_request(13, "plus");
        assert_eq!(value["cmd"], "set_renderer");
        assert_eq!(value["renderer"], "plus");
    }

    /// Gap 1 (archive 4520a): the live replies keep the v1 `state` and add the
    /// `sources`/`active` payload; the client must parse both without treating
    /// the line as a broken state payload.
    #[test]
    fn a_live_reply_parses_sources_and_active_beside_the_state() {
        let shared = Shared::new();
        let line = json!({
            "v": 1,
            "id": 1,
            "ok": true,
            "state": full_state_value(),
            "sources": {
                "rooms": [{"id": "anechoic", "label": "Anechoic"}],
                "heads": [{"id": "synthesized", "kind": "synth"}],
            },
        })
        .to_string();
        shared.absorb(&line);
        assert_eq!(
            shared.error.lock().unwrap().clone(),
            None,
            "a live reply must not be a state error"
        );
        let sources = shared
            .sources
            .lock()
            .unwrap()
            .clone()
            .expect("sources parsed");
        assert_eq!(
            sources.rooms,
            vec![RoomEntry {
                id: "anechoic".into(),
                label: "Anechoic".into()
            }]
        );
        assert_eq!(
            sources.heads,
            vec![HeadEntry {
                id: "synthesized".into(),
                kind: "synth".into()
            }]
        );
        assert_eq!(
            shared
                .state
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .output_gain_db,
            -3.25,
            "the state beside a live payload must still parse"
        );

        let line = json!({
            "v": 1,
            "id": 2,
            "ok": true,
            "state": full_state_value(),
            "active": {"room": "anechoic", "generation": 3, "latency_samples": 512},
        })
        .to_string();
        shared.absorb(&line);
        let active = shared
            .active
            .lock()
            .unwrap()
            .clone()
            .expect("active parsed");
        assert_eq!(active.kind, "room");
        assert_eq!(active.id, "anechoic");
        assert_eq!(active.generation, 3);
        assert_eq!(active.latency_samples, 512);
        assert_eq!(shared.error.lock().unwrap().clone(), None);

        let line = json!({
            "v": 1,
            "id": 3,
            "ok": true,
            "state": full_state_value(),
            "active": {"head": "synthesized", "generation": 4, "latency_samples": 512},
        })
        .to_string();
        shared.absorb(&line);
        let active = shared.active.lock().unwrap().clone().unwrap();
        assert_eq!(active.kind, "head");
        assert_eq!(active.id, "synthesized");
    }

    #[test]
    fn a_tracking_block_is_optional_and_parses_verbatim() {
        let value = full_state_value();
        let state = DaemonState::from_json(&value).unwrap();
        assert_eq!(state.output_gain_db, -3.25);
        let mut older = value.clone();
        older.as_object_mut().unwrap().remove("output_gain_db");
        assert_eq!(
            DaemonState::from_json(&older).unwrap().output_gain_db,
            0.0,
            "a daemon built before the trim command must still parse (unity)"
        );
        let tracking = state
            .tracking
            .expect("the fixture carries a tracking block");
        assert!(tracking.enabled);
        assert_eq!(tracking.source, "opentrack");
        assert_eq!(tracking.addr, "127.0.0.1:4242");
        assert_eq!(tracking.stale_ms, 250);
        assert_eq!(tracking.accepted, 1204);
        assert_eq!(tracking.rejected, 3);
        assert_eq!(tracking.stale_clears, 1);
        assert_eq!(tracking.last_error, None);

        let mut absent = value.clone();
        absent.as_object_mut().unwrap().remove("tracking");
        assert_eq!(
            DaemonState::from_json(&absent).unwrap().tracking,
            None,
            "a daemon without the block is usable, not zero-filled"
        );

        let mut null = value.clone();
        null["tracking"] = Value::Null;
        assert_eq!(DaemonState::from_json(&null).unwrap().tracking, None);

        let mut bad = value.clone();
        bad["tracking"]["enabled"] = json!("yes");
        let state = DaemonState::from_json(&bad)
            .expect("a malformed tracking block must not take the render telemetry with it");
        assert_eq!(
            state.tracking, None,
            "the blast radius of a bad tracking block is the tracking rows"
        );
        assert_eq!(state.blocks, 42);
        assert_eq!(state.peak_l, 0.5);
        assert_eq!(state.sample_rate, 48_000);
    }

    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_TRACKING_V2=1` drops the v2 extension in
    /// the parser, so every assertion on an extension field must fail under it.
    #[test]
    fn a_v2_tracking_block_parses_the_full_extended_contract() {
        let tracking = DaemonTracking::from_json(&tracking_v2_value())
            .expect("the full v2 tracking block parses");
        assert!(tracking.enabled);
        assert_eq!(tracking.source, "opentrack");
        assert_eq!(tracking.addr, "127.0.0.1:4242");
        assert_eq!(tracking.stale_ms, 250);
        assert_eq!(tracking.accepted, 1204);
        assert_eq!(tracking.rejected, 3);
        assert_eq!(tracking.stale_clears, 1);
        assert_eq!(tracking.stage, "hold");
        assert_eq!(tracking.confidence, Some(0.8125));
        assert_eq!(tracking.outliers, 5);
        assert_eq!(tracking.speed_rejected, 6);
        assert_eq!(tracking.low_confidence, 7);
        assert_eq!(tracking.submit_errors, 2);
        assert!(tracking.connected);
        assert_eq!(tracking.transport.as_deref(), Some("tcp"));
        assert_eq!(
            tracking.ready,
            TrackingReady {
                bound: true,
                plus_renderer: true,
                room: false,
                rate_48k: true,
            }
        );
        assert_eq!(tracking.last_error, None);
    }

    #[test]
    fn a_legacy_tracking_block_parses_with_the_extension_defaulted() {
        let tracking =
            DaemonTracking::from_json(&tracking_value()).expect("the legacy block still parses");
        assert_eq!(tracking.stage, "none");
        assert_eq!(tracking.confidence, None);
        assert_eq!(tracking.outliers, 0);
        assert_eq!(tracking.speed_rejected, 0);
        assert_eq!(tracking.low_confidence, 0);
        assert_eq!(tracking.submit_errors, 0);
        assert!(!tracking.connected);
        assert_eq!(tracking.transport, None);
        assert_eq!(tracking.ready, TrackingReady::default());
        assert_eq!(tracking.stale_clears, 1);
    }

    #[test]
    fn the_v2_extension_is_strict_and_its_nullables_are_nullable() {
        let mut missing_ready = tracking_v2_value();
        missing_ready.as_object_mut().unwrap().remove("ready");
        assert_eq!(
            DaemonTracking::from_json(&missing_ready),
            None,
            "a v2 block without its ready object is malformed"
        );

        let mut bad_confidence = tracking_v2_value();
        bad_confidence["confidence"] = json!("high");
        assert_eq!(DaemonTracking::from_json(&bad_confidence), None);

        let mut bad_transport = tracking_v2_value();
        bad_transport["transport"] = json!(7);
        assert_eq!(DaemonTracking::from_json(&bad_transport), None);

        let mut nulled = tracking_v2_value();
        nulled["confidence"] = Value::Null;
        nulled["transport"] = Value::Null;
        let tracking = DaemonTracking::from_json(&nulled).expect("nullables accept null");
        assert_eq!(tracking.confidence, None);
        assert_eq!(tracking.transport, None);
        assert_eq!(tracking.stage, "hold");
    }

    #[test]
    fn set_tracking_builder_pins_the_daemon_keys() {
        let value = set_tracking_request(9, true, "127.0.0.1:4242", 250);
        assert_eq!(value["v"], 1);
        assert_eq!(value["id"], 9);
        assert_eq!(value["cmd"], "set_tracking");
        assert_eq!(value["enabled"], true);
        assert_eq!(value["addr"], "127.0.0.1:4242");
        assert_eq!(value["stale_ms"], 250);
    }

    /// The live `set_xtc` document is all four knobs under the daemon's own
    /// keys: a document, never a delta.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_XTC_FIELDS=1` drops `bass_hz`, so the
    /// final assertion goes red.
    #[test]
    fn set_xtc_builder_pins_the_four_knob_document() {
        let spec = LiveXtcSpec {
            span_deg: 22.5,
            dist_m: 0.85,
            reg_beta: 0.03,
            bass_hz: 120.0,
        };
        let value = set_xtc_request(9, &spec);
        assert_eq!(value["v"], 1);
        assert_eq!(value["id"], 9);
        assert_eq!(value["cmd"], "set_xtc");
        assert_eq!(value["span_deg"], 22.5);
        assert_eq!(value["dist_m"], 0.85);
        assert_eq!(value["reg_beta"], 0.03);
        assert_eq!(value["bass_hz"], 120.0);
    }

    /// The client mirrors the daemon's parse-time ranges, so a bad slider
    /// value is refused locally with the knob's name instead of costing a
    /// round trip that would name no control.
    #[test]
    fn a_live_xtc_outside_the_daemon_bounds_is_refused_before_the_wire() {
        let valid = LiveXtcSpec {
            span_deg: 20.0,
            dist_m: 0.9,
            reg_beta: 0.02,
            bass_hz: 120.0,
        };
        assert_eq!(valid.validate(), Ok(()));
        for (spec, name) in [
            (
                LiveXtcSpec {
                    span_deg: 0.5,
                    ..valid
                },
                "span_deg",
            ),
            (
                LiveXtcSpec {
                    span_deg: 60.5,
                    ..valid
                },
                "span_deg",
            ),
            (
                LiveXtcSpec {
                    dist_m: 0.1,
                    ..valid
                },
                "dist_m",
            ),
            (
                LiveXtcSpec {
                    dist_m: 4.5,
                    ..valid
                },
                "dist_m",
            ),
            (
                LiveXtcSpec {
                    reg_beta: -0.1,
                    ..valid
                },
                "reg_beta",
            ),
            (
                LiveXtcSpec {
                    bass_hz: -1.0,
                    ..valid
                },
                "bass_hz",
            ),
            (
                LiveXtcSpec {
                    span_deg: f64::NAN,
                    ..valid
                },
                "span_deg",
            ),
        ] {
            let error = spec.validate().expect_err("an out-of-range knob");
            assert!(error.contains(name), "{error} must name `{name}`");
        }
    }

    /// Only the control that was refused is named: a `set_room` refusal must
    /// not surface in the XTC panel as if the canceller had been rejected.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_XTC_REFUSAL=1` hides the line, so the
    /// second assertion goes red.
    #[test]
    fn a_refusal_for_another_control_is_not_drawn_in_the_xtc_panel() {
        let room = CommandRefusal {
            command: Some("set_room".to_string()),
            code: Some("unknown_room".to_string()),
            message: "no room with id `nope`".to_string(),
        };
        assert_eq!(live_xtc_refusal_line(Some(&room)), None);
        let xtc = CommandRefusal {
            command: Some("set_xtc".to_string()),
            code: None,
            message: "the XTC canceller was not armed at startup".to_string(),
        };
        assert_eq!(
            live_xtc_refusal_line(Some(&xtc)).as_deref(),
            Some("set_xtc refused: the XTC canceller was not armed at startup")
        );
    }

    /// The live `set_xtc` refusal keeps the daemon's typed code; the panel's
    /// line names the control, the code and the reason.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_XTC_REFUSAL=1` hides the line, so the
    /// `line` assertion goes red (the latched refusal object still stands).
    #[test]
    fn a_live_xtc_refusal_keeps_the_code_and_the_reason() {
        let socket = TempSocket::new("xtc-refusal");
        let listener = UnixListener::bind(socket.path()).unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let request: Value = serde_json::from_str(line.trim_end()).unwrap();
            assert_eq!(request["cmd"], "set_xtc");
            assert_eq!(request["id"], 1);
            assert_eq!(request["span_deg"], 20.0);
            assert_eq!(request["dist_m"], 0.9);
            assert_eq!(request["reg_beta"], 0.02);
            assert_eq!(request["bass_hz"], 120.0);
            stream
                .write_all(
                    b"{\"v\":1,\"id\":1,\"ok\":false,\
                      \"code\":\"latency_change_requires_reactivate\",\
                      \"error\":\"set_xtc: this change moves the XTC modeling delay \
                      from 48 to 64 samples\"}\n",
                )
                .unwrap();
        });

        let client = Client::connect(socket.path());
        assert!(
            wait_for(
                || client.is_connected().then_some(()),
                Duration::from_secs(2)
            )
            .is_some(),
            "client did not connect: {:?}",
            client.error()
        );
        let spec = LiveXtcSpec {
            span_deg: 20.0,
            dist_m: 0.9,
            reg_beta: 0.02,
            bass_hz: 120.0,
        };
        client.set_xtc(&spec).expect("an in-range document is sent");
        let refusal = wait_for(|| client.command_refusal(), Duration::from_secs(2))
            .expect("a refused set_xtc must reach the panel");
        assert_eq!(refusal.command.as_deref(), Some("set_xtc"), "{refusal:?}");
        assert_eq!(
            refusal.code.as_deref(),
            Some("latency_change_requires_reactivate"),
            "{refusal:?}"
        );
        let line = client
            .xtc_refusal_line()
            .expect("the panel must draw the live refusal");
        assert!(
            line.contains("set_xtc refused (latency_change_requires_reactivate)"),
            "{line}"
        );
        assert!(line.contains("modeling delay"), "{line}");
        server.join().unwrap();
    }

    #[test]
    fn socket_path_precedence_is_argument_then_env_then_runtime_dir() {
        let args = vec!["--socket".to_string(), "/tmp/abras-a.sock".to_string()];
        assert_eq!(
            resolve_socket_path(args, Some("/tmp/abras-b.sock".into())),
            Some(PathBuf::from("/tmp/abras-a.sock"))
        );
        let args = vec!["--socket=/tmp/abras-c.sock".to_string()];
        assert_eq!(
            resolve_socket_path(args, None),
            Some(PathBuf::from("/tmp/abras-c.sock"))
        );
        assert_eq!(
            resolve_socket_path(Vec::<String>::new(), Some("/tmp/abras-b.sock".into())),
            Some(PathBuf::from("/tmp/abras-b.sock"))
        );
        // `--socket` without a value falls through to the environment.
        let args = vec!["--socket".to_string()];
        assert_eq!(
            resolve_socket_path(args, Some("/tmp/abras-b.sock".into())),
            Some(PathBuf::from("/tmp/abras-b.sock"))
        );
        // An empty `--socket=` states no path and must not shadow the env.
        let args = vec!["--socket=".to_string()];
        assert_eq!(
            resolve_socket_path(args, Some("/tmp/abras-b.sock".into())),
            Some(PathBuf::from("/tmp/abras-b.sock"))
        );
        // A following flag is not a socket path.
        let args = vec!["--socket".to_string(), "--verbose".to_string()];
        assert_eq!(
            resolve_socket_path(args, Some("/tmp/abras-b.sock".into())),
            Some(PathBuf::from("/tmp/abras-b.sock"))
        );
        // A socket path is a filesystem path: non-Unicode bytes are legal and
        // must not panic the way `std::env::args()` would.
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let raw = std::ffi::OsString::from_vec(b"/tmp/abras-\xff.sock".to_vec());
            assert_eq!(
                resolve_socket_path(
                    vec![std::ffi::OsString::from("--socket"), raw.clone()],
                    None
                ),
                Some(PathBuf::from(raw))
            );
            // The joined spelling keeps the path's bytes too: `--socket=<path>`
            // must not be silently ignored just because the path is not Unicode.
            let joined = b"--socket=/tmp/abras-\xff.sock".to_vec();
            let expected = std::ffi::OsString::from_vec(b"/tmp/abras-\xff.sock".to_vec());
            assert_eq!(
                resolve_socket_path(vec![std::ffi::OsString::from_vec(joined)], None),
                Some(PathBuf::from(expected.clone()))
            );
            // And the environment override is an OsString as well.
            assert_eq!(
                resolve_socket_path(Vec::<String>::new(), Some(expected.clone())),
                Some(PathBuf::from(expected))
            );
        }
    }

    #[test]
    fn a_refused_command_is_latched_until_the_next_successful_reply() {
        let socket = TempSocket::new("refusal");
        let listener = UnixListener::bind(socket.path()).unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let first: Value = serde_json::from_str(line.trim_end()).unwrap();
            assert_eq!(first["cmd"], "set_pose");
            stream
                .write_all(
                    b"{\"v\":1,\"id\":1,\"ok\":false,\"error\":\"tracking is enabled; the pose is driven by OpenTrack\"}\n",
                )
                .unwrap();
            line.clear();
            reader.read_line(&mut line).unwrap();
            stream.write_all(ok_state_line(2).as_bytes()).unwrap();
        });

        let client = Client::connect(socket.path());
        assert!(
            wait_for(
                || client.is_connected().then_some(()),
                Duration::from_secs(2)
            )
            .is_some(),
            "client did not connect: {:?}",
            client.error()
        );
        client.set_pose(PoseState::default());
        let error = wait_for(|| client.command_error(), Duration::from_secs(2))
            .expect("a refused command must stay readable past the telemetry rate");
        assert!(error.contains("tracking is enabled"), "{error}");
        client.set_pose(PoseState::default());
        assert!(
            wait_for(
                || client.command_error().is_none().then_some(()),
                Duration::from_secs(2)
            )
            .is_some(),
            "the next successful reply must clear the refusal"
        );
        server.join().unwrap();
    }

    /// The chrome must be able to name the refused control and the daemon's
    /// typed code, not just show the raw sentence. The command name is
    /// recovered from the request id; the code comes from the wire's `code`
    /// field.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_TRACKING_ERROR=1` drops the refused
    /// command's error, so the wait times out and this test goes red.
    #[test]
    fn a_coded_refusal_keeps_the_command_name_and_code() {
        let socket = TempSocket::new("coded-refusal");
        let listener = UnixListener::bind(socket.path()).unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let request: Value = serde_json::from_str(line.trim_end()).unwrap();
            assert_eq!(request["cmd"], "set_room");
            assert_eq!(request["id"], 1);
            stream
                .write_all(
                    b"{\"v\":1,\"id\":1,\"ok\":false,\"code\":\"unknown_room\",\
                      \"error\":\"no room with id `nope`\"}\n",
                )
                .unwrap();
        });

        let client = Client::connect(socket.path());
        assert!(
            wait_for(
                || client.is_connected().then_some(()),
                Duration::from_secs(2)
            )
            .is_some(),
            "client did not connect: {:?}",
            client.error()
        );
        client.set_room("nope");
        let refusal = wait_for(|| client.command_refusal(), Duration::from_secs(2))
            .expect("a coded refusal must reach the chrome");
        assert_eq!(refusal.command.as_deref(), Some("set_room"), "{refusal:?}");
        assert_eq!(refusal.code.as_deref(), Some("unknown_room"), "{refusal:?}");
        assert_eq!(refusal.message, "no room with id `nope`");
        let line = refusal.to_string();
        assert!(line.contains("set_room refused (unknown_room)"), "{line}");
        assert!(line.contains("no room with id"), "{line}");
        server.join().unwrap();
    }

    /// A peer that streams bytes without a newline must not grow the client's
    /// line buffer without bound: the oversized line is dropped, the diagnostic
    /// names it, and the next well-formed snapshot still lands.
    #[test]
    fn an_oversized_line_is_dropped_and_the_stream_resynchronizes() {
        let socket = TempSocket::new("oversized-line");
        let listener = UnixListener::bind(socket.path()).unwrap();
        let (release, released) = mpsc::channel::<()>();
        let (done, finished) = mpsc::channel::<()>();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            // 2 MiB with no terminator: twice the client's line cap.
            let chunk = vec![b'x'; 64 * 1024];
            for _ in 0..32 {
                stream.write_all(&chunk).unwrap();
            }
            stream.write_all(b"\n").unwrap();
            // Hold the valid line until the client has reported the drop, so
            // the test does not race the diagnostic it is asserting on.
            let _ = released.recv_timeout(Duration::from_secs(10));
            stream.write_all(full_state_line().as_bytes()).unwrap();
            // Keep the link open until the test has read the snapshot: closing
            // here would race the error assertion with "daemon closed".
            let _ = finished.recv_timeout(Duration::from_secs(10));
        });

        let client = Client::connect(socket.path());
        assert!(
            wait_for(
                || client.is_connected().then_some(()),
                Duration::from_secs(2)
            )
            .is_some(),
            "client did not connect: {:?}",
            client.error()
        );
        wait_for(
            || {
                client
                    .error()
                    .filter(|error| error.contains("over the size limit"))
            },
            Duration::from_secs(3),
        )
        .expect("an oversized line must be reported, not buffered without bound");

        release.send(()).unwrap();
        let state = wait_for(|| client.state(), Duration::from_secs(2))
            .expect("the stream must resynchronize and deliver the next snapshot");
        assert_eq!(state.blocks, 42, "the snapshot after the drop must be real");
        assert_eq!(
            client.error(),
            None,
            "the next good snapshot clears the diagnostic"
        );
        done.send(()).unwrap();
        server.join().unwrap();
    }

    #[test]
    fn a_state_payload_that_does_not_parse_is_reported_not_silently_dropped() {
        let shared = Shared::new();
        let error = || {
            shared
                .error
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        };
        let snapshot = || {
            shared
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        };

        // A line that carries no usable state is named, not ignored, and no
        // partial snapshot is invented from it.
        shared.absorb(r#"{"v":1,"event":"telemetry","state":{"blocks":1}}"#);
        assert!(
            error()
                .expect("an unparseable state must be reported while still connected")
                .contains("did not parse"),
            "the diagnostic must say the payload failed"
        );
        assert_eq!(snapshot(), None);

        // A malformed tracking block degrades the tracking rows only: the
        // render numbers in the same push still land, and clear the message.
        let mut telemetry = json!({"v": 1, "event": "telemetry", "state": full_state_value()});
        telemetry["state"]["tracking"]["enabled"] = json!("yes");
        shared.absorb(&telemetry.to_string());
        assert_eq!(error(), None, "a usable snapshot clears the diagnostic");
        let state = snapshot().expect("the render telemetry is still usable");
        assert_eq!(state.blocks, 42);
        assert_eq!(state.tracking, None);

        // The reply path carries a state too: `ok:true` without a usable state
        // is a protocol break, not a successful command.
        shared.absorb(r#"{"v":1,"id":3,"ok":true}"#);
        assert!(
            error()
                .expect("an ok reply with no state must be reported")
                .contains("did not parse")
        );
        shared.absorb(full_state_line().trim_end());
        assert_eq!(error(), None);
        assert_eq!(snapshot().unwrap().blocks, 42);
    }

    #[test]
    fn tracking_gate_truth_table() {
        let disabled = DaemonTracking {
            enabled: false,
            ..DaemonTracking::default()
        };
        let enabled = DaemonTracking {
            enabled: true,
            ..DaemonTracking::default()
        };
        assert!(!tracking_owns_pose(None, false));
        assert!(!tracking_owns_pose(Some(&disabled), false));
        assert!(tracking_owns_pose(Some(&enabled), false));
        assert!(
            tracking_owns_pose(None, true),
            "an enable request gates until the daemon's snapshot arrives"
        );
        assert!(tracking_owns_pose(Some(&disabled), true));
        assert!(
            tracking_owns_pose(Some(&enabled), false),
            "the daemon keeps refusing even when the link is down"
        );
    }

    #[test]
    fn tracking_toggle_availability_and_summary() {
        let bound = DaemonTracking {
            enabled: true,
            source: "opentrack".to_string(),
            addr: "127.0.0.1:4242".to_string(),
            stale_ms: 250,
            accepted: 1204,
            rejected: 3,
            io_errors: 1,
            changed: 233,
            unchanged: 971,
            dropped_stale: 2,
            stale_clears: 4,
            last_error: None,
            ..DaemonTracking::default()
        };
        assert!(tracking_toggle_available(Some(&bound), true));
        assert!(!tracking_toggle_available(Some(&bound), false));
        assert!(!tracking_toggle_available(None, true));
        assert!(
            !tracking_toggle_available(Some(&DaemonTracking::default()), true),
            "an unbound daemon needs a restart, not a toggle"
        );
        let summary = tracking_summary(&bound);
        assert!(summary.contains("127.0.0.1:4242"), "{summary}");
        assert!(summary.contains("250 ms"), "{summary}");
        assert!(summary.contains("1204 accepted"), "{summary}");
        assert!(summary.contains("4 stale clears"), "{summary}");
    }

    #[test]
    fn a_full_telemetry_state_parses_and_a_partial_one_does_not() {
        let line = full_state_line();
        let value: Value = serde_json::from_str(line.trim_end()).unwrap();
        let state = DaemonState::from_json(&value["state"]).unwrap();
        assert_eq!(state.ab_side, AbSide::B);
        assert_eq!(state.match_gain_db, -6.5);
        assert_eq!(state.pose.yaw_deg, 12.0);
        assert_eq!(state.blocks, 42);
        assert_eq!(state.peak_l, 0.5);
        assert_eq!(state.integrated_lufs, Some(-18.5));
        assert_eq!(state.level_match_db, Some(3.25));
        assert_eq!(state.bypass_delay_samples, 48);
        assert_eq!(state.rendered_blocks, 40);
        assert_eq!(state.crossfade_samples, 240);
        assert!(state.nupola_active);

        let mut partial = value["state"].clone();
        partial.as_object_mut().unwrap().remove("blocks");
        assert_eq!(DaemonState::from_json(&partial), None);
        let mut bad_side = value["state"].clone();
        bad_side["ab_side"] = json!("c");
        assert_eq!(DaemonState::from_json(&bad_side), None);
        let mut no_lufs = value["state"].clone();
        no_lufs["integrated_lufs"] = Value::Null;
        assert_eq!(
            DaemonState::from_json(&no_lufs).unwrap().integrated_lufs,
            None
        );
        let mut no_match = value["state"].clone();
        no_match["level_match_db"] = Value::Null;
        assert_eq!(
            DaemonState::from_json(&no_match).unwrap().level_match_db,
            None,
            "a daemon that has not measured the match sends null, not 0 dB"
        );
        let mut no_delay = value["state"].clone();
        no_delay
            .as_object_mut()
            .unwrap()
            .remove("bypass_delay_samples");
        assert_eq!(
            DaemonState::from_json(&no_delay),
            None,
            "a missing bypass delay is not defaulted to zero"
        );
        let mut no_crossfade = value["state"].clone();
        no_crossfade
            .as_object_mut()
            .unwrap()
            .remove("crossfade_samples");
        assert_eq!(
            DaemonState::from_json(&no_crossfade),
            None,
            "a missing crossfade length is not defaulted away"
        );
    }

    #[test]
    fn a_missing_daemon_is_reported_without_panicking() {
        let socket = TempSocket::new("missing");
        let client = Client::connect(socket.path());
        let error = wait_for(|| client.error(), Duration::from_secs(2))
            .expect("a missing daemon must produce an error");
        assert!(error.contains("cannot connect"), "{error}");
        assert!(!client.is_connected());
        assert_eq!(client.state(), None, "no state without a daemon");
        // Dropping a never-connected client must not hang or panic.
        drop(client);
    }

    #[test]
    fn client_round_trips_with_a_mock_server_and_absorbs_telemetry() {
        let socket = TempSocket::new("roundtrip");
        let listener = UnixListener::bind(socket.path()).unwrap();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let value: Value = serde_json::from_str(line.trim_end()).unwrap();
            assert_eq!(value["v"], 1);
            assert_eq!(value["cmd"], "state");
            let mut stream = stream;
            stream.write_all(full_state_line().as_bytes()).unwrap();
        });

        let client = Client::connect(socket.path());
        assert!(
            wait_for(
                || client.is_connected().then_some(()),
                Duration::from_secs(2)
            )
            .is_some(),
            "client did not connect: {:?}",
            client.error()
        );
        client.request_state();
        let state = wait_for(|| client.state(), Duration::from_secs(2)).expect("telemetry");
        assert_eq!(state.blocks, 42);
        assert_eq!(state.integrated_lufs, Some(-18.5));
        server.join().unwrap();
    }

    #[test]
    fn a_foreign_protocol_version_becomes_an_error_not_a_state() {
        let socket = TempSocket::new("version");
        let listener = UnixListener::bind(socket.path()).unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            stream
                .write_all(b"{\"v\":2,\"event\":\"telemetry\",\"state\":{}}\n")
                .unwrap();
        });

        let client = Client::connect(socket.path());
        client.request_state();
        let error = wait_for(|| client.error(), Duration::from_secs(2)).expect("version error");
        assert!(error.contains("protocol version 2"), "{error}");
        assert!(error.contains("speaks 1"), "{error}");
        assert_eq!(client.state(), None);
        server.join().unwrap();
    }

    /// The reconnect delay doubles to the cap and resets once the link is
    /// back: the measured production sequence, pinned.
    #[test]
    fn reconnect_backoff_doubles_to_a_cap_and_resets_after_success() {
        let mut backoff = Backoff::new(Duration::from_millis(100), Duration::from_millis(2_000));
        let sequence: Vec<u64> = (0..8)
            .map(|_| backoff.next_delay().as_millis() as u64)
            .collect();
        assert_eq!(
            sequence,
            vec![100, 200, 400, 800, 1600, 2000, 2000, 2000],
            "the delay must double from the initial value and stop at the cap"
        );
        assert_eq!(backoff.attempt(), 8);

        backoff.reset();
        assert_eq!(backoff.attempt(), 0);
        assert_eq!(
            backoff.next_delay(),
            Duration::from_millis(100),
            "a successful connection must restart the sequence at the initial delay"
        );
    }

    /// The GUI chrome's only reconnect text: connected is silent, the first
    /// wait is "connecting", and a retry names the attempt and the measured
    /// backoff it is waiting out.
    #[test]
    fn connection_status_lines_name_the_attempt_and_delay() {
        assert_eq!(ConnectionStatus::connected().status_line(), None);
        assert_eq!(
            ConnectionStatus::reconnecting(0, 0).status_line(),
            None,
            "no failed attempt yet (or no worker): nothing measured to report"
        );
        let retrying = ConnectionStatus::reconnecting(3, 400)
            .status_line()
            .unwrap();
        assert!(retrying.contains("attempt 3"), "{retrying}");
        assert!(retrying.contains("400 ms"), "{retrying}");
        assert!(!retrying.contains("connected —"), "{retrying}");
    }

    /// Autostart is off unless explicitly asked for, by flag or environment.
    #[test]
    fn daemon_autostart_is_off_unless_explicitly_requested() {
        let none: Option<&std::ffi::OsStr> = None;
        assert!(!autostart_enabled(
            std::iter::empty::<std::ffi::OsString>(),
            none
        ));
        for disabled in ["", "0", "false", "TRUE"] {
            assert!(
                !autostart_enabled(
                    std::iter::empty::<std::ffi::OsString>(),
                    Some(std::ffi::OsStr::new(disabled))
                ),
                "{disabled:?} must not enable autostart"
            );
        }
        assert!(autostart_enabled(
            std::iter::empty::<std::ffi::OsString>(),
            Some(std::ffi::OsStr::new("1"))
        ));
        assert!(autostart_enabled(
            vec![std::ffi::OsString::from("--autostart-daemon")],
            none
        ));
    }

    /// The daemon dies and restarts at the same path; the client must follow
    /// the path, re-reach the new listener, and carry new commands and
    /// telemetry. The two listeners are distinct: the first is dropped and the
    /// socket path unlinked before the second binds. (The filesystem may
    /// recycle the inode number, so the accept on the new listener — not an
    /// inode comparison — is the proof the recreated socket was reached.)
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_RECONNECT=1` restores the old one-shot
    /// behavior, so the restarted daemon is never accepted and this test fails
    /// on its reconnect deadline.
    #[test]
    fn client_reconnects_after_the_daemon_restarts_on_the_same_path() {
        let socket = TempSocket::new("reconnect");
        let first = UnixListener::bind(socket.path()).unwrap();
        let (accepted, accepted_rx) = mpsc::channel::<()>();
        let (die, die_rx) = mpsc::channel::<()>();
        let first_server = thread::spawn(move || {
            let (_stream, _) = first.accept().unwrap();
            accepted.send(()).unwrap();
            let _ = die_rx.recv_timeout(Duration::from_secs(10));
            // `_stream` drops here: the daemon's half of the link closes.
        });

        let client = Client::connect_configured(
            socket.path(),
            BackoffPolicy {
                initial: Duration::from_millis(10),
                max: Duration::from_millis(80),
            },
            false,
        );
        accepted_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("the first daemon never accepted the client");
        assert!(
            wait_for(
                || client.is_connected().then_some(()),
                Duration::from_secs(2)
            )
            .is_some(),
            "client did not connect: {:?}",
            client.error()
        );
        die.send(()).unwrap();
        first_server.join().unwrap();
        assert!(
            wait_for(
                || (client.connection_status().phase == ConnectionPhase::Reconnecting)
                    .then_some(()),
                Duration::from_secs(2)
            )
            .is_some(),
            "a lost daemon must enter the retry state, got {:?}",
            client.connection_status()
        );

        // A restart unlinks the stale socket and binds a new listener at the
        // same path. The client must follow the path, not the old file.
        std::fs::remove_file(socket.path()).unwrap();
        let second = UnixListener::bind(socket.path()).unwrap();
        second.set_nonblocking(true).unwrap();

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut stream = loop {
            match second.accept() {
                Ok((stream, _)) => break stream,
                Err(error) if error.kind() == ErrorKind::WouldBlock => {
                    assert!(
                        Instant::now() < deadline,
                        "client did not reconnect to the restarted daemon; status {:?}, error {:?}",
                        client.connection_status(),
                        client.error()
                    );
                    thread::sleep(Duration::from_millis(10));
                }
                Err(error) => panic!("accept on the restarted daemon failed: {error}"),
            }
        };
        stream.set_nonblocking(false).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();

        assert!(
            wait_for(
                || client.is_connected().then_some(()),
                Duration::from_secs(2)
            )
            .is_some(),
            "the new socket accepted but the client did not mark itself connected"
        );
        let status = client.connection_status();
        assert_eq!(status.phase, ConnectionPhase::Connected);
        assert_eq!(
            status.attempt, 0,
            "a successful reconnect must reset the backoff counter"
        );
        assert_eq!(status.status_line(), None);

        // New commands travel on the new connection; telemetry comes back.
        client.request_state();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .expect("the restarted daemon must receive a command over the new link");
        let value: Value = serde_json::from_str(line.trim_end()).unwrap();
        assert_eq!(
            value["cmd"], "state",
            "the reconnected link must carry new commands"
        );
        stream.write_all(full_state_line().as_bytes()).unwrap();
        let state = wait_for(|| client.state(), Duration::from_secs(2))
            .expect("telemetry must flow again after reconnect");
        assert_eq!(state.blocks, 42);
    }

    /// The pure pin for every `gui_sabotage` consumer: only the exact strings
    /// `1` and `true` enable a switch; unset, empty, `0`, `false`, padded or
    /// other values keep the real path, so an all-zero sabotage matrix cannot
    /// perturb a GUI live path.
    #[test]
    fn gui_sabotage_requires_an_explicit_affirmative() {
        for disabled in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
            Some("TRUE"),
            Some("2"),
        ] {
            assert!(
                !sabotage_flag_enabled(disabled),
                "{disabled:?} must not enable a switch"
            );
        }
        for enabled in [Some("1"), Some("true")] {
            assert!(
                sabotage_flag_enabled(enabled),
                "{enabled:?} must enable a switch"
            );
        }
    }
}
