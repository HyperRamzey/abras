//! Safe, host-agnostic core shared by the ABRAS relay VST3 and CLAP shells.
//!
//! The crate owns everything a plugin shell must not reimplement:
//!
//! - one relay **session** over the `abras-relay-protocol` v2 wire: the
//!   `relay_hello` negotiation, `pcm_open`, the `ABR1` audio frames, the
//!   `relay_stats`/`meter` event subscriptions and the room/head selector;
//! - an allocation-free, lock-free **process path** (`ShellCore::process`) that
//!   feeds the worker through a preallocated SPSC ring and emits the host's dry
//!   mix delayed by the daemon's reported `pdc_frames`;
//! - the **parameter model** (room, head, meter, bypass) the shells map onto
//!   their host's parameter API;
//! - **state** serialization (`abras-relay-state/1`) for the host's save/load;
//! - the **status/latency/stats publication** the editor and the host read;
//! - the **reconnect/pass-through state machine**: a lost daemon never blocks
//!   the audio thread and never turns into a retry storm.
//!
//! # Host contract
//!
//! The shells call, in order:
//!
//! 1. `ShellCore::new(config)` from the plugin constructor — no I/O, no thread.
//! 2. `ShellCore::open_session(rate, max_block)` from `activate` /
//!    `setupProcessing`. This is the only blocking call (bounded by
//!    `ShellConfig::open_timeout`) and the only place the reported latency may
//!    change.
//! 3. `ShellCore::process(...)` from the audio callback.
//! 4. `ShellCore::set_param(...)` from the host's parameter thread (atomics).
//! 5. `ShellCore::state_json()` / `ShellCore::restore(...)` around save/load,
//!    off the audio thread.
//! 6. `ShellCore::close_session()` from `deactivate` / `setActive(false)`.
//!
//! # What `process` emits
//!
//! The v2 PCM plane is client-to-daemon: the shell sends the host's stereo mix
//! to the daemon, and the daemon renders it to its own output device. The
//! plugin's output is therefore the dry mix, delayed by the daemon's reported
//! `pdc_frames` so the host's monitoring path lands in time with the daemon's
//! render. With no session open the reported latency is 0 and the dry path is
//! direct; when a session engages the delay, the change is crossfaded over
//! 5 ms. Nothing here allocates, locks, or calls into the OS on that path.
//!
//! # Panic containment
//!
//! Every public entry point is written not to panic. The audio-thread entry
//! points additionally route through `catch_unwind` and fall back to a direct
//! dry copy, so a defect in this crate cannot unwind across the host ABI. The
//! shells still wrap their own exported C entry points: that is their job, not
//! this crate's.

#![forbid(unsafe_code)]

mod delay;
mod params;
mod ring;
mod state;
mod worker;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use abras_relay_protocol::ppm::PPM_FLOOR_DB;
use abras_relay_protocol::wire::{ErrorCode, MeterPayload, RelayStats, Sources};
use abras_relay_protocol::{RELAY_IDLE_TIMEOUT, queue_frames};

use delay::PdcDelay;
pub use params::{METER_HZ, ParamDesc, ParamId, ParamKind};
use params::{ParamState, Selection};
use ring::AudioRing;
use worker::{Control, OpenFailure, OpenReply, Pcm};

pub use state::{PersistedState, StateError};

/// Upper bound the PDC delay line is sized for, beyond the pre-roll. The
/// daemon's algorithmic latency is a renderer figure (hundreds of samples);
/// 16,384 frames is 341 ms at 48 kHz, far past any real chain.
const MAX_ALGORITHM_LATENCY: u32 = 16_384;

/// Crossfade applied when the reported latency engages mid-activation.
const LATENCY_RAMP_MS: u32 = 5;

/// Connection state a shell publishes to its host/editor.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Disconnected = 0,
    Connecting = 1,
    Live = 2,
    /// Another instance owns the daemon's single relay session.
    Busy = 3,
    /// A named refusal such as `rate_unsupported`.
    Error = 4,
}

impl Status {
    #[must_use]
    pub fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Connecting,
            2 => Self::Live,
            3 => Self::Busy,
            4 => Self::Error,
            _ => Self::Disconnected,
        }
    }

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Disconnected => "disconnected",
            Self::Connecting => "connecting",
            Self::Live => "live",
            Self::Busy => "busy",
            Self::Error => "error",
        }
    }

    #[must_use]
    pub fn is_live(self) -> bool {
        self == Self::Live
    }
}

/// The result of `open_session`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionReport {
    pub status: Status,
    pub rate: u32,
    /// The daemon's `pdc_frames`; frozen for the activation. 0 when no
    /// session opened.
    pub latency_frames: u32,
    pub pre_roll_frames: u32,
    pub queue_frames: u32,
    pub quantum: u32,
    pub session_id: u64,
    pub message: Option<String>,
}

impl SessionReport {
    fn disconnected(rate: u32, status: Status, message: impl Into<String>) -> Self {
        Self {
            status,
            rate,
            latency_frames: 0,
            pre_roll_frames: 0,
            queue_frames: 0,
            quantum: 0,
            session_id: 0,
            message: Some(message.into()),
        }
    }
}

/// What one `process` call did. Cheap, `Copy`, and useful to the shells' debug
/// overlays and to the tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessReport {
    pub frames: usize,
    /// Frames queued for the daemon (0 while bypassed or disconnected).
    pub pushed: usize,
    /// Cumulative frames dropped because the ring was full.
    pub dropped_total: u64,
    pub bypassed: bool,
    /// True when the guarded path caught a panic and emitted dry audio.
    pub panicked: bool,
}

/// The parameters restored from a host state blob, with fallbacks named.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestoreReport {
    pub room: Option<String>,
    pub head: Option<String>,
    pub meter: bool,
    pub bypass: bool,
    pub notes: Vec<String>,
}

/// How the core reaches the daemon and how patient the worker is.
#[derive(Clone, Debug)]
pub struct ShellConfig {
    /// Control socket (`abras-pipewire.sock`, or the Windows pipe).
    pub control_path: PathBuf,
    /// PCM socket (`abras-pipewire.pcm.sock`); derived from `control_path` by
    /// [`ShellConfig::local`].
    pub pcm_path: PathBuf,
    /// Total deadline for the synchronous handshake in `open_session`.
    pub open_timeout: Duration,
    /// Timeout for one off-realtime request or write.
    pub io_timeout: Duration,
    /// First reconnect delay after a lost session.
    pub retry_initial: Duration,
    /// Reconnect delay ceiling.
    pub retry_max: Duration,
    /// Delay between `pcm_open` attempts while another instance is live.
    pub busy_retry: Duration,
    /// Keepalive interval when no audio is flowing.
    pub keepalive: Duration,
    /// Block size used when the host passes 0 (unknown) to `open_session`.
    pub max_block_frames: u32,
}

impl Default for ShellConfig {
    fn default() -> Self {
        Self {
            control_path: PathBuf::new(),
            pcm_path: PathBuf::new(),
            open_timeout: Duration::from_millis(500),
            io_timeout: Duration::from_millis(100),
            retry_initial: Duration::from_millis(250),
            retry_max: Duration::from_secs(2),
            busy_retry: Duration::from_secs(2),
            keepalive: abras_relay_protocol::KEEPALIVE_INTERVAL,
            max_block_frames: 4096,
        }
    }
}

impl ShellConfig {
    /// A configuration for one control socket; the PCM name is its sibling by
    /// the daemon's own rule (`abras-pipewire.sock` -> `abras-pipewire.pcm.sock`,
    /// anything else gets `.pcm` appended).
    #[must_use]
    pub fn local(control_path: impl Into<PathBuf>) -> Self {
        let control_path = control_path.into();
        let pcm_path = pcm_socket_path(&control_path);
        Self {
            control_path,
            pcm_path,
            ..Self::default()
        }
    }

    /// Resolve the daemon's default control socket: `ABRAS_DAEMON_SOCKET`,
    /// then `$PIPEWIRE_RUNTIME_DIR`, then `$XDG_RUNTIME_DIR`. No I/O.
    #[must_use]
    pub fn from_env() -> Self {
        let control_path = std::env::var_os("ABRAS_DAEMON_SOCKET")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("PIPEWIRE_RUNTIME_DIR")
                    .map(|dir| PathBuf::from(dir).join(SOCKET_FILE))
            })
            .or_else(|| {
                std::env::var_os("XDG_RUNTIME_DIR").map(|dir| PathBuf::from(dir).join(SOCKET_FILE))
            })
            .unwrap_or_else(|| PathBuf::from(SOCKET_FILE));
        Self::local(control_path)
    }

    /// A fast-retry variant for tests and for hosts that activate/deactivate
    /// rapidly. Production shells should keep the defaults.
    #[must_use]
    pub fn fast(control_path: impl Into<PathBuf>) -> Self {
        Self {
            open_timeout: Duration::from_millis(300),
            io_timeout: Duration::from_millis(50),
            retry_initial: Duration::from_millis(10),
            retry_max: Duration::from_millis(40),
            busy_retry: Duration::from_millis(50),
            keepalive: Duration::from_millis(100),
            ..Self::local(control_path)
        }
    }
}

/// The daemon's default control socket filename.
pub const SOCKET_FILE: &str = "abras-pipewire.sock";

/// The PCM sibling of a control socket path.
///
/// Delegates to the shared relay rule
/// ([`abras_relay_protocol::transport::pcm_path`]), which preserves raw Unix
/// path bytes exactly as the daemon's `ipc::pcm_socket_path` does: a control
/// socket whose name is not valid UTF-8 must still name the PCM socket the
/// daemon binds. Sabotage: `ABRAS_SABOTAGE_PLUGIN_PCM_PATH=1` restores the old
/// lossy `to_string_lossy` derivation.
#[must_use]
pub fn pcm_socket_path(control: &Path) -> PathBuf {
    if pcm_path_sabotage() {
        return lossy_pcm_socket_path(control);
    }
    abras_relay_protocol::transport::pcm_path(control)
}

/// The pre-fix derivation: `to_string_lossy` replaces invalid UTF-8 bytes with
/// U+FFFD, so the plugin connects to a name the daemon never bound.
#[cfg(unix)]
fn lossy_pcm_socket_path(control: &Path) -> PathBuf {
    let name = control
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| SOCKET_FILE.to_string());
    let sibling = match name.strip_suffix(".sock") {
        Some(stem) => format!("{stem}.pcm.sock"),
        None => format!("{name}.pcm"),
    };
    control.with_file_name(sibling)
}

#[cfg(not(unix))]
fn lossy_pcm_socket_path(control: &Path) -> PathBuf {
    // The shared rule already goes through `to_string_lossy` on Windows.
    abras_relay_protocol::transport::pcm_path(control)
}

#[cfg(any(test, debug_assertions))]
fn pcm_path_sabotage() -> bool {
    flag("ABRAS_SABOTAGE_PLUGIN_PCM_PATH")
}

/// Release twin: the shipped bundle always uses the byte-preserving rule.
#[cfg(not(any(test, debug_assertions)))]
fn pcm_path_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_*` switches, read once off the realtime thread in
/// `ShellCore::new`. Exactly `"1"` or `"true"` enables one.
///
/// The reader exists only in dev/test builds: `cfg(test)` covers this crate's
/// unit tests and `debug_assertions` covers the integration tests (which link
/// the rlib without `cfg(test)`) and a debug plugin host. The shipped release
/// bundle compiles the `Default` constructor instead, so neither the switch
/// names nor a live read reach the artifact.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Sabotage {
    /// `ABRAS_SABOTAGE_PLUGIN_ALLOC`: allocate inside `process`.
    pub alloc: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_LATENCY`: report `pdc + 1`, apply `pdc`.
    pub latency: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_STATE`: omit `room` from the state JSON.
    pub state: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_NO_CATCH`: let `process` unwind.
    pub no_catch: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_RECONNECT`: never reopen a lost session.
    pub reconnect: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_BUSY`: retry `session_busy` without backoff.
    pub busy: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_LAST_SENT`: drop the acknowledged-selector
    /// handoff and record a live refusal as applied (the old lifecycle).
    pub last_sent: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_PROTOCOL`: skip the `relay_hello` protocol check.
    pub protocol: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_PDC`: skip the `pcm_open` PDC consistency check.
    pub pdc: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_NO_DROP`: skip `Drop`'s teardown (the pre-fix
    /// detached lifecycle, which leaks the worker and its session).
    pub no_drop: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_RECONNECT_PDC`: accept a reconnected session
    /// whose `pdc_frames` exceeds the activation's frozen latency and go Live
    /// (the pre-fix behaviour), so the reactivation test goes red.
    pub reconnect_pdc: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_PDC_CAP`: skip the `pcm_open` check that the
    /// reported `pdc_frames` fits the delay line, so the reported-vs-applied
    /// test goes red.
    pub pdc_cap: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_ERROR_MAP`: restore the pre-fix failure mapping:
    /// a `pcm_open` protocol error becomes a retried `Disconnected` instead of
    /// a terminal `Error`, so the stable-error test goes red.
    pub error_map: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_METER_DEFAULT`: report 0 dBFS (full scale) for
    /// the PPM banks before the first meter event instead of the -60 dBFS
    /// floor, so the floor test goes red.
    pub meter_default: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_STALE`: skip the 1 s stats-silence rule, so a
    /// session whose stats stream went silent stays Live and the test goes red.
    pub stale: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_FLUSH`: ignore `ShellCore::flush`, so no kind=1
    /// frame is sent and the daemon timeline is never re-based (the pre-fix
    /// behaviour); the flush test goes red.
    pub flush: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_SESSION_FILTER`: accept stats/meter events whose
    /// `session_id` is older than the open session, so the stale-event test
    /// goes red.
    pub session_filter: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_SUBSCRIBE`: ignore a failed `relay_stats`
    /// subscription and open PCM anyway (the pre-fix behaviour), so the
    /// subscribe test goes red.
    pub subscribe: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_FRAME_POSITION`: never advance the frame timeline
    /// position, so every audio frame and keepalive carries position 0 and the
    /// timeline test goes red.
    pub frame_position: bool,
    /// `ABRAS_SABOTAGE_PLUGIN_FRAME_SPLIT`: send a block as one frame even
    /// above `MAX_FRAME_FRAMES`, so the encoder refuses it and the split test
    /// goes red.
    pub frame_split: bool,
}

impl Sabotage {
    #[cfg(any(test, debug_assertions))]
    fn from_env() -> Self {
        Self {
            alloc: flag("ABRAS_SABOTAGE_PLUGIN_ALLOC"),
            latency: flag("ABRAS_SABOTAGE_PLUGIN_LATENCY"),
            state: flag("ABRAS_SABOTAGE_PLUGIN_STATE"),
            no_catch: flag("ABRAS_SABOTAGE_PLUGIN_NO_CATCH"),
            reconnect: flag("ABRAS_SABOTAGE_PLUGIN_RECONNECT"),
            busy: flag("ABRAS_SABOTAGE_PLUGIN_BUSY"),
            last_sent: flag("ABRAS_SABOTAGE_PLUGIN_LAST_SENT"),
            protocol: flag("ABRAS_SABOTAGE_PLUGIN_PROTOCOL"),
            pdc: flag("ABRAS_SABOTAGE_PLUGIN_PDC"),
            no_drop: flag("ABRAS_SABOTAGE_PLUGIN_NO_DROP"),
            reconnect_pdc: flag("ABRAS_SABOTAGE_PLUGIN_RECONNECT_PDC"),
            pdc_cap: flag("ABRAS_SABOTAGE_PLUGIN_PDC_CAP"),
            error_map: flag("ABRAS_SABOTAGE_PLUGIN_ERROR_MAP"),
            meter_default: flag("ABRAS_SABOTAGE_PLUGIN_METER_DEFAULT"),
            stale: flag("ABRAS_SABOTAGE_PLUGIN_STALE"),
            flush: flag("ABRAS_SABOTAGE_PLUGIN_FLUSH"),
            session_filter: flag("ABRAS_SABOTAGE_PLUGIN_SESSION_FILTER"),
            subscribe: flag("ABRAS_SABOTAGE_PLUGIN_SUBSCRIBE"),
            frame_position: flag("ABRAS_SABOTAGE_PLUGIN_FRAME_POSITION"),
            frame_split: flag("ABRAS_SABOTAGE_PLUGIN_FRAME_SPLIT"),
        }
    }

    /// Release twin: every leg off. Compiling this instead keeps the switch-name
    /// literals above out of the shipped bundle entirely.
    #[cfg(not(any(test, debug_assertions)))]
    fn from_env() -> Self {
        Self::default()
    }
}

/// Debug/test reader: the environment is never touched in a release build; the
/// function does not exist there.
#[cfg(any(test, debug_assertions))]
fn flag(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1") | Some("true")
    )
}

/// PPM level a bank with no data reports. The shipped value is the -60 dBFS
/// floor; `ABRAS_SABOTAGE_PLUGIN_METER_DEFAULT` restores the pre-fix 0 dBFS,
/// which a display reads as full scale.
fn meter_floor_db(sabotage: Sabotage) -> f64 {
    if sabotage.meter_default {
        0.0
    } else {
        PPM_FLOOR_DB
    }
}

/// Frames the PDC delay line holds: half the daemon's 100 ms queue plus the
/// largest algorithmic latency the line is sized for. A reported `pdc_frames`
/// above this cannot be applied and must be refused by name (`worker::Pcm`),
/// never silently clamped.
pub(crate) fn delay_capacity_frames(rate: u32) -> u32 {
    (queue_frames(rate) / 2).saturating_add(MAX_ALGORITHM_LATENCY)
}

/// Atomically published `relay_stats`.
pub(crate) struct StatsShared {
    queued_frames: AtomicU32,
    target_frames: AtomicU32,
    underrun_frames: AtomicU64,
    overrun_frames: AtomicU64,
    drift_ppm_bits: AtomicU64,
    pdc_frames: AtomicU32,
    generation: AtomicU64,
}

impl Default for StatsShared {
    fn default() -> Self {
        Self {
            queued_frames: AtomicU32::new(0),
            target_frames: AtomicU32::new(0),
            underrun_frames: AtomicU64::new(0),
            overrun_frames: AtomicU64::new(0),
            drift_ppm_bits: AtomicU64::new(0.0f64.to_bits()),
            pdc_frames: AtomicU32::new(0),
            generation: AtomicU64::new(0),
        }
    }
}

impl StatsShared {
    fn store(&self, stats: &RelayStats) {
        self.queued_frames
            .store(stats.queued_frames, Ordering::Relaxed);
        self.target_frames
            .store(stats.target_frames, Ordering::Relaxed);
        self.underrun_frames
            .store(stats.underrun_frames, Ordering::Relaxed);
        self.overrun_frames
            .store(stats.overrun_frames, Ordering::Relaxed);
        self.drift_ppm_bits
            .store(stats.drift_ppm.to_bits(), Ordering::Relaxed);
        self.pdc_frames.store(stats.pdc_frames, Ordering::Relaxed);
        self.generation.store(stats.generation, Ordering::Relaxed);
    }

    fn snapshot(&self) -> RelayStats {
        RelayStats {
            queued_frames: self.queued_frames.load(Ordering::Relaxed),
            target_frames: self.target_frames.load(Ordering::Relaxed),
            underrun_frames: self.underrun_frames.load(Ordering::Relaxed),
            overrun_frames: self.overrun_frames.load(Ordering::Relaxed),
            drift_ppm: f64::from_bits(self.drift_ppm_bits.load(Ordering::Relaxed)),
            pdc_frames: self.pdc_frames.load(Ordering::Relaxed),
            generation: self.generation.load(Ordering::Relaxed),
        }
    }
}

/// Atomically published `meter` event.
pub(crate) struct MeterShared {
    pre_tp_lin: [AtomicU32; 2],
    gr_db: [AtomicU32; 2],
    post_tp_lin: [AtomicU32; 2],
    blocks: AtomicU64,
    input_db: [AtomicU64; 2],
    reduction_db: [AtomicU64; 2],
    output_db: [AtomicU64; 2],
    max_gr_db_bits: AtomicU64,
}

impl Default for MeterShared {
    fn default() -> Self {
        Self::new(PPM_FLOOR_DB)
    }
}

impl MeterShared {
    /// Build the pre-event snapshot. A PPM bank with no data must read the
    /// -60 dBFS floor, not 0 dBFS (full scale); gain reduction starts at 0 dB
    /// because no reduction has occurred. `floor_db` is 0.0 only under
    /// `ABRAS_SABOTAGE_PLUGIN_METER_DEFAULT`.
    fn new(floor_db: f64) -> Self {
        let floor = floor_db.to_bits();
        Self {
            pre_tp_lin: std::array::from_fn(|_| AtomicU32::new(0)),
            gr_db: std::array::from_fn(|_| AtomicU32::new(0)),
            post_tp_lin: std::array::from_fn(|_| AtomicU32::new(0)),
            blocks: AtomicU64::new(0),
            input_db: std::array::from_fn(|_| AtomicU64::new(floor)),
            reduction_db: std::array::from_fn(|_| AtomicU64::new(0.0f64.to_bits())),
            output_db: std::array::from_fn(|_| AtomicU64::new(floor)),
            max_gr_db_bits: AtomicU64::new(0.0f64.to_bits()),
        }
    }
}

impl MeterShared {
    fn store(&self, meter: &MeterPayload) {
        for (slot, value) in self.pre_tp_lin.iter().zip(meter.pre_tp_lin) {
            slot.store(value.to_bits(), Ordering::Relaxed);
        }
        for (slot, value) in self.gr_db.iter().zip(meter.gr_db) {
            slot.store(value.to_bits(), Ordering::Relaxed);
        }
        for (slot, value) in self.post_tp_lin.iter().zip(meter.post_tp_lin) {
            slot.store(value.to_bits(), Ordering::Relaxed);
        }
        for (slot, value) in self.input_db.iter().zip(meter.ppm.input_db) {
            slot.store(value.to_bits(), Ordering::Relaxed);
        }
        for (slot, value) in self.reduction_db.iter().zip(meter.ppm.reduction_db) {
            slot.store(value.to_bits(), Ordering::Relaxed);
        }
        for (slot, value) in self.output_db.iter().zip(meter.ppm.output_db) {
            slot.store(value.to_bits(), Ordering::Relaxed);
        }
        self.blocks.store(meter.blocks, Ordering::Relaxed);
        self.max_gr_db_bits
            .store(meter.max_gr_db.to_bits(), Ordering::Relaxed);
    }

    fn snapshot(&self) -> MeterPayload {
        let read_f32 = |slots: &[AtomicU32; 2]| {
            [
                f32::from_bits(slots[0].load(Ordering::Relaxed)),
                f32::from_bits(slots[1].load(Ordering::Relaxed)),
            ]
        };
        let read_f64 = |slots: &[AtomicU64; 2]| {
            [
                f64::from_bits(slots[0].load(Ordering::Relaxed)),
                f64::from_bits(slots[1].load(Ordering::Relaxed)),
            ]
        };
        MeterPayload {
            pre_tp_lin: read_f32(&self.pre_tp_lin),
            gr_db: read_f32(&self.gr_db),
            post_tp_lin: read_f32(&self.post_tp_lin),
            blocks: self.blocks.load(Ordering::Relaxed),
            ppm: abras_relay_protocol::wire::PpmBanks {
                input_db: read_f64(&self.input_db),
                reduction_db: read_f64(&self.reduction_db),
                output_db: read_f64(&self.output_db),
            },
            max_gr_db: f64::from_bits(self.max_gr_db_bits.load(Ordering::Relaxed)),
        }
    }
}

#[derive(Default)]
struct SessionShared {
    info: Mutex<Option<OpenReply>>,
}

impl SessionShared {
    fn store(&self, reply: &OpenReply) {
        if let Ok(mut slot) = self.info.lock() {
            *slot = Some(*reply);
        }
    }

    fn clear(&self) {
        if let Ok(mut slot) = self.info.lock() {
            *slot = None;
        }
    }

    /// The open session's id, or 0 when no session is open.
    fn session_id(&self) -> u64 {
        self.info
            .lock()
            .ok()
            .and_then(|slot| slot.as_ref().map(|reply| reply.session_id))
            .unwrap_or(0)
    }
}

/// State shared between the audio thread and the worker.
pub(crate) struct Shared {
    status: AtomicU8,
    error: Mutex<Option<String>>,
    /// Published PDC for this activation; written only by `open_session`.
    latency: AtomicU32,
    /// PPM level a bank with no data reports: -60 dBFS, or 0.0 under
    /// `ABRAS_SABOTAGE_PLUGIN_METER_DEFAULT`.
    pub meter_floor: f64,
    /// `ABRAS_SABOTAGE_PLUGIN_SESSION_FILTER`: accept stats/meter events whose
    /// `session_id` predates the open session (the pre-fix behaviour).
    pub session_filter: bool,
    rates: Mutex<Vec<u32>>,
    session: SessionShared,
    pub stats: StatsShared,
    pub meters: MeterShared,
    pub params: ParamState,
    pub ring: AudioRing,
    pub stop: AtomicBool,
    pub pcm_attempts: AtomicU64,
    pub sent_frames: AtomicU64,
    pub queue_depth: AtomicU32,
    /// Host seek: the timeline position the daemon must re-base to, published
    /// by `ShellCore::flush` and consumed by the worker, which sends the kind=1
    /// frame in band with the audio.
    flush_target: AtomicU64,
    flush_pending: AtomicBool,
}

impl Shared {
    fn new(
        params: ParamState,
        ring_capacity: usize,
        meter_floor: f64,
        session_filter: bool,
    ) -> Self {
        Self {
            status: AtomicU8::new(Status::Disconnected as u8),
            error: Mutex::new(None),
            latency: AtomicU32::new(0),
            meter_floor,
            session_filter,
            rates: Mutex::new(Vec::new()),
            session: SessionShared::default(),
            stats: StatsShared::default(),
            meters: MeterShared::new(meter_floor),
            params,
            ring: AudioRing::new(ring_capacity),
            stop: AtomicBool::new(false),
            pcm_attempts: AtomicU64::new(0),
            sent_frames: AtomicU64::new(0),
            queue_depth: AtomicU32::new(0),
            flush_target: AtomicU64::new(0),
            flush_pending: AtomicBool::new(false),
        }
    }

    /// Publish a seek: the worker drops the queued audio, sends one kind=1
    /// frame, and continues the audio at `position`.
    fn request_flush(&self, position: u64) {
        self.flush_target.store(position, Ordering::Relaxed);
        self.flush_pending.store(true, Ordering::Release);
    }

    /// Consume the pending seek, if any. The latest seek wins.
    pub(crate) fn take_flush(&self) -> Option<u64> {
        if self.flush_pending.swap(false, Ordering::AcqRel) {
            Some(self.flush_target.load(Ordering::Acquire))
        } else {
            None
        }
    }

    pub(crate) fn status(&self) -> Status {
        Status::from_u8(self.status.load(Ordering::Acquire))
    }

    pub(crate) fn set_status(&self, status: Status, message: Option<String>) {
        self.status.store(status as u8, Ordering::Release);
        if let Ok(mut slot) = self.error.lock() {
            *slot = message;
        }
    }

    /// Publish a refusal/message without changing the connection status.
    pub(crate) fn set_last_error(&self, message: &str) {
        if let Ok(mut slot) = self.error.lock() {
            *slot = Some(message.to_string());
        }
    }

    fn error_text(&self) -> Option<String> {
        self.error.lock().ok().and_then(|slot| slot.clone())
    }
}

/// The relay shell core. One instance drives one daemon session.
pub struct ShellCore {
    config: ShellConfig,
    shared: Arc<Shared>,
    delay: PdcDelay,
    worker: Option<JoinHandle<()>>,
    sabotage: Sabotage,
    #[cfg(test)]
    panic_on_process: bool,
}

impl std::fmt::Debug for ShellCore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShellCore")
            .field("config", &self.config)
            .field("status", &self.status())
            .field("latency", &self.latency_frames())
            .field("opened", &self.worker.is_some())
            .finish()
    }
}

/// Dev/test-only observation handle returned by [`ShellCore::worker_liveness`].
///
/// It holds a weak reference to the session state. The core itself keeps one
/// strong reference while it lives, so the handle only becomes informative
/// after the core is dropped: a joined worker released its reference before
/// `drop` returned, while a detached worker keeps the state — and the relay
/// session — alive indefinitely.
#[cfg(any(test, debug_assertions))]
pub struct WorkerLiveness(std::sync::Weak<Shared>);

#[cfg(any(test, debug_assertions))]
impl WorkerLiveness {
    /// True while some thread still owns the session state.
    #[must_use]
    pub fn alive(&self) -> bool {
        self.0.strong_count() > 0
    }
}

impl ShellCore {
    /// Build the core. No I/O, no thread, no allocation beyond the initial
    /// placeholder ring; safe to call from a plugin constructor.
    #[must_use]
    pub fn new(config: ShellConfig) -> Self {
        let sabotage = Sabotage::from_env();
        let meter_floor = meter_floor_db(sabotage);
        let shared = Arc::new(Shared::new(
            ParamState::default(),
            1024,
            meter_floor,
            sabotage.session_filter,
        ));
        Self {
            config,
            shared,
            delay: PdcDelay::new(1, 0, 1),
            worker: None,
            sabotage,
            #[cfg(test)]
            panic_on_process: false,
        }
    }

    /// The configuration this core was built with.
    #[must_use]
    pub fn config(&self) -> &ShellConfig {
        &self.config
    }

    /// Start (or restart) a session. Blocking, bounded by
    /// `ShellConfig::open_timeout`; call from the host's activate path only.
    ///
    /// The reported latency is fixed here for the whole activation. A worker
    /// that reconnects later never changes it: VST3 forbids a latency change
    /// while the processor is active, and the host has already compensated.
    pub fn open_session(&mut self, rate: u32, max_frames: u32) -> SessionReport {
        self.close_session();
        let max_frames = if max_frames == 0 {
            self.config.max_block_frames
        } else {
            max_frames
        };

        // Preserve the host's parameters across activations; a fresh Shared
        // gives the new session a fresh ring and status atomics.
        let ring_capacity = queue_frames(rate)
            .max(max_frames.saturating_mul(2))
            .max(1024) as usize;
        let params = self.shared.params.copy();
        let shared = Shared::new(
            params,
            ring_capacity,
            meter_floor_db(self.sabotage),
            self.sabotage.session_filter,
        );
        shared.set_status(Status::Connecting, None);
        let ramp_frames = (u64::from(rate) * u64::from(LATENCY_RAMP_MS) / 1000).max(1) as u32;
        let delay_capacity = delay_capacity_frames(rate);
        self.delay = PdcDelay::new(delay_capacity as usize, 0, ramp_frames);

        let deadline = Instant::now() + self.config.open_timeout;
        let mut start: Option<worker::Start> = None;
        let mut report = match Control::connect(&self.config.control_path, self.config.open_timeout)
        {
            Ok(mut control) => match control.hello(deadline, &shared, self.sabotage) {
                Ok(true) => {
                    // The stats subscription is the session's liveness clock
                    // and each control request gets its own fresh deadline; a
                    // daemon that never acknowledges it must not reach Live
                    // (contract §2.7). Sabotage: `_SUBSCRIBE` opens anyway.
                    if !control.subscribe(self.config.open_timeout, &shared)
                        && !self.sabotage.subscribe
                    {
                        shared.set_status(
                            Status::Disconnected,
                            Some(worker::SUBSCRIBE_REFUSED.into()),
                        );
                        SessionReport::disconnected(
                            rate,
                            Status::Disconnected,
                            worker::SUBSCRIBE_REFUSED,
                        )
                    } else {
                        let applied = worker::apply_initial_params(
                            &mut control,
                            &shared,
                            Instant::now() + self.config.io_timeout,
                            self.sabotage,
                        );
                        match Pcm::open(&self.config, rate, max_frames, deadline, self.sabotage) {
                            Ok((pcm, reply)) => {
                                shared.session.store(&reply);
                                shared.latency.store(reply.pdc_frames, Ordering::Release);
                                self.delay.reset_to(reply.pdc_frames);
                                shared.set_status(Status::Live, None);
                                let report = SessionReport {
                                    status: Status::Live,
                                    rate: reply.rate,
                                    latency_frames: reply.pdc_frames,
                                    pre_roll_frames: reply.pre_roll_frames,
                                    queue_frames: reply.queue_frames,
                                    quantum: reply.quantum,
                                    session_id: reply.session_id,
                                    message: None,
                                };
                                start = Some((control, Some((pcm, reply)), applied));
                                report
                            }
                            Err(OpenFailure::Busy { message }) => {
                                shared.set_status(Status::Busy, Some(message.clone()));
                                start = Some((control, None, applied));
                                SessionReport::disconnected(rate, Status::Busy, message)
                            }
                            Err(failure) => {
                                let status = if matches!(
                                    failure.code(),
                                    Some(ErrorCode::RateUnsupported | ErrorCode::ProtocolError)
                                ) {
                                    Status::Error
                                } else {
                                    Status::Disconnected
                                };
                                shared.set_status(status, Some(failure.message().to_string()));
                                start = Some((control, None, applied));
                                SessionReport::disconnected(rate, status, failure.message())
                            }
                        }
                    }
                }
                Ok(false) => {
                    shared.set_status(
                        Status::Busy,
                        Some("another relay instance owns the daemon session".into()),
                    );
                    start = Some((control, None, worker::LastSent::default()));
                    SessionReport::disconnected(
                        rate,
                        Status::Busy,
                        "another relay instance owns the daemon session",
                    )
                }
                Err(failure) => {
                    let status = if matches!(
                        failure.code(),
                        Some(ErrorCode::RateUnsupported | ErrorCode::ProtocolError)
                    ) {
                        Status::Error
                    } else {
                        Status::Disconnected
                    };
                    shared.set_status(status, Some(failure.message().to_string()));
                    SessionReport::disconnected(rate, status, failure.message())
                }
            },
            Err(error) => {
                shared.set_status(Status::Disconnected, Some(error.to_string()));
                SessionReport::disconnected(rate, Status::Disconnected, error.to_string())
            }
        };
        if report.status != Status::Live
            && let Some(error) = shared.error_text()
            && !error.is_empty()
        {
            report.message = Some(error);
        }

        self.shared = Arc::new(shared);
        self.worker = Some(worker::spawn(
            self.shared.clone(),
            self.config.clone(),
            rate,
            max_frames,
            self.sabotage,
            start,
        ));
        report
    }

    /// Stop the worker and close the session. Idempotent; called from the
    /// host's deactivate path, and from [`Drop`] when the host does not call
    /// it. The worker drains the ring and releases both transports on its way
    /// out, so a joined teardown leaves nothing queued.
    pub fn close_session(&mut self) {
        if let Some(worker) = self.worker.take() {
            self.shared.stop.store(true, Ordering::Release);
            let _ = worker.join();
        }
        self.shared.session.clear();
        self.shared.set_status(Status::Disconnected, None);
    }

    /// Dev/test-only: observe whether the relay worker still owns the session
    /// state. Take the handle before dropping the core; after a joined
    /// teardown [`WorkerLiveness::alive`] is false.
    #[cfg(any(test, debug_assertions))]
    #[must_use]
    pub fn worker_liveness(&self) -> WorkerLiveness {
        WorkerLiveness(Arc::downgrade(&self.shared))
    }

    /// True while the daemon session is open.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.shared.status() == Status::Live
    }

    /// The only audio-thread entry point.
    ///
    /// Copies the stereo input to the output delayed by the reported PDC and
    /// queues the input for the daemon. Allocation-free, lock-free,
    /// syscall-free; a panic is caught and turns into a direct dry copy.
    pub fn process(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> ProcessReport {
        if self.sabotage.no_catch {
            return self.process_inner(in_l, in_r, out_l, out_r);
        }
        match catch_unwind(AssertUnwindSafe(|| {
            self.process_inner(in_l, in_r, out_l, out_r)
        })) {
            Ok(report) => report,
            Err(_) => {
                // Defensive fallback: direct dry copy, no state touched.
                let frames = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
                if frames > 0 {
                    out_l[..frames].copy_from_slice(&in_l[..frames]);
                    out_r[..frames].copy_from_slice(&in_r[..frames]);
                }
                ProcessReport {
                    frames,
                    panicked: true,
                    ..ProcessReport::default()
                }
            }
        }
    }

    /// Host seek/stop: drop the dry delay tail and re-base the daemon timeline
    /// at `position`, the next timeline frame the host will produce.
    ///
    /// The worker drops the queued audio, sends one kind=1 flush frame in band
    /// with the audio, and continues the stream at `position`; the daemon drops
    /// its queued tail and re-arms its pre-roll gate (contract §2.5). Call from
    /// the host's seek/stop handler, on the `process` thread. Allocation-free
    /// and lock-free; no-op for the wire while no session is live.
    pub fn flush(&mut self, position: u64) {
        self.delay
            .reset_to(self.shared.latency.load(Ordering::Acquire));
        self.shared.request_flush(position);
    }

    fn process_inner(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> ProcessReport {
        #[cfg(test)]
        {
            if self.panic_on_process {
                panic!("injected panic inside process");
            }
        }
        if self.sabotage.alloc {
            // Sabotage leg: one allocation on the realtime path so the
            // 10,000-block allocation gate goes red.
            std::hint::black_box(Vec::<f32>::with_capacity(8));
        }

        let frames = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        if frames == 0 {
            return ProcessReport::default();
        }

        let bypassed = self.shared.params.bypassed();
        let mut pushed = 0;
        if !bypassed && self.shared.status() == Status::Live {
            pushed = self
                .shared
                .ring
                .push_stereo(&in_l[..frames], &in_r[..frames]);
        }
        let delay = self.shared.latency.load(Ordering::Acquire);
        self.delay.process(
            &in_l[..frames],
            &in_r[..frames],
            &mut out_l[..frames],
            &mut out_r[..frames],
            delay,
        );

        ProcessReport {
            frames,
            pushed,
            dropped_total: self.shared.ring.dropped_frames(),
            bypassed,
            panicked: false,
        }
    }

    /// Set a parameter. Realtime-safe: an atomic store only; the worker
    /// coalesces the change into at most one control command.
    pub fn set_param(&self, id: ParamId, value: u32) {
        self.shared.params.set(id, value);
    }

    #[must_use]
    pub fn param_value(&self, id: ParamId) -> u32 {
        self.shared.params.value(id)
    }

    /// The current parameter descriptors, with the discovered step counts.
    #[must_use]
    pub fn params(&self) -> [ParamDesc; 4] {
        let sources = self.shared.params.sources_snapshot();
        std::array::from_fn(|index| {
            let id = ParamId::ALL[index];
            self.shared.params.descriptor(id, &sources)
        })
    }

    /// The last `list_sources` snapshot.
    #[must_use]
    pub fn sources(&self) -> Sources {
        self.shared.params.sources_snapshot()
    }

    #[must_use]
    pub fn selected_room(&self) -> Option<String> {
        self.shared.params.selection_snapshot().room_id
    }

    #[must_use]
    pub fn selected_head(&self) -> Option<String> {
        self.shared.params.selection_snapshot().head_id
    }

    /// Reported `pdc_frames` for this activation; 0 before a session opens.
    #[must_use]
    pub fn latency_frames(&self) -> u32 {
        let pdc = self.shared.latency.load(Ordering::Acquire);
        if self.sabotage.latency {
            pdc.saturating_add(1)
        } else {
            pdc
        }
    }

    /// The daemon's last `relay_stats` event (zeros until one arrives).
    #[must_use]
    pub fn stats(&self) -> RelayStats {
        self.shared.stats.snapshot()
    }

    /// The daemon's last `meter` event.
    #[must_use]
    pub fn meters(&self) -> MeterPayload {
        self.shared.meters.snapshot()
    }

    /// Frames currently queued for the daemon.
    #[must_use]
    pub fn queue_depth(&self) -> u32 {
        self.shared.queue_depth.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn status(&self) -> Status {
        self.shared.status()
    }

    /// The status message (connection error, busy reason, selector refusal).
    #[must_use]
    pub fn status_text(&self) -> Option<String> {
        self.shared.error_text()
    }

    /// Connection attempts the worker has made, for diagnostics and tests.
    #[must_use]
    pub fn pcm_attempts(&self) -> u64 {
        self.shared.pcm_attempts.load(Ordering::Relaxed)
    }

    /// Audio frames actually written to the daemon.
    #[must_use]
    pub fn sent_frames(&self) -> u64 {
        self.shared.sent_frames.load(Ordering::Relaxed)
    }

    /// Serialize the host state (`abras-relay-state/1`).
    #[must_use]
    pub fn state_json(&self) -> String {
        let selection = self.shared.params.selection_snapshot();
        let state = PersistedState {
            room: selection.room_id,
            head: selection.head_id,
            meter: self.shared.params.metering(),
            bypass: self.shared.params.bypassed(),
        };
        state::to_json(&state, self.sabotage.state)
    }

    /// Restore host state. Unknown fields are ignored; an unknown room/head id
    /// falls back to the first listed entry and is reported in `notes`.
    pub fn restore(&self, text: &str) -> Result<RestoreReport, StateError> {
        let loaded = state::from_json(text)?;
        self.shared
            .params
            .set(ParamId::Meter, u32::from(loaded.meter));
        self.shared
            .params
            .set(ParamId::Bypass, u32::from(loaded.bypass));

        let sources = self.shared.params.sources_snapshot();
        let mut notes = Vec::new();
        let mut selection = Selection::default();

        let room = resolve_restored(
            loaded.room,
            sources.rooms.iter().map(|room| room.id.as_str()),
            "room",
            &mut notes,
        );
        match &room {
            Some((index, id)) => {
                self.shared.params.set(ParamId::Room, *index);
                selection.room_id = Some(id.clone());
            }
            None => self.shared.params.set(ParamId::Room, 0),
        }

        let head = resolve_restored(
            loaded.head,
            sources.heads.iter().map(|head| head.id.as_str()),
            "head",
            &mut notes,
        );
        match &head {
            Some((index, id)) => {
                self.shared.params.set(ParamId::Head, *index);
                selection.head_id = Some(id.clone());
            }
            None => self.shared.params.set(ParamId::Head, 0),
        }
        self.shared.params.replace_selection(selection);

        Ok(RestoreReport {
            room: room.map(|(_, id)| id),
            head: head.map(|(_, id)| id),
            meter: loaded.meter,
            bypass: loaded.bypass,
            notes,
        })
    }

    #[cfg(test)]
    fn set_panic_on_process(&mut self, on: bool) {
        self.panic_on_process = on;
    }
}

impl Drop for ShellCore {
    /// A host that forgets the deactivate call must not leak the relay worker:
    /// dropping the core stops and joins it, which drains the ring and releases
    /// both transports in the worker's own teardown. `close_session` takes the
    /// handle, so an explicit teardown followed by `Drop` is a no-op.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_PLUGIN_NO_DROP=1` restores the pre-fix
    /// detached lifecycle so the leak test goes red.
    fn drop(&mut self) {
        if !self.sabotage.no_drop {
            self.close_session();
        }
    }
}

/// Resolve a restored id against the current source list. `None` means the id
/// was absent; an unknown id falls back to step 0 and is named in `notes`.
/// An id restored before `list_sources` arrived is taken at face value and
/// resolved by the worker once the list is known.
fn resolve_restored<'a>(
    id: Option<String>,
    ids: impl Iterator<Item = &'a str>,
    what: &str,
    notes: &mut Vec<String>,
) -> Option<(u32, String)> {
    let id = id?;
    let ids: Vec<&str> = ids.collect();
    if ids.is_empty() {
        return Some((params::EXPLICIT_ID, id));
    }
    match ids.iter().position(|candidate| *candidate == id) {
        Some(index) => Some((index as u32, id)),
        None => {
            let fallback = ids[0].to_string();
            notes.push(format!("unknown {what} `{id}` fell back to `{fallback}`"));
            Some((0, fallback))
        }
    }
}

/// The daemon's idle window; exposed so a shell can warn before it closes.
pub const IDLE_TIMEOUT: Duration = RELAY_IDLE_TIMEOUT;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_core_is_disconnected_and_reports_no_latency() {
        let core = ShellCore::new(ShellConfig::default());
        assert_eq!(core.status(), Status::Disconnected);
        assert_eq!(core.latency_frames(), 0);
        assert!(!core.is_open());
        assert!(core.sources().rooms.is_empty());
    }

    #[test]
    fn the_pcm_path_is_the_control_sockets_sibling() {
        assert_eq!(
            pcm_socket_path(Path::new("/run/user/1000/abras-pipewire.sock")),
            PathBuf::from("/run/user/1000/abras-pipewire.pcm.sock")
        );
        assert_eq!(
            pcm_socket_path(Path::new("/tmp/relay")),
            PathBuf::from("/tmp/relay.pcm")
        );
        // One rule for the daemon and both shells: the shared relay rule.
        for control in ["/run/user/1000/abras-pipewire.sock", "/tmp/relay"] {
            assert_eq!(
                pcm_socket_path(Path::new(control)),
                abras_relay_protocol::transport::pcm_path(Path::new(control))
            );
        }
    }

    /// The daemon binds the PCM endpoint with the byte-preserving rule
    /// (`ipc::pcm_socket_path`), so a control socket whose name is not valid
    /// UTF-8 must not be rewritten by the shell. Sabotage:
    /// `ABRAS_SABOTAGE_PLUGIN_PCM_PATH=1` restores the lossy derivation, which
    /// substitutes U+FFFD and connects to a name the daemon never bound.
    #[cfg(unix)]
    #[test]
    fn the_pcm_path_preserves_raw_path_bytes_like_the_daemon() {
        use std::os::unix::ffi::OsStringExt;
        let directory = Path::new("/run/user/1000");
        let control = directory.join(std::ffi::OsString::from_vec(b"abras-\xff.sock".to_vec()));
        let expected = directory.join(std::ffi::OsString::from_vec(
            b"abras-\xff.pcm.sock".to_vec(),
        ));
        assert_eq!(pcm_socket_path(&control), expected);
        assert_eq!(
            pcm_socket_path(&control),
            abras_relay_protocol::transport::pcm_path(&control)
        );
    }

    #[test]
    fn state_round_trips_through_json() {
        let core = ShellCore::new(ShellConfig::default());
        let selection = Selection {
            room_id: Some("studio".into()),
            head_id: Some("synth".into()),
        };
        core.shared.params.replace_selection(selection);
        core.set_param(ParamId::Meter, 0);
        core.set_param(ParamId::Bypass, 1);
        let json = core.state_json();
        let restored = core.restore(&json).unwrap();
        assert_eq!(restored.room.as_deref(), Some("studio"));
        assert_eq!(restored.head.as_deref(), Some("synth"));
        assert!(!restored.meter);
        assert!(restored.bypass);
        assert!(restored.notes.is_empty());
    }

    #[test]
    fn process_is_direct_passthrough_without_a_session() {
        let mut core = ShellCore::new(ShellConfig::default());
        let left = [0.25f32, -0.5, 0.0, 1.0];
        let right = [0.5f32, -1.0, 0.0, 0.25];
        let mut out_l = [0.0f32; 4];
        let mut out_r = [0.0f32; 4];
        let report = core.process(&left, &right, &mut out_l, &mut out_r);
        assert_eq!(report.frames, 4);
        assert_eq!(report.pushed, 0);
        assert_eq!(out_l, left);
        assert_eq!(out_r, right);
    }

    /// Green run: the injected panic is caught and the output is the direct
    /// dry copy. Sabotage: `ABRAS_SABOTAGE_PLUGIN_NO_CATCH=1` lets the panic
    /// unwind and this test goes red.
    #[test]
    fn a_panic_inside_process_is_contained() {
        let mut core = ShellCore::new(ShellConfig::default());
        core.set_panic_on_process(true);
        let input = [0.25f32; 8];
        let mut out_l = [0.0f32; 8];
        let mut out_r = [0.0f32; 8];
        let report = core.process(&input, &input, &mut out_l, &mut out_r);
        assert!(report.panicked);
        assert_eq!(out_l, input);
        assert_eq!(out_r, input);
    }

    #[test]
    fn restore_falls_back_when_the_source_list_is_not_known_yet() {
        let core = ShellCore::new(ShellConfig::default());
        let json = r#"{"schema":"abras-relay-state/1","room":"studio","head":"synth"}"#;
        let report = core.restore(json).unwrap();
        // With no list yet the id is taken at face value and resolved by the
        // worker when `list_sources` arrives.
        assert_eq!(report.room.as_deref(), Some("studio"));
        assert_eq!(report.head.as_deref(), Some("synth"));
        assert!(report.notes.is_empty());
    }

    #[test]
    fn a_foreign_state_schema_is_refused() {
        let core = ShellCore::new(ShellConfig::default());
        assert!(core.restore(r#"{"schema":"abras-relay-state/9"}"#).is_err());
    }
}
