//! Audible A/B auditions through the `abras-pipewire` daemon.
//!
//! The GUI process still never opens an audio device — that guarantee is what
//! keeps the test suite silent — but A/B listening now has a real output path.
//! Both audition programs are synthesized here and streamed to the running
//! daemon over its v1 PCM data plane: the same Unix socket sibling of the
//! control socket the Playback window uses (`playback::pcm_socket_path`), with
//! the same 28-byte wire header.
//!
//! Two programs are presented:
//!
//! * **Canal-peak tuner** ([`AuditionPair::CanalPeak`]): a one-third-octave
//!   noise burst centred on the geometric middle of
//!   [`DEFAULT_CANAL_BAND_HZ`](abras_core::hptf::DEFAULT_CANAL_BAND_HZ). Side A
//!   carries the trial compensation gain, side B is the neutral reference at
//!   0 dB. The listener judges which is louder, which is exactly what the
//!   [`CanalPeakTuner`](abras_core::hptf::canal::CanalPeakTuner) state machine
//!   asks.
//! * **Hear-to-Hear anatomy loop** ([`AuditionPair::Anatomy`]): a pink probe
//!   rendered through the core Snowman head/torso model at the candidate's
//!   head radius and torso spacing, plus the same high-shelf the Plus renderer
//!   applies for the pinna parameter (`abras-core/src/plus.rs`, the
//!   `x = f / 4000 Hz` shelf). Both candidates are normalized to the same RMS
//!   so the comparison is spectral, not a loudness difference.
//!
//! The daemon owns the single processing point: the streamed stereo passes
//! through the chain the daemon was started with (spatial render on A, dry
//! bypass on B) identically for both sides, so the comparison is preserved.
//! The probes peak at -18 dBFS so the daemon's limiter is not driven.
//!
//! The daemon side is untouched: no command was added, and no allocation was
//! added to its callback. When the host cannot be started, [`DaemonAudition`]
//! returns a typed [`AuditionRefusal`] and the tuner's state machine continues
//! (the panel shows the refusal; nothing panics).
//!
//! # Every trial starts the host
//!
//! An in-app trial is never allowed to be a dead control. Before refusing,
//! [`DaemonAudition::enqueue`] asks its [`HostLauncher`] to bring the audio
//! host up ([`SystemHost`]: `systemctl --user enable --now
//! abras-pipewire.service`, then a detached `abras-pipewire --connect
//! --ipc-socket <control>`). The launch itself is bounded and returns as soon
//! as the child exists; the wait for readiness runs on the `abras-audition`
//! worker, up to [`HOST_START_WAIT`], so a slow preset room build neither
//! blocks a repaint nor gets the host killed. Readiness is a *completed PCM
//! handshake*, not a bare connect: the daemon binds both sockets before it
//! builds a preset room, so a connect succeeds into the listen backlog long
//! before anything can be answered. Windows refuses with a typed "the WASAPI
//! daemon is not available" until that backend lands.
//!
//! # Bundle-aware start
//!
//! [`DaemonAudition::ensure_host_with_bundle`] starts the host with
//! `--bundle <profile.json>` so an Easy Mode build is heard through the
//! profile it just installed; the request is remembered, so a later trial
//! that finds the host down restarts it with the same bundle. A bundle is
//! startup-only (`abras-pipewire` refuses a second load), so an
//! already-serving host is used as it is. The bundle states the canceller
//! (`engine.xtc`), which the daemon applies at startup; no `--xtc*` flag is
//! passed beside it, because the daemon refuses a typed flag that the bundle
//! also states. A start request is not readiness: callers that must report
//! "the daemon is ready" use [`DaemonAudition::wait_for_ready`], which returns
//! only after the PCM server completes a `pcm_open` handshake, and says
//! whether this window's start is the one that came up.
//!
//! # Host lease and Stop
//!
//! A successful start returns a [`HostLease`] that says what this window now
//! owns: the packaged user service ([`HostLease::Unit`]) or a detached
//! `abras-pipewire` child this process spawned ([`HostLease::Spawned`]).
//! [`DaemonAudition::owns_host`] exposes the lease to the UI, and
//! [`DaemonAudition::stop_host`] stops exactly that host: `systemctl --user
//! stop` for the unit, the daemon's own `shutdown` verb followed by a bounded
//! `try_wait`/kill backstop for the spawned child. A host this window found
//! already serving is not owned, so Stop refuses it with
//! [`AuditionRefusal::NotOwned`] instead of killing an unrelated daemon.
//!
//! # Idle exit
//!
//! Every host this window spawns is started with `--idle-exit-secs
//! [`IDLE_EXIT_SECS`]`, so a GUI crash cannot leave a daemon rendering
//! forever: once its control and PCM clients are gone for the window, the
//! daemon exits on its own. The packaged unit's command line is fixed by the
//! service file and keeps the daemon's own default (no reaping), because the
//! unit is expected to outlive any one GUI.
//!
//! # The ABX seam
//!
//! [`DaemonAudition::present_program`] enqueues a caller-built program on the
//! same worker (and through the same host-start policy) for blind ABX trials,
//! which present exactly one side rather than an A/B pair.
//!
//! # Refusal before blocking
//!
//! [`AuditionPlayback::present`] runs on the egui thread: it locks two short
//! mutexes, probes the PCM socket, and (only when the host is down and the
//! listener explicitly pressed a trial) asks the launcher to start it. The
//! readiness wait, synthesis, the socket handshake, pacing and the drain hold
//! all happen on `abras-audition`, so the UI never waits on the host or the
//! audio stream. A start that never binds is reported through
//! [`DaemonAudition::take_error`], because it is discovered on the worker.
//!
//! # Sabotage
//!
//! `ABRAS_SABOTAGE_AUDIBLE_AB=1` (test builds only) drops side B from every
//! program; the fake-daemon test asserts that both sides were streamed, so the
//! switch turns that test red. `ABRAS_SABOTAGE_AUDIBLE_NO_HOST_START=1` skips
//! the host start and restores the old immediate refusal; the start-then-play
//! test goes red. `ABRAS_SABOTAGE_AUDIBLE_BUNDLE=1` drops the `--bundle` pair
//! from the spawn arguments; the argv test goes red.
//! `ABRAS_SABOTAGE_AUDIBLE_IDLE_FLAG=1` drops `--idle-exit-secs` from the same
//! arguments; the argv test goes red. `..._AUDIBLE_STOP_SKIP=1` makes
//! [`DaemonAudition::stop_host`] return without stopping the owned host;
//! `..._AUDIBLE_STOP_WRONG_KIND=1` routes a unit lease through the socket stop;
//! `..._AUDIBLE_STOP_FOREIGN=1` lets Stop succeed with no lease instead of
//! refusing [`AuditionRefusal::NotOwned`]; `..._AUDIBLE_LEASE_DROPPED=1`
//! drops (and stops) the lease when a readiness wait fails, where the shipping
//! policy keeps it for a later Stop; and `..._AUDIBLE_BARE_CONNECT_READY=1`
//! treats a bare connect as readiness, so the bound-but-unserved test goes red
//! with a transport refusal instead of the typed start failure. Each has a
//! named red test below. Shipped builds compile the reads out.

use abras_core::cochlea::AnatomyParams;
use abras_core::fft::{Complex, FftPlan};
use abras_core::hptf::DEFAULT_CANAL_BAND_HZ;
use abras_core::scattering::{SnowmanGeom, snowman_hrtf};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

/// Fallback sample rate when no daemon snapshot has arrived (the daemon's
/// default is 48 kHz; the Playback window uses the same fallback).
pub const FALLBACK_RATE_HZ: u32 = 48_000;

/// Duration of one presented side.
pub const SEGMENT_SECONDS: f64 = 1.0;

/// Silence between side A and side B, so the two are heard as separate events.
pub const GAP_SECONDS: f64 = 0.35;

/// Silence after side B. It is still queued when the producer finishes, which
/// is what lets the daemon drain without the session closing early.
pub const TAIL_SECONDS: f64 = 0.6;

/// Raised-cosine fade at both ends of every tone, in seconds.
pub const FADE_SECONDS: f64 = 0.010;

/// Probe peak amplitude (-18 dBFS), chosen to stay below the daemon's limiter.
pub const PROBE_PEAK: f64 = 0.125;

/// Common RMS both anatomy candidates are normalized to.
pub const ANATOMY_RMS: f64 = 0.05;

/// How long the worker keeps the PCM session open after the last write so the
/// daemon consumes the queued tail instead of dropping it at EOF. The daemon's
/// feed is 8192 frames (~0.17 s) plus the socket buffer.
pub const SESSION_HOLD: Duration = Duration::from_millis(1_500);

/// Front-left direction the Snowman probe is rendered from (degrees, + left).
pub const HRTF_AZIMUTH_DEG: f64 = 30.0;
/// Elevation of the probe (degrees, + up).
pub const HRTF_ELEVATION_DEG: f64 = 0.0;
/// Source distance for the Snowman HRTF (metres).
pub const HRTF_DISTANCE_M: f64 = 1.2;
/// Speed of sound used by the Snowman model (m/s, 20 °C dry air).
pub const SPEED_OF_SOUND_M_S: f64 = 343.0;
/// FFT size for the candidate FIR synthesis.
pub const HRTF_FFT: usize = 2_048;
/// Taps kept from the shifted impulse response.
pub const HRTF_TAPS: usize = 512;
/// Samples trimmed from the front of the shifted response (linear-phase slack).
pub const HRTF_LEAD: usize = 96;
/// Taps faded at the tail to avoid truncation ringing.
pub const HRTF_TAIL: usize = 64;
/// The Plus pinna shelf is defined at 4 kHz (`plus.rs`); above this the HRTF
/// is held at its 20 kHz value instead of being extrapolated.
pub const MAX_HRTF_HZ: f64 = 20_000.0;
/// Pinna shelf corner, matching `abras-core/src/plus.rs`.
pub const PINNA_SHELF_HZ: f64 = 4_000.0;

/// How often the worker wakes to notice that its owner went away.
const WORKER_POLL: Duration = Duration::from_millis(250);

/// How long the audition worker keeps waiting for the audio host's PCM server
/// to answer a handshake after asking the host to start. The daemon binds its
/// control/PCM sockets before building a preset room, so a bare connect
/// succeeds within milliseconds while nothing is answered until the build
/// finishes (measured 159,149 ms for musikverein; an earlier contended run was
/// 120.7 s). The wait is sized to cover that build; a server that answers
/// within its own 2 s handshake never waits at all. The wait runs on the
/// audition worker, never on the egui thread.
pub const HOST_START_WAIT: Duration = Duration::from_secs(240);

/// Longest single handshake attempt inside [`HOST_START_WAIT`]. A bound but
/// unserved reservation holds the connect in its backlog, so one attempt can
/// block this long; the worker then rechecks its state (new trial, Stop,
/// shutdown, child exit) before retrying with the remaining budget.
pub const HOST_HANDSHAKE_SLICE: Duration = Duration::from_secs(5);

/// Pause after a probe that failed without blocking (the socket is not bound
/// yet), waiting on the worker's condvar so a new trial or Stop wakes it.
pub const HOST_RETRY_PAUSE: Duration = Duration::from_millis(50);

/// Idle-exit window passed to every host this GUI spawns: the daemon exits on
/// its own once no control or PCM client has been connected for this long.
/// 120 s survives a GUI crash plus a restart attempt and still cleans up in
/// two minutes. The packaged systemd unit does not pass this flag (its
/// `ExecStart` is fixed), so a service-managed host keeps the daemon default.
pub const IDLE_EXIT_SECS: u64 = 120;

/// How long a Stop waits for a spawned host to exit after the `shutdown` reply
/// before the kill backstop. Matches the `timeout 2` used for `systemctl`.
#[cfg_attr(test, allow(dead_code))] // tests inject a stub and pass their own wait
pub const HOST_STOP_WAIT: Duration = Duration::from_millis(2_000);

/// Poll cadence while waiting for a spawned host to exit.
pub const HOST_STOP_POLL: Duration = Duration::from_millis(20);

/// Read deadline for the one-line reply to the `shutdown` request. The daemon
/// replies before it starts tearing down, so only a wedged host reaches it.
#[cfg(unix)]
const SHUTDOWN_REPLY_WAIT: Duration = Duration::from_millis(500);

/// Upper bound on `systemctl --user enable --now`, enforced with coreutils
/// `timeout` so a wedged user bus cannot stall the trial.
#[cfg(target_os = "linux")]
const SYSTEMCTL_TIMEOUT_SECONDS: &str = "2";

/// Which side of the A/B comparison a program presents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbSide {
    /// The trial being judged (trial gain, or candidate A).
    A,
    /// The reference (0 dB, or candidate B).
    B,
}

/// One A/B pair to present through the daemon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AuditionPair {
    /// Canal-peak tuner: side A is the probe at `gain_db`, side B at 0 dB.
    CanalPeak { gain_db: f64 },
    /// Hear-to-Hear: side A is the probe through `a`, side B through `b`.
    Anatomy { a: AnatomyParams, b: AnatomyParams },
}

/// Why an audition could not be presented.
///
/// The first three are decided on the UI thread before any work is queued; the
/// rest are reported by the worker through [`DaemonAudition::take_error`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuditionRefusal {
    /// No control socket path is resolved (`--socket`, `ABRAS_DAEMON_SOCKET`,
    /// or the runtime directory default).
    NoDaemonSocket,
    /// The control client is not connected to a daemon.
    DaemonDown,
    /// The daemon's PCM data plane is not present next to the control socket.
    PcmUnavailable { path: PathBuf },
    /// The daemon refused the session in its own words (rate mismatch, another
    /// PCM session already open, malformed handshake).
    Refused { detail: String },
    /// The socket transport failed after the session was requested.
    Transport { detail: String },
    /// The probe could not be synthesized (non-finite parameters or output).
    InvalidProgram { detail: String },
    /// The audio host could not be started for this trial. `detail` names what
    /// was attempted (user service, then daemon binary) and why it failed.
    HostStartFailed { detail: String },
    /// This window did not start the audio host (it was already serving when
    /// the window first looked, or another client started it), so Stop will
    /// not stop it.
    NotOwned,
    /// The owned audio host could not be stopped. `detail` names the command
    /// or backstop that failed.
    HostStopFailed { detail: String },
    /// This host has no daemon PCM data plane (non-Unix builds today, until
    /// the Windows WASAPI backend lands).
    Unsupported { detail: &'static str },
}

impl fmt::Display for AuditionRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDaemonSocket => write!(
                f,
                "no abras-pipewire control socket is resolved; start the daemon or pass --socket"
            ),
            Self::DaemonDown => {
                write!(
                    f,
                    "the abras-pipewire daemon is not connected; A/B playback needs it"
                )
            }
            Self::PcmUnavailable { path } => write!(
                f,
                "the daemon PCM socket `{}` is not present; A/B playback is unavailable",
                path.display()
            ),
            Self::Refused { detail } => {
                write!(f, "the daemon refused the A/B stream: {detail}")
            }
            Self::Transport { detail } => write!(f, "the A/B stream failed: {detail}"),
            Self::InvalidProgram { detail } => {
                write!(f, "the A/B probe could not be synthesized: {detail}")
            }
            Self::HostStartFailed { detail } => {
                write!(f, "the audio host could not be started: {detail}")
            }
            Self::NotOwned => write!(
                f,
                "the audio host was started outside this window; stop it with \
                 `systemctl --user stop abras-pipewire.service`"
            ),
            Self::HostStopFailed { detail } => {
                write!(f, "the audio host could not be stopped: {detail}")
            }
            Self::Unsupported { detail } => {
                write!(f, "A/B playback is unavailable on this host: {detail}")
            }
        }
    }
}

impl std::error::Error for AuditionRefusal {}

/// What a completed readiness probe proved about the daemon's PCM plane.
///
/// [`DaemonAudition::wait_for_ready`] returns this only after the daemon has
/// answered a `pcm_open` handshake. A bare connect is not enough evidence: the
/// daemon binds its sockets before it builds a preset room, so a connect lands
/// in the listen backlog for minutes while nothing is answered.
#[cfg_attr(not(unix), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostReadiness {
    /// The host this window asked to start answered the handshake.
    Started,
    /// A host that was already serving when this window looked answered the
    /// handshake. `abras-pipewire --bundle` is startup-only, so that host did
    /// not apply the bundle this window requested.
    AlreadyServing,
}

/// The playback hook the tuner and the Hear-to-Hear loop share.
///
/// Implementations must not block the egui thread: [`DaemonAudition`] only
/// validates and enqueues, and [`SilentPlayback`] does nothing.
pub trait AuditionPlayback: Send + Sync {
    fn present(&self, pair: AuditionPair) -> Result<(), AuditionRefusal>;
}

/// The test double and the `Default` of [`crate::hptf_ui::TunerWizard`]: no
/// daemon, no audio, always accepted.
#[derive(Clone, Copy, Debug, Default)]
pub struct SilentPlayback;

impl AuditionPlayback for SilentPlayback {
    fn present(&self, _pair: AuditionPair) -> Result<(), AuditionRefusal> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Audio-host start: no trial is allowed to be a dead control
// ---------------------------------------------------------------------------

/// Starts the audio host for an explicit in-app trial.
///
/// The policy lives in the playback abstraction on purpose: every consumer
/// (canal tuner, Hear-to-Hear, ABX) gets it by calling `present`/`present_program`
/// on [`DaemonAudition`]. Unit tests inject a stub through
/// [`DaemonAudition::with_launcher`], so no test can start a real service; the
/// shipped binary uses [`SystemHost`].
pub trait HostLauncher: Send + Sync {
    /// Ask the host to start and return what this window now owns. Readiness
    /// is polled separately by the caller: a started service may take a moment
    /// to bind its PCM socket.
    ///
    /// `bundle` is an `abras-profile/2` bundle the host must load at startup
    /// (`--bundle`); it is startup-only, so an already-running host keeps the
    /// configuration it was started with.
    fn launch(&self, control: &Path, bundle: Option<&Path>) -> Result<HostLease, AuditionRefusal>;

    /// Stop the host named by `lease`. Only called with a lease this window
    /// received from [`HostLauncher::launch`].
    fn stop(&self, control: &Path, lease: &HostLease) -> Result<(), AuditionRefusal>;
}

/// What a successful [`HostLauncher::launch`] left behind, and therefore what
/// [`DaemonAudition::stop_host`] may stop.
#[derive(Clone, Debug)]
pub enum HostLease {
    /// The packaged user service; `enable --now` succeeded, so Stop uses
    /// `systemctl --user stop abras-pipewire.service`.
    Unit,
    /// A detached `abras-pipewire` child this process spawned. Stop asks it to
    /// shut down over the control socket, then kills it if the reply/exit
    /// never arrives. The handle is shared so a stop can run on a worker
    /// while the lease stays readable for the status line.
    Spawned {
        child: Arc<Mutex<std::process::Child>>,
    },
}

impl HostLease {
    /// Short label for the status bar and the Playback window.
    pub fn description(&self) -> &'static str {
        match self {
            Self::Unit => "the user service",
            Self::Spawned { .. } => "a daemon this window spawned",
        }
    }
}

/// The shipped launcher.
///
/// Linux: without a bundle, `timeout 2 systemctl --user enable --now
/// abras-pipewire.service`, then, if that fails, spawn `abras-pipewire
/// --connect --ipc-socket <control>` detached (the same contract as the GUI's
/// opt-in autostart). With a bundle, spawn directly: the user unit has a fixed
/// command line and cannot carry `--bundle`. Other Unix: spawn only, because
/// `systemctl --user` may not exist. Windows: a typed "WASAPI daemon is not
/// available" refusal — never a silent success.
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(test, allow(dead_code))] // tests inject a stub instead
pub struct SystemHost;

impl HostLauncher for SystemHost {
    fn launch(&self, control: &Path, bundle: Option<&Path>) -> Result<HostLease, AuditionRefusal> {
        launch_system_host(control, bundle)
    }

    fn stop(&self, control: &Path, lease: &HostLease) -> Result<(), AuditionRefusal> {
        stop_system_host(control, lease)
    }
}

#[cfg(target_os = "linux")]
#[cfg_attr(test, allow(dead_code))] // tests inject a stub instead
fn launch_system_host(control: &Path, bundle: Option<&Path>) -> Result<HostLease, AuditionRefusal> {
    // A bundle describes one private host; the user unit's fixed command line
    // cannot apply it, so spawning the service would start a different host on
    // a different socket. Spawn directly instead.
    if bundle.is_some() {
        return spawn_pipewire(control, bundle)
            .map(lease_from_child)
            .map_err(|error| AuditionRefusal::HostStartFailed {
                detail: format!("spawning abras-pipewire with the audition bundle failed: {error}"),
            });
    }
    // The packaged install ships a user unit; `enable --now` both persists it
    // for the next login and starts it now. A missing unit (or a session
    // without a user bus) falls through to spawning the binary.
    let service = std::process::Command::new("timeout")
        .arg(SYSTEMCTL_TIMEOUT_SECONDS)
        .arg("systemctl")
        .args(["--user", "enable", "--now", "abras-pipewire.service"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    if service.is_ok_and(|status| status.success()) {
        return Ok(HostLease::Unit);
    }
    spawn_pipewire(control, None)
        .map(lease_from_child)
        .map_err(|error| AuditionRefusal::HostStartFailed {
            detail: format!(
                "`systemctl --user enable --now abras-pipewire.service` did not succeed and \
                 spawning abras-pipewire failed: {error}"
            ),
        })
}

#[cfg(all(unix, not(target_os = "linux")))]
#[cfg_attr(test, allow(dead_code))] // tests inject a stub instead
fn launch_system_host(control: &Path, bundle: Option<&Path>) -> Result<HostLease, AuditionRefusal> {
    spawn_pipewire(control, bundle)
        .map(lease_from_child)
        .map_err(|error| AuditionRefusal::HostStartFailed {
            detail: format!("spawning abras-pipewire failed: {error}"),
        })
}

#[cfg(not(unix))]
#[cfg_attr(test, allow(dead_code))] // tests inject a stub instead
fn launch_system_host(
    _control: &Path,
    _bundle: Option<&Path>,
) -> Result<HostLease, AuditionRefusal> {
    Err(AuditionRefusal::Unsupported {
        detail: "the WASAPI daemon is not available on this host; live Windows \
                 playback needs the w4 backend",
    })
}

#[cfg(unix)]
fn lease_from_child(child: std::process::Child) -> HostLease {
    HostLease::Spawned {
        child: Arc::new(Mutex::new(child)),
    }
}

/// Which stop mechanism a lease needs. Pure, so the unit test can pin the
/// routing without ever running `systemctl` (which would stop the operator's
/// real service). `SABOTAGE` (`ABRAS_SABOTAGE_AUDIBLE_STOP_WRONG_KIND=1`)
/// routes a unit lease through the socket stop, reddening its test.
fn lease_stops_via_service(lease: &HostLease) -> bool {
    if sabotage_stop_wrong_kind() {
        return false;
    }
    matches!(lease, HostLease::Unit)
}

#[cfg(target_os = "linux")]
#[cfg_attr(test, allow(dead_code))] // tests inject a stub instead
fn stop_system_host(control: &Path, lease: &HostLease) -> Result<(), AuditionRefusal> {
    if lease_stops_via_service(lease) {
        let status = std::process::Command::new("timeout")
            .arg(SYSTEMCTL_TIMEOUT_SECONDS)
            .arg("systemctl")
            .args(["--user", "stop", "abras-pipewire.service"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        return match status {
            Ok(status) if status.success() => Ok(()),
            Ok(status) => Err(AuditionRefusal::HostStopFailed {
                detail: format!(
                    "`systemctl --user stop abras-pipewire.service` exited with {status}"
                ),
            }),
            Err(error) => Err(AuditionRefusal::HostStopFailed {
                detail: format!(
                    "could not run `systemctl --user stop abras-pipewire.service`: {error}"
                ),
            }),
        };
    }
    match lease {
        HostLease::Spawned { child } => stop_spawned_host(control, child, HOST_STOP_WAIT),
        // Only reachable under the wrong-kind sabotage.
        HostLease::Unit => Err(AuditionRefusal::HostStopFailed {
            detail: "a user-service lease cannot be stopped over the control socket".to_string(),
        }),
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
#[cfg_attr(test, allow(dead_code))] // tests inject a stub instead
fn stop_system_host(control: &Path, lease: &HostLease) -> Result<(), AuditionRefusal> {
    match lease {
        HostLease::Spawned { child } => stop_spawned_host(control, child, HOST_STOP_WAIT),
        HostLease::Unit => Err(AuditionRefusal::HostStopFailed {
            detail: "no user service exists on this host".to_string(),
        }),
    }
}

#[cfg(not(unix))]
#[cfg_attr(test, allow(dead_code))] // tests inject a stub instead
fn stop_system_host(_control: &Path, _lease: &HostLease) -> Result<(), AuditionRefusal> {
    Err(AuditionRefusal::Unsupported {
        detail: "the WASAPI daemon is not available on this host; there is no host to stop",
    })
}

/// Stop a spawned host the clean way, then with the bounded kill backstop.
#[cfg(unix)]
fn stop_spawned_host(
    control: &Path,
    child: &Arc<Mutex<std::process::Child>>,
    wait: Duration,
) -> Result<(), AuditionRefusal> {
    request_daemon_shutdown(control);
    let deadline = Instant::now() + wait;
    loop {
        {
            let mut child = lock(child);
            match child.try_wait() {
                Ok(Some(_)) => return Ok(()),
                Ok(None) => {}
                Err(error) => {
                    return Err(AuditionRefusal::HostStopFailed {
                        detail: format!("could not poll the spawned host: {error}"),
                    });
                }
            }
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(HOST_STOP_POLL);
    }
    let mut child = lock(child);
    if child.try_wait().ok().flatten().is_some() {
        return Ok(());
    }
    child
        .kill()
        .map_err(|error| AuditionRefusal::HostStopFailed {
            detail: format!(
                "the spawned host did not exit after the shutdown request and could not be killed: \
             {error}"
            ),
        })?;
    let _ = child.wait();
    Ok(())
}

/// Ask a spawned daemon to shut down over the v1 control socket: one
/// `{"v":1,"id":0,"cmd":"shutdown"}` line, then read the reply. Socket errors
/// are deliberately not returned: the listener may already be gone (the daemon
/// exited on its own), and a daemon that cannot answer is exactly what the
/// caller's `try_wait`/kill backstop exists for. EOF counts as success, as
/// the daemon's own contract says.
#[cfg(unix)]
fn request_daemon_shutdown(control: &Path) {
    use std::io::{BufRead, BufReader, Write};
    let Ok(mut stream) = std::os::unix::net::UnixStream::connect(control) else {
        return;
    };
    let _ = stream.set_read_timeout(Some(SHUTDOWN_REPLY_WAIT));
    let _ = stream.set_write_timeout(Some(SHUTDOWN_REPLY_WAIT));
    if stream
        .write_all(br#"{"v":1,"id":0,"cmd":"shutdown"}"#)
        .is_err()
        || stream.write_all(b"\n").is_err()
    {
        return;
    }
    let mut reply = String::new();
    let _ = BufReader::new(stream).read_line(&mut reply);
}

/// The argument vector for the detached host spawn. Pure, so the
/// sabotage-checked argv test asserts the command line without starting a
/// process.
#[cfg(unix)]
fn pipewire_args(control: &Path, bundle: Option<&Path>) -> Vec<std::ffi::OsString> {
    let mut args: Vec<std::ffi::OsString> =
        vec!["--connect".into(), "--ipc-socket".into(), control.into()];
    // A host this window spawns reaps itself once the GUI is gone, so a crash
    // cannot leave a daemon rendering forever. SABOTAGE (env-gated, test-only):
    // drop the pair, so its argv test goes red.
    if !sabotage_drops_idle_flag() {
        args.push("--idle-exit-secs".into());
        args.push(IDLE_EXIT_SECS.to_string().into());
    }
    // SABOTAGE (env-gated, test-only): drop the bundle pair, so
    // `the_bundle_flag_reaches_the_daemon_command_line` goes red.
    let bundle = if sabotage_drops_bundle_flag() {
        None
    } else {
        bundle
    };
    if let Some(bundle) = bundle {
        args.push("--bundle".into());
        args.push(bundle.into());
    }
    args
}

fn sabotage_drops_bundle_flag() -> bool {
    #[cfg(test)]
    {
        crate::ipc::gui_sabotage("ABRAS_SABOTAGE_AUDIBLE_BUNDLE")
    }
    #[cfg(not(test))]
    {
        false
    }
}

fn sabotage_drops_idle_flag() -> bool {
    #[cfg(test)]
    {
        crate::ipc::gui_sabotage("ABRAS_SABOTAGE_AUDIBLE_IDLE_FLAG")
    }
    #[cfg(not(test))]
    {
        false
    }
}

#[cfg(test)]
fn sabotage_skips_stop() -> bool {
    crate::ipc::gui_sabotage("ABRAS_SABOTAGE_AUDIBLE_STOP_SKIP")
}

fn sabotage_stop_wrong_kind() -> bool {
    #[cfg(test)]
    {
        crate::ipc::gui_sabotage("ABRAS_SABOTAGE_AUDIBLE_STOP_WRONG_KIND")
    }
    #[cfg(not(test))]
    {
        false
    }
}

#[cfg(test)]
fn sabotage_stop_foreign_host() -> bool {
    crate::ipc::gui_sabotage("ABRAS_SABOTAGE_AUDIBLE_STOP_FOREIGN")
}

/// Test-only: drop (and stop) the lease when a readiness wait fails. Shipping
/// policy keeps the lease, because the child is still building its room and a
/// later Stop must be able to reach it.
fn sabotage_drops_lease_on_failed_start() -> bool {
    #[cfg(test)]
    {
        crate::ipc::gui_sabotage("ABRAS_SABOTAGE_AUDIBLE_LEASE_DROPPED")
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Start `abras-pipewire` detached, pinned to the socket this client uses.
/// Mirrors the GUI's opt-in autostart contract exactly; `ABRAS_PIPEWIRE_BIN`
/// lets a wrapped install point at its own binary.
#[cfg(unix)]
#[cfg_attr(test, allow(dead_code))] // tests inject a stub instead
fn spawn_pipewire(control: &Path, bundle: Option<&Path>) -> std::io::Result<std::process::Child> {
    use std::process::{Command, Stdio};
    let program = std::env::var_os(crate::ipc::PIPEWIRE_BIN_ENV)
        .unwrap_or_else(|| std::ffi::OsString::from("abras-pipewire"));
    Command::new(program)
        .args(pipewire_args(control, bundle))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
}

/// Whether the daemon's PCM plane is actually serving. A socket inode can
/// outlive its daemon, so existence is not enough: only a completed connect
/// proves a listener. The probe closes before the handshake, which the daemon
/// treats as a closed session — no sound and no state change.
#[cfg(unix)]
fn host_ready(pcm: &Path) -> bool {
    std::os::unix::net::UnixStream::connect(pcm).is_ok()
}

#[cfg(not(unix))]
fn host_ready(_pcm: &Path) -> bool {
    false
}

fn sabotage_skips_host_start() -> bool {
    #[cfg(test)]
    {
        crate::ipc::gui_sabotage("ABRAS_SABOTAGE_AUDIBLE_NO_HOST_START")
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test-only: treat a lease for another control socket as this endpoint's, the
/// pre-fix behavior. A work-dir start then looks pending behind a trial-started
/// host, and a readiness claim can say "started here" for a host this window
/// started elsewhere. The two socket-match tests go red; nothing else changes.
fn sabotage_lease_ignores_socket() -> bool {
    #[cfg(test)]
    {
        crate::ipc::gui_sabotage("ABRAS_SABOTAGE_AUDIBLE_LEASE_ANY_SOCKET")
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test-only: treat a bare connect as readiness (the pre-bind-early model), so
/// a trial against a bound-but-unserved reservation fails with a transport
/// refusal instead of the typed start failure. The bound-but-unserved test
/// goes red; nothing else changes.
fn sabotage_accepts_bare_connect_as_ready() -> bool {
    #[cfg(test)]
    {
        crate::ipc::gui_sabotage("ABRAS_SABOTAGE_AUDIBLE_BARE_CONNECT_READY")
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// The launcher the shipped binary uses. Tests get a refusing stub so a unit
/// test can never start a real service or daemon; tests that need the launch
/// to succeed inject their own stub with [`DaemonAudition::with_launcher`].
#[cfg(not(test))]
fn default_host_launcher() -> Arc<dyn HostLauncher> {
    Arc::new(SystemHost)
}

#[cfg(test)]
fn default_host_launcher() -> Arc<dyn HostLauncher> {
    Arc::new(TestNoHost)
}

#[cfg(test)]
struct TestNoHost;

#[cfg(test)]
impl HostLauncher for TestNoHost {
    fn launch(
        &self,
        _control: &Path,
        _bundle: Option<&Path>,
    ) -> Result<HostLease, AuditionRefusal> {
        Err(AuditionRefusal::DaemonDown)
    }

    fn stop(&self, _control: &Path, _lease: &HostLease) -> Result<(), AuditionRefusal> {
        Err(AuditionRefusal::DaemonDown)
    }
}

/// One finite stereo segment for the daemon's v1 PCM plane.
#[derive(Clone, Debug, PartialEq)]
pub struct PcmProgram {
    /// Interleaved L, R f32 samples.
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl PcmProgram {
    #[cfg(test)]
    pub fn frames(&self) -> usize {
        self.samples.len() / 2
    }
}

// ---------------------------------------------------------------------------
// Program synthesis
// ---------------------------------------------------------------------------

/// Build the pair's program. Pure and deterministic: the same pair and rate
/// produce byte-identical samples.
pub fn build_program(pair: &AuditionPair, sample_rate: u32) -> Result<PcmProgram, AuditionRefusal> {
    match *pair {
        AuditionPair::CanalPeak { gain_db } => canal_program(gain_db, sample_rate),
        AuditionPair::Anatomy { a, b } => anatomy_program(a, b, sample_rate),
    }
}

/// The canal-peak program: the same probe on both sides, with side A scaled by
/// `gain_db`.
pub fn canal_program(gain_db: f64, sample_rate: u32) -> Result<PcmProgram, AuditionRefusal> {
    let rate = checked_rate(sample_rate)?;
    if !gain_db.is_finite() {
        return Err(AuditionRefusal::InvalidProgram {
            detail: format!("canal trial gain {gain_db} is not finite"),
        });
    }
    let probe = canal_probe(rate);
    let a = canal_side(&probe, gain_db, rate);
    let b = canal_side(&probe, 0.0, rate);
    Ok(assemble(a, b, rate, sabotage_drops_side_b()))
}

/// The Hear-to-Hear program: two anatomy candidates rendered from one probe
/// and normalized to the same RMS.
pub fn anatomy_program(
    a: AnatomyParams,
    b: AnatomyParams,
    sample_rate: u32,
) -> Result<PcmProgram, AuditionRefusal> {
    let rate = checked_rate(sample_rate)?;
    let probe = pink_probe(rate);
    let mut side_a = render_anatomy(a, &probe, rate)?;
    let mut side_b = render_anatomy(b, &probe, rate)?;
    equalize_rms(&mut side_a, &mut side_b)?;
    Ok(assemble(side_a, side_b, rate, sabotage_drops_side_b()))
}

fn checked_rate(sample_rate: u32) -> Result<u32, AuditionRefusal> {
    if (8_000..=192_000).contains(&sample_rate) {
        Ok(sample_rate)
    } else {
        Err(AuditionRefusal::InvalidProgram {
            detail: format!("sample rate {sample_rate} Hz is outside 8..=192 kHz"),
        })
    }
}

/// Side A, silence, side B, tail silence.
fn assemble(a: Vec<f32>, b: Vec<f32>, rate: u32, drop_b: bool) -> PcmProgram {
    let gap_frames = seconds_to_frames(GAP_SECONDS, rate);
    let tail_frames = seconds_to_frames(TAIL_SECONDS, rate);
    let mut samples = Vec::with_capacity(a.len() + b.len() + (gap_frames + tail_frames) * 2);
    samples.extend_from_slice(&a);
    push_silence(&mut samples, gap_frames);
    if !drop_b {
        samples.extend_from_slice(&b);
    }
    push_silence(&mut samples, tail_frames);
    PcmProgram {
        samples,
        sample_rate: rate,
    }
}

fn push_silence(out: &mut Vec<f32>, frames: usize) {
    out.resize(out.len() + frames * 2, 0.0);
}

fn seconds_to_frames(seconds: f64, rate: u32) -> usize {
    (seconds * f64::from(rate)).round().max(0.0) as usize
}

// ---------------------------------------------------------------------------
// Canal-peak probe: one-third-octave noise at the band's geometric centre
// ---------------------------------------------------------------------------

/// Deterministic SplitMix64 uniform stream in `[-1, 1)`.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // 53 random bits -> [-1, 1), the same shape as a uniform white source.
        ((z >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// RBJ band-pass biquad (constant skirt gain, 0 dB peak).
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn band_pass(centre_hz: f64, q: f64, rate: u32) -> Self {
        use std::f64::consts::PI;
        let w0 = 2.0 * PI * centre_hz / f64::from(rate);
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: -2.0 * cos / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

fn canal_probe(rate: u32) -> Vec<f64> {
    let (band_low, band_high) = DEFAULT_CANAL_BAND_HZ;
    let centre = (band_low * band_high).sqrt();
    // One-third octave: Q = 1 / (2 sinh(ln2 / 2 * BW_oct)).
    let q = 1.0 / (2.0 * (std::f64::consts::LN_2 / 2.0 / 3.0).sinh());
    let mut filter = Biquad::band_pass(centre, q, rate);
    let mut rng = Rng::new(0x00C0_FFEE_1234_5678);
    let frames = seconds_to_frames(SEGMENT_SECONDS, rate);
    let mut probe: Vec<f64> = (0..frames)
        .map(|_| filter.process(rng.next_unit()))
        .collect();
    normalize_peak(&mut probe, PROBE_PEAK);
    probe
}

fn canal_side(probe: &[f64], gain_db: f64, rate: u32) -> Vec<f32> {
    let gain = 10.0_f64.powf(gain_db / 20.0);
    let mut mono: Vec<f64> = probe.iter().map(|&x| x * gain).collect();
    apply_fades(&mut mono, rate);
    interleave(&mono)
}

// ---------------------------------------------------------------------------
// Anatomy probe: deterministic pink noise
// ---------------------------------------------------------------------------

/// Paul Kellet's economy pink filter: white in, 1/f-ish out.
struct Pink {
    b0: f64,
    b1: f64,
    b2: f64,
}

impl Pink {
    fn new() -> Self {
        Self {
            b0: 0.0,
            b1: 0.0,
            b2: 0.0,
        }
    }

    fn process(&mut self, white: f64) -> f64 {
        self.b0 = 0.997_65 * self.b0 + white * 0.099_046_0;
        self.b1 = 0.963_00 * self.b1 + white * 0.296_516_4;
        self.b2 = 0.570_00 * self.b2 + white * 1.052_691_3;
        self.b0 + self.b1 + self.b2 + white * 0.184_8
    }
}

fn pink_probe(rate: u32) -> Vec<f64> {
    let mut pink = Pink::new();
    let mut rng = Rng::new(0x00A8_4A7E_51DE_2026);
    let frames = seconds_to_frames(SEGMENT_SECONDS, rate);
    let mut probe: Vec<f64> = (0..frames).map(|_| pink.process(rng.next_unit())).collect();
    normalize_peak(&mut probe, PROBE_PEAK);
    probe
}

fn normalize_peak(samples: &mut [f64], peak: f64) {
    let max = samples.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
    if max > 1e-12 {
        let gain = peak / max;
        for sample in samples.iter_mut() {
            *sample *= gain;
        }
    }
}

fn apply_fades(mono: &mut [f64], rate: u32) {
    let fade = seconds_to_frames(FADE_SECONDS, rate).min(mono.len() / 2);
    if fade == 0 {
        return;
    }
    for index in 0..fade {
        let weight = 0.5 - 0.5 * (std::f64::consts::PI * index as f64 / fade as f64).cos();
        mono[index] *= weight;
        let tail = mono.len() - 1 - index;
        mono[tail] *= weight;
    }
}

fn interleave(mono: &[f64]) -> Vec<f32> {
    let mut out = Vec::with_capacity(mono.len() * 2);
    for &sample in mono {
        let value = sample as f32;
        out.push(value);
        out.push(value);
    }
    out
}

// ---------------------------------------------------------------------------
// Anatomy rendering: Snowman HRTF + the Plus pinna shelf
// ---------------------------------------------------------------------------

/// One candidate's binaural rendering of `probe`.
fn render_anatomy(
    params: AnatomyParams,
    probe: &[f64],
    rate: u32,
) -> Result<Vec<f32>, AuditionRefusal> {
    if !(params.head_radius_m.is_finite()
        && params.torso_height_m.is_finite()
        && params.pinna_shelf_db.is_finite())
    {
        return Err(AuditionRefusal::InvalidProgram {
            detail: "anatomy candidate has a non-finite parameter".to_string(),
        });
    }
    let geom = SnowmanGeom::from_head_and_torso(params.head_radius_m, params.torso_height_m);
    let left = convolve(probe, &anatomy_fir(geom, params.pinna_shelf_db, 1.0, rate));
    let right = convolve(probe, &anatomy_fir(geom, params.pinna_shelf_db, -1.0, rate));
    if left.len() != right.len() {
        return Err(AuditionRefusal::InvalidProgram {
            detail: "anatomy render produced different ear lengths".to_string(),
        });
    }
    let mut out = Vec::with_capacity(left.len() * 2);
    for (l, r) in left.iter().zip(right.iter()) {
        if !l.is_finite() || !r.is_finite() {
            return Err(AuditionRefusal::InvalidProgram {
                detail: "anatomy render produced a non-finite sample".to_string(),
            });
        }
        out.push(*l as f32);
        out.push(*r as f32);
    }
    Ok(out)
}

/// The candidate's ear FIR: Snowman HRTF magnitude/phase on an FFT grid, the
/// Plus pinna shelf, a linear-phase shift to centre the non-causal response,
/// then a tail fade.
fn anatomy_fir(geom: SnowmanGeom, pinna_shelf_db: f64, ear_sign: f64, rate: u32) -> Vec<f64> {
    let plan = FftPlan::new(HRTF_FFT);
    let bins_count = HRTF_FFT / 2 + 1;
    let bin_hz = f64::from(rate) / HRTF_FFT as f64;
    let shelf_gain = 10.0_f64.powf(pinna_shelf_db / 20.0);
    let mut bins = Vec::with_capacity(bins_count);
    for index in 0..bins_count {
        let f = (index as f64 * bin_hz).min(MAX_HRTF_HZ);
        let hrtf = snowman_hrtf(
            f,
            geom,
            HRTF_AZIMUTH_DEG,
            HRTF_ELEVATION_DEG,
            HRTF_DISTANCE_M,
            ear_sign,
            SPEED_OF_SOUND_M_S,
            true,
        );
        // Same shelf as the Plus direct path: sqrt((g^2 x^2 + 1) / (x^2 + 1)),
        // x = f / 4 kHz. Applied as a magnitude, which is zero-phase; the
        // linear-phase shift below makes the result causal either way.
        let x = f / PINNA_SHELF_HZ;
        let shelf = ((shelf_gain * shelf_gain * x * x + 1.0) / (x * x + 1.0)).sqrt();
        let mut bin = Complex::from_polar(hrtf.norm() * shelf, hrtf.arg());
        // e^{-j pi k} shifts the impulse response by HRTF_FFT / 2 samples.
        if index % 2 == 1 {
            bin = bin.scale(-1.0);
        }
        bins.push(bin);
    }
    let mut scratch = vec![Complex::ZERO; HRTF_FFT];
    let mut full = vec![0.0; HRTF_FFT];
    plan.irfft(&bins, &mut scratch, &mut full);
    let start = HRTF_FFT / 2 - HRTF_LEAD;
    let mut ir = full[start..start + HRTF_TAPS].to_vec();
    fade_tail(&mut ir, HRTF_TAIL);
    ir
}

fn fade_tail(taps: &mut [f64], length: usize) {
    let length = length.min(taps.len());
    if length == 0 {
        return;
    }
    for index in 0..length {
        let weight = 0.5 + 0.5 * (std::f64::consts::PI * index as f64 / length as f64).cos();
        let at = taps.len() - length + index;
        taps[at] *= weight;
    }
}

/// Streaming convolution of the probe with one ear FIR (overlap-add on
/// [`HRTF_FFT`]).
fn convolve(input: &[f64], fir: &[f64]) -> Vec<f64> {
    if input.is_empty() || fir.is_empty() {
        return Vec::new();
    }
    let plan = FftPlan::new(HRTF_FFT);
    let block = HRTF_FFT - fir.len() + 1;
    let bins_count = HRTF_FFT / 2 + 1;
    let mut scratch = vec![Complex::ZERO; HRTF_FFT];
    let mut fir_pad = vec![0.0; HRTF_FFT];
    fir_pad[..fir.len()].copy_from_slice(fir);
    let mut fir_bins = vec![Complex::ZERO; bins_count];
    plan.rfft(&fir_pad, &mut scratch, &mut fir_bins);

    let mut out = vec![0.0; input.len() + fir.len() - 1];
    let mut buffer = vec![0.0; HRTF_FFT];
    let mut bins = vec![Complex::ZERO; bins_count];
    let mut full = vec![0.0; HRTF_FFT];
    let mut position = 0usize;
    while position < input.len() {
        let take = block.min(input.len() - position);
        buffer[..take].copy_from_slice(&input[position..position + take]);
        buffer[take..].fill(0.0);
        plan.rfft(&buffer, &mut scratch, &mut bins);
        for (bin, &filter) in bins.iter_mut().zip(fir_bins.iter()) {
            *bin = bin.mul(filter);
        }
        plan.irfft(&bins, &mut scratch, &mut full);
        let produced = take + fir.len() - 1;
        for index in 0..produced {
            out[position + index] += full[index];
        }
        position += take;
    }
    out
}

fn equalize_rms(a: &mut [f32], b: &mut [f32]) -> Result<(), AuditionRefusal> {
    let rms_a = rms(a);
    let rms_b = rms(b);
    if rms_a < 1e-9 || rms_b < 1e-9 {
        return Err(AuditionRefusal::InvalidProgram {
            detail: "an anatomy candidate rendered silent".to_string(),
        });
    }
    let gain_a = ANATOMY_RMS / rms_a;
    let gain_b = ANATOMY_RMS / rms_b;
    for sample in a.iter_mut() {
        *sample = (*sample as f64 * gain_a) as f32;
    }
    for sample in b.iter_mut() {
        *sample = (*sample as f64 * gain_b) as f32;
    }
    Ok(())
}

fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    (sum / samples.len() as f64).sqrt()
}

fn sabotage_drops_side_b() -> bool {
    #[cfg(test)]
    {
        crate::ipc::gui_sabotage("ABRAS_SABOTAGE_AUDIBLE_AB")
    }
    #[cfg(not(test))]
    {
        false
    }
}

// ---------------------------------------------------------------------------
// Daemon-backed playback
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct Endpoint {
    control: Option<PathBuf>,
    connected: bool,
    rate: u32,
}

/// One unit of work for the audition worker.
enum Job {
    /// An A/B pair: synthesized here as side A, gap, side B.
    Pair(AuditionPair),
    /// One prebuilt program streamed unchanged. ABX uses this to play exactly
    /// one side; the caller owns the synthesis and the rate contract.
    Program(PcmProgram),
}

struct State {
    job: Option<Job>,
    running: bool,
    shutdown: bool,
    last_error: Option<String>,
}

/// The bundle remembered for the next auto-start: a trial that finds the host
/// down restarts it with the same bundle.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct HostStart {
    bundle: Option<PathBuf>,
}

/// A host this window started: the control socket it was launched for (so a
/// later endpoint change cannot redirect Stop) and what the launcher returned.
#[derive(Clone, Debug)]
struct OwnedHost {
    control: PathBuf,
    lease: HostLease,
    /// When this start attempt's readiness budget expires. A service lease is
    /// re-requested once the budget is spent; a live spawned child keeps
    /// waiting instead of being respawned.
    ready_by: Instant,
}

struct Shared {
    endpoint: Mutex<Endpoint>,
    state: Mutex<State>,
    wake: Condvar,
    /// Starts and stops the audio host. Injected in tests so no unit test can
    /// start a real service or daemon.
    launcher: Arc<dyn HostLauncher>,
    /// The bundle [`DaemonAudition::enqueue`] uses when a trial has to start
    /// the host. Empty until a bundle-aware start asks.
    host_start: Mutex<HostStart>,
    /// The host this window started and may therefore stop. `None` when the
    /// host was already serving or was started by another client.
    lease: Mutex<Option<OwnedHost>>,
    /// Bounded readiness budget for a started host, on the worker. Ship builds
    /// use [`HOST_START_WAIT`]; tests inject a short one.
    host_start_wait: Duration,
}

impl Drop for Shared {
    fn drop(&mut self) {
        if let Ok(mut state) = self.state.lock() {
            state.shutdown = true;
        }
        self.wake.notify_all();
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The shipped playback backend: a worker thread owns the PCM session and the
/// synthesis; the egui thread only enqueues the newest pair.
///
/// Clones share the same worker, so the tuner and the Hear-to-Hear loop can
/// hold separate handles without ever opening two daemon sessions.
#[derive(Clone)]
pub struct DaemonAudition {
    shared: Arc<Shared>,
}

impl Default for DaemonAudition {
    fn default() -> Self {
        Self::new()
    }
}

impl DaemonAudition {
    pub fn new() -> Self {
        Self::with_launcher(default_host_launcher())
    }

    /// Build the backend around an explicit host launcher. The shipped binary
    /// uses [`SystemHost`]; tests inject a stub so they can exercise
    /// start-then-play without touching `systemctl` or spawning a daemon.
    pub fn with_launcher(launcher: Arc<dyn HostLauncher>) -> Self {
        Self::with_launcher_and_wait(launcher, HOST_START_WAIT)
    }

    /// Build the backend with an explicit readiness budget for a started host.
    /// The wait runs on the audition worker; tests use a short budget so a
    /// never-binding stub fails in milliseconds instead of a minute.
    pub fn with_launcher_and_wait(
        launcher: Arc<dyn HostLauncher>,
        host_start_wait: Duration,
    ) -> Self {
        let shared = Arc::new(Shared {
            endpoint: Mutex::new(Endpoint {
                control: None,
                connected: false,
                rate: FALLBACK_RATE_HZ,
            }),
            state: Mutex::new(State {
                job: None,
                running: false,
                shutdown: false,
                last_error: None,
            }),
            wake: Condvar::new(),
            launcher,
            host_start: Mutex::new(HostStart::default()),
            lease: Mutex::new(None),
            host_start_wait,
        });
        let weak = Arc::downgrade(&shared);
        // A failed spawn leaves every `present` refused: there is no worker to
        // synthesize or stream, so saying so is the honest state.
        if std::thread::Builder::new()
            .name("abras-audition".to_string())
            .spawn(move || run_worker(weak))
            .is_err()
        {
            lock(&shared.state).last_error =
                Some("the A/B playback worker could not be started".to_string());
        }
        Self { shared }
    }

    /// Point the backend at the daemon the app is currently talking to. Called
    /// once per frame; it only locks and compares, so it is cheap.
    pub fn set_endpoint(&self, control: Option<PathBuf>, connected: bool, sample_rate: u32) {
        let next = Endpoint {
            control,
            connected,
            rate: sample_rate.max(8_000),
        };
        let mut endpoint = lock(&self.shared.endpoint);
        if *endpoint != next {
            *endpoint = next;
        }
    }

    /// Take the last worker-side refusal for display in the status line.
    pub fn take_error(&self) -> Option<String> {
        lock(&self.shared.state).last_error.take()
    }

    /// True when no pair is queued or streaming. Test/observation only.
    #[cfg(test)]
    pub fn is_idle(&self) -> bool {
        let state = lock(&self.shared.state);
        state.job.is_none() && !state.running
    }

    /// True when this window started the audio host and may stop it. A host
    /// that was already serving when the window first looked is not owned.
    // Consumed by the status bar and by the Playback window's Stop control
    // (gui-wiring's region)
    pub fn owns_host(&self) -> bool {
        lock(&self.shared.lease).is_some()
    }

    /// What this window owns, for the status bar and the Playback window.
    pub fn host_lease_description(&self) -> Option<&'static str> {
        lock(&self.shared.lease)
            .as_ref()
            .map(|owned| owned.lease.description())
    }

    /// Stop the audio host this window started.
    ///
    /// `NotOwned` when there is no lease: the host was already serving before
    /// this window asked for one, so stopping it is not this window's call.
    /// A successful stop releases the lease; a failed stop keeps it so the
    /// operator can retry.
    ///
    /// This blocks for up to [`HOST_STOP_WAIT`] plus the shutdown reply
    /// deadline, so the Playback window must call it on a worker, never on the
    /// egui thread.
    // The Playback window's Stop control (gui-wiring's region) is the only
    // production caller; unit tests drive it until that wiring lands.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn stop_host(&self) -> Result<(), AuditionRefusal> {
        let owned = lock(&self.shared.lease).take();
        let Some(owned) = owned else {
            #[cfg(test)]
            {
                if sabotage_stop_foreign_host() {
                    // The old "stop whatever is there" behavior; L11 goes red.
                    return Ok(());
                }
            }
            return Err(AuditionRefusal::NotOwned);
        };
        #[cfg(test)]
        {
            if sabotage_skips_stop() {
                // Restore the lease so the red leg's ownership assertion is
                // about the skip, not a swallowed handle.
                let mut slot = lock(&self.shared.lease);
                if slot.is_none() {
                    *slot = Some(owned);
                }
                return Ok(());
            }
        }
        match self.shared.launcher.stop(&owned.control, &owned.lease) {
            Ok(()) => Ok(()),
            Err(error) => {
                let mut slot = lock(&self.shared.lease);
                if slot.is_none() {
                    *slot = Some(owned);
                }
                Err(error)
            }
        }
    }
}

impl DaemonAudition {
    /// Bring the audio host up for an explicit trial, loading `bundle` when
    /// one is supplied.
    ///
    /// The bundle is applied by a fresh start only: `abras-pipewire --bundle`
    /// is startup-only, so an already-serving host is used as it is and the
    /// bundle is not claimed to be applied. The request is remembered, so a
    /// later trial that finds the host down starts it with the same bundle.
    pub fn ensure_host_with_bundle(&self, bundle: Option<&Path>) -> Result<(), AuditionRefusal> {
        {
            let mut start = lock(&self.shared.host_start);
            start.bundle = bundle.map(Path::to_path_buf);
        }
        self.ensure_host()
    }

    /// Wait for the daemon's PCM plane to answer a completed `pcm_open`
    /// handshake, then close the probe session.
    ///
    /// This is the evidence behind a "daemon is ready" claim. A start request
    /// (`ensure_host*`) only asks the host to come up; the daemon binds its
    /// control/PCM sockets before building a preset room, so a bare connect
    /// proves nothing for minutes. The wait is bounded by the backend's
    /// host-start budget and must run off the egui thread: the Easy Mode
    /// live-playback step owns that worker. A host this window started that
    /// exits, refuses the handshake or never answers returns a typed
    /// [`AuditionRefusal`]; so does a host that was already serving but cannot
    /// be probed.
    #[cfg(unix)]
    pub fn wait_for_ready(&self) -> Result<HostReadiness, AuditionRefusal> {
        let endpoint = lock(&self.shared.endpoint).clone();
        let Some(control) = endpoint.control.as_deref() else {
            return Err(AuditionRefusal::NoDaemonSocket);
        };
        let pcm = crate::playback::pcm_socket_path(control);
        // A lease only names the host this window started for *this* control
        // socket; a trial that started a host elsewhere must not make an Easy
        // Mode start claim the bundle was applied here.
        let started_here = lock(&self.shared.lease).as_ref().is_some_and(|owned| {
            sabotage_lease_ignores_socket() || owned.control.as_path() == control
        });
        let wait = self.shared.host_start_wait;
        let deadline = Instant::now() + wait;
        loop {
            if lock(&self.shared.state).shutdown {
                return Err(AuditionRefusal::DaemonDown);
            }
            if started_here {
                let lease_state = lock(&self.shared.lease)
                    .as_ref()
                    .filter(|owned| {
                        sabotage_lease_ignores_socket() || owned.control.as_path() == control
                    })
                    .map(|owned| match &owned.lease {
                        HostLease::Unit => true,
                        HostLease::Spawned { child } => {
                            matches!(lock(child).try_wait(), Ok(None))
                        }
                    });
                match lease_state {
                    None => {
                        return Err(AuditionRefusal::HostStartFailed {
                            detail: format!(
                                "the host was stopped while waiting for its PCM handshake on `{}`",
                                pcm.display()
                            ),
                        });
                    }
                    Some(false) => {
                        return Err(AuditionRefusal::HostStartFailed {
                            detail: format!(
                                "the host exited before answering a PCM handshake on `{}`",
                                pcm.display()
                            ),
                        });
                    }
                    Some(true) => {}
                }
            }
            if sabotage_accepts_bare_connect_as_ready() && host_ready(&pcm) {
                // SABOTAGE (`ABRAS_SABOTAGE_AUDIBLE_BARE_CONNECT_READY=1`): the
                // old bare-connect readiness. The bound-but-unserved test goes
                // red with a fabricated success.
                return Ok(if started_here {
                    HostReadiness::Started
                } else {
                    HostReadiness::AlreadyServing
                });
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                let owner = if started_here {
                    "the audio host this window started"
                } else {
                    "the host already serving when this window looked"
                };
                return Err(AuditionRefusal::HostStartFailed {
                    detail: format!(
                        "{owner} did not answer a PCM handshake on `{}` within {} ms",
                        pcm.display(),
                        wait.as_millis()
                    ),
                });
            }
            let slice = remaining.min(HOST_HANDSHAKE_SLICE);
            match crate::playback::PcmSender::connect_with_timeout(control, endpoint.rate, slice) {
                Ok(sender) => {
                    // A completed handshake is the proof; the probe opens no
                    // audio and closes before sending a frame, which the daemon
                    // treats as a closed session.
                    drop(sender);
                    return Ok(if started_here {
                        HostReadiness::Started
                    } else {
                        HostReadiness::AlreadyServing
                    });
                }
                // The daemon answered and refused: it is serving, but this
                // client cannot stream. Surface its own words.
                Err(crate::playback::PlaybackError::Refused(detail)) => {
                    return Err(AuditionRefusal::HostStartFailed {
                        detail: format!("the daemon refused the PCM handshake: {detail}"),
                    });
                }
                // Not bound yet, or bound but not answering yet: retry.
                Err(_) => std::thread::sleep(HOST_RETRY_PAUSE),
            }
        }
    }

    /// Non-Unix hosts have no daemon PCM plane, so readiness cannot be proven
    /// there (the Windows WASAPI backend is not wired yet).
    #[cfg(not(unix))]
    pub fn wait_for_ready(&self) -> Result<HostReadiness, AuditionRefusal> {
        Err(AuditionRefusal::Unsupported {
            detail: "the daemon PCM data plane is Unix-only; readiness cannot be proven on this host",
        })
    }

    /// Start the host when its PCM plane is not already serving.
    ///
    /// Blocks: the readiness probe is a connect and the launch may run
    /// `systemctl`. It runs on the audition worker (a trial) or a plan worker
    /// (a bundle start), never on the egui thread. The bounded wait for the
    /// plane then belongs to [`wait_for_host_ready`], so a slow preset-room
    /// build neither blocks a frame nor gets the child killed by an arbitrary
    /// deadline. A live child this window already started is reused instead of
    /// spawning a second daemon on the same socket.
    fn ensure_host(&self) -> Result<(), AuditionRefusal> {
        ensure_host(&self.shared)
    }

    /// Enqueue the newest job.
    ///
    /// Nothing blocking runs here: the endpoint is only read, and the host
    /// start (a connect probe plus a possible `systemctl` spawn) belongs to the
    /// worker, which reports its refusal through [`DaemonAudition::take_error`].
    fn enqueue(&self, job: Job) -> Result<(), AuditionRefusal> {
        if lock(&self.shared.endpoint).control.is_none() {
            return Err(AuditionRefusal::NoDaemonSocket);
        }
        let mut state = lock(&self.shared.state);
        if state.shutdown {
            return Err(AuditionRefusal::DaemonDown);
        }
        // The newest job wins: a listener who changes their mind should hear
        // the next trial, not a backlog of stale ones.
        state.job = Some(job);
        drop(state);
        self.shared.wake.notify_one();
        Ok(())
    }

    /// Play one caller-built program unchanged on the audition worker.
    ///
    /// This is the ABX seam: blind trials present exactly one side, not an A/B
    /// pair. The program must carry the endpoint's sample rate; the worker
    /// refuses a mismatch with [`AuditionRefusal::InvalidProgram`]. The same
    /// host-start policy as [`AuditionPlayback::present`] applies, because both
    /// go through [`DaemonAudition::enqueue`].
    pub fn present_program(&self, program: PcmProgram) -> Result<(), AuditionRefusal> {
        self.enqueue(Job::Program(program))
    }
}

impl AuditionPlayback for DaemonAudition {
    fn present(&self, pair: AuditionPair) -> Result<(), AuditionRefusal> {
        self.enqueue(Job::Pair(pair))
    }
}

/// Start the host when its PCM plane is not already serving. The worker-side
/// body of [`DaemonAudition::ensure_host`]: it blocks on a connect and possibly
/// on `systemctl`, so it must never run on the egui thread.
fn ensure_host(shared: &Shared) -> Result<(), AuditionRefusal> {
    let endpoint = lock(&shared.endpoint).clone();
    let Some(control) = endpoint.control else {
        return Err(AuditionRefusal::NoDaemonSocket);
    };
    let pcm = crate::playback::pcm_socket_path(&control);
    if host_ready(&pcm) {
        return Ok(());
    }
    if sabotage_skips_host_start() {
        // The old refusal, preserved for the sabotage leg: without the
        // start attempt a missing host is a dead control.
        return Err(if endpoint.connected {
            AuditionRefusal::PcmUnavailable { path: pcm }
        } else {
            AuditionRefusal::DaemonDown
        });
    }
    {
        let lease = lock(&shared.lease);
        // A pending lease for another control socket is not this start's
        // host: the work-dir daemon must still be launched.
        if let Some(owned) = lease
            .as_ref()
            .filter(|owned| sabotage_lease_ignores_socket() || owned.control.as_path() == control)
        {
            let pending = match &owned.lease {
                // A child that is still running keeps its chance: the next
                // trial must not spawn a second daemon on the same socket.
                HostLease::Spawned { child } => matches!(lock(child).try_wait(), Ok(None)),
                // A service start is re-requested once its budget is spent
                // (`enable --now` is idempotent), never on every trial.
                HostLease::Unit => Instant::now() < owned.ready_by,
            };
            if pending {
                // Still building: the worker keeps waiting on the same host.
                return Ok(());
            }
        }
    }
    let bundle = lock(&shared.host_start).bundle.clone();
    let lease = shared.launcher.launch(&control, bundle.as_deref())?;
    *lock(&shared.lease) = Some(OwnedHost {
        control,
        lease,
        ready_by: Instant::now() + shared.host_start_wait,
    });
    Ok(())
}

fn run_worker(shared: Weak<Shared>) {
    loop {
        // Hold the strong reference only while doing work, so dropping the
        // last external handle lets the worker notice and exit.
        let Some(shared) = shared.upgrade() else {
            return;
        };
        let mut job = {
            let mut state = lock(&shared.state);
            loop {
                if state.shutdown {
                    return;
                }
                if let Some(job) = state.job.take() {
                    state.running = true;
                    break job;
                }
                let (next, _) = shared
                    .wake
                    .wait_timeout(state, WORKER_POLL)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                state = next;
            }
        };
        let endpoint = lock(&shared.endpoint).clone();
        // The host start belongs to this worker: a trial click only enqueues.
        // A refusal (a dead launcher, an unconnected daemon) is reported below
        // through `last_error` instead of blocking the egui thread.
        let result = match ensure_host(&shared) {
            Ok(()) => loop {
                match wait_for_host_ready(&shared, &endpoint) {
                    // A newer trial replaced the one being waited for: the
                    // newest job wins, exactly as it does in the queue.
                    Ok(ReadyAction::NewerJob(newer)) => job = newer,
                    // The readiness handshake is the session the trial streams
                    // on: one trial, one PCM session.
                    #[cfg(unix)]
                    Ok(ReadyAction::Session(sender)) => break stream_job(&endpoint, job, sender),
                    Ok(ReadyAction::Connect) => break play_job(&endpoint, job),
                    Err(error) => break Err(error),
                }
            },
            Err(error) => Err(error),
        };
        if matches!(result, Err(AuditionRefusal::HostStartFailed { .. }))
            && sabotage_drops_lease_on_failed_start()
            && let Some(owned) = lock(&shared.lease).take()
        {
            let _ = shared.launcher.stop(&owned.control, &owned.lease);
        }
        let mut state = lock(&shared.state);
        state.running = false;
        if let Err(error) = result {
            state.last_error = Some(error.to_string());
        }
    }
}

/// What the worker should do after a readiness check.
enum ReadyAction {
    /// A newer trial replaced the one being waited for.
    NewerJob(Job),
    /// Unix: a PCM session whose handshake completed; the trial streams on it.
    #[cfg(unix)]
    Session(crate::playback::PcmSender),
    /// No start of this window is in flight, so connect inside [`play_job`]
    /// and let a dead session report its own typed transport refusal.
    Connect,
}

/// Wait, off the caller's thread, for the audio host's PCM server to answer a
/// handshake after this window asked it to start.
///
/// A completed handshake is the only proof of readiness: the daemon binds its
/// control/PCM reservations before a preset-room build, so a bare connect
/// succeeds into the listen backlog for minutes while nothing is answered.
/// Each attempt waits at most [`HOST_HANDSHAKE_SLICE`] and the remaining
/// budget is retried; the returned sender is the session the trial streams on.
/// The lease is deliberately left in place on failure: the child may still be
/// building its room, and a later Stop must be able to reach it.
#[cfg(unix)]
fn wait_for_host_ready(
    shared: &Shared,
    endpoint: &Endpoint,
) -> Result<ReadyAction, AuditionRefusal> {
    let Some(control) = endpoint.control.as_deref() else {
        return Err(AuditionRefusal::NoDaemonSocket);
    };
    let pcm = crate::playback::pcm_socket_path(control);
    if lock(&shared.lease).is_none() {
        // Nothing this window started is pending: a probe that fails here is a
        // dead session, which the stream reports with its own typed refusal.
        return Ok(ReadyAction::Connect);
    }
    let wait = shared.host_start_wait;
    let deadline = Instant::now() + wait;
    loop {
        {
            let mut state = lock(&shared.state);
            if state.shutdown {
                return Err(AuditionRefusal::DaemonDown);
            }
            if let Some(job) = state.job.take() {
                return Ok(ReadyAction::NewerJob(job));
            }
        }
        // A Stop can release the lease while this wait is in flight.
        let lease_state = lock(&shared.lease)
            .as_ref()
            .map(|owned| match &owned.lease {
                HostLease::Unit => true,
                HostLease::Spawned { child } => matches!(lock(child).try_wait(), Ok(None)),
            });
        match lease_state {
            None => return Ok(ReadyAction::Connect),
            Some(false) => {
                return Err(AuditionRefusal::HostStartFailed {
                    detail: format!(
                        "the host exited before answering a PCM handshake on `{}`",
                        pcm.display()
                    ),
                });
            }
            Some(true) => {}
        }
        if sabotage_accepts_bare_connect_as_ready() && host_ready(&pcm) {
            // SABOTAGE (`ABRAS_SABOTAGE_AUDIBLE_BARE_CONNECT_READY=1`): the old
            // bare-connect readiness. The reservation answers a connect into
            // the backlog minutes before the server accepts, so a test that
            // expects the typed start failure goes red.
            return Ok(ReadyAction::Connect);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(AuditionRefusal::HostStartFailed {
                detail: format!(
                    "the host did not answer a PCM handshake on `{}` within {} ms",
                    pcm.display(),
                    wait.as_millis()
                ),
            });
        }
        let slice = remaining.min(HOST_HANDSHAKE_SLICE);
        match crate::playback::PcmSender::connect_with_timeout(control, endpoint.rate, slice) {
            Ok(sender) => return Ok(ReadyAction::Session(sender)),
            // A daemon that answers and refuses is not starting: fail now.
            Err(crate::playback::PlaybackError::Refused(detail)) => {
                return Err(AuditionRefusal::HostStartFailed {
                    detail: format!("the daemon refused the PCM handshake: {detail}"),
                });
            }
            // Not bound yet, or bound but not serving yet: retry.
            Err(_) => {
                let state = lock(&shared.state);
                let _ = shared.wake.wait_timeout(state, HOST_RETRY_PAUSE);
            }
        }
    }
}

#[cfg(not(unix))]
fn wait_for_host_ready(
    _shared: &Shared,
    _endpoint: &Endpoint,
) -> Result<ReadyAction, AuditionRefusal> {
    Ok(ReadyAction::Connect)
}

#[cfg(unix)]
fn build_job_program(endpoint: &Endpoint, job: Job) -> Result<PcmProgram, AuditionRefusal> {
    let program = match job {
        Job::Pair(pair) => build_program(&pair, endpoint.rate)?,
        Job::Program(program) => {
            if program.sample_rate != endpoint.rate {
                return Err(AuditionRefusal::InvalidProgram {
                    detail: format!(
                        "program is {} Hz but the daemon endpoint is {} Hz",
                        program.sample_rate, endpoint.rate
                    ),
                });
            }
            program
        }
    };
    Ok(program)
}

#[cfg(unix)]
fn play_job(endpoint: &Endpoint, job: Job) -> Result<(), AuditionRefusal> {
    let program = build_job_program(endpoint, job)?;
    let Some(control) = endpoint.control.as_deref() else {
        return Err(AuditionRefusal::NoDaemonSocket);
    };
    let mut sender = crate::playback::PcmSender::connect(control, program.sample_rate)
        .map_err(map_playback_error)?;
    stream_program(&mut sender, &program)
}

/// Build the program for `job` and stream it on a session whose handshake the
/// readiness wait already completed.
#[cfg(unix)]
fn stream_job(
    endpoint: &Endpoint,
    job: Job,
    mut sender: crate::playback::PcmSender,
) -> Result<(), AuditionRefusal> {
    let program = build_job_program(endpoint, job)?;
    stream_program(&mut sender, &program)
}

#[cfg(unix)]
fn stream_program(
    sender: &mut crate::playback::PcmSender,
    program: &PcmProgram,
) -> Result<(), AuditionRefusal> {
    for chunk in program
        .samples
        .chunks(crate::playback::PCM_CHUNK_FRAMES * 2)
    {
        sender.send_blocking(chunk).map_err(map_playback_error)?;
    }
    // Keep the session open for the queued tail. The daemon drops whatever is
    // still queued when the client closes, so closing immediately would cut
    // the end of side B; the sleep runs on the worker, never on the UI thread.
    std::thread::sleep(SESSION_HOLD);
    Ok(())
}

#[cfg(not(unix))]
fn play_job(_endpoint: &Endpoint, _job: Job) -> Result<(), AuditionRefusal> {
    Err(AuditionRefusal::Unsupported {
        detail: "the daemon PCM data plane is Unix-only; live Windows playback needs the WASAPI daemon",
    })
}

#[cfg(unix)]
fn map_playback_error(error: crate::playback::PlaybackError) -> AuditionRefusal {
    use crate::playback::PlaybackError;
    match error {
        PlaybackError::Refused(detail) => AuditionRefusal::Refused { detail },
        PlaybackError::Socket { path, detail } => AuditionRefusal::Transport {
            detail: format!("{}: {detail}", path.display()),
        },
        PlaybackError::Transport(detail) => AuditionRefusal::Transport { detail },
        other => AuditionRefusal::Transport {
            detail: other.to_string(),
        },
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::{Duration, Instant};

    const OPEN_REPLY: &str = "{\"v\":1,\"ok\":true,\"pcm\":{\"rate\":48000,\"channels\":2,\
                              \"format\":\"f32le\",\"max_payload_bytes\":65536,\
                              \"queue_frames\":8192}}\n";

    fn scratch_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "abras-audition-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create the audition scratch dir");
        dir
    }

    fn read_line(stream: &mut UnixStream) -> Option<Vec<u8>> {
        let mut line = Vec::new();
        let mut byte = [0u8; 1];
        loop {
            match stream.read(&mut byte) {
                Ok(0) => return None,
                Ok(_) if byte[0] == b'\n' => return Some(line),
                Ok(_) if line.len() < 64 * 1024 => line.push(byte[0]),
                Ok(_) => return None,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return None,
            }
        }
    }

    fn read_exact(stream: &mut UnixStream, buf: &mut [u8]) -> bool {
        let mut filled = 0;
        while filled < buf.len() {
            match stream.read(&mut buf[filled..]) {
                Ok(0) => return false,
                Ok(count) => filled += count,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return false,
            }
        }
        true
    }

    /// One accepted PCM session: answer the handshake, then record every audio
    /// sample until the client closes. Returns false when the accept loop
    /// itself must stop.
    fn serve_session(
        mut stream: UnixStream,
        samples: &Mutex<Vec<f32>>,
        sessions: &AtomicUsize,
    ) -> bool {
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");
        let Some(line) = read_line(&mut stream) else {
            return true;
        };
        let handshake: serde_json::Value =
            serde_json::from_slice(&line).expect("the handshake is JSON");
        assert_eq!(handshake["v"], 1, "handshake version");
        assert_eq!(handshake["rate"], 48_000);
        assert_eq!(handshake["channels"], 2);
        stream
            .write_all(OPEN_REPLY.as_bytes())
            .expect("write the handshake reply");
        sessions.fetch_add(1, Ordering::SeqCst);
        loop {
            let mut header = [0u8; crate::playback::PCM_HEADER_BYTES];
            if !read_exact(&mut stream, &mut header) {
                return true;
            }
            assert_eq!(&header[..4], &crate::playback::PCM_MAGIC, "frame magic");
            let kind = header[4];
            let rate = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
            assert_eq!(rate, 48_000, "frame sample rate");
            let frames = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
            let payload = u32::from_le_bytes([header[16], header[17], header[18], header[19]]);
            let mut body = vec![0u8; payload as usize];
            if !read_exact(&mut stream, &mut body) {
                return true;
            }
            assert_eq!(kind, 0, "the audition backend sends audio frames only");
            assert_eq!(payload as usize, frames as usize * 8, "stereo f32 payload");
            samples.lock().unwrap().extend(
                body.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| f32::from_le_bytes(*bytes)),
            );
        }
    }

    /// A stand-in for the daemon's v1 PCM plane: binds the sibling socket the
    /// real daemon binds, answers the handshake, and records the samples of
    /// every session it accepts.
    struct MockPcm {
        dir: PathBuf,
        control: PathBuf,
        samples: Arc<Mutex<Vec<f32>>>,
        sessions: Arc<AtomicUsize>,
        stop: Arc<AtomicBool>,
        finished: mpsc::Receiver<()>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl MockPcm {
        /// A host that is already serving: the socket exists and accepts
        /// before this returns, so a trial never mistakes it for a down host.
        fn start(tag: &str) -> Self {
            let mock = Self::start_delayed(tag, Duration::ZERO);
            let pcm = crate::playback::pcm_socket_path(mock.control());
            let deadline = Instant::now() + Duration::from_secs(2);
            while Instant::now() < deadline {
                if std::os::unix::net::UnixStream::connect(&pcm).is_ok() {
                    return mock;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            panic!("the fake PCM socket did not start accepting");
        }

        /// A host that binds `delay` after this returns: the start-then-play
        /// test measures the bounded readiness wait against it.
        fn start_delayed(tag: &str, delay: Duration) -> Self {
            let dir = scratch_dir(tag);
            let control = dir.join("abras-pipewire.sock");
            let path = crate::playback::pcm_socket_path(&control);
            let samples = Arc::new(Mutex::new(Vec::new()));
            let sessions = Arc::new(AtomicUsize::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let (finished_tx, finished) = mpsc::channel();
            let recorded = samples.clone();
            let accepted = sessions.clone();
            let stopping = stop.clone();
            let thread = std::thread::spawn(move || {
                if !delay.is_zero() {
                    std::thread::sleep(delay);
                }
                let listener = UnixListener::bind(&path).expect("bind the fake PCM socket");
                listener.set_nonblocking(true).expect("nonblocking accept");
                loop {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            stream.set_nonblocking(false).expect("blocking session");
                            serve_session(stream, &recorded, &accepted);
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            if stopping.load(Ordering::SeqCst) {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => break,
                    }
                }
                let _ = finished_tx.send(());
            });
            Self {
                dir,
                control,
                samples,
                sessions,
                stop,
                finished,
                thread: Some(thread),
            }
        }

        fn control(&self) -> &Path {
            &self.control
        }

        fn sessions(&self) -> usize {
            self.sessions.load(Ordering::SeqCst)
        }

        fn samples(&self) -> Vec<f32> {
            self.samples.lock().unwrap().clone()
        }

        /// Bounded wait for at least `frames` interleaved stereo frames.
        fn wait_for_frames(&self, frames: usize) {
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                if self.samples.lock().unwrap().len() / 2 >= frames {
                    return;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            panic!(
                "the fake daemon saw {} of {frames} frames in 5 s",
                self.samples.lock().unwrap().len() / 2
            );
        }
    }

    impl Drop for MockPcm {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            // The client closes its session right after SESSION_HOLD; the
            // bounded channel makes a stuck accept loop visible instead of
            // hanging the test binary.
            let _ = self.finished.recv_timeout(Duration::from_secs(6));
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// A stand-in for the daemon's control socket: accepts one connection,
    /// records the request line, answers with an ok snapshot, then stops.
    struct MockControl {
        dir: PathBuf,
        control: PathBuf,
        line: Arc<Mutex<Option<String>>>,
        stop: Arc<AtomicBool>,
        finished: mpsc::Receiver<()>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl MockControl {
        fn start(tag: &str) -> Self {
            let dir = scratch_dir(tag);
            let control = dir.join("abras-pipewire.sock");
            let listener = UnixListener::bind(&control).expect("bind the fake control socket");
            listener
                .set_nonblocking(true)
                .expect("nonblocking control accept");
            let line = Arc::new(Mutex::new(None));
            let recorded = line.clone();
            let stop = Arc::new(AtomicBool::new(false));
            let stopping = stop.clone();
            let (finished_tx, finished) = mpsc::channel();
            let thread = std::thread::spawn(move || {
                loop {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            stream
                                .set_read_timeout(Some(Duration::from_secs(2)))
                                .expect("read timeout");
                            if let Some(bytes) = read_line(&mut stream) {
                                *recorded.lock().expect("line log") = String::from_utf8(bytes).ok();
                            }
                            let _ = stream.write_all(b"{\"v\":1,\"ok\":true,\"state\":{}}\n");
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            if stopping.load(Ordering::SeqCst) {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => break,
                    }
                }
                let _ = finished_tx.send(());
            });
            Self {
                dir,
                control,
                line,
                stop,
                finished,
                thread: Some(thread),
            }
        }

        fn control(&self) -> &Path {
            &self.control
        }

        fn request_line(&self) -> String {
            self.line
                .lock()
                .expect("line log")
                .clone()
                .expect("the stop request line")
        }
    }

    impl Drop for MockControl {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            let _ = self.finished.recv_timeout(Duration::from_secs(3));
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// One recorded host-start request: control socket and bundle.
    type LaunchCall = (PathBuf, Option<PathBuf>);

    /// One recorded stop request: control socket and the lease it was given.
    type StopCall = (PathBuf, HostLease);

    /// A host launcher a test can observe and control: every call is recorded
    /// and returns the programmed outcome.
    struct StubHost {
        calls: Arc<Mutex<Vec<LaunchCall>>>,
        stops: Arc<Mutex<Vec<StopCall>>>,
        outcome: Result<HostLease, AuditionRefusal>,
        stop_outcome: Result<(), AuditionRefusal>,
    }

    impl HostLauncher for StubHost {
        fn launch(
            &self,
            control: &Path,
            bundle: Option<&Path>,
        ) -> Result<HostLease, AuditionRefusal> {
            self.calls
                .lock()
                .expect("launch log")
                .push((control.to_path_buf(), bundle.map(Path::to_path_buf)));
            self.outcome.clone()
        }

        fn stop(&self, control: &Path, lease: &HostLease) -> Result<(), AuditionRefusal> {
            self.stops
                .lock()
                .expect("stop log")
                .push((control.to_path_buf(), lease.clone()));
            self.stop_outcome.clone()
        }
    }

    /// The stub plus its two logs, so a stop test reads its own records.
    struct StubRecorder {
        host: Arc<dyn HostLauncher>,
        launches: Arc<Mutex<Vec<LaunchCall>>>,
        stops: Arc<Mutex<Vec<StopCall>>>,
    }

    fn stub_host(
        outcome: Result<HostLease, AuditionRefusal>,
    ) -> (Arc<dyn HostLauncher>, Arc<Mutex<Vec<LaunchCall>>>) {
        let stub = stub_host_recording(outcome, Ok(()));
        (stub.host, stub.launches)
    }

    fn stub_host_recording(
        outcome: Result<HostLease, AuditionRefusal>,
        stop_outcome: Result<(), AuditionRefusal>,
    ) -> StubRecorder {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let stops = Arc::new(Mutex::new(Vec::new()));
        StubRecorder {
            host: Arc::new(StubHost {
                calls: calls.clone(),
                stops: stops.clone(),
                outcome,
                stop_outcome,
            }),
            launches: calls,
            stops,
        }
    }

    /// A lease around a real, harmless stand-in process. Stop tests must never
    /// spawn the daemon; `sleep` lets `try_wait` observe a live child and the
    /// kill backstop reap it deterministically.
    fn spawned_lease() -> HostLease {
        let child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("spawn the stand-in host process");
        spawned_lease_from(child)
    }

    fn spawned_lease_from(child: std::process::Child) -> HostLease {
        HostLease::Spawned {
            child: Arc::new(Mutex::new(child)),
        }
    }

    fn reap_lease(lease: &HostLease) {
        if let HostLease::Spawned { child } = lease {
            let mut child = lock(child);
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    /// Poll the launch log until the worker has made `expected` host-start
    /// attempts. The start runs on the audition worker (a trial click only
    /// enqueues), so reading the log the instant `present` returns would race
    /// the worker.
    fn wait_for_launches(calls: &Arc<Mutex<Vec<LaunchCall>>>, expected: usize) {
        let deadline = Instant::now() + Duration::from_secs(12);
        while Instant::now() < deadline {
            if calls.lock().expect("launch log").len() >= expected {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!(
            "the worker made {} host-start attempts, expected at least {expected}",
            calls.lock().expect("launch log").len()
        );
    }

    /// One function's source text, from its `fn` line through its closing
    /// brace, so a structural assertion cannot drift into a neighbouring item.
    fn fn_source(name: &str) -> &'static str {
        let src = include_str!("audition.rs");
        let method = format!("    fn {name}(");
        let free = format!("\nfn {name}(");
        let (start, end) = if let Some(index) = src.find(&method) {
            (index, "\n    }\n")
        } else if let Some(index) = src.find(&free) {
            (index + 1, "\n}\n")
        } else {
            panic!("`{name}` is gone from audition.rs");
        };
        let after = &src[start..];
        let len = after
            .find(end)
            .map(|index| index + end.len())
            .unwrap_or(after.len());
        &src[start..start + len]
    }

    /// Poll `take_error` until the worker reports something or the budget runs
    /// out: a failed start or a dead stream is discovered asynchronously, by
    /// design.
    fn wait_for_reported_error(audition: &DaemonAudition) -> Option<String> {
        let deadline = Instant::now() + Duration::from_secs(12);
        while Instant::now() < deadline {
            if let Some(reported) = audition.take_error() {
                return Some(reported);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        None
    }

    /// A host that serves exactly the readiness probe, then vanishes: the
    /// trial is enqueued but the worker's session cannot complete.
    struct FlakyPcm {
        dir: PathBuf,
        control: PathBuf,
        finished: mpsc::Receiver<()>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl FlakyPcm {
        fn start(tag: &str) -> Self {
            let dir = scratch_dir(tag);
            let control = dir.join("abras-pipewire.sock");
            let path = crate::playback::pcm_socket_path(&control);
            let listener = UnixListener::bind(&path).expect("bind the flaky socket");
            let (finished_tx, finished) = mpsc::channel();
            let thread = std::thread::spawn(move || {
                if let Ok((stream, _)) = listener.accept() {
                    drop(stream);
                }
                drop(listener);
                let _ = finished_tx.send(());
            });
            Self {
                dir,
                control,
                finished,
                thread: Some(thread),
            }
        }

        fn control(&self) -> &Path {
            &self.control
        }
    }

    impl Drop for FlakyPcm {
        fn drop(&mut self) {
            let _ = self.finished.recv_timeout(Duration::from_secs(3));
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn region_rms(samples: &[f32], start_frame: usize, frames: usize) -> f64 {
        let start = start_frame * 2;
        let end = start + frames * 2;
        let region = &samples[start..end];
        let sum: f64 = region
            .iter()
            .map(|&sample| f64::from(sample) * f64::from(sample))
            .sum();
        (sum / region.len() as f64).sqrt()
    }

    #[test]
    fn canal_pair_streams_side_a_then_side_b_through_the_pcm_plane() {
        let rate = 48_000;
        let mock = MockPcm::start("canal-pair");
        let audition = DaemonAudition::new();
        audition.set_endpoint(Some(mock.control().to_path_buf()), true, rate);
        audition
            .present(AuditionPair::CanalPeak { gain_db: -6.0 })
            .expect("the fake daemon is reachable");

        let program = canal_program(-6.0, rate).expect("canal program");
        mock.wait_for_frames(program.frames());
        let samples = mock.samples();
        let side = seconds_to_frames(SEGMENT_SECONDS, rate);
        let gap = seconds_to_frames(GAP_SECONDS, rate);
        let b_start = side + gap;
        let b_end = b_start + side;
        assert!(
            samples.len() / 2 >= b_end,
            "side B was not streamed: {} frames, expected {b_end}",
            samples.len() / 2
        );
        assert_eq!(mock.sessions(), 1, "one rehearsal per pair");

        let rms_a = region_rms(&samples, 0, side);
        let rms_b = region_rms(&samples, b_start, side);
        assert!(rms_a > 0.0 && rms_b > 0.0, "both sides must be audible");
        let expected = 10.0_f64.powf(-6.0 / 20.0);
        let ratio = rms_a / rms_b;
        assert!(
            (ratio - expected).abs() < 0.01,
            "side A must carry the trial gain: ratio {ratio:.4}, expected {expected:.4}"
        );
    }

    #[test]
    fn anatomy_pair_streams_equal_loudness_candidates() {
        let rate = 48_000;
        let a = AnatomyParams {
            head_radius_m: 0.076,
            torso_height_m: 0.22,
            pinna_shelf_db: -2.5,
        };
        let b = AnatomyParams {
            head_radius_m: 0.099,
            torso_height_m: 0.33,
            pinna_shelf_db: 2.5,
        };
        let one = anatomy_program(a, b, rate).expect("anatomy program");
        let two = anatomy_program(a, b, rate).expect("anatomy program again");
        assert_eq!(one, two, "the anatomy program must be deterministic");

        let gap = seconds_to_frames(GAP_SECONDS, rate);
        let tail = seconds_to_frames(TAIL_SECONDS, rate);
        let side = (one.frames() - gap - tail) / 2;
        let b_start = side + gap;
        let rms_a = region_rms(&one.samples, 0, side);
        let rms_b = region_rms(&one.samples, b_start, side);
        for (name, rms) in [("A", rms_a), ("B", rms_b)] {
            assert!(
                (rms - ANATOMY_RMS).abs() / ANATOMY_RMS < 0.01,
                "candidate {name} RMS {rms:.5} is not the common target {ANATOMY_RMS:.5}"
            );
        }

        let mut candidate_delta = 0.0_f64;
        let mut lateral = 0.0_f64;
        for frame in 0..side {
            let l = f64::from(one.samples[frame * 2]);
            let r = f64::from(one.samples[frame * 2 + 1]);
            let b_l = f64::from(one.samples[(b_start + frame) * 2]);
            candidate_delta += (l - b_l).abs();
            lateral += (l - r).abs();
        }
        assert!(
            candidate_delta / side as f64 > 1e-4,
            "candidates A and B must sound different"
        );
        assert!(
            lateral / side as f64 > 1e-5,
            "the 30-degree probe must reach the two ears differently"
        );
    }

    #[test]
    fn refuses_without_a_resolved_socket() {
        let (host, calls) = stub_host(Ok(HostLease::Unit));
        let audition = DaemonAudition::with_launcher(host);
        assert_eq!(
            audition.present(AuditionPair::CanalPeak { gain_db: 0.0 }),
            Err(AuditionRefusal::NoDaemonSocket)
        );
        assert_eq!(
            calls.lock().expect("launch log").len(),
            0,
            "no socket, nothing to start"
        );
    }

    /// A trial click never starts the host on the caller's thread: it enqueues,
    /// the worker attempts the launch, and the refusal arrives through
    /// `take_error` naming the launcher's typed reason.
    #[test]
    fn a_disconnected_trial_click_enqueues_and_the_worker_reports_the_refusal() {
        let dir = scratch_dir("daemon-down");
        let (host, calls) = stub_host(Err(AuditionRefusal::DaemonDown));
        let audition = DaemonAudition::with_launcher(host);
        audition.set_endpoint(Some(dir.join("abras-pipewire.sock")), false, 48_000);
        let pressed = Instant::now();
        audition
            .present(AuditionPair::CanalPeak { gain_db: 0.0 })
            .expect("the trial enqueues without running the launcher here");
        assert!(
            pressed.elapsed() < Duration::from_millis(250),
            "the launcher must not run on the caller's thread: {:?}",
            pressed.elapsed()
        );
        let error = wait_for_reported_error(&audition).expect("the worker reports the refusal");
        assert!(
            error.contains(&AuditionRefusal::DaemonDown.to_string()),
            "the refusal must keep the launcher's typed reason: {error}"
        );
        assert_eq!(
            calls.lock().expect("launch log").len(),
            1,
            "the worker attempts the host before refusing"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The trial click must not touch the host: `enqueue` only records the job
    /// and wakes the worker, whose `ensure_host` owns the readiness probe and
    /// the launcher call. The behaviour half is
    /// `a_disconnected_trial_click_enqueues_and_the_worker_reports_the_refusal`
    /// (present returns under 250 ms with a launcher that refuses); this pins
    /// the split so a future edit cannot move the probe back onto the caller.
    #[test]
    fn the_trial_click_never_probes_or_launches_the_host() {
        let enqueue = fn_source("enqueue");
        assert!(
            !enqueue.contains("ensure_host"),
            "enqueue must not start the host on the caller's thread"
        );
        assert!(
            !enqueue.contains("launcher.launch"),
            "enqueue must not spawn the host on the caller's thread"
        );
        let worker = fn_source("run_worker");
        assert!(
            worker.contains("ensure_host(&shared)"),
            "the worker must own the host start"
        );
    }

    /// A start that never opens its PCM plane must end in a typed failure, not
    /// a hang or a refund: the wait runs on the worker (the egui thread
    /// returns at once), `take_error` names it, and the still-building child
    /// stays leased so a later Stop can reach it.
    ///
    /// SABOTAGE `ABRAS_SABOTAGE_AUDIBLE_LEASE_DROPPED=1` drops and stops the
    /// lease on the failed wait, so the ownership assertion goes red.
    #[test]
    fn a_host_that_never_opens_its_pcm_plane_reports_and_keeps_its_lease() {
        let dir = scratch_dir("no-pcm");
        let control = dir.join("abras-pipewire.sock");
        // The stub reports a successful start, but nothing ever binds the PCM
        // socket; the bounded wait must end in a typed failure, not a hang.
        let lease = spawned_lease();
        let (host, calls) = stub_host(Ok(lease.clone()));
        let audition = DaemonAudition::with_launcher_and_wait(host, Duration::from_millis(150));
        audition.set_endpoint(Some(control), true, 48_000);
        audition
            .present(AuditionPair::CanalPeak { gain_db: 0.0 })
            .expect("the trial asks for the start instead of blocking on it");
        wait_for_launches(&calls, 1);
        let error =
            wait_for_reported_error(&audition).expect("the worker reports the failed start");
        assert!(
            error.contains("did not answer a PCM handshake"),
            "the refusal should name the readiness wait: {error}"
        );
        assert!(
            audition.owns_host(),
            "a child that may still bind must stay leased"
        );
        assert_eq!(
            audition.stop_host(),
            Ok(()),
            "a later Stop must reach the still-building child"
        );
        assert!(
            !audition.owns_host(),
            "a successful stop releases the lease"
        );
        reap_lease(&lease);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The daemon binds its PCM reservation before a preset-room build, so a
    /// bare connect succeeds while nothing is answered. Readiness must be a
    /// completed handshake: with a 5 s budget the trial fails typed, keeps the
    /// lease, and never reports a transport refusal.
    ///
    /// SABOTAGE `ABRAS_SABOTAGE_AUDIBLE_BARE_CONNECT_READY=1` restores
    /// bare-connect readiness, so the trial streams against the unserved
    /// socket and reports the transport refusal instead: this test goes red.
    #[test]
    fn a_bound_but_unserved_pcm_plane_fails_typed_within_the_budget() {
        let dir = scratch_dir("bound-unserved");
        let control = dir.join("abras-pipewire.sock");
        let pcm = crate::playback::pcm_socket_path(&control);
        let lease = spawned_lease();
        let stub = stub_host_recording(Ok(lease.clone()), Ok(()));
        let audition = DaemonAudition::with_launcher_and_wait(stub.host, Duration::from_secs(5));
        audition.set_endpoint(Some(control), true, 48_000);
        // The start is requested while no socket exists, so the lease is ours.
        audition
            .ensure_host_with_bundle(None)
            .expect("the start request is accepted");
        // Then the reservation appears but is never served: connect succeeds,
        // the handshake does not.
        let _listener =
            std::os::unix::net::UnixListener::bind(&pcm).expect("bind the unserved PCM plane");
        let pressed = Instant::now();
        audition
            .present(AuditionPair::CanalPeak { gain_db: 0.0 })
            .expect("the trial is enqueued");
        assert!(
            pressed.elapsed() < Duration::from_millis(250),
            "the egui thread must not wait for the handshake: {:?}",
            pressed.elapsed()
        );
        let error =
            wait_for_reported_error(&audition).expect("the worker reports the unserved plane");
        assert!(
            error.contains("did not answer a PCM handshake"),
            "the failure must be the typed start failure: {error}"
        );
        assert!(
            !error.contains("A/B stream"),
            "a bare connect is not readiness: {error}"
        );
        assert!(
            audition.owns_host(),
            "the still-building child stays leased"
        );
        assert_eq!(audition.stop_host(), Ok(()), "a later Stop reaches it");
        reap_lease(&lease);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `wait_for_ready` is the typed evidence behind an Easy Mode "daemon
    /// ready" claim: a bound-but-unserved reservation must never satisfy it.
    ///
    /// SABOTAGE `ABRAS_SABOTAGE_AUDIBLE_BARE_CONNECT_READY=1` restores the old
    /// bare-connect readiness, so this test goes red with a fabricated `Ok`.
    #[test]
    fn wait_for_ready_rejects_a_bound_but_unserved_plane() {
        let dir = scratch_dir("wait-ready-unserved");
        let control = dir.join("abras-pipewire.sock");
        let pcm = crate::playback::pcm_socket_path(&control);
        let lease = spawned_lease();
        let (host, _calls) = stub_host(Ok(lease.clone()));
        let audition = DaemonAudition::with_launcher_and_wait(host, Duration::from_millis(300));
        audition.set_endpoint(Some(control), true, 48_000);
        audition
            .ensure_host_with_bundle(None)
            .expect("the start request is accepted");
        // The reservation appears but is never served: a bare connect succeeds
        // and nothing answers the handshake.
        let _listener =
            std::os::unix::net::UnixListener::bind(&pcm).expect("bind the unserved PCM plane");
        let error = audition
            .wait_for_ready()
            .expect_err("a bare connect is not readiness");
        assert!(
            error.to_string().contains("did not answer a PCM handshake"),
            "the refusal must name the missing handshake: {error}"
        );
        assert!(
            audition.owns_host(),
            "the failed readiness wait must keep the lease for a later Stop"
        );
        assert_eq!(
            audition.stop_host(),
            Ok(()),
            "a later Stop reaches the host"
        );
        reap_lease(&lease);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A serving host proves readiness with its handshake and is reported as
    /// already serving, so the caller knows a startup-only bundle was not
    /// applied by this window.
    #[test]
    fn wait_for_ready_accepts_a_completed_handshake() {
        let mock = MockPcm::start("wait-ready-serving");
        let (host, calls) = stub_host(Ok(HostLease::Unit));
        let audition = DaemonAudition::with_launcher(host);
        audition.set_endpoint(Some(mock.control().to_path_buf()), true, 48_000);
        let readiness = audition
            .wait_for_ready()
            .expect("a serving PCM plane answers the handshake");
        assert_eq!(readiness, HostReadiness::AlreadyServing);
        assert!(
            calls.lock().expect("launch log").is_empty(),
            "an already-serving host must not be relaunched"
        );
    }

    /// A lease is the identity of the socket it was started for: a host left
    /// pending on one control socket must not swallow the start of a daemon on
    /// another (the Easy Mode work-dir daemon after a trial-started host).
    /// `ABRAS_SABOTAGE_AUDIBLE_LEASE_ANY_SOCKET=1` makes every lease match, so
    /// the second start never happens and this test goes red.
    #[test]
    fn a_lease_for_another_socket_does_not_block_the_work_dir_start() {
        let dir = scratch_dir("lease-socket");
        let trial_control = dir.join("trial.sock");
        let work_control = dir.join("work.sock");
        let stub = stub_host_recording(Ok(HostLease::Unit), Ok(()));
        let audition = DaemonAudition::with_launcher(stub.host.clone());

        audition.set_endpoint(Some(trial_control.clone()), false, 48_000);
        audition
            .ensure_host()
            .expect("the trial endpoint starts its host");
        assert_eq!(
            stub.launches.lock().expect("launch log").len(),
            1,
            "the first start must launch the trial daemon"
        );

        audition.set_endpoint(Some(work_control.clone()), false, 48_000);
        audition
            .ensure_host()
            .expect("the work-dir endpoint starts its own host");
        let calls = stub.launches.lock().expect("launch log");
        assert_eq!(
            calls.len(),
            2,
            "a lease for another socket must not block this start"
        );
        assert_eq!(
            calls[1].0, work_control,
            "the second start must name the work-dir socket"
        );
        drop(calls);

        audition
            .stop_host()
            .expect("the work-dir host is the owned one");
        assert_eq!(
            stub.stops.lock().expect("stop log")[0].0,
            work_control,
            "the lease must follow the socket that actually started"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_trial_starts_the_host_and_then_plays() {
        let rate = 48_000;
        // The host comes up 300 ms after the trial is pressed: without the
        // spawn-then-wait policy this present() would return DaemonDown. The
        // wait belongs to the worker, so present() itself returns at once.
        let mock = MockPcm::start_delayed("autostart", Duration::from_millis(300));
        let (host, calls) = stub_host(Ok(HostLease::Unit));
        let audition = DaemonAudition::with_launcher_and_wait(host, Duration::from_secs(5));
        audition.set_endpoint(Some(mock.control().to_path_buf()), false, rate);
        let pressed = Instant::now();
        audition
            .present(AuditionPair::CanalPeak { gain_db: 0.0 })
            .expect("a trial must start the host instead of refusing");
        assert!(
            pressed.elapsed() < Duration::from_millis(250),
            "the egui thread must not wait for the bind: {:?}",
            pressed.elapsed()
        );
        // One start attempt per trial, made by the worker.
        wait_for_launches(&calls, 1);

        let program = canal_program(0.0, rate).expect("canal program");
        mock.wait_for_frames(program.frames());
        assert_eq!(mock.sessions(), 1, "the started host served the trial");

        let deadline = Instant::now() + Duration::from_secs(6);
        while Instant::now() < deadline && !audition.is_idle() {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(audition.is_idle(), "the worker must finish the trial");
        assert_eq!(
            calls.lock().expect("launch log").len(),
            1,
            "a repaint must not restart the host"
        );
    }

    /// The spawned command line carries `--bundle <path>` after the idle-exit
    /// pair. `ABRAS_SABOTAGE_AUDIBLE_BUNDLE=1` drops the bundle pair from
    /// `pipewire_args`, so this test goes red.
    #[test]
    fn the_bundle_flag_reaches_the_daemon_command_line() {
        let control = Path::new("/run/abras/abras-pipewire.sock");
        let bundle = Path::new("/work/profile/profile.json");
        let rendered = |args: Vec<std::ffi::OsString>| {
            args.iter()
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect::<Vec<String>>()
        };
        assert_eq!(
            rendered(pipewire_args(control, Some(bundle))),
            vec![
                "--connect".to_string(),
                "--ipc-socket".to_string(),
                control.display().to_string(),
                "--idle-exit-secs".to_string(),
                IDLE_EXIT_SECS.to_string(),
                "--bundle".to_string(),
                bundle.display().to_string(),
            ],
            "a bundle start must name the exact bundle after --bundle"
        );
        assert_eq!(
            rendered(pipewire_args(control, None)),
            vec![
                "--connect".to_string(),
                "--ipc-socket".to_string(),
                control.display().to_string(),
                "--idle-exit-secs".to_string(),
                IDLE_EXIT_SECS.to_string(),
            ],
            "a plain spawn still carries the idle-exit pair"
        );
    }

    /// L8 in `docs/handoffs/daemon-lifecycle-xtc-2026-12-04.md` §1.6: a host
    /// this GUI spawns exits on its own once the window is gone.
    /// `ABRAS_SABOTAGE_AUDIBLE_IDLE_FLAG=1` drops the pair, so this test goes
    /// red.
    #[test]
    fn the_spawned_host_command_line_carries_the_idle_exit_flag() {
        let control = Path::new("/run/abras/abras-pipewire.sock");
        for bundle in [None, Some(Path::new("/work/profile/profile.json"))] {
            let args = pipewire_args(control, bundle);
            let rendered: Vec<String> = args
                .iter()
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect();
            let position = rendered
                .iter()
                .position(|arg| arg == "--idle-exit-secs")
                .unwrap_or_else(|| panic!("`--idle-exit-secs` missing from {rendered:?}"));
            assert_eq!(
                rendered.get(position + 1),
                Some(&IDLE_EXIT_SECS.to_string()),
                "the idle-exit window must follow its flag: {rendered:?}"
            );
        }
    }

    /// An Easy trial with no daemon: the bundle-aware start requests the host,
    /// the worker waits for the PCM plane, then the same trial plays. The
    /// remembered bundle is what a later auto-start reuses.
    #[test]
    fn a_bundle_trial_starts_the_host_with_the_bundle_and_then_plays() {
        let rate = 48_000;
        let mock = MockPcm::start_delayed("bundle-autostart", Duration::from_millis(300));
        let (host, calls) = stub_host(Ok(HostLease::Unit));
        let audition = DaemonAudition::with_launcher_and_wait(host, Duration::from_secs(5));
        audition.set_endpoint(Some(mock.control().to_path_buf()), false, rate);
        let bundle = Path::new("/work/profile/profile.json");
        audition
            .ensure_host_with_bundle(Some(bundle))
            .expect("the bundle host start request is accepted");
        {
            let calls = calls.lock().expect("launch log");
            assert_eq!(calls.len(), 1, "one start attempt per bundle request");
            assert_eq!(calls[0].0, mock.control(), "the work-dir control socket");
            assert_eq!(
                calls[0].1.as_deref(),
                Some(bundle),
                "the spawn must receive the bundle"
            );
        }
        audition
            .present(AuditionPair::CanalPeak { gain_db: 0.0 })
            .expect("the started host serves the trial");
        let program = canal_program(0.0, rate).expect("canal program");
        mock.wait_for_frames(program.frames());
        assert_eq!(
            mock.sessions(),
            1,
            "the bundle-started host played the trial"
        );
    }

    /// A bundle start that cannot produce a PCM plane is reported by the
    /// worker, and once its budget is spent the next trial's auto-start asks
    /// for the same bundle again.
    #[test]
    fn a_bundle_start_that_never_binds_is_reported_and_remembered() {
        let dir = scratch_dir("bundle-remember");
        let control = dir.join("abras-pipewire.sock");
        let (host, calls) = stub_host(Ok(HostLease::Unit));
        let audition = DaemonAudition::with_launcher_and_wait(host, Duration::from_millis(150));
        audition.set_endpoint(Some(control), false, 48_000);
        let bundle = Path::new("/work/profile/profile.json");
        audition
            .ensure_host_with_bundle(Some(bundle))
            .expect("the bundle host start request is accepted");
        audition
            .present(AuditionPair::CanalPeak { gain_db: 0.0 })
            .expect("the trial is enqueued behind the start");
        let error =
            wait_for_reported_error(&audition).expect("the worker reports the failed start");
        assert!(
            error.contains("did not answer a PCM handshake"),
            "the refusal should name the readiness wait: {error}"
        );
        // The budget is spent, so this trial re-requests the start (on the
        // worker, so the log is polled rather than read).
        audition
            .present(AuditionPair::CanalPeak { gain_db: 0.0 })
            .expect("a later trial retries the host start");
        wait_for_launches(&calls, 2);
        let calls = calls.lock().expect("launch log");
        assert_eq!(calls.len(), 2, "the trial retried the host start");
        for call in calls.iter() {
            assert_eq!(
                call.1.as_deref(),
                Some(bundle),
                "every start must carry the remembered bundle"
            );
        }
        drop(calls);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A refusing launcher keeps the typed refusal: a bundle request is not a
    /// reason to claim success.
    #[test]
    fn a_bundle_host_start_surfaces_the_launcher_refusal() {
        let dir = scratch_dir("bundle-refuse");
        let control = dir.join("abras-pipewire.sock");
        let (host, calls) = stub_host(Err(AuditionRefusal::DaemonDown));
        let audition = DaemonAudition::with_launcher(host);
        audition.set_endpoint(Some(control), false, 48_000);
        assert_eq!(
            audition.ensure_host_with_bundle(Some(Path::new("/work/profile.json"))),
            Err(AuditionRefusal::DaemonDown)
        );
        assert_eq!(calls.lock().expect("launch log").len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn worker_reports_a_transport_refusal_instead_of_panicking() {
        // The host answers the readiness probe, then vanishes: the trial is
        // enqueued, and the worker must report the dead session rather than
        // panic or claim success.
        let host = FlakyPcm::start("vanished");
        let (launcher, _) = stub_host(Ok(HostLease::Unit));
        let audition = DaemonAudition::with_launcher(launcher);
        audition.set_endpoint(Some(host.control().to_path_buf()), true, 48_000);
        assert!(
            audition
                .present(AuditionPair::CanalPeak { gain_db: 0.0 })
                .is_ok()
        );

        let deadline = Instant::now() + Duration::from_secs(6);
        let mut error = None;
        while Instant::now() < deadline {
            if let Some(reported) = audition.take_error() {
                error = Some(reported);
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let error = error.expect("the worker must report the failed PCM session");
        assert!(
            error.contains("A/B stream"),
            "the refusal should name the stream: {error}"
        );
    }

    #[test]
    fn present_program_streams_exactly_one_program() {
        let rate = 48_000;
        let mock = MockPcm::start("program");
        let (host, _) = stub_host(Ok(HostLease::Unit));
        let audition = DaemonAudition::with_launcher(host);
        audition.set_endpoint(Some(mock.control().to_path_buf()), true, rate);
        let program = PcmProgram {
            samples: (0..960)
                .map(|index| (index as f32 * 0.01).sin() * 0.125)
                .collect(),
            sample_rate: rate,
        };
        audition
            .present_program(program.clone())
            .expect("the one-side program is accepted");
        mock.wait_for_frames(program.frames());
        assert_eq!(
            mock.samples(),
            program.samples,
            "the worker must stream the program unchanged"
        );
    }

    #[test]
    fn present_program_refuses_a_rate_mismatch_on_the_worker() {
        let mock = MockPcm::start("program-rate");
        let (host, _) = stub_host(Ok(HostLease::Unit));
        let audition = DaemonAudition::with_launcher(host);
        audition.set_endpoint(Some(mock.control().to_path_buf()), true, 48_000);
        let program = PcmProgram {
            samples: vec![0.0; 960],
            sample_rate: 44_100,
        };
        audition.present_program(program).expect("enqueued");
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut error = None;
        while Instant::now() < deadline {
            if let Some(reported) = audition.take_error() {
                error = Some(reported);
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let error = error.expect("the worker must refuse the mismatched program");
        assert!(
            error.contains("44100") && error.contains("48000"),
            "the refusal should name both rates: {error}"
        );
    }

    /// The Stop request is lane A's `shutdown` verb, on the v1 wire, and a
    /// missing listener is not an error (the daemon may have already exited).
    #[test]
    fn the_stop_request_is_the_v1_shutdown_verb() {
        let mock = MockControl::start("shutdown-wire");
        request_daemon_shutdown(mock.control());
        let line = mock.request_line();
        let value: serde_json::Value =
            serde_json::from_str(line.trim_end()).expect("the stop request is JSON");
        assert_eq!(value["v"], 1, "v1 wire: {line}");
        assert_eq!(value["cmd"], "shutdown", "{line}");
        assert!(
            value.get("id").is_some(),
            "the request carries an id: {line}"
        );

        // No listener is success-by-absence, not a panic.
        let dir = scratch_dir("shutdown-wire-gone");
        request_daemon_shutdown(&dir.join("missing.sock"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The kill backstop: a daemon that never answers the shutdown request (no
    /// listener here, so the request is a no-op) is killed after the bounded
    /// wait instead of leaking a process the GUI can no longer reach.
    #[test]
    fn stop_kills_a_spawned_host_that_never_exits() {
        let dir = scratch_dir("stop-wedged");
        let control = dir.join("missing.sock");
        let lease = spawned_lease();
        let HostLease::Spawned { child } = &lease else {
            unreachable!("spawned_lease builds a Spawned lease")
        };
        let started = Instant::now();
        stop_spawned_host(&control, child, Duration::from_millis(50))
            .expect("the backstop must stop a wedged host");
        assert!(
            started.elapsed() >= Duration::from_millis(50),
            "the clean wait must elapse before the kill"
        );
        let mut child = lock(child);
        assert!(
            child.try_wait().expect("poll the killed child").is_some(),
            "the backstop must reap the child"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// L9 §1.6: Stop on a host this window spawned goes through the launcher
    /// with the `Spawned` lease and the control socket it was launched for.
    /// `ABRAS_SABOTAGE_AUDIBLE_STOP_SKIP=1` returns without stopping, so this
    /// test goes red.
    #[test]
    fn stop_sends_shutdown_to_a_spawned_host() {
        let mock = MockPcm::start_delayed("stop-spawned", Duration::from_millis(200));
        let lease = spawned_lease();
        let stub = stub_host_recording(Ok(lease.clone()), Ok(()));
        let audition = DaemonAudition::with_launcher(stub.host);
        audition.set_endpoint(Some(mock.control().to_path_buf()), false, 48_000);
        audition
            .ensure_host_with_bundle(None)
            .expect("the stub start waits for the delayed PCM plane");
        assert!(audition.owns_host(), "the start must take the lease");
        assert_eq!(stub.launches.lock().expect("launch log").len(), 1);

        audition.stop_host().expect("the owned host is stopped");
        {
            let stops = stub.stops.lock().expect("stop log");
            assert_eq!(stops.len(), 1, "exactly one stop for one lease");
            assert_eq!(stops[0].0, mock.control(), "the lease's control socket");
            assert!(
                matches!(stops[0].1, HostLease::Spawned { .. }),
                "a spawned host is stopped as spawned"
            );
        }
        assert!(
            !audition.owns_host(),
            "a successful stop must release the lease"
        );
        assert_eq!(
            audition.stop_host(),
            Err(AuditionRefusal::NotOwned),
            "a second stop has nothing left to own"
        );
        reap_lease(&lease);
    }

    /// L10 §1.6: a unit lease is stopped with `systemctl --user stop`, never
    /// over the control socket. The routing predicate is tested rather than
    /// the command: running the real stop inside `cargo test` would stop the
    /// operator's service. `ABRAS_SABOTAGE_AUDIBLE_STOP_WRONG_KIND=1` routes
    /// the unit lease through the socket stop, so this test goes red.
    #[test]
    fn stop_uses_the_service_stop_for_a_unit_lease() {
        assert!(
            lease_stops_via_service(&HostLease::Unit),
            "a user-service lease must use `systemctl --user stop`"
        );
        let spawned = spawned_lease();
        assert!(
            !lease_stops_via_service(&spawned),
            "a spawned lease must use the control-socket shutdown"
        );
        reap_lease(&spawned);
    }

    /// L11 §1.6: a host that was already serving when the window looked is not
    /// this window's to stop. `ABRAS_SABOTAGE_AUDIBLE_STOP_FOREIGN=1` lets the
    /// stop succeed with no lease, so this test goes red.
    #[test]
    fn stop_refuses_a_host_this_window_did_not_start() {
        let stub = stub_host_recording(Ok(HostLease::Unit), Ok(()));
        let audition = DaemonAudition::with_launcher(stub.host);
        assert_eq!(
            audition.stop_host(),
            Err(AuditionRefusal::NotOwned),
            "no lease means the host is not ours"
        );
        assert!(
            stub.stops.lock().expect("stop log").is_empty(),
            "a foreign host must not receive a stop"
        );
        assert!(stub.launches.lock().expect("launch log").is_empty());
        let refusal = AuditionRefusal::NotOwned.to_string();
        assert!(
            refusal.contains("started outside this window")
                && refusal.contains("systemctl --user stop"),
            "the refusal must name the manual command: {refusal}"
        );
    }

    /// L12 §1.6 (revised 2026-12-04): a start whose PCM plane has not bound
    /// yet keeps its lease. The child may still be building a preset room
    /// (measured 120.7 s), so killing it at an arbitrary deadline would throw
    /// the build away; the lease names the exact child this window spawned, so
    /// a later Stop reaches that child and nothing else.
    /// `ABRAS_SABOTAGE_AUDIBLE_LEASE_DROPPED=1` drops and stops it, so this
    /// test goes red.
    #[test]
    fn a_failed_bind_keeps_the_lease_for_a_later_stop() {
        let dir = scratch_dir("failed-bind-lease");
        let control = dir.join("abras-pipewire.sock");
        let lease = spawned_lease();
        let stub = stub_host_recording(Ok(lease.clone()), Ok(()));
        let audition =
            DaemonAudition::with_launcher_and_wait(stub.host, Duration::from_millis(150));
        audition.set_endpoint(Some(control), true, 48_000);
        audition
            .present(AuditionPair::CanalPeak { gain_db: 0.0 })
            .expect("the start request is accepted");
        let error =
            wait_for_reported_error(&audition).expect("the worker reports the failed start");
        assert!(
            error.contains("did not answer a PCM handshake"),
            "the refusal should name the readiness wait: {error}"
        );
        assert!(
            audition.owns_host(),
            "a host whose build may still finish keeps its lease"
        );
        assert!(
            stub.stops.lock().expect("stop log").is_empty(),
            "the failed wait must not stop the child"
        );
        assert_eq!(
            audition.stop_host(),
            Ok(()),
            "a later Stop reaches the still-building child"
        );
        {
            let stops = stub.stops.lock().expect("stop log");
            assert_eq!(stops.len(), 1, "exactly one stop for the later Stop");
            assert!(matches!(stops[0].1, HostLease::Spawned { .. }));
        }
        reap_lease(&lease);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn silent_playback_accepts_without_a_daemon() {
        let a = AnatomyParams {
            head_radius_m: 0.0875,
            torso_height_m: 0.26,
            pinna_shelf_db: 0.0,
        };
        assert_eq!(
            SilentPlayback.present(AuditionPair::Anatomy { a, b: a }),
            Ok(())
        );
    }
}
