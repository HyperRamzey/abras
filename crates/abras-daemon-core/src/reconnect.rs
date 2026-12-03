//! Relay v2 reconnect / pass-through state machine (design §2.7).
//!
//! The plugin shell's `process()` cannot block, allocate, or talk to the
//! daemon, so the link state is computed here from worker-thread events and
//! read as a plain enum on the audio thread:
//!
//! ```text
//! Disconnected -> Connecting -> Priming -> Live
//!        ^             |          |         |
//!        +-------------+----------+---------+   (socket close / 1 s silent)
//! any state -> Error on a protocol error
//! ```
//!
//! Output is dry in every state except `Live`; `Priming` stays dry until the
//! `pre_roll_frames` the daemon honored have been queued, then the shell
//! crossfades to wet. The PDC is fixed for the lifetime of the instance: a
//! later session that reports a larger value leaves the shell dry with
//! [`ReconnectMachine::latency_mismatch`] set; a smaller value is padded to the
//! original, which can only add latency the host already compensates.
//!
//! All times are caller-supplied milliseconds from one monotonic clock, which
//! makes the retry/timeout rules exactly testable.

/// First reconnect delay after a close.
pub const RETRY_BASE_MS: u64 = 250;
/// Backoff delay once [`RETRY_BACKOFF_AFTER_FAILURES`] attempts have failed.
pub const RETRY_BACKOFF_MS: u64 = 2_000;
/// Failed attempts before the delay backs off to [`RETRY_BACKOFF_MS`].
pub const RETRY_BACKOFF_AFTER_FAILURES: u32 = 3;
/// A `Live` session with no stats event or keepalive ack for this long is
/// treated as disconnected.
pub const LIVE_TIMEOUT_MS: u64 = 1_000;
/// Equal-gain ramp on every dry entry/exit, in milliseconds.
pub const ENTRY_RAMP_MS: u64 = 5;
/// Wet crossfade when `Priming` reaches `Live`, in milliseconds.
pub const CROSSFADE_MS: u64 = 10;

/// `ABRAS_SABOTAGE_DAEMON_RECONNECT_TIMEOUT=1`: disable the 1 s live timeout,
/// so `live_times_out_after_one_silent_second` goes red.
#[cfg(test)]
fn reconnect_timeout_sabotage() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_DAEMON_RECONNECT_TIMEOUT")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn reconnect_timeout_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_DAEMON_RECONNECT_PDC=1`: accept a larger PDC from a new
/// session, so `larger_pdc_keeps_the_instance_value_and_stays_dry` goes red.
#[cfg(test)]
fn reconnect_pdc_sabotage() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_DAEMON_RECONNECT_PDC")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn reconnect_pdc_sabotage() -> bool {
    false
}

/// The link state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkState {
    Disconnected,
    Connecting,
    Priming,
    Live,
    Error,
}

/// What `process()` must output right now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    Dry,
    Wet,
}

/// One plugin instance's reconnect state.
#[derive(Clone, Debug)]
pub struct ReconnectMachine {
    state: LinkState,
    failures: u32,
    next_attempt_ms: u64,
    last_alive_ms: u64,
    pre_roll_frames: u32,
    queued_wet_frames: u32,
    fixed_pdc_frames: u32,
    adopted: bool,
    latency_mismatch: bool,
    dry_since_ms: Option<u64>,
    live_since_ms: Option<u64>,
}

impl ReconnectMachine {
    /// A machine born disconnected, carrying the last saved session's PDC as
    /// a provisional value (0 when nothing was saved). The first successful
    /// `pcm_open` reply replaces the provisional value.
    #[must_use]
    pub fn new(provisional_pdc_frames: u32) -> Self {
        Self {
            state: LinkState::Disconnected,
            failures: 0,
            next_attempt_ms: 0,
            last_alive_ms: 0,
            pre_roll_frames: 0,
            queued_wet_frames: 0,
            fixed_pdc_frames: provisional_pdc_frames,
            adopted: false,
            latency_mismatch: false,
            dry_since_ms: Some(0),
            live_since_ms: None,
        }
    }

    #[must_use]
    pub fn state(&self) -> LinkState {
        self.state
    }

    /// The PDC this instance reports to its host. It never changes after the
    /// first successful session.
    #[must_use]
    pub fn pdc_frames(&self) -> u32 {
        self.fixed_pdc_frames
    }

    /// True when a later session reported a PDC larger than the one this
    /// instance promised; the host must re-activate to adopt it.
    #[must_use]
    pub fn latency_mismatch(&self) -> bool {
        self.latency_mismatch
    }

    /// What `process()` outputs: wet only in [`LinkState::Live`].
    #[must_use]
    pub fn output(&self) -> OutputMode {
        match self.state {
            LinkState::Live => OutputMode::Wet,
            _ => OutputMode::Dry,
        }
    }

    /// When the output last became dry, for the 5 ms entry ramp.
    #[must_use]
    pub fn dry_since_ms(&self) -> Option<u64> {
        self.dry_since_ms
    }

    /// When the output last became wet, for the crossfade bookkeeping.
    #[must_use]
    pub fn live_since_ms(&self) -> Option<u64> {
        self.live_since_ms
    }

    /// Frames still needed before `Priming` may crossfade to wet.
    #[must_use]
    pub fn priming_remaining_frames(&self) -> u32 {
        self.pre_roll_frames.saturating_sub(self.queued_wet_frames)
    }

    /// The worker established the control/PCM sockets; the session reply is
    /// still pending.
    pub fn on_socket_connected(&mut self, now_ms: u64) {
        self.state = LinkState::Connecting;
        self.failures = 0;
        self.next_attempt_ms = now_ms;
    }

    /// A connect or handshake attempt failed. The delay is 250 ms for the
    /// first three failures and 2 s after that.
    pub fn on_connect_failed(&mut self, now_ms: u64) {
        self.failures = self.failures.saturating_add(1);
        let delay = if self.failures >= RETRY_BACKOFF_AFTER_FAILURES {
            RETRY_BACKOFF_MS
        } else {
            RETRY_BASE_MS
        };
        self.next_attempt_ms = now_ms.saturating_add(delay);
        if self.state != LinkState::Error {
            self.state = LinkState::Connecting;
        }
    }

    /// `true` when the worker may start the next connect attempt.
    #[must_use]
    pub fn retry_due(&self, now_ms: u64) -> bool {
        matches!(self.state, LinkState::Disconnected | LinkState::Connecting)
            && now_ms >= self.next_attempt_ms
    }

    /// The next attempt's deadline, for the worker's timer.
    #[must_use]
    pub fn next_attempt_ms(&self) -> u64 {
        self.next_attempt_ms
    }

    /// The daemon accepted `pcm_open`. `pdc_frames` is the reply's total.
    ///
    /// Returns `false` when the reply's PDC is larger than the instance's
    /// value; the machine then stays dry and exposes `latency_mismatch`.
    pub fn on_session_ready(&mut self, now_ms: u64, pre_roll_frames: u32, pdc_frames: u32) -> bool {
        self.pre_roll_frames = pre_roll_frames;
        self.queued_wet_frames = 0;
        self.latency_mismatch = false;
        if !self.adopted {
            self.fixed_pdc_frames = pdc_frames;
            self.adopted = true;
        } else if pdc_frames > self.fixed_pdc_frames && !reconnect_pdc_sabotage() {
            // D4: a larger PDC would under-compensate every sample the host
            // already scheduled; stay dry and ask for re-activation.
            self.latency_mismatch = true;
            self.state = LinkState::Error;
            self.mark_dry(now_ms);
            return false;
        }
        // A smaller PDC is padded: the host compensates the original value,
        // and the extra delay is silence the shell inserts, never negative.
        self.state = LinkState::Priming;
        self.last_alive_ms = now_ms;
        self.mark_dry(now_ms);
        true
    }

    /// Wet PCM queued by the worker. Reaching the pre-roll target moves
    /// `Priming` to `Live`; the shell then crossfades over [`CROSSFADE_MS`].
    pub fn on_wet_frames(&mut self, now_ms: u64, frames: u32) {
        if self.state != LinkState::Priming {
            return;
        }
        self.queued_wet_frames = self.queued_wet_frames.saturating_add(frames);
        if self.queued_wet_frames >= self.pre_roll_frames {
            self.state = LinkState::Live;
            self.live_since_ms = Some(now_ms);
            self.last_alive_ms = now_ms;
        }
    }

    /// A stats event or keepalive ack arrived; refresh the liveness deadline.
    pub fn on_alive(&mut self, now_ms: u64) {
        self.last_alive_ms = now_ms;
    }

    /// Advance the clock. Returns `true` when the state changed. A `Live`
    /// session silent for [`LIVE_TIMEOUT_MS`] drops to `Disconnected`.
    pub fn on_tick(&mut self, now_ms: u64) -> bool {
        if self.state == LinkState::Live
            && !reconnect_timeout_sabotage()
            && now_ms.saturating_sub(self.last_alive_ms) >= LIVE_TIMEOUT_MS
        {
            self.on_disconnect(now_ms);
            return true;
        }
        false
    }

    /// The socket closed (daemon exit, host seek, network teardown). Output is
    /// dry on this same call; the worker retries in 250 ms.
    pub fn on_disconnect(&mut self, now_ms: u64) {
        self.state = LinkState::Disconnected;
        self.queued_wet_frames = 0;
        self.failures = 0;
        self.next_attempt_ms = now_ms.saturating_add(RETRY_BASE_MS);
        self.mark_dry(now_ms);
    }

    /// A protocol error (bad handshake, wrong session id, rate refusal). The
    /// shell stays dry and does not retry-spam.
    pub fn on_protocol_error(&mut self, now_ms: u64) {
        self.state = LinkState::Error;
        self.queued_wet_frames = 0;
        self.mark_dry(now_ms);
    }

    fn mark_dry(&mut self, now_ms: u64) {
        self.live_since_ms = None;
        self.dry_since_ms = Some(now_ms);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn live(pre_roll: u32, pdc: u32) -> ReconnectMachine {
        let mut machine = ReconnectMachine::new(0);
        machine.on_socket_connected(0);
        assert!(machine.on_session_ready(0, pre_roll, pdc));
        machine.on_wet_frames(0, pre_roll);
        assert_eq!(machine.state(), LinkState::Live);
        machine
    }

    #[test]
    fn priming_stays_dry_until_the_pre_roll_is_queued() {
        let mut machine = ReconnectMachine::new(0);
        machine.on_socket_connected(0);
        assert!(machine.on_session_ready(0, 2_304, 3_025));
        assert_eq!(machine.state(), LinkState::Priming);
        assert_eq!(machine.output(), OutputMode::Dry);
        assert_eq!(machine.priming_remaining_frames(), 2_304);

        machine.on_wet_frames(1, 2_303);
        assert_eq!(machine.state(), LinkState::Priming);
        assert_eq!(machine.output(), OutputMode::Dry);
        machine.on_wet_frames(2, 1);
        assert_eq!(machine.state(), LinkState::Live);
        assert_eq!(machine.output(), OutputMode::Wet);
        assert_eq!(machine.live_since_ms(), Some(2));
    }

    #[test]
    fn disconnect_is_dry_immediately_and_retries_250_ms_then_backs_off() {
        let mut machine = live(960, 2_000);
        assert_eq!(machine.output(), OutputMode::Wet);

        machine.on_disconnect(100);
        assert_eq!(machine.state(), LinkState::Disconnected);
        assert_eq!(machine.output(), OutputMode::Dry);
        assert_eq!(machine.dry_since_ms(), Some(100));

        assert!(!machine.retry_due(349));
        assert!(machine.retry_due(350));
        machine.on_connect_failed(350);
        assert!(!machine.retry_due(599));
        assert!(machine.retry_due(600));
        machine.on_connect_failed(600);
        assert!(machine.retry_due(850));
        machine.on_connect_failed(850);
        // Third failure backs off to 2 s.
        assert!(!machine.retry_due(2_849));
        assert!(machine.retry_due(2_850));
    }

    /// The 1 s liveness rule is what turns a wedged daemon into dry output
    /// instead of a host waiting on wet PCM forever. Sabotage:
    /// `ABRAS_SABOTAGE_DAEMON_RECONNECT_TIMEOUT=1` disables it and this goes
    /// red.
    #[test]
    fn live_times_out_after_one_silent_second() {
        let mut machine = live(960, 2_000);
        machine.on_alive(100);
        assert!(!machine.on_tick(1_099));
        assert_eq!(machine.state(), LinkState::Live);
        assert!(machine.on_tick(1_100));
        assert_eq!(machine.state(), LinkState::Disconnected);
        assert_eq!(machine.output(), OutputMode::Dry);
    }

    /// A restarted daemon must come back through Priming and go Live as soon
    /// as the pre-roll is queued, without changing the instance PDC.
    #[test]
    fn reconnect_reaches_live_with_the_same_pdc() {
        let mut machine = live(960, 2_000);
        machine.on_disconnect(10);
        machine.on_socket_connected(260);
        assert!(machine.on_session_ready(261, 960, 2_000));
        assert_eq!(machine.pdc_frames(), 2_000);
        machine.on_wet_frames(262, 960);
        assert_eq!(machine.state(), LinkState::Live);
        assert_eq!(machine.output(), OutputMode::Wet);
    }

    /// D4: PDC is fixed. A larger new value keeps the instance dry and flags
    /// `latency_mismatch`. Sabotage: `ABRAS_SABOTAGE_DAEMON_RECONNECT_PDC=1`
    /// accepts it and this goes red.
    #[test]
    fn larger_pdc_keeps_the_instance_value_and_stays_dry() {
        let mut machine = live(960, 2_000);
        machine.on_disconnect(10);
        machine.on_socket_connected(260);
        assert!(!machine.on_session_ready(261, 960, 2_001));
        assert_eq!(machine.state(), LinkState::Error);
        assert_eq!(machine.output(), OutputMode::Dry);
        assert_eq!(machine.pdc_frames(), 2_000);
        assert!(machine.latency_mismatch());
    }

    #[test]
    fn smaller_pdc_is_padded_to_the_instance_value() {
        let mut machine = live(960, 2_000);
        machine.on_disconnect(10);
        machine.on_socket_connected(260);
        assert!(machine.on_session_ready(261, 960, 1_500));
        assert_eq!(machine.pdc_frames(), 2_000);
        assert!(!machine.latency_mismatch());
        machine.on_wet_frames(262, 960);
        assert_eq!(machine.state(), LinkState::Live);
    }

    #[test]
    fn protocol_error_is_dry_and_does_not_retry() {
        let mut machine = live(960, 2_000);
        machine.on_protocol_error(50);
        assert_eq!(machine.state(), LinkState::Error);
        assert_eq!(machine.output(), OutputMode::Dry);
        assert!(!machine.retry_due(10_000));
    }

    /// Design §2.7: only `Live` drops on 1 s of silence; a `Priming` session
    /// that never delivers its pre-roll is ended by the worker's socket read,
    /// not by this clock. Pinning it keeps the timeout from firing on a
    /// `Priming` session whose `last_alive_ms` predates it.
    #[test]
    fn priming_is_outside_the_live_liveness_timeout() {
        let mut machine = ReconnectMachine::new(0);
        machine.on_socket_connected(0);
        assert!(machine.on_session_ready(0, 960, 2_000));
        assert_eq!(machine.state(), LinkState::Priming);
        assert!(!machine.on_tick(60_000));
        assert_eq!(machine.state(), LinkState::Priming);
        assert_eq!(machine.output(), OutputMode::Dry);
    }

    #[test]
    fn the_first_session_adopts_its_pdc_over_the_saved_provisional() {
        let mut machine = ReconnectMachine::new(123);
        assert_eq!(machine.pdc_frames(), 123);
        machine.on_socket_connected(0);
        assert!(machine.on_session_ready(0, 960, 2_000));
        assert_eq!(machine.pdc_frames(), 2_000);
    }
}
