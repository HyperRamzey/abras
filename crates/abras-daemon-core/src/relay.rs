//! Relay v2 state: the lock-free PCM ring, the meter banks, and the runtime
//! room/head selector.
//!
//! The wire contract is `docs/handoffs/windows-relay-design-2026-12-02.md`
//! §2; the message strings and the arithmetic live in `abras-relay-protocol`,
//! which this module re-exports through. Nothing here is on the file-player
//! path: a v1 `pcm_open` still uses [`crate::ipc::PcmFeed`] with its 8192-frame
//! feed and 10 s idle window.
//!
//! # The ring
//!
//! [`RelayRing`] is a single-producer/single-consumer queue built only from
//! atomics (this crate forbids unsafe code, so there is no `UnsafeCell`). Each
//! frame is two `AtomicU32` holding the f32 bits; the producer publishes with
//! `Release` on `head`, the consumer reads with `Acquire` and advances `tail`
//! with a CAS so a concurrent drop-oldest by the producer cannot be rewound.
//! `push`/`pop` allocate nothing and take no locks.
//!
//! # The meter stage
//!
//! With no limiter in the chain, `pre_tp_lin` and `post_tp_lin` are both the
//! block's true peak and `gr_db` is exactly zero: that is not a fabricated
//! reading, it is the truth about a chain that does not attenuate. When the
//! daemon is launched with `--limiter`, the bridge feeds the limiter's own
//! block telemetry instead (pre, gain reduction, post), so the same event
//! carries real reduction.

use arc_swap::ArcSwapOption;
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use abras_core::limiter::Limiter;
use abras_core::meter::{LimiterMeters, LimiterReading};
use abras_core::plus::{MeasuredHead, Renderer};
use abras_core::room::ShoeboxPreset;
use abras_core::tp::{Detector, Ratio};
use abras_relay_protocol::wire::{
    ActiveChain, ErrorCode, HeadEntry, PcmOpenRequest, RoomEntry, Sources,
};
use abras_relay_protocol::{clamp_pre_roll, queue_frames};

use crate::config::{RoomSelection, SinkConfig};

/// Environment switch reader. Only compiled into test builds: the switches
/// exist to show a guard red, not to run in production.
#[cfg(test)]
fn sabotage(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1") | Some("true")
    )
}

macro_rules! cached_switch {
    ($fn_name:ident, $env_name:literal, $doc:literal) => {
        #[doc = $doc]
        fn $fn_name() -> bool {
            #[cfg(test)]
            {
                static ON: OnceLock<bool> = OnceLock::new();
                *ON.get_or_init(|| sabotage($env_name))
            }
            #[cfg(not(test))]
            {
                false
            }
        }
    };
}

cached_switch!(
    ring_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_RELAY_RING",
    "`ABRAS_SABOTAGE_PIPEWIRE_RELAY_RING=1`: the producer advances `tail` with `head`, pretending the consumer read every frame; the no-loss stress test then reads silence instead of its sequence and goes red."
);
cached_switch!(
    pre_roll_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_RELAY_PREROLL",
    "`ABRAS_SABOTAGE_PIPEWIRE_RELAY_PREROLL=1`: let the consumer start before the pre-roll target is queued, so the gate test goes red."
);
cached_switch!(
    pre_roll_report_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_PRE_ROLL_REPORT",
    "`ABRAS_SABOTAGE_PIPEWIRE_PRE_ROLL_REPORT=1`: publish the unclamped `clamp_pre_roll` value instead of the gate the ring honors, so the published-gate test goes red."
);
cached_switch!(
    meters_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_RELAY_METERS",
    "`ABRAS_SABOTAGE_PIPEWIRE_RELAY_METERS=1`: skip the bank update, so the meter test reads zeros."
);
cached_switch!(
    selector_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_RELAY_SELECTOR",
    "`ABRAS_SABOTAGE_PIPEWIRE_RELAY_SELECTOR=1`: accept a selector command without rebuilding or bumping the generation."
);
cached_switch!(
    session_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_RELAY_SESSION",
    "`ABRAS_SABOTAGE_PIPEWIRE_RELAY_SESSION=1`: allow a second open, so the one-session test goes red."
);
cached_switch!(
    select_gate_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_SELECT_GATE",
    "`ABRAS_SABOTAGE_PIPEWIRE_SELECT_GATE=1`: skip the gate that makes the chain-switch check and `open_session` one atomic step, so a session can open mid-bake and the in-flight-switch test goes red."
);
cached_switch!(
    handshake_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_RELAY_HANDSHAKE",
    "`ABRAS_SABOTAGE_PIPEWIRE_RELAY_HANDSHAKE=1`: accept a rate the chain cannot build, so the rate-refusal test goes red."
);
cached_switch!(
    pdc_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_RELAY_PDC",
    "`ABRAS_SABOTAGE_PIPEWIRE_RELAY_PDC=1`: report the pre-roll alone as the PDC total, omitting the algorithmic latency."
);
cached_switch!(
    set_room_json_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_SET_ROOM_JSON",
    "`ABRAS_SABOTAGE_PIPEWIRE_SET_ROOM_JSON=1`: drop the preserved room.json source from `sources()` after a preset switch, reproducing the unreachable `json:` entry."
);
cached_switch!(
    set_room_head_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_SET_ROOM_HEAD",
    "`ABRAS_SABOTAGE_PIPEWIRE_SET_ROOM_HEAD=1`: rebuild a room switch from the configured mesh/measured assets instead of the active head, silently re-enabling a head the operator deselected."
);
cached_switch!(
    processor_latency_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_SKIP_PROCESSOR_LATENCY",
    "`ABRAS_SABOTAGE_PIPEWIRE_SKIP_PROCESSOR_LATENCY=1`: publish renderer + limiter only, dropping the XTC/unmask latency from `Selector::latency_samples`; the latency-split tests go red."
);
cached_switch!(
    xtc_head_swap_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_XTC_ALLOW_HEAD_SWAP",
    "`ABRAS_SABOTAGE_PIPEWIRE_XTC_ALLOW_HEAD_SWAP=1`: allow a relay head swap while the XTC canceller is armed, so the head-lock test goes red."
);
cached_switch!(
    selector_limiter_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_SELECTOR_LIMITER",
    "`ABRAS_SABOTAGE_PIPEWIRE_SELECTOR_LIMITER=1`: report renderer latency only after a selector switch, dropping the limiter lookahead from PDC."
);
cached_switch!(
    stale_close_sabotage,
    "ABRAS_SABOTAGE_PIPEWIRE_RELAY_STALE_CLOSE",
    "`ABRAS_SABOTAGE_PIPEWIRE_RELAY_STALE_CLOSE=1`: release the session slot on every close, even for an id that is no longer current; the stale-close test then goes red."
);

/// Why a ring push was refused. A rejected chunk is a protocol violation, not
/// a lost frame: the session closes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RingError {
    #[error("audio chunk has an odd sample count ({0})")]
    OddSamples(usize),
    #[error("audio chunk of {frames} frames exceeds the {capacity}-frame ring")]
    FrameTooLarge { frames: usize, capacity: usize },
}

/// A lock-free stereo SPSC ring with a pre-roll gate and drop-oldest overflow.
///
/// Capacity is rounded up to a power of two so the index wrap is a mask.
#[derive(Debug)]
pub struct RelayRing {
    data: Box<[AtomicU32]>,
    mask: usize,
    capacity: usize,
    pre_roll_frames: usize,
    /// Frames the producer has published (monotonic).
    head: AtomicUsize,
    /// Frames the consumer has released (monotonic).
    tail: AtomicUsize,
    /// Producer-only timeline: position the next pushed frame must carry.
    expected_position: AtomicU64,
    started: AtomicBool,
    pushed_frames: AtomicU64,
    popped_frames: AtomicU64,
    underrun_frames: AtomicU64,
    overrun_frames: AtomicU64,
    non_finite_samples: AtomicU64,
    discontinuities: AtomicU64,
    flush_count: AtomicU64,
}

impl RelayRing {
    /// `capacity_frames` is rounded up to a power of two, minimum 64. The
    /// consumer starts only once `pre_roll_frames` are queued.
    #[must_use]
    pub fn new(capacity_frames: usize, pre_roll_frames: usize) -> Self {
        let capacity = capacity_frames.max(64).next_power_of_two();
        let pre_roll = pre_roll_frames.min(capacity);
        Self {
            data: (0..capacity * 2).map(|_| AtomicU32::new(0)).collect(),
            mask: capacity - 1,
            capacity,
            pre_roll_frames: pre_roll,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            expected_position: AtomicU64::new(0),
            started: AtomicBool::new(false),
            pushed_frames: AtomicU64::new(0),
            popped_frames: AtomicU64::new(0),
            underrun_frames: AtomicU64::new(0),
            overrun_frames: AtomicU64::new(0),
            non_finite_samples: AtomicU64::new(0),
            discontinuities: AtomicU64::new(0),
            flush_count: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub fn capacity_frames(&self) -> usize {
        self.capacity
    }

    #[must_use]
    pub fn pre_roll_frames(&self) -> usize {
        self.pre_roll_frames
    }

    /// Frames currently queued. The producer reads it for backpressure; the
    /// consumer's read is advisory only.
    #[must_use]
    pub fn queued_frames(&self) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        head.saturating_sub(tail).min(self.capacity)
    }

    #[must_use]
    pub fn started(&self) -> bool {
        self.started.load(Ordering::Acquire)
    }

    /// Whether the producer has pushed any audio at all. This is the sink's
    /// arming signal: a session opened before the plugin's host starts
    /// playback must not mute the capture path while it waits.
    #[must_use]
    pub fn has_audio(&self) -> bool {
        self.pushed_frames.load(Ordering::Acquire) > 0
    }

    /// Append interleaved stereo frames. Never blocks. When the ring is full
    /// the oldest queued frame is dropped and counted, which is the contract's
    /// last resort after the socket reader's backpressure.
    pub fn push(&self, interleaved: &[f32], position: u64) -> Result<usize, RingError> {
        if !interleaved.len().is_multiple_of(2) {
            return Err(RingError::OddSamples(interleaved.len()));
        }
        let frames = interleaved.len() / 2;
        if frames == 0 {
            return Ok(0);
        }
        if frames > self.capacity {
            return Err(RingError::FrameTooLarge {
                frames,
                capacity: self.capacity,
            });
        }

        // Timeline continuity is a producer-side property: `position` is the
        // plugin's running frame count, so a gap means the shell skipped audio,
        // independent of what the consumer has drained.
        let expected = self.expected_position.load(Ordering::Relaxed);
        if self.pushed_frames.load(Ordering::Relaxed) > 0 && position != expected {
            self.discontinuities.fetch_add(1, Ordering::Relaxed);
        }
        self.expected_position
            .store(position.saturating_add(frames as u64), Ordering::Relaxed);

        let mut head = self.head.load(Ordering::Relaxed);
        for frame in 0..frames {
            loop {
                let tail = self.tail.load(Ordering::Acquire);
                if head.wrapping_sub(tail) < self.capacity {
                    break;
                }
                if self
                    .tail
                    .compare_exchange_weak(tail, tail + 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    self.overrun_frames.fetch_add(1, Ordering::Relaxed);
                }
            }
            let slot = (head & self.mask) * 2;
            let left = interleaved[frame * 2];
            let right = interleaved[frame * 2 + 1];
            if left.is_finite() {
                self.data[slot].store(left.to_bits(), Ordering::Relaxed);
            } else {
                self.non_finite_samples.fetch_add(1, Ordering::Relaxed);
                self.data[slot].store(0.0f32.to_bits(), Ordering::Relaxed);
            }
            if right.is_finite() {
                self.data[slot + 1].store(right.to_bits(), Ordering::Relaxed);
            } else {
                self.non_finite_samples.fetch_add(1, Ordering::Relaxed);
                self.data[slot + 1].store(0.0f32.to_bits(), Ordering::Relaxed);
            }
            head += 1;
            self.head.store(head, Ordering::Release);
            if ring_sabotage() {
                // Sabotage only: hand the frame straight back to the producer.
                self.tail.store(head, Ordering::Release);
            }
        }
        self.pushed_frames
            .fetch_add(frames as u64, Ordering::Relaxed);
        if !self.started.load(Ordering::Relaxed)
            && (pre_roll_sabotage()
                || head.wrapping_sub(self.tail.load(Ordering::Acquire)) >= self.pre_roll_frames)
        {
            self.started.store(true, Ordering::Release);
        }
        Ok(frames)
    }

    /// Pull up to `left.len()` frames. Before the pre-roll gate the output is
    /// silence and is *not* counted as an underrun (nothing was promised yet).
    /// After it, a short pull is zero-filled and the missing frames are
    /// counted. Returns the real frame count.
    pub fn pop_into(&self, left: &mut [f32], right: &mut [f32]) -> usize {
        let want = left.len().min(right.len());
        if want == 0 {
            return 0;
        }
        if !self.started() && !pre_roll_sabotage() {
            left[..want].fill(0.0);
            right[..want].fill(0.0);
            return 0;
        }
        let mut real = 0;
        for frame in 0..want {
            let (l, r) = loop {
                let tail = self.tail.load(Ordering::Relaxed);
                let head = self.head.load(Ordering::Acquire);
                if head == tail {
                    left[frame..want].fill(0.0);
                    right[frame..want].fill(0.0);
                    self.underrun_frames
                        .fetch_add((want - frame) as u64, Ordering::Relaxed);
                    self.popped_frames.fetch_add(real as u64, Ordering::Relaxed);
                    return real;
                }
                let slot = (tail & self.mask) * 2;
                // Read before releasing the slot: the producer cannot
                // overwrite slot `tail` until `tail` advances past it.
                let l = f32::from_bits(self.data[slot].load(Ordering::Relaxed));
                let r = f32::from_bits(self.data[slot + 1].load(Ordering::Relaxed));
                if self
                    .tail
                    .compare_exchange_weak(tail, tail + 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    break (l, r);
                }
            };
            left[frame] = l;
            right[frame] = r;
            real += 1;
        }
        self.popped_frames.fetch_add(real as u64, Ordering::Relaxed);
        real
    }

    /// Drop everything queued and re-base the timeline. The producer clears
    /// `started` so the next pre-roll is honored again.
    pub fn flush(&self, position: u64) {
        self.tail
            .store(self.head.load(Ordering::Acquire), Ordering::Release);
        self.started.store(false, Ordering::Release);
        self.expected_position.store(position, Ordering::Relaxed);
        self.flush_count.fetch_add(1, Ordering::Relaxed);
    }

    /// A consistent-enough snapshot for the stats event.
    #[must_use]
    pub fn stats(&self) -> RelayRingStats {
        RelayRingStats {
            queued_frames: self.queued_frames(),
            started: self.started(),
            pushed_frames: self.pushed_frames.load(Ordering::Relaxed),
            popped_frames: self.popped_frames.load(Ordering::Relaxed),
            underrun_frames: self.underrun_frames.load(Ordering::Relaxed),
            overrun_frames: self.overrun_frames.load(Ordering::Relaxed),
            non_finite_samples: self.non_finite_samples.load(Ordering::Relaxed),
            discontinuities: self.discontinuities.load(Ordering::Relaxed),
            flush_count: self.flush_count.load(Ordering::Relaxed),
        }
    }
}

/// Counters published by `relay_stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RelayRingStats {
    pub queued_frames: usize,
    pub started: bool,
    pub pushed_frames: u64,
    pub popped_frames: u64,
    pub underrun_frames: u64,
    pub overrun_frames: u64,
    pub non_finite_samples: u64,
    pub discontinuities: u64,
    pub flush_count: u64,
}

/// One relay PCM session, from a successful `pcm_open` to socket close.
#[derive(Debug)]
pub struct RelaySession {
    pub id: u64,
    pub rate: u32,
    pub pre_roll_frames: u32,
    pub latency_samples: u32,
    pub quantum: u32,
    pub queue_frames: u32,
    pub ring: RelayRing,
    pub opened: Instant,
}

impl RelaySession {
    /// The number the plugin reports to its host. `pre_roll` alone is a lie:
    /// the renderer's own algorithmic latency is in the loop too.
    #[must_use]
    pub fn pdc_frames(&self) -> u32 {
        if pdc_sabotage() {
            return self.pre_roll_frames;
        }
        abras_relay_protocol::pdc_frames(self.pre_roll_frames, self.latency_samples)
    }
}

/// Lock-free meter banks shared by the render block and the meter subscribers.
#[derive(Default)]
pub struct RelayMeters {
    meters: LimiterMeters,
    watched: AtomicUsize,
}

impl RelayMeters {
    /// Render-thread side: one block's maxima.
    pub fn observe(&self, pre_tp_lin: &[f32], gr_db: &[f32], post_tp_lin: &[f32]) {
        if meters_sabotage() {
            return;
        }
        self.meters.observe(pre_tp_lin, gr_db, post_tp_lin);
    }

    /// Subscriber side: everything since the previous read, then zero.
    #[must_use]
    pub fn take(&self) -> LimiterReading {
        self.meters.take()
    }

    pub fn clear(&self) {
        self.meters.clear();
    }

    /// The one live meter subscriber, or `None` when another connection holds
    /// it. The banks are consumed by their reader, so a second subscriber
    /// would silently steal blocks; the daemon refuses it by name instead.
    #[must_use]
    pub fn watch(self: &Arc<Self>) -> Option<MeterWatch> {
        self.watched
            .compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst)
            .ok()?;
        Some(MeterWatch {
            meters: self.clone(),
        })
    }

    #[must_use]
    pub fn watched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) > 0
    }

    fn unwatch(&self) {
        let _ = self
            .watched
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
                Some(n.saturating_sub(1))
            });
    }
}

/// A live meter subscription; dropping it stops the watch and lets the render
/// path skip the meter work again.
pub struct MeterWatch {
    meters: Arc<RelayMeters>,
}

impl Drop for MeterWatch {
    fn drop(&mut self) {
        self.meters.unwatch();
    }
}

/// True-peak meter for the no-limiter case: two independent channels, each
/// reading its block maximum from `Detector::push` (which is per-sample and
/// keeps the interpolator history across blocks).
pub struct MeterStage {
    left: Detector,
    right: Detector,
}

impl Default for MeterStage {
    fn default() -> Self {
        Self {
            left: Detector::new(Ratio::X4),
            right: Detector::new(Ratio::X4),
        }
    }
}

impl MeterStage {
    /// Observe one rendered block. No limiter means pre == post and GR == 0.
    pub fn observe(&mut self, meters: &RelayMeters, left: &[f64], right: &[f64]) {
        let block_left = left
            .iter()
            .fold(0.0_f64, |peak, &x| peak.max(self.left.push(x)));
        let block_right = right
            .iter()
            .fold(0.0_f64, |peak, &x| peak.max(self.right.push(x)));
        let pre = [block_left as f32, block_right as f32];
        meters.observe(&pre, &[0.0, 0.0], &pre);
    }

    /// Observe a limiter's own block telemetry. The limiter is the only stage
    /// that can report a real reduction.
    pub fn observe_limiter(meters: &RelayMeters, limiter: &Limiter) {
        if limiter.telemetry_enabled() {
            meters.observe(
                limiter.block_pre_tp_lin(),
                limiter.block_gr_db(),
                limiter.block_post_tp_lin(),
            );
        }
    }
}

/// The latency the daemon reports for a chain, matching
/// `DaemonState::latency_samples`: a `Plus` chain reports the engine latency
/// (the facade's one-hop staging is not part of the render path) and a tracked
/// chain its total. The selector and `run::connect` must agree or a `set_room`
/// reply would name a different number than the next `state` snapshot.
#[must_use]
pub fn renderer_latency(renderer: &Renderer) -> u32 {
    match renderer {
        Renderer::Plus(plus) => plus.engine_latency_samples() as u32,
        Renderer::PlusTracked(tracked) => tracked.latency_samples() as u32,
    }
}

/// Why a selector command was refused. The code is what the shell branches on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelectError {
    UnknownRoom,
    UnknownHead,
    /// A head swap while the XTC canceller is armed: the canceller is paired
    /// to the HRIRs of the head it was designed from, and retuning it for a
    /// new head would also reset its filter history.
    HeadLockedByXtc,
    LatencyChangeRequiresReactivate(String),
    Protocol(String),
}

impl SelectError {
    #[must_use]
    pub fn code(&self) -> ErrorCode {
        match self {
            Self::UnknownRoom => ErrorCode::UnknownRoom,
            Self::UnknownHead => ErrorCode::UnknownHead,
            // No dedicated wire code exists for the head lock; the message
            // names the reason and the shell treats it as a refused command.
            Self::HeadLockedByXtc => ErrorCode::ProtocolError,
            Self::LatencyChangeRequiresReactivate(_) => ErrorCode::LatencyChangeRequiresReactivate,
            Self::Protocol(_) => ErrorCode::ProtocolError,
        }
    }

    #[must_use]
    pub fn message(&self) -> &str {
        match self {
            Self::UnknownRoom => "unknown room id",
            Self::UnknownHead => "unknown head id",
            Self::HeadLockedByXtc => {
                "the XTC canceller is paired to the head it was built from; restart the daemon to change heads"
            }
            Self::LatencyChangeRequiresReactivate(message) | Self::Protocol(message) => message,
        }
    }
}

/// Runtime room/head selection over one shared renderer.
///
/// The renderer is baked from the room geometry and the head assets, so a
/// switch builds a fresh [`Renderer`] and swaps it under a mutex the render
/// block already takes. A switch is only allowed while no relay session is
/// open: PDC is fixed for a plugin instance (D4), and this engine cannot prove
/// a rebuild latency-identical without building it. `set_room` before
/// `pcm_open` is the path the shell uses, and it changes the session that
/// follows.
pub struct Selector {
    cfg: Mutex<SinkConfig>,
    mesh: Option<abras_core::bem::TriangleMesh>,
    measured: Option<MeasuredHead>,
    mask: u32,
    renderer: Arc<Mutex<Renderer>>,
    active_room: Mutex<String>,
    active_head: Mutex<String>,
    generation: AtomicU64,
    /// The published capture-to-output latency: renderer + processors +
    /// limiter. This is what `pdc_frames` and `DaemonState.latency_samples`
    /// report; it is deliberately not the dry-path delay (see `run.rs`).
    latency: AtomicU32,
    /// The last measured renderer latency, without processors or the limiter.
    /// `Bridge::bypass_delay` is this plus the pre-crossfade processor
    /// latency (XTC), so an A/B fade never combs on the limiter lookahead.
    renderer_latency: AtomicU32,
    /// Latency of the startup-fixed processors that sit in the published
    /// chain: XTC (pre-crossfade) + unmask (post-crossfade). Set once through
    /// [`Selector::with_processor_latency`] before the selector is shared.
    processor_latency: u32,
    /// `SinkConfig::xtc`: a head swap would invalidate the canceller, so
    /// `set_head` refuses while this is true.
    xtc_locked: bool,
    /// The startup `room_json` path. `cfg.room_json` is cleared when a preset
    /// is selected so `resolve_room` honours the preset, but the path stays
    /// here: `sources()` keeps advertising `json:<file>` and selecting it
    /// restores `cfg.room_json`.
    json_source: Option<PathBuf>,
    /// The limiter lookahead that is part of the chain's PDC. A selector
    /// rebuild reports renderer + processors + limiter, matching the startup
    /// handshake.
    limiter_latency: u32,
    #[cfg(test)]
    rebuilt_with_mesh: AtomicUsize,
}

impl Selector {
    pub fn new(
        cfg: SinkConfig,
        mesh: Option<abras_core::bem::TriangleMesh>,
        measured: Option<MeasuredHead>,
        mask: u32,
        renderer: Arc<Mutex<Renderer>>,
        limiter_latency: u32,
    ) -> Self {
        let active_room = room_id(&cfg);
        let active_head = head_id(&cfg);
        let json_source = cfg.room_json.clone();
        let xtc_locked = cfg.xtc;
        let renderer_latency = renderer_latency(
            &renderer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        );
        let latency = if selector_limiter_sabotage() {
            renderer_latency
        } else {
            renderer_latency.saturating_add(limiter_latency)
        };
        Self {
            cfg: Mutex::new(cfg),
            mesh,
            measured,
            mask,
            renderer,
            active_room: Mutex::new(active_room),
            active_head: Mutex::new(active_head),
            generation: AtomicU64::new(0),
            latency: AtomicU32::new(latency),
            renderer_latency: AtomicU32::new(renderer_latency),
            processor_latency: 0,
            xtc_locked,
            json_source,
            limiter_latency,
            #[cfg(test)]
            rebuilt_with_mesh: AtomicUsize::new(0),
        }
    }

    /// Add the startup processors' published latency (XTC + unmask) to the
    /// selector's total. The limiter is already known from [`Selector::new`],
    /// so the total becomes renderer + processors + limiter. Builder-style:
    /// called by `run::connect` before the selector is shared, never at
    /// runtime (arming a processor mid-stream would change latency).
    #[must_use]
    pub fn with_processor_latency(mut self, latency: u32) -> Self {
        self.processor_latency = latency;
        let published_processor = if processor_latency_sabotage() {
            0
        } else {
            latency
        };
        let published_limiter = if selector_limiter_sabotage() {
            0
        } else {
            self.limiter_latency
        };
        let published = self
            .renderer_latency
            .load(Ordering::SeqCst)
            .saturating_add(published_processor)
            .saturating_add(published_limiter);
        self.latency.store(published, Ordering::SeqCst);
        self
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }

    /// The published capture-to-output latency (renderer + processors + limiter).
    #[must_use]
    pub fn latency_samples(&self) -> u32 {
        self.latency.load(Ordering::SeqCst)
    }

    /// The renderer's own latency, without processors or the limiter.
    #[must_use]
    pub fn renderer_latency_samples(&self) -> u32 {
        self.renderer_latency.load(Ordering::SeqCst)
    }

    #[must_use]
    pub fn active_room(&self) -> String {
        self.active_room
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    #[must_use]
    pub fn active_head(&self) -> String {
        self.active_head
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// The configured chain, as `list_sources` reports it.
    #[must_use]
    pub fn sources(&self) -> Sources {
        let cfg = self
            .cfg
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut rooms = vec![RoomEntry {
            id: "anechoic".to_string(),
            label: "Anechoic".to_string(),
        }];
        rooms.extend(ShoeboxPreset::ALL.iter().map(|preset| RoomEntry {
            id: preset.as_str().to_string(),
            label: preset.label().to_string(),
        }));
        let json_source = if set_room_json_sabotage() {
            cfg.room_json.as_ref()
        } else {
            cfg.room_json.as_ref().or(self.json_source.as_ref())
        };
        if let Some(path) = json_source {
            rooms.push(RoomEntry {
                id: format!("json:{}", basename(path)),
                label: "custom geometry".to_string(),
            });
        }
        let mut heads = vec![HeadEntry {
            id: "synthesized".to_string(),
            kind: "synth".to_string(),
        }];
        if let Some(path) = &cfg.sofa {
            heads.push(HeadEntry {
                id: format!("sofa:{}", basename(path)),
                kind: "sofa".to_string(),
            });
        }
        if let Some(path) = &cfg.head_mesh {
            heads.push(HeadEntry {
                id: format!("mesh:{}", basename(path)),
                kind: "mesh".to_string(),
            });
        }
        Sources { rooms, heads }
    }

    /// Apply a room selection. Only called when no relay session is open.
    pub fn set_room(&self, id: &str) -> Result<ActiveChain, SelectError> {
        let mut cfg = self
            .cfg
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        let json_id = self
            .json_source
            .as_ref()
            .map(|path| format!("json:{}", basename(path)));
        if json_id.as_deref() == Some(id) {
            // Re-select the startup JSON geometry. The path lives in
            // `json_source` precisely so a prior preset switch did not lose it.
            cfg.room_json = self.json_source.clone();
        } else {
            let selection = RoomSelection::parse(id).map_err(|_| SelectError::UnknownRoom)?;
            if selection.as_str() != id {
                return Err(SelectError::UnknownRoom);
            }
            cfg.room = selection;
            // `resolve_room` gives `room_json` precedence; clear the config
            // copy so the preset is the active geometry. `json_source` keeps
            // the path advertised and selectable.
            cfg.room_json = None;
        }
        if selector_sabotage() {
            *self
                .active_room
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = id.to_string();
            return Ok(ActiveChain {
                kind: "room",
                id: id.to_string(),
                generation: self.generation(),
                latency_samples: self.latency_samples(),
            });
        }
        if cfg.tracking {
            return Err(SelectError::LatencyChangeRequiresReactivate(
                "the tracked renderer's chain is built at startup; restart to change rooms".into(),
            ));
        }
        let resolved = cfg.resolve_room().map_err(|error| {
            SelectError::Protocol(format!("room `{id}` does not resolve: {error}"))
        })?;
        // A room switch must keep the head the operator actually selected.
        // Rebuilding from `self.mesh`/`self.measured` unconditionally would
        // silently re-enable a head `set_head("synthesized")` had turned off.
        let active_head = self.active_head();
        let (mesh, measured) = if set_room_head_sabotage() {
            (self.mesh.clone(), self.measured.clone())
        } else {
            self.head_assets(&cfg, &active_head)?
        };
        #[cfg(test)]
        if mesh.is_some() {
            self.rebuilt_with_mesh.fetch_add(1, Ordering::SeqCst);
        }
        let renderer = Renderer::new_with_assets_and_measured(
            cfg.renderer,
            cfg.plus_cfg(),
            self.mask,
            cfg.sample_rate,
            resolved.as_ref().and_then(|room| room.custom_room()),
            mesh.as_ref(),
            measured.as_ref(),
        );
        self.install(renderer);
        let latency = self.latency_samples();
        *self
            .active_room
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = id.to_string();
        *self
            .cfg
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = cfg;
        Ok(ActiveChain {
            kind: "room",
            id: id.to_string(),
            generation: self.generation(),
            latency_samples: latency,
        })
    }

    /// Apply a head selection. Only the configured assets are selectable: the
    /// daemon does not read a new SOFA or mesh file at runtime, so an id it
    /// did not load at startup is `unknown_head`, never a silent fallback.
    pub fn set_head(&self, id: &str) -> Result<ActiveChain, SelectError> {
        let cfg = self
            .cfg
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        // The canceller was designed from the startup head's HRIRs. Swapping
        // the renderer would leave the canceller filtering a different direct
        // path (and `retune_for_pose` resets its history), so refuse the swap
        // and name the reason instead of silently rendering a mismatch.
        if self.xtc_locked && !xtc_head_swap_sabotage() {
            return Err(SelectError::HeadLockedByXtc);
        }
        let (mesh, measured) = self.head_assets(&cfg, id)?;
        if selector_sabotage() {
            *self
                .active_head
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = id.to_string();
            return Ok(ActiveChain {
                kind: "head",
                id: id.to_string(),
                generation: self.generation(),
                latency_samples: self.latency_samples(),
            });
        }
        if cfg.tracking {
            return Err(SelectError::LatencyChangeRequiresReactivate(
                "the tracked renderer's chain is built at startup; restart to change heads".into(),
            ));
        }
        let resolved = cfg.resolve_room().map_err(|error| {
            SelectError::Protocol(format!("the active room does not resolve: {error}"))
        })?;
        let renderer = Renderer::new_with_assets_and_measured(
            cfg.renderer,
            cfg.plus_cfg(),
            self.mask,
            cfg.sample_rate,
            resolved.as_ref().and_then(|room| room.custom_room()),
            mesh.as_ref(),
            measured.as_ref(),
        );
        self.install(renderer);
        let latency = self.latency_samples();
        *self
            .active_head
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = id.to_string();
        Ok(ActiveChain {
            kind: "head",
            id: id.to_string(),
            generation: self.generation(),
            latency_samples: latency,
        })
    }

    /// Resolve one head id against the assets loaded at startup. The returned
    /// pair is exactly what the renderer must be built from: a synthesized
    /// selection supplies neither, a SOFA selection the measured set, and a
    /// mesh selection the mesh. Unknown ids are refused by name.
    fn head_assets(
        &self,
        cfg: &SinkConfig,
        id: &str,
    ) -> Result<(Option<abras_core::bem::TriangleMesh>, Option<MeasuredHead>), SelectError> {
        if id == "synthesized" {
            Ok((None, None))
        } else if let Some(name) = id.strip_prefix("sofa:") {
            match &cfg.sofa {
                Some(path) if basename(path) == name => Ok((None, self.measured.clone())),
                _ => Err(SelectError::UnknownHead),
            }
        } else if let Some(name) = id.strip_prefix("mesh:") {
            match &cfg.head_mesh {
                Some(path) if basename(path) == name => Ok((self.mesh.clone(), None)),
                _ => Err(SelectError::UnknownHead),
            }
        } else {
            Err(SelectError::UnknownHead)
        }
    }

    fn install(&self, renderer: Renderer) {
        let renderer_latency = renderer_latency(&renderer);
        let published_processor = if processor_latency_sabotage() {
            0
        } else {
            self.processor_latency
        };
        let published_limiter = if selector_limiter_sabotage() {
            0
        } else {
            self.limiter_latency
        };
        let total = renderer_latency
            .saturating_add(published_processor)
            .saturating_add(published_limiter);
        let old = {
            let mut slot = self
                .renderer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            std::mem::replace(&mut *slot, renderer)
        };
        // Drop the old bank outside the lock and off the render thread.
        drop(old);
        self.renderer_latency
            .store(renderer_latency, Ordering::SeqCst);
        self.latency.store(total, Ordering::SeqCst);
        self.generation.fetch_add(1, Ordering::SeqCst);
    }
}

fn basename(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

fn room_id(cfg: &SinkConfig) -> String {
    match &cfg.room_json {
        Some(path) => format!("json:{}", basename(path)),
        None => cfg.room.as_str().to_string(),
    }
}

fn head_id(cfg: &SinkConfig) -> String {
    if let Some(path) = &cfg.head_mesh {
        format!("mesh:{}", basename(path))
    } else if let Some(path) = &cfg.sofa {
        format!("sofa:{}", basename(path))
    } else {
        "synthesized".to_string()
    }
}

/// Everything the relay planes share: the one open session, the meter banks,
/// the selector, and the numbers a handshake reports.
pub struct RelayState {
    sample_rate: u32,
    quantum: u32,
    supported_rates: Vec<u32>,
    latency_samples: AtomicU32,
    next_session_id: AtomicU64,
    session_busy: AtomicBool,
    current: Mutex<Option<Arc<RelaySession>>>,
    /// Lock-free mirror of `current` read by the render callback's
    /// `pcm_active` check. Writers hold `current`'s mutex while they store the
    /// mirror, so a reader sees only a completed open or close.
    current_fast: ArcSwapOption<RelaySession>,
    /// Held across the "no session, so change the chain" check and the
    /// rebuild, and across `open_session`'s claim-and-read-latency, so the
    /// one-session rule cannot be interleaved. A room/head bake takes long
    /// enough that a plain atomic check leaves a real window: a session that
    /// opens inside it binds to the PDC the chain is about to replace (D4).
    select_gate: Mutex<()>,
    /// Admission gate for the one PCM slot shared by the v2 relay plane and
    /// the v1 file-player plane (D2). A handshake holds it across "is the
    /// other plane open?" and "claim this plane", so the two planes cannot
    /// both pass the check. It is a separate mutex from `select_gate` because
    /// `open_session` takes that one itself.
    admission: Mutex<()>,
    meters: Arc<RelayMeters>,
    selector: Option<Arc<Selector>>,
}

impl RelayState {
    #[must_use]
    pub fn new(
        sample_rate: u32,
        quantum: u32,
        latency_samples: u32,
        selector: Option<Arc<Selector>>,
    ) -> Arc<Self> {
        // The advertised set is the standard set intersected with what the
        // configured chain can build. In M1 the chain is built once at the
        // configured rate, so it advertises that rate alone; a relay handshake
        // for any other rate is refused with `rate_unsupported` rather than
        // silently resampled.
        let supported_rates = if abras_relay_protocol::SUPPORTED_RATES.contains(&sample_rate) {
            vec![sample_rate]
        } else {
            Vec::new()
        };
        Arc::new(Self {
            sample_rate,
            quantum,
            supported_rates,
            latency_samples: AtomicU32::new(latency_samples),
            next_session_id: AtomicU64::new(0),
            session_busy: AtomicBool::new(false),
            current: Mutex::new(None),
            current_fast: ArcSwapOption::empty(),
            select_gate: Mutex::new(()),
            admission: Mutex::new(()),
            meters: Arc::new(RelayMeters::default()),
            selector,
        })
    }

    /// Build the state for a server with no renderer attached (unit and
    /// socket tests): the control snapshot's numbers, no selector.
    #[must_use]
    pub fn from_snapshot(sample_rate: u32, quantum: u32, latency_samples: u32) -> Arc<Self> {
        Self::new(sample_rate, quantum, latency_samples, None)
    }

    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[must_use]
    pub fn quantum(&self) -> u32 {
        self.quantum
    }

    #[must_use]
    pub fn supported_rates(&self) -> &[u32] {
        &self.supported_rates
    }

    #[must_use]
    pub fn latency_samples(&self) -> u32 {
        self.latency_samples.load(Ordering::SeqCst)
    }

    pub fn set_latency_samples(&self, latency: u32) {
        self.latency_samples.store(latency, Ordering::SeqCst);
    }

    #[must_use]
    pub fn session_busy(&self) -> bool {
        self.session_busy.load(Ordering::SeqCst)
    }

    /// The one-PCM-slot admission gate shared by the v2 relay plane and the
    /// v1 file-player plane (D2). A handshake holds it across "is the other
    /// plane open?" and "claim this plane", so the two planes cannot both pass
    /// the check-then-claim.
    pub fn admission_gate(&self) -> std::sync::MutexGuard<'_, ()> {
        self.admission
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The gate that makes "no session, so the chain may change" atomic with
    /// "the slot is claimed, so read the latency it will report".
    /// `ABRAS_SABOTAGE_PIPEWIRE_SELECT_GATE=1` returns no guard, restoring the
    /// check-then-act the switch/open race test exercises.
    fn select_gate(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        if select_gate_sabotage() {
            return None;
        }
        Some(
            self.select_gate
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
    }

    #[must_use]
    pub fn meters(&self) -> &Arc<RelayMeters> {
        &self.meters
    }

    #[must_use]
    pub fn selector(&self) -> Option<&Arc<Selector>> {
        self.selector.as_ref()
    }

    /// The open session, if any. Lock-free: the render callback calls this per
    /// block, and queueing behind a control-thread open/close is exactly the
    /// stall the mirror exists to remove.
    #[must_use]
    pub fn current(&self) -> Option<Arc<RelaySession>> {
        self.current_fast.load_full()
    }

    #[must_use]
    pub fn queue_frames(&self) -> u32 {
        queue_frames(self.sample_rate)
    }

    /// Reserve the one relay session, create its ring, and publish it.
    pub fn open_session(&self, open: &PcmOpenRequest) -> Result<Arc<RelaySession>, ErrorCode> {
        if !handshake_sabotage()
            && (open.rate != self.sample_rate || !self.supported_rates.contains(&open.rate))
        {
            return Err(ErrorCode::RateUnsupported);
        }
        // Keep the claim and the latency read atomic with a chain switch.
        let _gate = self.select_gate();
        if !session_sabotage()
            && self
                .session_busy
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
        {
            return Err(ErrorCode::SessionBusy);
        }
        let queue = queue_frames(self.sample_rate);
        let pre_roll = clamp_pre_roll(open.pre_roll_frames, self.quantum, queue);
        let latency = self.latency_samples();
        let id = self.next_session_id.fetch_add(1, Ordering::SeqCst) + 1;
        let ring = RelayRing::new(queue as usize, pre_roll as usize);
        // The ring rounds its capacity up to a power of two and gates on at
        // most that many frames. When the honored bounds cross (a quantum
        // above queue/4 - 128) the clamped request exceeds what the ring can
        // hold, and the ring gates on its capacity instead. `pre_roll_frames`
        // is the target the shell schedules against and `pdc_frames` is the
        // latency the plugin host compensates, so both must name the gate the
        // ring honors, not the request it refused; publishing the unclamped
        // value made a 4096-frame quantum report 8448 frames against a
        // 8192-frame gate (256 frames of over-compensation).
        let honored_pre_roll = if pre_roll_report_sabotage() {
            pre_roll
        } else {
            u32::try_from(ring.pre_roll_frames()).unwrap_or(pre_roll)
        };
        let session = Arc::new(RelaySession {
            id,
            rate: self.sample_rate,
            pre_roll_frames: honored_pre_roll,
            latency_samples: latency,
            quantum: self.quantum,
            queue_frames: queue,
            ring,
            opened: Instant::now(),
        });
        let mut current = self
            .current
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *current = Some(session.clone());
        // Publish the lock-free mirror while the writer mutex still orders it
        // against a concurrent close.
        self.current_fast.store(Some(session.clone()));
        drop(current);
        Ok(session)
    }

    /// Close `id` if it is still the current session. A close for any other
    /// id (a duplicate or delayed teardown of an already-closed session) must
    /// not release the slot the current session holds, or a second session
    /// could be opened while the first is still live.
    pub fn close_session(&self, id: u64) {
        let mut current = self
            .current
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let was_current = current.as_ref().is_some_and(|session| session.id == id);
        if was_current {
            *current = None;
            self.current_fast.store(None);
        }
        drop(current);
        if was_current || stale_close_sabotage() {
            self.session_busy.store(false, Ordering::SeqCst);
        }
    }

    /// Apply `set_room` under the session rule: a switch while a relay session
    /// is open is refused with `latency_change_requires_reactivate`, because
    /// PDC cannot change under a plugin instance (D4).
    pub fn set_room(&self, id: &str) -> Result<ActiveChain, SelectError> {
        // Held across the check, the bake, and the latency publish: a session
        // that slipped in between would report a PDC the new chain no longer
        // has (D4).
        let _gate = self.select_gate();
        let selector = self
            .selector
            .as_ref()
            .ok_or_else(|| SelectError::Protocol("this daemon has no selector".into()))?;
        if self.session_busy() {
            return Err(SelectError::LatencyChangeRequiresReactivate(
                "a relay session is open; close it and select again".into(),
            ));
        }
        let active = selector.set_room(id)?;
        self.set_latency_samples(active.latency_samples);
        Ok(active)
    }

    /// Apply `set_head` under the same rule as [`Self::set_room`].
    pub fn set_head(&self, id: &str) -> Result<ActiveChain, SelectError> {
        // Same gate as `set_room`: the head swap changes the renderer latency.
        let _gate = self.select_gate();
        let selector = self
            .selector
            .as_ref()
            .ok_or_else(|| SelectError::Protocol("this daemon has no selector".into()))?;
        if self.session_busy() {
            return Err(SelectError::LatencyChangeRequiresReactivate(
                "a relay session is open; close it and select again".into(),
            ));
        }
        let active = selector.set_head(id)?;
        self.set_latency_samples(active.latency_samples);
        Ok(active)
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.selector
            .as_ref()
            .map_or(0, |selector| selector.generation())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use abras_core::dsp::MASK_STEREO;
    use abras_core::plus::RendererMode;
    use abras_relay_protocol::wire::PcmMode;

    fn plus_config() -> SinkConfig {
        SinkConfig {
            renderer: RendererMode::Plus,
            sample_rate: 48_000,
            ..SinkConfig::default()
        }
    }

    fn plus_selector() -> Arc<Selector> {
        let cfg = plus_config();
        let renderer = Arc::new(Mutex::new(Renderer::new(
            RendererMode::Plus,
            cfg.plus_cfg(),
            MASK_STEREO,
            48_000,
        )));
        Arc::new(Selector::new(cfg, None, None, MASK_STEREO, renderer, 0))
    }

    fn relay_open() -> PcmOpenRequest {
        PcmOpenRequest {
            version: 2,
            mode: PcmMode::Relay,
            rate: 48_000,
            channels: 2,
            pre_roll_frames: 960,
            block_frames: 512,
        }
    }

    fn frames(count: usize, start: usize) -> Vec<f32> {
        (0..count)
            .flat_map(|frame| {
                let value = ((start + frame) % 4096) as f32;
                [value, value]
            })
            .collect()
    }

    #[test]
    fn ring_moves_ten_million_frames_without_loss() {
        use std::sync::atomic::AtomicBool;

        let ring = Arc::new(RelayRing::new(1 << 20, 2_304));
        let done = Arc::new(AtomicBool::new(false));
        let producer = {
            let ring = ring.clone();
            let done = done.clone();
            std::thread::spawn(move || {
                let mut sent = 0usize;
                while sent < 10_000_000 {
                    let chunk = 512.min(10_000_000 - sent);
                    while ring.queued_frames() + chunk > ring.capacity_frames() {
                        std::hint::spin_loop();
                    }
                    let block: Vec<f32> = (0..chunk)
                        .flat_map(|i| {
                            let v = ((sent + i) % 1_000) as f32;
                            [v, v]
                        })
                        .collect();
                    ring.push(&block, sent as u64).unwrap();
                    sent += chunk;
                }
                done.store(true, Ordering::Release);
            })
        };

        let mut left = vec![0.0f32; 512];
        let mut right = vec![0.0f32; 512];
        let mut popped = 0usize;
        // The consumer models the output callback: it never asks for more
        // frames than are queued, so a short pull is a bug under test, not an
        // expected underrun. (The underrun counter has its own test.)
        loop {
            let remaining = 10_000_000_usize.saturating_sub(popped);
            if remaining == 0 {
                break;
            }
            let queued = ring.queued_frames();
            if queued == 0 {
                if done.load(Ordering::Acquire) {
                    break;
                }
                std::hint::spin_loop();
                continue;
            }
            let want = 512.min(remaining).min(queued);
            let got = ring.pop_into(&mut left[..want], &mut right[..want]);
            for frame in 0..got {
                let expected = ((popped + frame) % 1_000) as f32;
                assert_eq!(left[frame], expected, "frame {}", popped + frame);
                assert_eq!(right[frame], expected, "frame {}", popped + frame);
            }
            popped += got;
            if got == 0 && !ring.started() {
                std::hint::spin_loop();
            }
        }
        producer.join().unwrap();
        let stats = ring.stats();
        assert_eq!(stats.pushed_frames, 10_000_000);
        assert_eq!(stats.popped_frames as usize, popped);
        assert_eq!(popped, 10_000_000, "the consumer lost frames");
        assert_eq!(stats.overrun_frames, 0);
        assert_eq!(stats.underrun_frames, 0);
    }

    #[test]
    fn ring_drops_oldest_at_capacity_and_counts_it() {
        let ring = RelayRing::new(128, 64);
        ring.push(&vec![1.0f32; 64 * 2], 0).unwrap();
        ring.push(&vec![2.0f32; 100 * 2], 64).unwrap();
        let stats = ring.stats();
        assert_eq!(ring.queued_frames(), 128);
        assert_eq!(stats.overrun_frames, 36);
        let mut left = vec![0.0f32; 128];
        let mut right = vec![0.0f32; 128];
        let got = ring.pop_into(&mut left, &mut right);
        assert_eq!(got, 128);
        // The oldest 36 frames were dropped; the retained head of the queue is
        // the last 28 frames of the first push followed by the second push.
        assert_eq!(left[0], 1.0);
    }

    #[test]
    fn pre_roll_gate_holds_silence_until_target() {
        let ring = RelayRing::new(4096, 512);
        ring.push(&frames(256, 0), 0).unwrap();
        let mut left = vec![1.0f32; 256];
        let mut right = vec![1.0f32; 256];
        assert_eq!(ring.pop_into(&mut left, &mut right), 0);
        assert!(left.iter().all(|&x| x == 0.0));
        assert_eq!(ring.stats().underrun_frames, 0);
        ring.push(&frames(256, 256), 256).unwrap();
        assert!(ring.started());
        let got = ring.pop_into(&mut left, &mut right);
        assert_eq!(got, 256);
        left[..got]
            .iter()
            .enumerate()
            .for_each(|(i, &x)| assert_eq!(x, (i % 4096) as f32));
    }

    #[test]
    fn a_started_ring_counts_every_missing_frame_as_an_underrun() {
        let ring = RelayRing::new(256, 64);
        ring.push(&frames(64, 0), 0).unwrap();
        assert!(ring.started());
        let mut left = vec![0.0f32; 64];
        let mut right = vec![0.0f32; 64];
        assert_eq!(ring.pop_into(&mut left, &mut right), 64);
        assert_eq!(ring.stats().underrun_frames, 0);
        let mut left = vec![0.0f32; 128];
        let mut right = vec![0.0f32; 128];
        assert_eq!(ring.pop_into(&mut left, &mut right), 0);
        assert_eq!(ring.stats().underrun_frames, 128);
        assert!(left.iter().all(|&value| value == 0.0));
    }

    /// The producer-side gap rule: a position that does not follow the last
    /// chunk is one discontinuity, and the expectation re-bases at the new
    /// position so the next contiguous chunk is clean. The frames the producer
    /// skipped are never invented; a backwards jump is a gap too (a restart).
    #[test]
    fn a_gap_jumped_push_counts_one_discontinuity_and_rebases() {
        let ring = RelayRing::new(256, 0);
        assert_eq!(ring.push(&frames(8, 0), 0), Ok(8));
        assert_eq!(ring.stats().discontinuities, 0);

        // The producer skipped frames 8..100: one gap, counted once.
        assert_eq!(ring.push(&frames(8, 0), 100), Ok(8));
        let stats = ring.stats();
        assert_eq!(stats.discontinuities, 1);
        assert_eq!(stats.pushed_frames, 16);
        assert_eq!(stats.queued_frames, 16);

        // The expectation moved with the gap: the next chunk is contiguous.
        assert_eq!(ring.push(&frames(8, 0), 108), Ok(8));
        assert_eq!(
            ring.stats().discontinuities,
            1,
            "a contiguous chunk after a gap must not be counted again"
        );

        // A backwards jump is a gap (the producer restarted its timeline).
        assert_eq!(ring.push(&frames(8, 0), 0), Ok(8));
        assert_eq!(ring.stats().discontinuities, 2);
    }

    /// A refused chunk is a protocol violation, not audio: `push` must reject
    /// it before it can move the timeline, so the next valid chunk is not
    /// counted as a discontinuity and no counter records a frame that never
    /// existed.
    #[test]
    fn a_rejected_chunk_leaves_the_timeline_and_counters_untouched() {
        let ring = RelayRing::new(128, 0);
        assert_eq!(ring.push(&[0.0; 3], 0), Err(RingError::OddSamples(3)));
        assert_eq!(
            ring.push(&[0.0; 130 * 2], 0),
            Err(RingError::FrameTooLarge {
                frames: 130,
                capacity: 128
            })
        );
        assert_eq!(ring.push(&[], 0), Ok(0));
        let stats = ring.stats();
        assert_eq!(stats.pushed_frames, 0);
        assert_eq!(stats.discontinuities, 0);
        assert_eq!(stats.queued_frames, 0);

        // The rejects did not move `expected_position`: the first valid chunk
        // starts the timeline at 0 without being called a gap.
        assert_eq!(ring.push(&frames(8, 0), 0), Ok(8));
        let stats = ring.stats();
        assert_eq!(stats.discontinuities, 0);
        assert_eq!(stats.pushed_frames, 8);
        assert!(ring.started(), "a zero pre-roll starts on the first chunk");
        let (mut left, mut right) = ([0.0f32; 8], [0.0f32; 8]);
        assert_eq!(ring.pop_into(&mut left, &mut right), 8);
        for (frame, &value) in left.iter().enumerate() {
            assert_eq!(value, (frame % 4096) as f32);
        }
    }

    /// A flush is the seek/pause contract: queued audio is dropped, the
    /// pre-roll gate is re-armed, and the next chunk's position re-bases the
    /// timeline instead of counting as a discontinuity.
    #[test]
    fn flush_re_arms_the_pre_roll_gate_and_rebases_the_timeline() {
        let ring = RelayRing::new(256, 64);
        ring.push(&frames(64, 0), 0).unwrap();
        assert!(ring.started());
        let (mut left, mut right) = ([0.0f32; 32], [0.0f32; 32]);
        assert_eq!(ring.pop_into(&mut left, &mut right), 32);

        ring.flush(10_000);
        let stats = ring.stats();
        assert_eq!(
            stats.queued_frames, 0,
            "the flush dropped the buffered tail"
        );
        assert!(!stats.started, "the next run must re-earn its pre-roll");
        assert_eq!(stats.flush_count, 1);
        // Priming again: a short pull is gated silence, not an underrun.
        assert_eq!(ring.pop_into(&mut left, &mut right), 0);
        assert_eq!(ring.stats().underrun_frames, 0);

        ring.push(&frames(32, 0), 10_000).unwrap();
        assert!(!ring.started(), "below the target the gate stays shut");
        assert_eq!(
            ring.stats().discontinuities,
            0,
            "the flush set the expectation"
        );
        ring.push(&frames(32, 32), 10_032).unwrap();
        assert!(ring.started());
        assert_eq!(ring.stats().discontinuities, 0);
        assert_eq!(ring.pop_into(&mut left, &mut right), 32);
        for (frame, &value) in left.iter().enumerate() {
            assert_eq!(value, (frame % 4096) as f32);
        }
    }

    /// A non-finite sample must never reach the renderer: the producer
    /// replaces it with silence and counts it, so one NaN cannot poison a
    /// whole block or the meter detectors downstream.
    #[test]
    fn non_finite_samples_are_replaced_with_silence_and_counted() {
        let ring = RelayRing::new(64, 0);
        ring.push(
            &[f32::NAN, 1.0, f32::INFINITY, -1.0, 2.0, f32::NEG_INFINITY],
            0,
        )
        .unwrap();
        let stats = ring.stats();
        assert_eq!(stats.non_finite_samples, 3);
        assert_eq!(stats.queued_frames, 3);
        let (mut left, mut right) = ([9.0f32; 3], [9.0f32; 3]);
        assert_eq!(ring.pop_into(&mut left, &mut right), 3);
        assert_eq!(left, [0.0, 0.0, 2.0]);
        assert_eq!(right, [1.0, -1.0, 0.0]);
    }

    #[test]
    fn meter_banks_take_every_block_maximum() {
        let shared = Arc::new(RelayMeters::default());
        let guard = shared.watch().expect("first watch wins");
        assert!(shared.watched());
        assert!(shared.watch().is_none(), "a second subscriber is refused");
        shared.observe(&[0.5, 0.25], &[0.0, 0.0], &[0.5, 0.25]);
        shared.observe(&[0.75, 0.1], &[0.0, 0.0], &[0.75, 0.1]);
        let reading = shared.take();
        assert_eq!(reading.blocks, 2);
        assert_eq!(reading.pre_tp_lin, [0.75, 0.25]);
        assert_eq!(reading.post_tp_lin, [0.75, 0.25]);
        assert_eq!(reading.gr_db, [0.0, 0.0]);
        // A second take is empty: the banks are consumed, not latched.
        assert_eq!(shared.take().blocks, 0);
        drop(guard);
        assert!(!shared.watched());
    }

    #[test]
    fn selector_lists_refuses_and_bumps_generation() {
        let selector = plus_selector();
        let sources = selector.sources();
        assert_eq!(sources.rooms[0].id, "anechoic");
        assert!(sources.rooms.iter().any(|room| room.id == "control-room"));
        assert_eq!(sources.heads[0].id, "synthesized");
        assert!(matches!(
            selector.set_room("no-such-room"),
            Err(SelectError::UnknownRoom)
        ));
        assert!(matches!(
            selector.set_head("sofa:none.sofa"),
            Err(SelectError::UnknownHead)
        ));
        let before = selector.generation();
        let active = selector.set_room("control-room").unwrap();
        assert_eq!(active.id, "control-room");
        assert!(selector.generation() > before);
        assert_eq!(selector.active_room(), "control-room");
    }

    /// Temp room JSON that removes itself on drop.
    struct TempRoom(PathBuf);

    impl Drop for TempRoom {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn room_json(dims: [f64; 3]) -> TempRoom {
        let mut geometry =
            abras_core::room::RoomGeometry::from_shoebox_preset(ShoeboxPreset::ControlRoom);
        geometry.dims_m = dims;
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "abras-pipewire-selector-room-{}-{unique}.json",
            std::process::id()
        ));
        std::fs::write(&path, serde_json::to_vec(&geometry).unwrap()).unwrap();
        TempRoom(path)
    }

    /// R2-9(a): a preset switch used to clear `cfg.room_json`, so the startup
    /// `json:<file>` room vanished from `sources()` and became unselectable.
    /// `ABRAS_SABOTAGE_PIPEWIRE_SET_ROOM_JSON=1` restores that loss.
    #[test]
    fn json_room_survives_a_preset_switch_and_can_be_reselected() {
        let json = room_json([10.0, 8.0, 5.0]);
        let json_id = format!("json:{}", json.0.file_name().unwrap().to_string_lossy());
        let mut cfg = plus_config();
        cfg.room_json = Some(json.0.clone());
        let renderer = Arc::new(Mutex::new(Renderer::new(
            RendererMode::Plus,
            cfg.plus_cfg(),
            MASK_STEREO,
            48_000,
        )));
        let selector = Selector::new(cfg, None, None, MASK_STEREO, renderer, 0);
        assert!(
            selector
                .sources()
                .rooms
                .iter()
                .any(|room| room.id == json_id),
            "the startup json room must be listed"
        );

        let active = selector.set_room("control-room").unwrap();
        assert_eq!(active.id, "control-room");
        assert!(
            selector
                .sources()
                .rooms
                .iter()
                .any(|room| room.id == json_id),
            "the json room disappeared from sources after a preset switch: {:?}",
            selector.sources().rooms
        );

        let active = selector.set_room(&json_id).unwrap();
        assert_eq!(active.id, json_id);
        assert_eq!(selector.active_room(), json_id);
    }

    /// R2-9(b): `set_room` rebuilt from the configured mesh/measured assets,
    /// ignoring `active_head()`. After `set_head("synthesized")`, a room switch
    /// silently re-enabled the mesh. The test-only counter records whether the
    /// rebuild handed a mesh to the renderer.
    /// `ABRAS_SABOTAGE_PIPEWIRE_SET_ROOM_HEAD=1` restores the old asset choice.
    #[test]
    fn synthesized_head_stays_synthesized_across_a_room_switch() {
        let mesh = abras_core::bem::TriangleMesh {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0],
                [0.0, 0.1, 0.0],
                [0.0, 0.0, 0.1],
            ],
            faces: vec![[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
        };
        let mut cfg = plus_config();
        cfg.head_mesh = Some(PathBuf::from("configured-head.obj"));
        let renderer = Arc::new(Mutex::new(Renderer::new(
            RendererMode::Plus,
            cfg.plus_cfg(),
            MASK_STEREO,
            48_000,
        )));
        let selector = Selector::new(cfg, Some(mesh), None, MASK_STEREO, renderer, 0);
        assert_eq!(selector.active_head(), "mesh:configured-head.obj");

        selector.set_head("synthesized").unwrap();
        assert_eq!(selector.active_head(), "synthesized");
        selector.set_room("control-room").unwrap();
        assert_eq!(selector.active_head(), "synthesized");
        assert_eq!(
            selector.rebuilt_with_mesh.load(Ordering::SeqCst),
            0,
            "a room switch rebuilt with the configured mesh, re-enabling the deselected head"
        );
    }

    /// R2-9(c): a selector rebuild used to overwrite the handshake latency with
    /// the renderer's alone, dropping the limiter lookahead from PDC.
    /// `ABRAS_SABOTAGE_PIPEWIRE_SELECTOR_LIMITER=1` restores that drop.
    #[test]
    fn selector_latency_keeps_the_limiter_after_a_switch() {
        let cfg = plus_config();
        let renderer = Renderer::new(RendererMode::Plus, cfg.plus_cfg(), MASK_STEREO, 48_000);
        let base = renderer_latency(&renderer);
        let limiter = 512;
        let selector = Arc::new(Selector::new(
            cfg,
            None,
            None,
            MASK_STEREO,
            Arc::new(Mutex::new(renderer)),
            limiter,
        ));
        assert_eq!(selector.latency_samples(), base + limiter);
        let relay = RelayState::new(
            48_000,
            1024,
            selector.latency_samples(),
            Some(selector.clone()),
        );
        let active = relay.set_room("control-room").unwrap();
        assert_eq!(active.latency_samples, base + limiter);
        assert_eq!(selector.latency_samples(), base + limiter);
        assert_eq!(relay.latency_samples(), base + limiter);
    }

    /// P-1: the selector publishes renderer + processors + limiter while
    /// `renderer_latency_samples()` stays the bare renderer latency that
    /// `Bridge::bypass_delay` is built from. `..._SKIP_PROCESSOR_LATENCY=1`
    /// drops the processor term and the total assertion goes red.
    #[test]
    fn selector_reports_renderer_plus_processors_plus_limiter() {
        let cfg = plus_config();
        let renderer = Renderer::new(RendererMode::Plus, cfg.plus_cfg(), MASK_STEREO, 48_000);
        let base = renderer_latency(&renderer);
        let processors = 1_024 + 768; // XTC + unmask
        let limiter = 512;
        let selector = Arc::new(
            Selector::new(
                cfg,
                None,
                None,
                MASK_STEREO,
                Arc::new(Mutex::new(renderer)),
                limiter,
            )
            .with_processor_latency(processors),
        );
        assert_eq!(selector.renderer_latency_samples(), base);
        assert_eq!(selector.latency_samples(), base + processors + limiter);
        // An anechoic rebuild keeps both ledgers: same renderer family, same
        // startup processors.
        let active = selector.set_room("anechoic").unwrap();
        assert_eq!(active.latency_samples, base + processors + limiter);
        assert_eq!(selector.renderer_latency_samples(), base);
        assert_eq!(selector.latency_samples(), base + processors + limiter);
    }

    /// I-14 §8.3: the canceller is paired to the head it was designed from, so
    /// a relay head swap is refused while XTC is armed; a room swap (a
    /// tail-only change) stays allowed. `..._XTC_ALLOW_HEAD_SWAP=1` restores
    /// the swap and the refusal assertion goes red.
    #[test]
    fn head_swap_is_refused_while_xtc_is_armed() {
        let cfg = SinkConfig {
            xtc: true,
            ..plus_config()
        };
        let renderer = Renderer::new(RendererMode::Plus, cfg.plus_cfg(), MASK_STEREO, 48_000);
        let selector = Arc::new(Selector::new(
            cfg,
            None,
            None,
            MASK_STEREO,
            Arc::new(Mutex::new(renderer)),
            0,
        ));
        assert_eq!(
            selector.set_head("synthesized"),
            Err(SelectError::HeadLockedByXtc)
        );
        // The late tail may change without invalidating the direct-path HRIRs.
        assert!(selector.set_room("anechoic").is_ok());
    }

    #[test]
    fn relay_state_refuses_a_second_session_and_a_switch_while_open() {
        let relay = RelayState::new(48_000, 1024, 721, Some(plus_selector()));
        let session = relay.open_session(&relay_open()).unwrap();
        assert_eq!(session.pre_roll_frames, 2_304);
        assert_eq!(session.pdc_frames(), 2_304 + 721);
        assert_eq!(
            relay.open_session(&relay_open()).unwrap_err(),
            ErrorCode::SessionBusy
        );
        assert!(matches!(
            relay.set_room("control-room"),
            Err(SelectError::LatencyChangeRequiresReactivate(_))
        ));
        relay.close_session(session.id);
        assert!(!relay.session_busy());
        assert!(relay.current().is_none());
        assert!(relay.set_room("control-room").is_ok());
    }

    /// A quantum of 4096 at 48 kHz crosses the pre-roll bounds: the honored
    /// request is 8448 frames, but a 4800-frame queue's ring rounds its
    /// capacity up to 8192 and gates on that. The published `pre_roll_frames`
    /// and `pdc_frames` used to advertise the 8448 the ring refused, so the
    /// shell and the plugin host compensated for 256 frames that never
    /// existed. `ABRAS_SABOTAGE_PIPEWIRE_PRE_ROLL_REPORT=1` restores the
    /// unclamped report and reds this test.
    #[test]
    fn the_published_pre_roll_is_the_gate_the_ring_honors() {
        let relay = RelayState::new(48_000, 4_096, 721, None);
        let session = relay.open_session(&relay_open()).unwrap();
        let gate = session.ring.pre_roll_frames() as u32;
        assert_eq!(gate, 8_192, "this quantum must exercise the ring's clamp");
        assert_eq!(session.pre_roll_frames, gate);
        assert_eq!(session.pdc_frames(), gate + 721);
        relay.close_session(session.id);
    }

    /// The one-session rule was a check-then-act: `set_room` loaded
    /// `session_busy`, then baked for as long as a room rebuild takes, and an
    /// `open_session` arriving in that window claimed the slot and bound its
    /// PDC to the latency the bake was about to replace (D4: PDC cannot change
    /// under a plugin instance). The gate makes the two atomic.
    /// `ABRAS_SABOTAGE_PIPEWIRE_SELECT_GATE=1` removes it and reds this test.
    #[test]
    fn a_session_cannot_open_while_a_chain_switch_is_in_flight() {
        let cfg = plus_config();
        let renderer = Arc::new(Mutex::new(Renderer::new(
            RendererMode::Plus,
            cfg.plus_cfg(),
            MASK_STEREO,
            48_000,
        )));
        let selector = Arc::new(Selector::new(
            cfg,
            None,
            None,
            MASK_STEREO,
            renderer.clone(),
            0,
        ));
        let relay = RelayState::new(48_000, 1024, selector.latency_samples(), Some(selector));
        // Park the switch inside the selector's rebuild: it has already
        // passed the `session_busy` check and has not published yet.
        let held = renderer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let switching = {
            let relay = relay.clone();
            // An anechoic rebuild is cheap; the switch parks at `install`,
            // which needs the renderer held above, after the busy check.
            std::thread::spawn(move || relay.set_room("anechoic"))
        };
        std::thread::sleep(std::time::Duration::from_millis(100));

        let (sender, receiver) = std::sync::mpsc::channel();
        let opening = {
            let relay = relay.clone();
            std::thread::spawn(move || {
                let _ = sender.send(relay.open_session(&relay_open()));
            })
        };
        assert!(
            receiver
                .recv_timeout(std::time::Duration::from_millis(200))
                .is_err(),
            "a session opened while a chain switch was still in flight"
        );

        drop(held);
        let session = receiver
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the open must proceed once the switch finishes")
            .expect("the slot is free after the switch");
        switching.join().unwrap().unwrap();
        opening.join().unwrap();
        assert!(relay.session_busy());
        relay.close_session(session.id);
    }

    /// The render callback reads [`RelayState::current`] through the
    /// lock-free mirror; every writer must publish it while the writer mutex
    /// still orders open/close, including the stale-close guard.
    #[test]
    fn the_lock_free_current_slot_tracks_open_and_stale_close() {
        let relay = RelayState::new(48_000, 1024, 721, Some(plus_selector()));
        assert!(relay.current().is_none(), "no session before any open");
        let first = relay.open_session(&relay_open()).expect("first open");
        assert_eq!(
            relay.current().map(|session| session.id),
            Some(first.id),
            "open must publish the mirror"
        );
        relay.close_session(first.id);
        assert!(relay.current().is_none(), "close must release the mirror");
        let second = relay.open_session(&relay_open()).expect("second open");
        relay.close_session(first.id);
        assert_eq!(
            relay.current().map(|session| session.id),
            Some(second.id),
            "a stale close must not release the live session's mirror"
        );
        relay.close_session(second.id);
        assert!(relay.current().is_none());
    }

    #[test]
    fn a_stale_close_does_not_release_the_open_session() {
        let relay = RelayState::new(48_000, 1024, 721, Some(plus_selector()));
        let first = relay.open_session(&relay_open()).unwrap();
        relay.close_session(first.id);
        assert!(!relay.session_busy());

        let second = relay.open_session(&relay_open()).unwrap();
        assert!(relay.session_busy());
        // A duplicate teardown for the already-closed first session must not
        // free the slot the second session holds.
        relay.close_session(first.id);
        assert!(
            relay.session_busy(),
            "a stale close released the live session's slot"
        );
        assert_eq!(
            relay.open_session(&relay_open()).unwrap_err(),
            ErrorCode::SessionBusy
        );

        relay.close_session(second.id);
        assert!(!relay.session_busy());
        assert!(relay.current().is_none());
    }

    #[test]
    fn unsupported_rate_is_refused_by_name() {
        let relay = RelayState::new(44_100, 1024, 721, None);
        assert_eq!(
            relay.open_session(&relay_open()).unwrap_err(),
            ErrorCode::RateUnsupported
        );
        assert_eq!(relay.supported_rates(), &[44_100]);
        // A non-standard configured rate advertises nothing at all.
        let odd = RelayState::new(47_000, 1024, 0, None);
        assert!(odd.supported_rates().is_empty());
    }
}
