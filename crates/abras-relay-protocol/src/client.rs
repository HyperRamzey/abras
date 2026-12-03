//! Relay client: the connect/handshake/stream state machine and the
//! RT-safe dry/wet output stage.
//!
//! Contract: `docs/handoffs/windows-relay-design-2026-12-02.md` §2.7. This
//! module owns both halves of the plugin's relay link:
//!
//! - [`RelayClient`] runs on the shell's worker thread. [`RelayClient::tick`]
//!   connects the control and PCM planes, negotiates `relay_hello` and the v2
//!   `pcm_open` handshake, pumps PCM in both directions, watches the stats
//!   stream for staleness, and reschedules reconnects with the contract's
//!   bounded backoff. It may block briefly on socket I/O, so it must never be
//!   called from `process()`.
//! - [`Output`] runs on the audio thread. [`Output::process`] allocates
//!   nothing, takes no locks, makes no syscalls, and logs nothing: it reads
//!   atomics and a lock-free SPSC ring, then mixes the PDC-delayed dry signal
//!   with the daemon's wet signal through the contract's ramps.
//!
//! The two halves share only [`Shared`] (atomics + two preallocated rings),
//! built once at activation. State transitions are published through one
//! atomic byte so the audio thread never sees a torn state.

use crate::frame::{FrameHeader, FrameKind, HEADER_BYTES};
use crate::transport::{self, Transport};
use crate::wire::{ErrorCode, RELAY_PROTOCOL_VERSION};
use crate::{KEEPALIVE_INTERVAL, MAX_PAYLOAD_BYTES, queue_frames};
use serde_json::Value;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// First reconnect delay, and the steady-state delay for the first three
/// failures (§2.7).
pub const RETRY_INITIAL_MS: u64 = 250;

/// Ceiling of the reconnect backoff, reached after [`RETRY_SLOW_AFTER`]
/// consecutive failures (§2.7).
pub const RETRY_MAX_MS: u64 = 2_000;

/// Consecutive failures after which the delay becomes [`RETRY_MAX_MS`].
pub const RETRY_SLOW_AFTER: u32 = 3;

/// A `Live` session that has seen no stats event or keepalive for this long is
/// treated as dead (§2.7).
pub const STALE_AFTER_MS: u64 = 1_000;

/// Dry pass-through entry/exit ramp (§2.7).
pub const DRY_RAMP_MS: u64 = 5;

/// Dry-to-wet crossfade at the end of priming (§2.7).
pub const WET_CROSSFADE_MS: u64 = 10;

/// `u32::MAX` in the shared PDC slot means "no session has fixed it yet".
const PDC_UNFIXED: u32 = u32::MAX;

/// `ABRAS_SABOTAGE_RELAY_RECONNECT=1`: never back off past
/// [`RETRY_INITIAL_MS`], so `retry_backoff_reaches_two_seconds` goes red.
#[cfg(any(test, debug_assertions))]
fn reconnect_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_RELAY_RECONNECT")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Release twin: the shipped client ignores the switch, so the name string
/// above is not compiled into the artifact.
#[cfg(not(any(test, debug_assertions)))]
fn reconnect_sabotage() -> bool {
    false
}

/// Delay before the next connection attempt after `consecutive_failures`
/// failed attempts: 250 ms, then 2 s once three attempts have failed.
#[must_use]
pub fn retry_delay_ms(consecutive_failures: u32) -> u64 {
    if reconnect_sabotage() {
        return RETRY_INITIAL_MS;
    }
    if consecutive_failures >= RETRY_SLOW_AFTER {
        RETRY_MAX_MS
    } else {
        RETRY_INITIAL_MS
    }
}

/// `ABRAS_SABOTAGE_RELAY_PARTIAL_WRITE=1`: restart a partially written PCM
/// frame at byte zero, duplicating bytes, so
/// `partial_pcm_writes_resume_at_the_exact_byte` goes red.
#[cfg(any(test, debug_assertions))]
fn partial_write_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_RELAY_PARTIAL_WRITE")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Release twin: the shipped client ignores the switch, so the name string
/// above is not compiled into the artifact.
#[cfg(not(any(test, debug_assertions)))]
fn partial_write_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_RELAY_CLIENT_FLUSH=1`: treat a daemon flush like a
/// keepalive, so the ring is not re-based and
/// `flush_from_the_daemon_rebases_the_ring_and_the_send_position` goes red.
#[cfg(any(test, debug_assertions))]
fn flush_ignore_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_RELAY_CLIENT_FLUSH")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Release twin: the shipped client ignores the switch.
#[cfg(not(any(test, debug_assertions)))]
fn flush_ignore_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_RELAY_SYSTEM_CONNECT=1`: refuse every `SystemConnector`
/// path, so `system_connector_opens_a_real_local_transport_session` goes red.
#[cfg(any(test, debug_assertions))]
fn system_connect_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_RELAY_SYSTEM_CONNECT")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Release twin: the shipped client ignores the switch.
#[cfg(not(any(test, debug_assertions)))]
fn system_connect_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_RELAY_HANDSHAKE_TIMEOUT=1`: make a handshake timeout
/// terminal instead of retryable, so the accept-then-silence legs go red.
#[cfg(any(test, debug_assertions))]
fn handshake_timeout_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_RELAY_HANDSHAKE_TIMEOUT")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Release twin: the shipped client ignores the switch.
#[cfg(not(any(test, debug_assertions)))]
fn handshake_timeout_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_RELAY_EOF_FATAL=1`: make a closed stream terminal instead
/// of retryable, so the closed-peer reconnect leg goes red.
#[cfg(any(test, debug_assertions))]
fn eof_fatal_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_RELAY_EOF_FATAL")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Release twin: the shipped client ignores the switch.
#[cfg(not(any(test, debug_assertions)))]
fn eof_fatal_sabotage() -> bool {
    false
}

/// Monotonic millisecond clock. Injected so the state-machine tests drive the
/// backoff and staleness schedule without sleeping.
pub trait Clock: Send + Sync {
    fn now_ms(&self) -> u64;
}

/// Wall-clock [`Clock`] anchored at construction.
#[derive(Debug)]
pub struct SystemClock {
    start: Instant,
}

impl SystemClock {
    #[must_use]
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }
}

/// The four contract states plus the terminal protocol-error state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClientState {
    /// No control connection. Dry output.
    Disconnected,
    /// Control connected, handshake or session negotiation in progress (or
    /// waiting out a `session_busy` backoff). Dry output.
    Connecting,
    /// Session open; waiting for the daemon's pre-roll. Dry, then a 10 ms
    /// crossfade to wet.
    Priming,
    /// Streaming wet audio.
    Live,
    /// A protocol error (including `rate_unsupported` and a larger PDC on
    /// reconnect). Stays dry until the host re-activates or
    /// [`RelayClient::reconnect_now`] is called.
    Error,
}

impl ClientState {
    fn as_u8(self) -> u8 {
        match self {
            Self::Disconnected => 0,
            Self::Connecting => 1,
            Self::Priming => 2,
            Self::Live => 3,
            Self::Error => 4,
        }
    }

    fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Connecting,
            2 => Self::Priming,
            3 => Self::Live,
            4 => Self::Error,
            _ => Self::Disconnected,
        }
    }
}

/// A named protocol failure, surfaced to the shell's editor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClientError {
    pub code: Option<ErrorCode>,
    pub message: String,
}

impl ClientError {
    fn protocol(message: impl Into<String>) -> Self {
        Self {
            code: Some(ErrorCode::ProtocolError),
            message: message.into(),
        }
    }

    fn named(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code: Some(code),
            message: message.into(),
        }
    }

    fn io(message: impl Into<String>) -> Self {
        Self {
            code: None,
            message: message.into(),
        }
    }
}

/// Counters the shell may display; monotonic for the lifetime of the client.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClientStats {
    /// Frames the wet ring needed but did not have while mixing.
    pub underrun_frames: u64,
    /// Host frames the input ring dropped because the worker fell behind.
    pub input_drop_frames: u64,
    /// Daemon frames dropped because the wet ring was full.
    pub wet_drop_frames: u64,
}

/// Everything the worker needs to reach one relay daemon.
#[derive(Clone, Debug)]
pub struct ClientConfig {
    pub control_path: PathBuf,
    pub pcm_path: PathBuf,
    /// Host rate; must be advertised by the daemon (§2.4, no resampling).
    pub rate: u32,
    /// Host block size, reported in `pcm_open`.
    pub block_frames: u32,
    /// Requested pre-roll; the daemon's reply is authoritative.
    pub pre_roll_frames: u32,
    /// `relay_stats` subscription rate; `0` disables the subscription, which
    /// also disables staleness detection.
    pub stats_hz: u32,
    /// `meter_subscribe` rate when the shell shows meters.
    pub meter_hz: Option<u32>,
    /// Wall-clock bound on one handshake reply.
    pub handshake_timeout: Duration,
}

impl ClientConfig {
    /// A relay session at `rate` with the contract defaults.
    #[must_use]
    pub fn new(control_path: PathBuf, pcm_path: PathBuf, rate: u32) -> Self {
        Self {
            control_path,
            pcm_path,
            rate,
            block_frames: 512,
            pre_roll_frames: 0,
            stats_hz: crate::STATS_DEFAULT_HZ,
            meter_hz: None,
            handshake_timeout: Duration::from_secs(1),
        }
    }
}

/// A fixed-capacity lock-free SPSC queue of interleaved stereo frames.
///
/// The producer and the consumer are each a single thread. Both indices are
/// monotonic frame counters; the slot is `counter % capacity`. The producer
/// owns `head`; both sides advance `tail` with a CAS because a full queue lets
/// the producer drop the oldest frame, racing the consumer's own advance.
/// A slot is written before `head` is released and read after `head` is
/// acquired, so no `unsafe` and no locks are needed.
struct SampleRing {
    slots: Box<[AtomicU32]>,
    capacity_frames: usize,
    head: AtomicU64,
    tail: AtomicU64,
    dropped: AtomicU64,
}

impl SampleRing {
    fn new(capacity_frames: usize) -> Self {
        let capacity_frames = capacity_frames.max(1);
        let slots: Vec<AtomicU32> = (0..capacity_frames * 2)
            .map(|_| AtomicU32::new(0))
            .collect();
        Self {
            slots: slots.into_boxed_slice(),
            capacity_frames,
            head: AtomicU64::new(0),
            tail: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        }
    }

    fn queued_frames(&self) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        usize::try_from(head.saturating_sub(tail)).unwrap_or(usize::MAX)
    }

    /// Producer: push interleaved frames, dropping the oldest when full.
    /// Returns the number of frames dropped by this call.
    fn push(&self, samples: &[f32]) -> usize {
        let frames = samples.len() / 2;
        let mut dropped = 0usize;
        for frame in 0..frames {
            let head = self.head.load(Ordering::Relaxed);
            let mut tail = self.tail.load(Ordering::Acquire);
            while head.saturating_sub(tail) >= self.capacity_frames as u64 {
                match self.tail.compare_exchange_weak(
                    tail,
                    tail + 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        dropped += 1;
                        self.dropped.fetch_add(1, Ordering::Relaxed);
                        tail += 1;
                    }
                    Err(actual) => tail = actual,
                }
            }
            let index = (head as usize % self.capacity_frames) * 2;
            self.slots[index].store(samples[frame * 2].to_bits(), Ordering::Relaxed);
            self.slots[index + 1].store(samples[frame * 2 + 1].to_bits(), Ordering::Relaxed);
            self.head.store(head + 1, Ordering::Release);
        }
        dropped
    }

    /// Consumer: pop up to `out.len() / 2` frames. Returns frames written.
    fn pop_into(&self, out: &mut [f32]) -> usize {
        let want = out.len() / 2;
        let mut got = 0usize;
        while got < want {
            let head = self.head.load(Ordering::Acquire);
            let tail = self.tail.load(Ordering::Relaxed);
            if tail >= head {
                break;
            }
            let index = (tail as usize % self.capacity_frames) * 2;
            let left = f32::from_bits(self.slots[index].load(Ordering::Relaxed));
            let right = f32::from_bits(self.slots[index + 1].load(Ordering::Relaxed));
            match self.tail.compare_exchange_weak(
                tail,
                tail + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    out[got * 2] = left;
                    out[got * 2 + 1] = right;
                    got += 1;
                }
                Err(_) => continue,
            }
        }
        got
    }

    /// Producer-side drop-all: everything queued at this instant is dropped.
    fn clear_from_producer(&self) {
        let tail = self.tail.load(Ordering::Acquire);
        self.head.store(tail, Ordering::Release);
    }

    /// Consumer-side drop-all, used when a session ends before the worker
    /// could forward the queued host input.
    fn clear_from_consumer(&self) {
        loop {
            let head = self.head.load(Ordering::Acquire);
            let tail = self.tail.load(Ordering::Relaxed);
            if tail >= head {
                break;
            }
            let _ =
                self.tail
                    .compare_exchange_weak(tail, head, Ordering::AcqRel, Ordering::Acquire);
        }
    }
}

/// Worker/audio-thread shared state. Built once; never resized.
struct Shared {
    state: AtomicU8,
    /// Fixed PDC in frames (`PDC_UNFIXED` before the first open).
    pdc_frames: AtomicU32,
    pre_roll_frames: AtomicU32,
    latency_mismatch: AtomicBool,
    /// Bumped by the worker on host flush; the audio thread reacts by clearing
    /// its delay history and the queued host input.
    flush_epoch: AtomicU64,
    wet: SampleRing,
    input: SampleRing,
    underruns: AtomicU64,
    input_drops: AtomicU64,
    wet_drops: AtomicU64,
}

/// Milliseconds to whole frames, rounded up, never zero.
fn ms_to_frames(ms: u64, rate: u32) -> usize {
    let frames = (u64::from(rate) * ms).div_ceil(1_000);
    usize::try_from(frames).unwrap_or(usize::MAX).max(1)
}

/// The audio-thread half: dry pass-through, the fixed PDC delay, and the
/// dry-to-wet crossfade.
///
/// Obtained from [`RelayClient::output`] at activation, which is where the
/// buffers are allocated. [`Output::process`] itself is RT-safe: no
/// allocation, locks, syscalls, or logging.
pub struct Output {
    shared: Arc<Shared>,
    rate: u32,
    max_block_frames: usize,
    /// Dry delay-line capacity in frames; also the largest PDC this stage can
    /// align. Chosen from the rate at construction.
    delay_capacity: usize,
    delay: Vec<f32>,
    delay_pos: usize,
    delayed_frames: u64,
    wet_scratch: Vec<f32>,
    /// Wet amount: 0 = dry, 1 = wet.
    mix: f32,
    seen_flush_epoch: u64,
}

impl Output {
    fn new(shared: Arc<Shared>, rate: u32, max_block_frames: usize) -> Self {
        let max_block_frames = max_block_frames.max(1);
        // 100 ms queue + 2 s of engine latency headroom, matching the
        // contract's PDC split; preallocated so `process` never grows it.
        let delay_capacity = queue_frames(rate) as usize + 2 * rate as usize;
        Self {
            shared,
            rate,
            max_block_frames,
            delay_capacity,
            delay: vec![0.0; delay_capacity * 2],
            delay_pos: 0,
            delayed_frames: 0,
            wet_scratch: vec![0.0; max_block_frames * 2],
            mix: 0.0,
            seen_flush_epoch: 0,
        }
    }

    /// The state the audio thread last observed.
    #[must_use]
    pub fn state(&self) -> ClientState {
        ClientState::from_u8(self.shared.state.load(Ordering::Acquire))
    }

    /// The fixed PDC in frames once a session has set it, else `None`.
    #[must_use]
    pub fn pdc_frames(&self) -> Option<u32> {
        let pdc = self.shared.pdc_frames.load(Ordering::Acquire);
        (pdc != PDC_UNFIXED).then_some(pdc)
    }

    /// `true` when a reconnected session reported a larger PDC than the fixed
    /// one; the stage then stays dry (§2.7).
    #[must_use]
    pub fn latency_mismatch(&self) -> bool {
        self.shared.latency_mismatch.load(Ordering::Acquire)
    }

    /// Process one interleaved stereo block in place.
    ///
    /// `input.len()` must equal `output.len()` and hold whole stereo frames;
    /// a tail frame is ignored. Blocks larger than the configured maximum are
    /// processed in chunks without allocating.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        let frames = input.len().min(output.len()) / 2;
        let mut offset = 0;
        while offset < frames {
            let chunk = (frames - offset).min(self.max_block_frames);
            let range = offset * 2..(offset + chunk) * 2;
            self.process_chunk(&input[range.clone()], &mut output[range]);
            offset += chunk;
        }
    }

    fn process_chunk(&mut self, input: &[f32], output: &mut [f32]) {
        let frames = input.len() / 2;

        // A host flush (seek/stop) drops the queued input and the delay
        // history. Resetting the read cursor is enough; stale delay slots are
        // unreadable until `delayed_frames` passes the PDC again.
        let epoch = self.shared.flush_epoch.load(Ordering::Acquire);
        if epoch != self.seen_flush_epoch {
            self.seen_flush_epoch = epoch;
            self.shared.input.clear_from_producer();
            self.delay_pos = 0;
            self.delayed_frames = 0;
        }

        let state = ClientState::from_u8(self.shared.state.load(Ordering::Acquire));
        let pre_roll = self.shared.pre_roll_frames.load(Ordering::Acquire) as usize;
        let pdc = {
            let pdc = self.shared.pdc_frames.load(Ordering::Acquire);
            if pdc == PDC_UNFIXED {
                0
            } else {
                (pdc as usize).min(self.delay_capacity.saturating_sub(1))
            }
        };

        let (target, ramp_ms, priming_complete) = match state {
            ClientState::Disconnected | ClientState::Connecting | ClientState::Error => {
                (0.0, DRY_RAMP_MS, false)
            }
            ClientState::Priming => {
                if self.shared.wet.queued_frames() >= pre_roll {
                    (1.0, WET_CROSSFADE_MS, true)
                } else {
                    (0.0, DRY_RAMP_MS, false)
                }
            }
            ClientState::Live => (1.0, WET_CROSSFADE_MS, true),
        };

        // Host input reaches the worker only while a session can consume it.
        if matches!(state, ClientState::Priming | ClientState::Live) {
            let dropped = self.shared.input.push(input);
            if dropped > 0 {
                self.shared
                    .input_drops
                    .fetch_add(dropped as u64, Ordering::Relaxed);
            }
        }

        let need_wet = self.mix > 0.0 || target > 0.0;
        if need_wet {
            let popped = self
                .shared
                .wet
                .pop_into(&mut self.wet_scratch[..frames * 2]);
            if popped < frames {
                self.shared
                    .underruns
                    .fetch_add((frames - popped) as u64, Ordering::Relaxed);
                for sample in &mut self.wet_scratch[popped * 2..frames * 2] {
                    *sample = 0.0;
                }
            }
        }

        let step = 1.0 / ms_to_frames(ramp_ms, self.rate) as f32;
        for frame in 0..frames {
            if self.mix < target {
                self.mix = (self.mix + step).min(target);
            } else if self.mix > target {
                self.mix = (self.mix - step).max(target);
            }
            let (left, right) = self.delay_push_read(input[frame * 2], input[frame * 2 + 1], pdc);
            let (wet_l, wet_r) = if need_wet {
                (self.wet_scratch[frame * 2], self.wet_scratch[frame * 2 + 1])
            } else {
                (0.0, 0.0)
            };
            output[frame * 2] = left * (1.0 - self.mix) + wet_l * self.mix;
            output[frame * 2 + 1] = right * (1.0 - self.mix) + wet_r * self.mix;
        }

        // Priming ends when the pre-roll was queued and the crossfade reached
        // wet. Only the audio thread promotes Priming → Live.
        if priming_complete && self.mix >= 1.0 && state == ClientState::Priming {
            let _ = self.shared.state.compare_exchange(
                ClientState::Priming.as_u8(),
                ClientState::Live.as_u8(),
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
    }

    /// Write the input to the delay line and read `pdc` frames back. Before
    /// the line has been primed with `pdc` frames the output is zero, which is
    /// the dry-entry ramp from silence.
    fn delay_push_read(&mut self, left: f32, right: f32, pdc: usize) -> (f32, f32) {
        if self.delay_capacity == 0 {
            return (left, right);
        }
        let write = self.delay_pos;
        self.delay[write * 2] = left;
        self.delay[write * 2 + 1] = right;
        let read = if pdc == 0 {
            write
        } else {
            (write + self.delay_capacity - pdc) % self.delay_capacity
        };
        let (delayed_l, delayed_r) = if self.delayed_frames >= pdc as u64 {
            (self.delay[read * 2], self.delay[read * 2 + 1])
        } else {
            (0.0, 0.0)
        };
        self.delay_pos = (write + 1) % self.delay_capacity;
        self.delayed_frames = self.delayed_frames.saturating_add(1);
        (delayed_l, delayed_r)
    }
}

/// Opens the two relay planes. The default connects real sockets; tests and
/// embedders can supply scripted transports.
pub trait Connector: Send {
    fn connect(&mut self, path: &Path) -> io::Result<Box<dyn Transport>>;
}

/// The production [`Connector`]: [`transport::connect`] on the configured path.
#[derive(Debug, Default)]
pub struct SystemConnector;

impl Connector for SystemConnector {
    fn connect(&mut self, path: &Path) -> io::Result<Box<dyn Transport>> {
        if system_connect_sabotage() {
            // SABOTAGE (`ABRAS_SABOTAGE_RELAY_SYSTEM_CONNECT=1`): the production
            // connector must use the configured path; refusing every path is
            // the red leg for the seam test.
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "sabotage: the system connector refused the configured path",
            ));
        }
        Ok(Box::new(transport::connect(path)?))
    }
}

fn would_block(kind: io::ErrorKind) -> bool {
    matches!(kind, io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut)
}

fn reply_error(value: &Value) -> ClientError {
    let message = value
        .get("error")
        .and_then(Value::as_str)
        .unwrap_or("relay request refused")
        .to_string();
    match value
        .get("code")
        .and_then(Value::as_str)
        .and_then(ErrorCode::parse)
    {
        Some(code) => ClientError::named(code, message),
        None => ClientError::protocol(message),
    }
}

fn pcm_u64(pcm: &Value, key: &str) -> Result<u64, ClientError> {
    pcm.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| ClientError::protocol(format!("pcm reply field `{key}` is missing")))
}

struct HelloReply {
    rates: Vec<u32>,
    session_busy: bool,
}

fn parse_hello(line: &str) -> Result<HelloReply, ClientError> {
    let value: Value = serde_json::from_str(line).map_err(|error| {
        ClientError::protocol(format!("relay_hello reply is not JSON: {error}"))
    })?;
    if value.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(reply_error(&value));
    }
    let relay = value
        .get("relay")
        .ok_or_else(|| ClientError::protocol("relay_hello reply has no `relay` object"))?;
    if relay.get("protocol").and_then(Value::as_u64) != Some(RELAY_PROTOCOL_VERSION) {
        return Err(ClientError::protocol(
            "daemon does not speak relay protocol 2",
        ));
    }
    let rates = relay
        .get("rates")
        .and_then(Value::as_array)
        .ok_or_else(|| ClientError::protocol("relay_hello reply has no `rates` array"))?
        .iter()
        .filter_map(Value::as_u64)
        .filter_map(|rate| u32::try_from(rate).ok())
        .collect();
    Ok(HelloReply {
        rates,
        session_busy: relay.get("session").and_then(Value::as_str) == Some("busy"),
    })
}

struct OpenReply {
    rate: u32,
    pre_roll_frames: u32,
    pdc_frames: u32,
    session_id: u64,
}

fn parse_open(line: &str) -> Result<OpenReply, ClientError> {
    let value: Value = serde_json::from_str(line)
        .map_err(|error| ClientError::protocol(format!("pcm_open reply is not JSON: {error}")))?;
    if value.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(reply_error(&value));
    }
    let pcm = value
        .get("pcm")
        .ok_or_else(|| ClientError::protocol("pcm_open reply has no `pcm` object"))?;
    let rate = u32::try_from(pcm_u64(pcm, "rate")?)
        .map_err(|_| ClientError::protocol("pcm rate does not fit in 32 bits"))?;
    let pre_roll_frames = u32::try_from(pcm_u64(pcm, "pre_roll_frames")?)
        .map_err(|_| ClientError::protocol("pre_roll_frames does not fit in 32 bits"))?;
    let latency_samples = u32::try_from(pcm_u64(pcm, "latency_samples")?)
        .map_err(|_| ClientError::protocol("latency_samples does not fit in 32 bits"))?;
    let pdc_frames = u32::try_from(pcm_u64(pcm, "pdc_frames")?)
        .map_err(|_| ClientError::protocol("pdc_frames does not fit in 32 bits"))?;
    let session_id = pcm_u64(pcm, "session_id")?;
    if pdc_frames != crate::pdc_frames(pre_roll_frames, latency_samples) {
        return Err(ClientError::protocol(format!(
            "pcm reply is inconsistent: pdc {pdc_frames} != pre_roll {pre_roll_frames} + latency {latency_samples}"
        )));
    }
    Ok(OpenReply {
        rate,
        pre_roll_frames,
        pdc_frames,
        session_id,
    })
}

fn wire_line(value: Value) -> String {
    let mut line = value.to_string();
    line.push('\n');
    line
}

fn hello_request(id: u64) -> String {
    wire_line(serde_json::json!({
        "v": RELAY_PROTOCOL_VERSION,
        "id": id,
        "cmd": crate::wire::CMD_RELAY_HELLO,
        "protocol": RELAY_PROTOCOL_VERSION,
    }))
}

fn pcm_open_request(config: &ClientConfig) -> String {
    wire_line(serde_json::json!({
        "v": RELAY_PROTOCOL_VERSION,
        "cmd": "pcm_open",
        "mode": "relay",
        "rate": config.rate,
        "channels": 2,
        "format": "f32le",
        "pre_roll_frames": config.pre_roll_frames,
        "block_frames": config.block_frames,
    }))
}

fn subscribe_request(id: u64, cmd: &str, hz: u32) -> String {
    wire_line(serde_json::json!({
        "v": RELAY_PROTOCOL_VERSION,
        "id": id,
        "cmd": cmd,
        "hz": hz,
    }))
}

/// Worker-thread half of the relay link.
///
/// The shell owns the thread and calls [`Self::tick`] on it; `tick` may block
/// for one handshake timeout while connecting and otherwise only performs
/// nonblocking socket work. It must never be called from `process()`.
pub struct RelayClient {
    shared: Arc<Shared>,
    config: ClientConfig,
    clock: Box<dyn Clock>,
    connector: Box<dyn Connector>,
    control: Option<Box<dyn Transport>>,
    pcm: Option<Box<dyn Transport>>,
    control_pending: Vec<u8>,
    pcm_pending: Vec<u8>,
    pcm_header: [u8; HEADER_BYTES],
    pcm_header_filled: usize,
    pcm_payload: Vec<u8>,
    pcm_payload_filled: usize,
    input_scratch: Vec<f32>,
    frame_scratch: Vec<f32>,
    /// One PCM frame being written, and how many of its bytes the socket has
    /// accepted. Nonblocking writes may be partial, so the offset must survive
    /// across ticks; writing a fresh frame over a partial one would corrupt
    /// the byte stream.
    pcm_write: Vec<u8>,
    pcm_write_filled: usize,
    pcm_write_frames: u32,
    /// A host flush waiting for the in-flight frame to finish.
    pending_flush: Option<u64>,
    state: ClientState,
    next_attempt_ms: u64,
    failures: u32,
    next_request_id: u64,
    last_alive_ms: u64,
    last_keepalive_ms: u64,
    send_position: u64,
    negotiated_rate: u32,
    negotiated_session: u64,
    last_error: Option<ClientError>,
}

impl RelayClient {
    /// A client over the real transports and the system clock.
    #[must_use]
    pub fn system(config: ClientConfig) -> Self {
        Self::with_connector(
            config,
            Box::new(SystemClock::new()),
            Box::new(SystemConnector),
        )
    }

    /// A client with an injected clock and connector.
    #[must_use]
    pub fn with_connector(
        config: ClientConfig,
        clock: Box<dyn Clock>,
        connector: Box<dyn Connector>,
    ) -> Self {
        let rate = config.rate;
        let ring_frames = queue_frames(rate) as usize + config.block_frames.max(64) as usize;
        let shared = Arc::new(Shared {
            state: AtomicU8::new(ClientState::Disconnected.as_u8()),
            pdc_frames: AtomicU32::new(PDC_UNFIXED),
            pre_roll_frames: AtomicU32::new(0),
            latency_mismatch: AtomicBool::new(false),
            flush_epoch: AtomicU64::new(0),
            wet: SampleRing::new(ring_frames),
            input: SampleRing::new(ring_frames),
            underruns: AtomicU64::new(0),
            input_drops: AtomicU64::new(0),
            wet_drops: AtomicU64::new(0),
        });
        let max_payload_frames = MAX_PAYLOAD_BYTES / 8;
        Self {
            shared,
            config,
            clock,
            connector,
            control: None,
            pcm: None,
            control_pending: Vec::with_capacity(4096),
            pcm_pending: Vec::with_capacity(4096),
            pcm_header: [0u8; HEADER_BYTES],
            pcm_header_filled: 0,
            pcm_payload: Vec::with_capacity(MAX_PAYLOAD_BYTES),
            pcm_payload_filled: 0,
            input_scratch: vec![0.0; max_payload_frames * 2],
            frame_scratch: vec![0.0; max_payload_frames * 2],
            pcm_write: Vec::with_capacity(HEADER_BYTES + MAX_PAYLOAD_BYTES),
            pcm_write_filled: 0,
            pcm_write_frames: 0,
            pending_flush: None,
            state: ClientState::Disconnected,
            next_attempt_ms: 0,
            failures: 0,
            next_request_id: 1,
            last_alive_ms: 0,
            last_keepalive_ms: 0,
            send_position: 0,
            negotiated_rate: rate,
            negotiated_session: 0,
            last_error: None,
        }
    }

    /// Build the audio-thread stage. Allocates the delay line and scratch
    /// buffers; call at activation, never from `process()`.
    #[must_use]
    pub fn output(&self, max_block_frames: usize) -> Output {
        Output::new(self.shared.clone(), self.config.rate, max_block_frames)
    }

    /// The state the audio thread observes.
    #[must_use]
    pub fn state(&self) -> ClientState {
        ClientState::from_u8(self.shared.state.load(Ordering::Acquire))
    }

    /// The fixed PDC in frames once the first session has set it.
    #[must_use]
    pub fn pdc_frames(&self) -> Option<u32> {
        let pdc = self.shared.pdc_frames.load(Ordering::Acquire);
        (pdc != PDC_UNFIXED).then_some(pdc)
    }

    /// `true` when a reconnect reported a larger PDC than the fixed one.
    #[must_use]
    pub fn latency_mismatch(&self) -> bool {
        self.shared.latency_mismatch.load(Ordering::Acquire)
    }

    /// The last failure, for the shell's status line.
    #[must_use]
    pub fn last_error(&self) -> Option<&ClientError> {
        self.last_error.as_ref()
    }

    /// Monotonic counters for the shell.
    #[must_use]
    pub fn stats(&self) -> ClientStats {
        ClientStats {
            underrun_frames: self.shared.underruns.load(Ordering::Relaxed),
            input_drop_frames: self.shared.input_drops.load(Ordering::Relaxed),
            wet_drop_frames: self.shared.wet_drops.load(Ordering::Relaxed),
        }
    }

    /// Queued wet frames. The flush contract test needs to observe the ring
    /// re-base; test/observation only.
    #[cfg(test)]
    fn wet_queued_frames(&self) -> usize {
        self.shared.wet.queued_frames()
    }

    /// Drive the state machine once. Called on the worker thread.
    pub fn tick(&mut self) -> ClientState {
        let now = self.clock.now_ms();
        match self.state {
            ClientState::Disconnected | ClientState::Connecting => {
                if now >= self.next_attempt_ms {
                    self.begin_connect(now);
                }
            }
            ClientState::Priming | ClientState::Live => self.service(now),
            ClientState::Error => {}
        }
        self.state()
    }

    /// Host seek/stop: drop queued audio on both sides and re-base the daemon
    /// timeline. Safe to call from the worker thread only.
    pub fn flush(&mut self, position: u64) {
        self.shared.wet.clear_from_producer();
        self.shared.input.clear_from_consumer();
        self.bump_flush_epoch();
        self.send_position = position;
        if matches!(self.state, ClientState::Priming | ClientState::Live) {
            // A partially written frame cannot be retracted from the socket;
            // stop counting its frames against the re-based position and let
            // the flush frame follow it once it completes.
            self.pcm_write_frames = 0;
            self.pending_flush = Some(position);
        }
    }

    /// Leave a terminal `Error` and retry immediately (the host re-activated
    /// or the user pressed "reconnect").
    pub fn reconnect_now(&mut self) {
        self.drop_transports();
        self.last_error = None;
        self.failures = 0;
        self.next_attempt_ms = self.clock.now_ms();
        self.publish(ClientState::Disconnected);
    }

    fn publish(&mut self, state: ClientState) {
        self.state = state;
        self.shared.state.store(state.as_u8(), Ordering::Release);
    }

    fn drop_transports(&mut self) {
        if let Some(control) = self.control.take() {
            let _ = control.shutdown();
        }
        if let Some(pcm) = self.pcm.take() {
            let _ = pcm.shutdown();
        }
        self.control_pending.clear();
        self.pcm_pending.clear();
        self.pcm_header_filled = 0;
        self.pcm_payload_filled = 0;
        self.pcm_write.clear();
        self.pcm_write_filled = 0;
        self.pcm_write_frames = 0;
        self.pending_flush = None;
    }

    fn bump_flush_epoch(&self) {
        self.shared.flush_epoch.fetch_add(1, Ordering::AcqRel);
    }

    fn fail_retry(&mut self, now: u64, staying_connected: bool, error: ClientError) {
        self.drop_transports();
        self.failures = self.failures.saturating_add(1);
        self.next_attempt_ms = now.saturating_add(retry_delay_ms(self.failures));
        self.last_error = Some(error);
        self.shared.wet.clear_from_producer();
        self.shared.input.clear_from_consumer();
        self.publish(if staying_connected {
            ClientState::Connecting
        } else {
            ClientState::Disconnected
        });
    }

    fn enter_terminal(&mut self, error: ClientError) {
        self.drop_transports();
        self.last_error = Some(error);
        self.shared.wet.clear_from_producer();
        self.shared.input.clear_from_consumer();
        self.publish(ClientState::Error);
    }

    fn next_id(&mut self) -> u64 {
        let id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        id
    }

    fn begin_connect(&mut self, now: u64) {
        let control = match self.connector.connect(&self.config.control_path) {
            Ok(control) => control,
            Err(error) => {
                self.fail_retry(
                    now,
                    false,
                    ClientError::io(format!("control connect: {error}")),
                );
                return;
            }
        };
        let _ = control.set_read_timeout(Some(self.config.handshake_timeout));
        self.control = Some(control);
        self.publish(ClientState::Connecting);

        let hello = hello_request(self.next_id());
        if let Err(error) = self.write_control(&hello) {
            self.fail_retry(now, false, error);
            return;
        }
        let hello_line = match self.read_control_reply() {
            Ok(line) => line,
            Err(error) => {
                if handshake_timeout_sabotage() && error.message.contains("timed out") {
                    // SABOTAGE (`ABRAS_SABOTAGE_RELAY_HANDSHAKE_TIMEOUT=1`): a
                    // silent daemon must be retried, not made terminal.
                    self.enter_terminal(error);
                } else {
                    self.fail_retry(now, false, error);
                }
                return;
            }
        };
        let hello = match parse_hello(&hello_line) {
            Ok(hello) => hello,
            Err(error) => {
                self.enter_terminal(error);
                return;
            }
        };
        if hello.session_busy {
            self.fail_retry(
                now,
                true,
                ClientError::named(
                    ErrorCode::SessionBusy,
                    "another relay session is already open",
                ),
            );
            return;
        }
        if !hello.rates.contains(&self.config.rate) {
            self.enter_terminal(ClientError::named(
                ErrorCode::RateUnsupported,
                format!(
                    "daemon cannot build {} Hz (advertised: {:?})",
                    self.config.rate, hello.rates
                ),
            ));
            return;
        }

        let pcm = match self.connector.connect(&self.config.pcm_path) {
            Ok(pcm) => pcm,
            Err(error) => {
                self.fail_retry(now, true, ClientError::io(format!("pcm connect: {error}")));
                return;
            }
        };
        let _ = pcm.set_read_timeout(Some(self.config.handshake_timeout));
        self.pcm = Some(pcm);
        let open = pcm_open_request(&self.config);
        if let Err(error) = self.write_pcm(open.as_bytes()) {
            self.fail_retry(now, true, error);
            return;
        }
        let open_line = match self.read_pcm_reply() {
            Ok(line) => line,
            Err(error) => {
                if handshake_timeout_sabotage() && error.message.contains("timed out") {
                    // SABOTAGE (`ABRAS_SABOTAGE_RELAY_HANDSHAKE_TIMEOUT=1`): a
                    // silent PCM plane must be retried, not made terminal.
                    self.enter_terminal(error);
                } else {
                    self.fail_retry(now, true, error);
                }
                return;
            }
        };
        let reply = match parse_open(&open_line) {
            Ok(reply) => reply,
            Err(error) if error.code == Some(ErrorCode::SessionBusy) => {
                self.fail_retry(now, true, error);
                return;
            }
            Err(error) if error.code == Some(ErrorCode::RateUnsupported) => {
                self.enter_terminal(error);
                return;
            }
            Err(error) => {
                self.fail_retry(now, true, error);
                return;
            }
        };
        if reply.rate != self.config.rate {
            self.fail_retry(
                now,
                true,
                ClientError::protocol(format!(
                    "daemon opened {} Hz for a {} Hz request",
                    reply.rate, self.config.rate
                )),
            );
            return;
        }

        // PDC is fixed for the lifetime of the instance (§2.7). A smaller
        // value on reconnect is padded to the original; a larger one keeps the
        // original and leaves the shell dry for a host re-activation.
        let fixed = self.shared.pdc_frames.load(Ordering::Acquire);
        if fixed == PDC_UNFIXED {
            self.shared
                .pdc_frames
                .store(reply.pdc_frames, Ordering::Release);
        } else if reply.pdc_frames > fixed {
            self.shared.latency_mismatch.store(true, Ordering::Release);
            self.enter_terminal(ClientError::named(
                ErrorCode::LatencyChangeRequiresReactivate,
                format!(
                    "reconnected session reports pdc {} > fixed {}; re-activate the plugin",
                    reply.pdc_frames, fixed
                ),
            ));
            return;
        }

        // Subscribe to stats (the staleness clock) and, when asked, meters.
        let mut subscriptions: Vec<String> = Vec::new();
        if self.config.stats_hz > 0 {
            subscriptions.push(subscribe_request(
                self.next_id(),
                crate::wire::CMD_RELAY_STATS,
                self.config.stats_hz,
            ));
        }
        if let Some(hz) = self.config.meter_hz {
            subscriptions.push(subscribe_request(
                self.next_id(),
                crate::wire::CMD_METER_SUBSCRIBE,
                hz,
            ));
        }
        for line in subscriptions {
            if let Err(error) = self.write_control(&line) {
                self.fail_retry(now, true, error);
                return;
            }
            // The daemon may emit an event before the subscription ack; skip
            // events (they still prove liveness) instead of mistaking one for
            // a refusal.
            let mut skipped = 0u32;
            loop {
                match self.read_control_reply() {
                    Ok(reply) => {
                        let Ok(value) = serde_json::from_str::<Value>(&reply) else {
                            self.fail_retry(
                                now,
                                true,
                                ClientError::protocol("subscription reply is not JSON"),
                            );
                            return;
                        };
                        if value.get("event").is_some() {
                            self.last_alive_ms = now;
                            skipped += 1;
                            if skipped < 16 {
                                continue;
                            }
                            self.fail_retry(
                                now,
                                true,
                                ClientError::protocol(
                                    "daemon sent only events, no subscription ack",
                                ),
                            );
                            return;
                        }
                        if value.get("ok").and_then(Value::as_bool) != Some(true) {
                            self.fail_retry(now, true, reply_error(&value));
                            return;
                        }
                        break;
                    }
                    Err(error) => {
                        self.fail_retry(now, true, error);
                        return;
                    }
                }
            }
        }

        // Streaming: both planes become nonblocking; the PCM write timeout
        // bounds backpressure so one hostile daemon cannot stall the worker.
        if let Some(control) = self.control.as_ref() {
            let _ = control.set_nonblocking(true);
        }
        if let Some(pcm) = self.pcm.as_ref() {
            let _ = pcm.set_nonblocking(true);
            let _ = pcm.set_write_timeout(Some(Duration::from_millis(100)));
        }

        self.negotiated_rate = reply.rate;
        self.negotiated_session = reply.session_id;
        self.shared
            .pre_roll_frames
            .store(reply.pre_roll_frames, Ordering::Release);
        self.shared.wet.clear_from_producer();
        self.shared.input.clear_from_consumer();
        self.send_position = 0;
        self.failures = 0;
        self.last_alive_ms = now;
        self.last_keepalive_ms = now;
        self.last_error = None;
        self.publish(ClientState::Priming);
    }

    fn write_control(&mut self, line: &str) -> Result<(), ClientError> {
        self.control
            .as_mut()
            .ok_or_else(|| ClientError::io("no control transport"))?
            .write_all(line.as_bytes())
            .map_err(|error| ClientError::io(format!("control write: {error}")))
    }

    fn write_pcm(&mut self, bytes: &[u8]) -> Result<(), ClientError> {
        self.pcm
            .as_mut()
            .ok_or_else(|| ClientError::io("no PCM transport"))?
            .write_all(bytes)
            .map_err(|error| ClientError::io(format!("pcm write: {error}")))
    }

    fn take_pending_line(&mut self) -> Result<Option<String>, ClientError> {
        let Some(position) = self.control_pending.iter().position(|byte| *byte == b'\n') else {
            return Ok(None);
        };
        let line: Vec<u8> = self.control_pending.drain(..=position).collect();
        let text = std::str::from_utf8(&line[..line.len() - 1])
            .map_err(|_| ClientError::protocol("relay line is not UTF-8"))?;
        Ok(Some(text.to_string()))
    }

    fn read_control_reply(&mut self) -> Result<String, ClientError> {
        let deadline = Instant::now() + self.config.handshake_timeout;
        loop {
            if let Some(line) = self.take_pending_line()? {
                return Ok(line);
            }
            if Instant::now() >= deadline {
                return Err(ClientError::protocol("handshake reply timed out"));
            }
            if self.control_pending.len() > 1 << 20 {
                return Err(ClientError::protocol(
                    "control reply line is longer than 1 MiB",
                ));
            }
            let mut buffer = [0u8; 4096];
            match self
                .control
                .as_mut()
                .ok_or_else(|| ClientError::io("no control transport"))?
                .read(&mut buffer)
            {
                Ok(0) => return Err(ClientError::io("control stream closed during handshake")),
                Ok(read) => self.control_pending.extend_from_slice(&buffer[..read]),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) if would_block(error.kind()) => {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(error) => return Err(ClientError::io(format!("control read: {error}"))),
            }
        }
    }

    fn read_pcm_reply(&mut self) -> Result<String, ClientError> {
        let deadline = Instant::now() + self.config.handshake_timeout;
        loop {
            if let Some(position) = self.pcm_pending.iter().position(|byte| *byte == b'\n') {
                let line: Vec<u8> = self.pcm_pending.drain(..=position).collect();
                let text = std::str::from_utf8(&line[..line.len() - 1])
                    .map_err(|_| ClientError::protocol("pcm reply is not UTF-8"))?;
                return Ok(text.to_string());
            }
            if Instant::now() >= deadline {
                return Err(ClientError::protocol("pcm_open reply timed out"));
            }
            let mut buffer = [0u8; 4096];
            match self
                .pcm
                .as_mut()
                .ok_or_else(|| ClientError::io("no PCM transport"))?
                .read(&mut buffer)
            {
                Ok(0) => return Err(ClientError::io("pcm stream closed during handshake")),
                Ok(read) => self.pcm_pending.extend_from_slice(&buffer[..read]),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) if would_block(error.kind()) => {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(error) => return Err(ClientError::io(format!("pcm read: {error}"))),
            }
        }
    }

    fn service(&mut self, now: u64) {
        if let Err(error) = self.pump_input(now) {
            self.fail_service(now, error);
            return;
        }
        if let Err(error) = self.pump_pcm() {
            self.fail_service(now, error);
            return;
        }
        if let Err(error) = self.poll_control(now) {
            self.fail_service(now, error);
            return;
        }
        // §2.7: Live -> Disconnected when the stats stream goes silent.
        if self.config.stats_hz > 0 && now.saturating_sub(self.last_alive_ms) > STALE_AFTER_MS {
            self.fail_retry(
                now,
                false,
                ClientError::io("relay control stream went silent for 1 s"),
            );
        }
    }

    /// Classify a streaming failure. A peer close is a retryable disconnect on
    /// both backends (Unix EOF is `Ok(0)`; Windows normalizes the pipe errors);
    /// the sabotage switch restores the terminal misclassification.
    fn fail_service(&mut self, now: u64, error: ClientError) {
        if eof_fatal_sabotage() && error.message.contains("stream closed") {
            self.enter_terminal(error);
        } else {
            self.fail_retry(now, false, error);
        }
    }

    fn pump_input(&mut self, now: u64) -> Result<(), ClientError> {
        // Finish the frame already in flight before anything else: a partial
        // write must be continued, never overwritten.
        if self.pcm_write_filled < self.pcm_write.len() {
            if self.write_pcm_some()? == 0 {
                return Ok(());
            }
            if self.pcm_write_filled < self.pcm_write.len() {
                return Ok(());
            }
            self.finish_pcm_frame(now);
        }

        // A host flush goes out before any audio so the daemon re-bases first.
        // Taking it here marks the frame as built: if the socket blocks, the
        // in-flight block above will finish it next tick without re-sending.
        if let Some(position) = self.pending_flush.take()
            && let Ok(header) = FrameHeader::flush(self.negotiated_rate, position).to_bytes()
        {
            self.pcm_write.clear();
            self.pcm_write.extend_from_slice(&header);
            self.pcm_write_filled = 0;
            self.pcm_write_frames = 0;
            if self.write_pcm_some()? == 0 {
                return Ok(());
            }
            if self.pcm_write_filled < self.pcm_write.len() {
                return Ok(());
            }
            self.finish_pcm_frame(now);
        }

        // Audio frames, bounded per tick so one call cannot monopolise the
        // worker while the socket is backed up.
        let mut budget = 4u32;
        while budget > 0 {
            let queued = self.shared.input.queued_frames();
            if queued == 0 {
                break;
            }
            let frames = queued.min(MAX_PAYLOAD_BYTES / 8);
            let popped = self
                .shared
                .input
                .pop_into(&mut self.input_scratch[..frames * 2]);
            if popped == 0 {
                break;
            }
            let header =
                FrameHeader::audio(self.negotiated_rate, popped as u32, self.send_position)
                    .to_bytes()
                    .map_err(|error| ClientError::protocol(error.to_string()))?;
            self.pcm_write.clear();
            self.pcm_write.extend_from_slice(&header);
            for sample in &self.input_scratch[..popped * 2] {
                self.pcm_write.extend_from_slice(&sample.to_le_bytes());
            }
            self.pcm_write_filled = 0;
            self.pcm_write_frames = popped as u32;
            if self.write_pcm_some()? == 0 {
                return Ok(());
            }
            if self.pcm_write_filled < self.pcm_write.len() {
                return Ok(());
            }
            self.finish_pcm_frame(now);
            budget -= 1;
        }

        if now.saturating_sub(self.last_keepalive_ms) >= KEEPALIVE_INTERVAL.as_millis() as u64 {
            let header = FrameHeader::keepalive(self.negotiated_rate, self.send_position)
                .to_bytes()
                .map_err(|error| ClientError::protocol(error.to_string()))?;
            self.pcm_write.clear();
            self.pcm_write.extend_from_slice(&header);
            self.pcm_write_filled = 0;
            self.pcm_write_frames = 0;
            // Mark the interval now, not on completion: a keepalive that blocks
            // mid-frame must not be queued a second time next tick.
            self.last_keepalive_ms = now;
            let _ = self.write_pcm_some()?;
            if self.pcm_write_filled == self.pcm_write.len() {
                self.finish_pcm_frame(now);
            }
        }
        Ok(())
    }

    /// One nonblocking write of whatever is left of the frame in `pcm_write`.
    /// `Ok(0)` means the socket is full or the write timed out; the offset is
    /// kept and the next tick resumes exactly where this one stopped.
    fn write_pcm_some(&mut self) -> Result<usize, ClientError> {
        let transport = self
            .pcm
            .as_mut()
            .ok_or_else(|| ClientError::io("no PCM transport"))?;
        match transport.write(&self.pcm_write[self.pcm_write_filled..]) {
            Ok(written) => {
                let remaining = self.pcm_write.len() - self.pcm_write_filled;
                self.pcm_write_filled += written;
                if partial_write_sabotage() && written < remaining {
                    self.pcm_write_filled = 0;
                }
                Ok(written)
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => Ok(0),
            Err(error) if would_block(error.kind()) => Ok(0),
            Err(error) => Err(ClientError::io(format!("pcm write: {error}"))),
        }
    }

    fn finish_pcm_frame(&mut self, now: u64) {
        if self.pcm_write_frames > 0 {
            self.send_position = self
                .send_position
                .saturating_add(u64::from(self.pcm_write_frames));
            self.last_keepalive_ms = now;
        }
        self.pcm_write.clear();
        self.pcm_write_filled = 0;
        self.pcm_write_frames = 0;
    }

    /// Read PCM-plane bytes, draining anything the handshake reader already
    /// pulled past the `pcm_open` reply line first. Without this, pre-roll
    /// frames sent in the same chunk as the reply would be lost.
    fn read_pcm_some(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if !self.pcm_pending.is_empty() {
            let take = self.pcm_pending.len().min(buffer.len());
            buffer[..take].copy_from_slice(&self.pcm_pending[..take]);
            self.pcm_pending.drain(..take);
            return Ok(take);
        }
        self.pcm
            .as_mut()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotConnected, "no PCM transport"))?
            .read(buffer)
    }

    fn pump_pcm(&mut self) -> Result<(), ClientError> {
        let mut handled = 0u32;
        while handled < 8 {
            if self.pcm_header_filled < HEADER_BYTES {
                let mut buffer = [0u8; HEADER_BYTES];
                let want = HEADER_BYTES - self.pcm_header_filled;
                match self.read_pcm_some(&mut buffer[..want]) {
                    Ok(0) => return Err(ClientError::io("relay PCM stream closed")),
                    Ok(read) => {
                        self.pcm_header[self.pcm_header_filled..self.pcm_header_filled + read]
                            .copy_from_slice(&buffer[..read]);
                        self.pcm_header_filled += read;
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) if would_block(error.kind()) => return Ok(()),
                    Err(error) => return Err(ClientError::io(format!("pcm read: {error}"))),
                }
                if self.pcm_header_filled < HEADER_BYTES {
                    continue;
                }
            }

            let header = FrameHeader::from_bytes(&self.pcm_header)
                .map_err(|error| ClientError::protocol(error.to_string()))?;
            if header.sample_rate != self.negotiated_rate {
                return Err(ClientError::protocol(format!(
                    "frame rate {} does not match the negotiated {} Hz",
                    header.sample_rate, self.negotiated_rate
                )));
            }
            match header.kind {
                FrameKind::Audio => {
                    let payload = header.payload_bytes();
                    if self.pcm_payload.len() < payload {
                        self.pcm_payload.resize(payload, 0);
                    }
                    let mut complete = true;
                    while self.pcm_payload_filled < payload {
                        let mut scratch = [0u8; 4096];
                        let want = (payload - self.pcm_payload_filled).min(scratch.len());
                        match self.read_pcm_some(&mut scratch[..want]) {
                            Ok(0) => return Err(ClientError::io("relay PCM stream closed")),
                            Ok(read) => {
                                let start = self.pcm_payload_filled;
                                self.pcm_payload[start..start + read]
                                    .copy_from_slice(&scratch[..read]);
                                self.pcm_payload_filled += read;
                            }
                            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                            Err(error) if would_block(error.kind()) => {
                                complete = false;
                                break;
                            }
                            Err(error) => {
                                return Err(ClientError::io(format!("pcm read: {error}")));
                            }
                        }
                    }
                    if !complete {
                        return Ok(());
                    }
                    self.push_wet_payload(payload);
                    self.pcm_payload_filled = 0;
                    self.pcm_header_filled = 0;
                    handled += 1;
                }
                FrameKind::Flush => {
                    if !flush_ignore_sabotage() {
                        // The daemon re-based its timeline: drop the wet ring
                        // and make the next host frame carry the new position.
                        self.shared.wet.clear_from_producer();
                        self.bump_flush_epoch();
                        self.send_position = header.position;
                    }
                    // SABOTAGE (`ABRAS_SABOTAGE_RELAY_CLIENT_FLUSH=1`) leaves
                    // the ring and the send position untouched, like a
                    // keepalive.
                    self.pcm_header_filled = 0;
                    handled += 1;
                }
                FrameKind::Keepalive => {
                    self.pcm_header_filled = 0;
                    handled += 1;
                }
            }
        }
        Ok(())
    }

    fn push_wet_payload(&mut self, payload: usize) {
        let frames = payload / 8;
        for frame in 0..frames {
            let offset = frame * 8;
            let left = f32::from_le_bytes([
                self.pcm_payload[offset],
                self.pcm_payload[offset + 1],
                self.pcm_payload[offset + 2],
                self.pcm_payload[offset + 3],
            ]);
            let right = f32::from_le_bytes([
                self.pcm_payload[offset + 4],
                self.pcm_payload[offset + 5],
                self.pcm_payload[offset + 6],
                self.pcm_payload[offset + 7],
            ]);
            self.frame_scratch[frame * 2] = left;
            self.frame_scratch[frame * 2 + 1] = right;
        }
        let dropped = self.shared.wet.push(&self.frame_scratch[..frames * 2]);
        if dropped > 0 {
            self.shared
                .wet_drops
                .fetch_add(dropped as u64, Ordering::Relaxed);
        }
    }

    fn poll_control(&mut self, now: u64) -> Result<(), ClientError> {
        loop {
            let Some(line) = self.take_pending_line()? else {
                let mut buffer = [0u8; 4096];
                match self
                    .control
                    .as_mut()
                    .ok_or_else(|| ClientError::io("no control transport"))?
                    .read(&mut buffer)
                {
                    Ok(0) => return Err(ClientError::io("relay control stream closed")),
                    Ok(read) => {
                        self.control_pending.extend_from_slice(&buffer[..read]);
                        continue;
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) if would_block(error.kind()) => return Ok(()),
                    Err(error) => {
                        return Err(ClientError::io(format!("control read: {error}")));
                    }
                }
            };
            let value: Value = serde_json::from_str(&line)
                .map_err(|error| ClientError::protocol(format!("event is not JSON: {error}")))?;
            if value.get("event").is_some() {
                // Stats and meters both prove the session is alive; events
                // from an older session are discarded (§2.2). Unknown future
                // events are ignored rather than treated as protocol errors.
                let session = value
                    .get("session_id")
                    .and_then(Value::as_u64)
                    .unwrap_or(self.negotiated_session);
                if session == self.negotiated_session {
                    self.last_alive_ms = now;
                }
                continue;
            }
            if value.get("ok").and_then(Value::as_bool) == Some(true) {
                self.last_alive_ms = now;
                continue;
            }
            return Err(reply_error(&value));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::transport::LocalTransport;
    use crate::transport::PipeTransport;
    use crate::wire::{RelayHelloReply, RelayOpenReply, relay_hello_reply, relay_open_reply};
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;

    // --- injected clock and connector -------------------------------------

    #[derive(Clone)]
    struct ManualClock(Arc<AtomicU64>);

    impl Clock for ManualClock {
        fn now_ms(&self) -> u64 {
            self.0.load(Ordering::Relaxed)
        }
    }

    fn manual_clock() -> (ManualClock, Arc<AtomicU64>) {
        let now = Arc::new(AtomicU64::new(0));
        (ManualClock(now.clone()), now)
    }

    struct ScriptedConnector {
        control: VecDeque<Box<dyn Transport>>,
        pcm: VecDeque<Box<dyn Transport>>,
        attempts: Arc<AtomicUsize>,
    }

    impl ScriptedConnector {
        fn new(
            control: Vec<Box<dyn Transport>>,
            pcm: Vec<Box<dyn Transport>>,
            attempts: Arc<AtomicUsize>,
        ) -> Self {
            Self {
                control: control.into(),
                pcm: pcm.into(),
                attempts,
            }
        }
    }

    impl Connector for ScriptedConnector {
        fn connect(&mut self, path: &Path) -> io::Result<Box<dyn Transport>> {
            self.attempts.fetch_add(1, Ordering::Relaxed);
            let queue = if path == Path::new("pcm") {
                &mut self.pcm
            } else {
                &mut self.control
            };
            queue.pop_front().ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, "no scripted transport queued")
            })
        }
    }

    /// The two shipped backends, so one contract test can drive both.
    #[derive(Clone, Copy, Debug)]
    enum Backend {
        /// `interprocess` local socket; the Windows named pipe on Windows.
        Pipe,
        /// `std` Unix stream; the production Linux transport.
        #[cfg(unix)]
        Local,
    }

    fn pair(backend: Backend) -> io::Result<(Box<dyn Transport>, Box<dyn Transport>)> {
        match backend {
            Backend::Pipe => {
                let (client, server) = PipeTransport::pair()?;
                Ok((Box::new(client), Box::new(server)))
            }
            #[cfg(unix)]
            Backend::Local => {
                let (client, server) = LocalTransport::pair()?;
                Ok((Box::new(client), Box::new(server)))
            }
        }
    }

    // --- scripted daemon ---------------------------------------------------

    #[derive(Clone)]
    struct DaemonPlan {
        rates: Vec<u32>,
        latency_samples: u32,
        pre_roll_frames: u32,
        session_busy: bool,
        pre_wet_frames: usize,
        wet_value: f32,
        echo_scale: f32,
        /// Send a `Flush` frame with this position after the pre-wet frames.
        flush_after_pre_wet: Option<u64>,
        /// Delay between the pre-wet frames and that flush.
        flush_delay_ms: u64,
        /// Close the PCM plane after this many host frames arrive.
        close_pcm_after_frames: Option<usize>,
    }

    impl DaemonPlan {
        fn live(rate: u32) -> Self {
            Self {
                rates: vec![rate],
                latency_samples: 100,
                pre_roll_frames: 384,
                session_busy: false,
                pre_wet_frames: 384,
                wet_value: 0.25,
                echo_scale: 0.5,
                flush_after_pre_wet: None,
                flush_delay_ms: 50,
                close_pcm_after_frames: None,
            }
        }

        fn hello_line(&self, id: u64) -> String {
            relay_hello_reply(
                Some(id),
                &RelayHelloReply {
                    rates: self.rates.clone(),
                    latency_samples: self.latency_samples,
                    session_busy: self.session_busy,
                },
            )
        }

        fn open_line(&self, rate: u32) -> String {
            relay_open_reply(&RelayOpenReply {
                rate,
                pre_roll_frames: self.pre_roll_frames,
                latency_samples: self.latency_samples,
                quantum: 64,
                queue_frames: crate::queue_frames(rate),
                session_id: 1,
            })
        }
    }

    struct Session {
        control: Box<dyn Transport>,
        pcm: Box<dyn Transport>,
        /// Positions of the audio frames the daemon received, in order.
        positions: Arc<std::sync::Mutex<Vec<u64>>>,
        /// Held only to keep the scripted daemon threads alive for the test.
        _threads: Vec<std::thread::JoinHandle<()>>,
    }

    fn read_line(transport: &mut dyn Transport) -> io::Result<String> {
        let mut line = Vec::new();
        loop {
            let mut byte = [0u8; 1];
            match transport.read(&mut byte) {
                Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "closed")),
                Ok(_) if byte[0] == b'\n' => break,
                Ok(_) => line.push(byte[0]),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
        String::from_utf8(line).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "utf8"))
    }

    fn read_exact(transport: &mut dyn Transport, mut buffer: &mut [u8]) -> bool {
        while !buffer.is_empty() {
            match transport.read(buffer) {
                Ok(0) => return false,
                Ok(read) => buffer = &mut buffer[read..],
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return false,
            }
        }
        true
    }

    fn spawn_session(plan: DaemonPlan, rate: u32) -> Session {
        spawn_session_on(plan, rate, Backend::Pipe)
    }

    fn spawn_session_on(plan: DaemonPlan, rate: u32, backend: Backend) -> Session {
        let (client_control, mut server_control) = pair(backend).expect("control pair");
        let (client_pcm, mut server_pcm) = pair(backend).expect("pcm pair");

        let control_plan = plan.clone();
        let control = std::thread::spawn(move || {
            let Ok(hello) = read_line(&mut *server_control) else {
                return;
            };
            let id = serde_json::from_str::<Value>(&hello)
                .ok()
                .and_then(|value| value.get("id").and_then(Value::as_u64))
                .unwrap_or(0);
            if server_control
                .write_all(control_plan.hello_line(id).as_bytes())
                .is_err()
            {
                return;
            }
            if control_plan.session_busy {
                // Keep the control plane open so the client can observe the
                // busy status; no PCM session is ever opened.
                let _ = read_line(&mut *server_control);
                return;
            }
            while let Ok(line) = read_line(&mut *server_control) {
                if line.contains("relay_stats") || line.contains("meter_subscribe") {
                    let _ = server_control.write_all(b"{\"v\":2,\"ok\":true}\n");
                }
            }
        });

        let pcm_plan = plan;
        let positions = Arc::new(std::sync::Mutex::new(Vec::new()));
        let pcm_positions = positions.clone();
        let pcm = std::thread::spawn(move || {
            let Ok(_open) = read_line(&mut *server_pcm) else {
                return;
            };
            if pcm_plan.session_busy {
                return;
            }
            if server_pcm
                .write_all(pcm_plan.open_line(rate).as_bytes())
                .is_err()
            {
                return;
            }
            let mut sent = 0usize;
            while sent < pcm_plan.pre_wet_frames {
                let frames = (pcm_plan.pre_wet_frames - sent).min(512);
                let header = FrameHeader::audio(rate, frames as u32, sent as u64)
                    .to_bytes()
                    .expect("pre-wet header");
                let mut payload = Vec::with_capacity(frames * 8);
                for _ in 0..frames * 2 {
                    payload.extend_from_slice(&pcm_plan.wet_value.to_le_bytes());
                }
                if server_pcm.write_all(&header).is_err() || server_pcm.write_all(&payload).is_err()
                {
                    return;
                }
                sent += frames;
            }
            if let Some(position) = pcm_plan.flush_after_pre_wet {
                std::thread::sleep(Duration::from_millis(pcm_plan.flush_delay_ms));
                let Ok(header) = FrameHeader::flush(rate, position).to_bytes() else {
                    return;
                };
                if server_pcm.write_all(&header).is_err() {
                    return;
                }
            }
            let mut received_frames = 0u64;
            loop {
                let mut header = [0u8; HEADER_BYTES];
                if !read_exact(&mut *server_pcm, &mut header) {
                    return;
                }
                let Ok(header) = FrameHeader::from_bytes(&header) else {
                    return;
                };
                match header.kind {
                    FrameKind::Audio => {
                        let mut payload = vec![0u8; header.payload_bytes()];
                        if !read_exact(&mut *server_pcm, &mut payload) {
                            return;
                        }
                        pcm_positions
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .push(header.position);
                        received_frames += u64::from(header.frames);
                        if let Some(limit) = pcm_plan.close_pcm_after_frames
                            && received_frames >= limit as u64
                        {
                            // The peer dies mid-session: the client must see a
                            // retryable close, not a terminal error.
                            let _ = server_pcm.shutdown();
                            return;
                        }
                        for sample in payload.as_chunks_mut::<4>().0 {
                            let value = f32::from_le_bytes(*sample);
                            *sample = (value * pcm_plan.echo_scale).to_le_bytes();
                        }
                        let Ok(header) =
                            FrameHeader::audio(rate, header.frames, header.position).to_bytes()
                        else {
                            return;
                        };
                        if server_pcm.write_all(&header).is_err()
                            || server_pcm.write_all(&payload).is_err()
                        {
                            return;
                        }
                    }
                    FrameKind::Flush | FrameKind::Keepalive => {}
                }
            }
        });

        Session {
            control: client_control,
            pcm: client_pcm,
            positions,
            _threads: vec![control, pcm],
        }
    }

    fn scripted_client(
        rate: u32,
        now: Arc<AtomicU64>,
        control: Vec<Box<dyn Transport>>,
        pcm: Vec<Box<dyn Transport>>,
        attempts: Arc<AtomicUsize>,
    ) -> RelayClient {
        let config = ClientConfig::new(PathBuf::from("control"), PathBuf::from("pcm"), rate);
        RelayClient::with_connector(
            config,
            Box::new(ManualClock(now)),
            Box::new(ScriptedConnector::new(control, pcm, attempts)),
        )
    }

    fn feed(output: &mut Output, value: f32) -> Vec<f32> {
        let input = vec![value; 512 * 2];
        let mut out = vec![0.0f32; 512 * 2];
        output.process(&input, &mut out);
        out
    }

    // --- tests -------------------------------------------------------------

    /// §2.7: retry every 250 ms, backing off to 2 s after three failures.
    /// Sabotage: `ABRAS_SABOTAGE_RELAY_RECONNECT=1` keeps it at 250 ms forever.
    #[test]
    fn retry_backoff_reaches_two_seconds() {
        assert_eq!(retry_delay_ms(0), RETRY_INITIAL_MS);
        assert_eq!(retry_delay_ms(1), RETRY_INITIAL_MS);
        assert_eq!(retry_delay_ms(2), RETRY_INITIAL_MS);
        assert_eq!(retry_delay_ms(3), RETRY_MAX_MS);
        assert_eq!(retry_delay_ms(10), RETRY_MAX_MS);
    }

    /// The schedule is measured on the injected clock: no attempt before the
    /// deadline, and the fourth attempt waits 2 s.
    #[test]
    fn connect_attempts_follow_the_backoff_schedule() {
        let (_clock, now) = manual_clock();
        let attempts = Arc::new(AtomicUsize::new(0));
        let mut client = scripted_client(
            48_000,
            now.clone(),
            Vec::new(),
            Vec::new(),
            attempts.clone(),
        );

        client.tick(); // t=0, attempt 1
        assert_eq!(attempts.load(Ordering::Relaxed), 1);
        assert_eq!(client.state(), ClientState::Disconnected);

        now.store(249, Ordering::Relaxed);
        client.tick();
        assert_eq!(
            attempts.load(Ordering::Relaxed),
            1,
            "no attempt before 250 ms"
        );

        now.store(250, Ordering::Relaxed);
        client.tick(); // attempt 2
        now.store(500, Ordering::Relaxed);
        client.tick(); // attempt 3
        assert_eq!(attempts.load(Ordering::Relaxed), 3);

        now.store(749, Ordering::Relaxed);
        client.tick();
        assert_eq!(
            attempts.load(Ordering::Relaxed),
            3,
            "third failure waits 2 s"
        );

        now.store(2_750, Ordering::Relaxed);
        client.tick(); // attempt 4, after the 2 s backoff
        assert_eq!(attempts.load(Ordering::Relaxed), 4);

        now.store(4_749, Ordering::Relaxed);
        client.tick();
        assert_eq!(attempts.load(Ordering::Relaxed), 4, "still backing off");
        now.store(4_750, Ordering::Relaxed);
        client.tick();
        assert_eq!(attempts.load(Ordering::Relaxed), 5);
    }

    /// With no session the output is an undelayed dry pass-through (the PDC
    /// is not fixed yet).
    #[test]
    fn disconnected_output_is_dry_passthrough() {
        let (_clock, now) = manual_clock();
        let attempts = Arc::new(AtomicUsize::new(0));
        let client = scripted_client(48_000, now, Vec::new(), Vec::new(), attempts);
        let mut output = client.output(512);
        let out = feed(&mut output, 1.0);
        assert!((out[0] - 1.0).abs() < 1e-6, "first frame is dry");
        assert!((out[511 * 2] - 1.0).abs() < 1e-6, "last frame is dry");
        assert_eq!(output.pdc_frames(), None);
    }

    /// Happy path: hello → pcm_open → Priming → pre-roll → 10 ms crossfade →
    /// Live wet, with the PDC fixed from the daemon's reply.
    #[test]
    fn happy_path_primes_crossfades_and_reports_fixed_pdc() {
        let (clock, _now) = manual_clock();
        let rate = 48_000;
        let session = spawn_session(DaemonPlan::live(rate), rate);
        let attempts = Arc::new(AtomicUsize::new(0));
        let mut client = RelayClient::with_connector(
            ClientConfig::new(PathBuf::from("control"), PathBuf::from("pcm"), rate),
            Box::new(clock),
            Box::new(ScriptedConnector::new(
                vec![session.control],
                vec![session.pcm],
                attempts,
            )),
        );
        let mut output = client.output(512);

        assert_eq!(client.tick(), ClientState::Priming);
        // Pump the pre-roll the daemon sent right after the handshake.
        for _ in 0..4 {
            std::thread::sleep(Duration::from_millis(2));
            client.tick();
        }
        assert_eq!(client.state(), ClientState::Priming);
        assert_eq!(client.pdc_frames(), Some(484), "384 pre-roll + 100 latency");

        // One block completes the 10 ms (480-frame) crossfade and promotes
        // Priming → Live.
        let _ = feed(&mut output, 1.0);
        assert_eq!(output.state(), ClientState::Live);
        assert_eq!(client.state(), ClientState::Live);

        // Echo the input a few blocks; the worker forwards host input and the
        // daemon returns it scaled by 0.5, so wet output is 0.5.
        for _ in 0..4 {
            let _ = feed(&mut output, 1.0);
            std::thread::sleep(Duration::from_millis(2));
            client.tick();
        }
        let out = feed(&mut output, 1.0);
        assert!(
            (out[100] - 0.5).abs() < 1e-5,
            "live output is the daemon's wet signal, got {}",
            out[100]
        );
        assert_eq!(client.stats().wet_drop_frames, 0);
    }

    /// A silent stats stream closes a Live session after 1 s (§2.7), and a
    /// reconnected session with a larger PDC raises `latency_mismatch` while
    /// keeping the originally reported value.
    #[test]
    fn stale_control_closes_and_larger_reconnect_pdc_raises_mismatch() {
        let (clock, now) = manual_clock();
        let rate = 48_000;
        let first = spawn_session(DaemonPlan::live(rate), rate);
        let mut second_plan = DaemonPlan::live(rate);
        second_plan.latency_samples = 616; // pdc 1000 > fixed 484
        let second = spawn_session(second_plan, rate);

        let attempts = Arc::new(AtomicUsize::new(0));
        let mut client = RelayClient::with_connector(
            ClientConfig::new(PathBuf::from("control"), PathBuf::from("pcm"), rate),
            Box::new(clock),
            Box::new(ScriptedConnector::new(
                vec![first.control, second.control],
                vec![first.pcm, second.pcm],
                attempts,
            )),
        );
        let mut output = client.output(512);
        assert_eq!(client.tick(), ClientState::Priming);
        for _ in 0..4 {
            std::thread::sleep(Duration::from_millis(2));
            client.tick();
        }
        let _ = feed(&mut output, 1.0);
        assert_eq!(client.state(), ClientState::Live);
        assert_eq!(client.pdc_frames(), Some(484));

        // No stats event arrives: 1 s of silence is a dead session.
        now.store(1_001, Ordering::Relaxed);
        client.tick();
        assert_eq!(client.state(), ClientState::Disconnected);

        // The retry lands 250 ms after the failure and reconnects to the
        // second daemon, whose PDC is larger than the fixed one.
        now.store(1_251, Ordering::Relaxed);
        client.tick();
        assert_eq!(client.state(), ClientState::Error);
        assert!(client.latency_mismatch());
        assert_eq!(client.pdc_frames(), Some(484), "the original PDC is kept");
        assert_eq!(
            client.last_error().and_then(|error| error.code),
            Some(ErrorCode::LatencyChangeRequiresReactivate)
        );

        // Terminal: more time does not reconnect on its own.
        now.store(60_000, Ordering::Relaxed);
        client.tick();
        assert_eq!(client.state(), ClientState::Error);
    }

    /// A smaller PDC on reconnect is padded to the original: the instance's
    /// reported latency never changes.
    #[test]
    fn smaller_reconnect_pdc_is_padded_to_the_original() {
        let (clock, now) = manual_clock();
        let rate = 48_000;
        let first = spawn_session(DaemonPlan::live(rate), rate);
        let mut second_plan = DaemonPlan::live(rate);
        second_plan.pre_roll_frames = 100;
        second_plan.latency_samples = 100; // pdc 200 < fixed 484
        let second = spawn_session(second_plan, rate);

        let attempts = Arc::new(AtomicUsize::new(0));
        let mut client = RelayClient::with_connector(
            ClientConfig::new(PathBuf::from("control"), PathBuf::from("pcm"), rate),
            Box::new(clock),
            Box::new(ScriptedConnector::new(
                vec![first.control, second.control],
                vec![first.pcm, second.pcm],
                attempts,
            )),
        );
        let mut output = client.output(512);
        assert_eq!(client.tick(), ClientState::Priming);
        for _ in 0..4 {
            std::thread::sleep(Duration::from_millis(2));
            client.tick();
        }
        let _ = feed(&mut output, 1.0);
        assert_eq!(client.state(), ClientState::Live);

        now.store(1_001, Ordering::Relaxed);
        client.tick();
        assert_eq!(client.state(), ClientState::Disconnected);
        now.store(1_251, Ordering::Relaxed);
        client.tick();
        assert_eq!(client.state(), ClientState::Priming);
        assert!(!client.latency_mismatch());
        assert_eq!(client.pdc_frames(), Some(484), "padded to the original");
    }

    /// A rate the daemon cannot build is terminal and dry (§2.4).
    #[test]
    fn rate_unsupported_is_terminal() {
        let (clock, now) = manual_clock();
        let mut plan = DaemonPlan::live(48_000);
        plan.rates = vec![44_100];
        let session = spawn_session(plan, 48_000);
        let attempts = Arc::new(AtomicUsize::new(0));
        let mut client = RelayClient::with_connector(
            ClientConfig::new(PathBuf::from("control"), PathBuf::from("pcm"), 48_000),
            Box::new(clock),
            Box::new(ScriptedConnector::new(
                vec![session.control],
                Vec::new(),
                attempts,
            )),
        );
        assert_eq!(client.tick(), ClientState::Error);
        assert_eq!(
            client.last_error().and_then(|error| error.code),
            Some(ErrorCode::RateUnsupported)
        );
        now.store(60_000, Ordering::Relaxed);
        client.tick();
        assert_eq!(client.state(), ClientState::Error, "never retried");
    }

    /// `session:"busy"` keeps the shell in Connecting and retries on the
    /// backoff schedule instead of spamming `pcm_open` (§3.2 rule 3).
    #[test]
    fn busy_daemon_retries_without_opening_a_session() {
        let (clock, now) = manual_clock();
        let mut plan = DaemonPlan::live(48_000);
        plan.session_busy = true;
        let first = spawn_session(plan.clone(), 48_000);
        let second = spawn_session(plan, 48_000);
        let attempts = Arc::new(AtomicUsize::new(0));
        let mut client = RelayClient::with_connector(
            ClientConfig::new(PathBuf::from("control"), PathBuf::from("pcm"), 48_000),
            Box::new(clock),
            Box::new(ScriptedConnector::new(
                vec![first.control, second.control],
                Vec::new(),
                attempts.clone(),
            )),
        );
        assert_eq!(client.tick(), ClientState::Connecting);
        assert_eq!(
            client.last_error().and_then(|error| error.code),
            Some(ErrorCode::SessionBusy)
        );
        now.store(250, Ordering::Relaxed);
        assert_eq!(client.tick(), ClientState::Connecting);
        assert_eq!(
            attempts.load(Ordering::Relaxed),
            2,
            "one control connect per attempt, no pcm_open while busy"
        );
    }

    /// The ring is the RT boundary: dropped-oldest on overflow, exact FIFO
    /// otherwise. This also pins the counter the shell displays.
    #[test]
    fn sample_ring_is_fifo_and_drops_oldest() {
        let ring = SampleRing::new(4);
        // Six frames into a four-frame ring drops the two oldest.
        ring.push(&[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ]);
        assert_eq!(ring.queued_frames(), 4);
        let mut out = [0.0f32; 8];
        assert_eq!(ring.pop_into(&mut out), 4);
        assert_eq!(
            out,
            [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            "oldest frames are dropped"
        );
        assert_eq!(ring.pop_into(&mut out), 0);
    }

    /// A full socket accepts part of a frame and then reports `WouldBlock`.
    /// The writer must resume at the exact byte it stopped at: overwriting a
    /// partial frame corrupts every later frame on the stream. Sabotage:
    /// `ABRAS_SABOTAGE_RELAY_PARTIAL_WRITE=1` rewinds the offset to zero and
    /// this goes red.
    #[test]
    fn partial_pcm_writes_resume_at_the_exact_byte() {
        struct DripTransport {
            written: Arc<std::sync::Mutex<Vec<u8>>>,
            budget: Arc<AtomicUsize>,
        }
        impl Read for DripTransport {
            fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
                Ok(0)
            }
        }
        impl Write for DripTransport {
            fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
                let budget = self.budget.swap(0, Ordering::Relaxed);
                if budget == 0 {
                    return Err(io::Error::new(io::ErrorKind::WouldBlock, "socket full"));
                }
                let take = budget.min(buffer.len());
                self.written
                    .lock()
                    .expect("sink")
                    .extend_from_slice(&buffer[..take]);
                Ok(take)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        impl Transport for DripTransport {
            fn shutdown(&self) -> io::Result<()> {
                Ok(())
            }
            fn set_read_timeout(&self, _timeout: Option<Duration>) -> io::Result<()> {
                Ok(())
            }
            fn set_write_timeout(&self, _timeout: Option<Duration>) -> io::Result<()> {
                Ok(())
            }
            fn set_nonblocking(&self, _nonblocking: bool) -> io::Result<()> {
                Ok(())
            }
        }

        let (_clock, now) = manual_clock();
        let attempts = Arc::new(AtomicUsize::new(0));
        let mut client = scripted_client(48_000, now, Vec::new(), Vec::new(), attempts);
        let written = Arc::new(std::sync::Mutex::new(Vec::new()));
        let budget = Arc::new(AtomicUsize::new(0));
        client.negotiated_rate = 48_000;
        client.pcm = Some(Box::new(DripTransport {
            written: written.clone(),
            budget: budget.clone(),
        }));

        let samples = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        client.shared.input.push(&samples);

        let mut ticks = 0;
        while client.shared.input.queued_frames() > 0 || !client.pcm_write.is_empty() {
            ticks += 1;
            assert!(ticks < 100, "writer never drained");
            budget.store(7, Ordering::Relaxed);
            client
                .pump_input(1_000)
                .expect("a blocked socket is not a session failure");
        }

        assert_eq!(client.send_position, 3);
        assert!(client.pcm_write.is_empty());
        let bytes = written.lock().expect("sink");
        assert_eq!(
            bytes.len(),
            HEADER_BYTES + samples.len() * 4,
            "no byte may be written twice or lost"
        );
        let header = FrameHeader::from_bytes(&bytes[..HEADER_BYTES]).expect("valid header");
        assert_eq!(header.kind, FrameKind::Audio);
        assert_eq!(header.frames, 3);
        for (sample, chunk) in samples.iter().zip(bytes[HEADER_BYTES..].as_chunks::<4>().0) {
            assert_eq!(*sample, f32::from_le_bytes(*chunk));
        }
    }

    /// A daemon flush re-bases the session: queued wet frames are dropped and
    /// the next host frame carries the daemon's new position.
    /// Sabotage: `ABRAS_SABOTAGE_RELAY_CLIENT_FLUSH=1` treats the flush like a
    /// keepalive and this goes red.
    #[test]
    fn flush_from_the_daemon_rebases_the_ring_and_the_send_position() {
        let rate = 48_000;
        let mut plan = DaemonPlan::live(rate);
        plan.flush_after_pre_wet = Some(9_600);
        let session = spawn_session(plan, rate);
        let (clock, _now) = manual_clock();
        let attempts = Arc::new(AtomicUsize::new(0));
        let mut client = RelayClient::with_connector(
            ClientConfig::new(PathBuf::from("control"), PathBuf::from("pcm"), rate),
            Box::new(clock),
            Box::new(ScriptedConnector::new(
                vec![session.control],
                vec![session.pcm],
                attempts,
            )),
        );
        assert_eq!(client.tick(), ClientState::Priming);

        // The pre-roll reaches the wet ring before the flush does.
        let deadline = Instant::now() + Duration::from_secs(2);
        while client.wet_queued_frames() == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
            client.tick();
        }
        assert!(
            client.wet_queued_frames() > 0,
            "the pre-roll must reach the wet ring before the flush"
        );

        // The daemon's flush must drop those frames.
        let deadline = Instant::now() + Duration::from_secs(2);
        while client.wet_queued_frames() > 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
            client.tick();
        }
        assert_eq!(
            client.wet_queued_frames(),
            0,
            "a daemon flush must drop the queued wet frames"
        );

        // The next host block is the first frame after the re-base.
        client.shared.input.push(&vec![0.25f32; 512 * 2]);
        let deadline = Instant::now() + Duration::from_secs(2);
        while session
            .positions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_empty()
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(2));
            client.tick();
        }
        let positions = session
            .positions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert_eq!(
            positions.first().copied(),
            Some(9_600),
            "the first frame after the flush must carry the daemon's position"
        );
    }

    /// The production [`SystemConnector`] must connect the two configured
    /// paths, not a cached or fabricated transport: the client reaches a real
    /// session over the shipped `LocalTransport`.
    /// Sabotage: `ABRAS_SABOTAGE_RELAY_SYSTEM_CONNECT=1` refuses every path and
    /// this goes red. Windows named pipes are host-gated: that branch needs an
    /// `interprocess` listener and cannot run on this host.
    #[cfg(unix)]
    #[test]
    fn system_connector_opens_a_real_local_transport_session() {
        use std::os::unix::net::UnixListener;

        fn read_blocking_line(stream: &mut impl Read) -> std::io::Result<String> {
            let mut line = Vec::new();
            loop {
                let mut byte = [0u8; 1];
                match stream.read(&mut byte) {
                    Ok(0) => {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::UnexpectedEof,
                            "closed",
                        ));
                    }
                    Ok(_) if byte[0] == b'\n' => break,
                    Ok(_) => line.push(byte[0]),
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(error) => return Err(error),
                }
            }
            String::from_utf8(line)
                .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "utf8"))
        }

        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let rate = 48_000;
        let dir = std::env::temp_dir().join(format!(
            "abras-relay-system-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let control = dir.join("abras-pipewire.sock");
        let pcm = crate::transport::pcm_path(&control);
        let control_listener = UnixListener::bind(&control).expect("bind control");
        let pcm_listener = UnixListener::bind(&pcm).expect("bind pcm");

        let control_thread = std::thread::spawn(move || {
            let Ok((mut stream, _)) = control_listener.accept() else {
                return;
            };
            let Ok(hello) = read_blocking_line(&mut stream) else {
                return;
            };
            let id = serde_json::from_str::<Value>(&hello)
                .ok()
                .and_then(|value| value.get("id").and_then(Value::as_u64))
                .unwrap_or(0);
            let reply = relay_hello_reply(
                Some(id),
                &RelayHelloReply {
                    rates: vec![rate],
                    latency_samples: 100,
                    session_busy: false,
                },
            );
            if stream.write_all(reply.as_bytes()).is_err() {
                return;
            }
            while let Ok(line) = read_blocking_line(&mut stream) {
                if line.contains("relay_stats") || line.contains("meter_subscribe") {
                    let _ = stream.write_all(b"{\"v\":2,\"ok\":true}\n");
                }
            }
        });

        let recorded = Arc::new(std::sync::Mutex::new(Vec::<FrameHeader>::new()));
        let pcm_recorded = recorded.clone();
        let pcm_thread = std::thread::spawn(move || {
            let Ok((mut stream, _)) = pcm_listener.accept() else {
                return;
            };
            let Ok(_open) = read_blocking_line(&mut stream) else {
                return;
            };
            let reply = relay_open_reply(&RelayOpenReply {
                rate,
                pre_roll_frames: 384,
                latency_samples: 100,
                quantum: 64,
                queue_frames: crate::queue_frames(rate),
                session_id: 1,
            });
            if stream.write_all(reply.as_bytes()).is_err() {
                return;
            }
            let mut header = [0u8; HEADER_BYTES];
            if stream.read_exact(&mut header).is_err() {
                return;
            }
            let Ok(header) = FrameHeader::from_bytes(&header) else {
                return;
            };
            let mut payload = vec![0u8; header.payload_bytes()];
            if stream.read_exact(&mut payload).is_err() {
                return;
            }
            pcm_recorded
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(header);
        });

        let mut config = ClientConfig::new(control.clone(), pcm.clone(), rate);
        config.handshake_timeout = Duration::from_millis(500);
        let mut client = RelayClient::system(config);
        assert_eq!(
            client.tick(),
            ClientState::Priming,
            "the system connector must open both configured paths: {:?}",
            client.last_error()
        );
        assert_eq!(client.pdc_frames(), Some(484));

        client.shared.input.push(&vec![0.5f32; 512 * 2]);
        let deadline = Instant::now() + Duration::from_secs(2);
        while recorded
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_empty()
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(2));
            client.tick();
        }
        let frames = recorded
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert_eq!(
            frames
                .first()
                .map(|header| (header.position, header.frames)),
            Some((0, 512)),
            "the daemon must receive the first host block over the real transport"
        );

        drop(client);
        let _ = control_thread.join();
        let _ = pcm_thread.join();
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn run_partial_write_real_backend(backend: Backend) {
        const BLOCK: usize = 512;
        const MAX_BLOCKS: usize = 400;
        let (_clock, now) = manual_clock();
        let attempts = Arc::new(AtomicUsize::new(0));
        let mut client = scripted_client(48_000, now, Vec::new(), Vec::new(), attempts);
        let (client_transport, mut server) = pair(backend).expect("transport pair");
        client.negotiated_rate = 48_000;
        client.pcm = Some(client_transport);
        client
            .pcm
            .as_ref()
            .unwrap()
            .set_nonblocking(true)
            .expect("nonblocking client");
        server
            .set_read_timeout(Some(Duration::from_millis(20)))
            .expect("server timeout");

        let mut expected: Vec<f32> = Vec::new();
        let mut next_block = 0usize;
        let mut stalled = false;
        let mut phase_one_guard = 0usize;
        while next_block < MAX_BLOCKS {
            phase_one_guard += 1;
            assert!(
                phase_one_guard < 10_000,
                "{backend:?}: the real socket never accepted a partial frame"
            );
            while client.shared.input.queued_frames() < 4_800 && next_block < MAX_BLOCKS {
                let mut block = Vec::with_capacity(BLOCK * 2);
                for index in 0..BLOCK {
                    let value = (next_block * BLOCK + index) as f32;
                    block.push(value);
                    block.push(-value);
                }
                client.shared.input.push(&block);
                expected.extend_from_slice(&block);
                next_block += 1;
            }
            client
                .pump_input(0)
                .expect("a full socket is not a session failure");
            if client.pcm_write_filled > 0 && client.pcm_write_filled < client.pcm_write.len() {
                stalled = true;
                break;
            }
        }
        assert!(
            stalled,
            "{backend:?}: the real socket never accepted a partial frame"
        );

        // Drain while the client resumes the in-flight frame: the byte stream
        // must be exactly the fed samples, once each, in order.
        let mut pending: Vec<u8> = Vec::new();
        let mut received: Vec<f32> = Vec::new();
        let mut frames: Vec<(u64, u32)> = Vec::new();
        let mut guard = 0usize;
        loop {
            guard += 1;
            assert!(guard < 2_000_000, "{backend:?}: the drain never finished");
            loop {
                let mut buffer = [0u8; 65_536];
                let read = match server.read(&mut buffer) {
                    Ok(read) => read,
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) if would_block(error.kind()) => 0,
                    Err(error) => panic!("{backend:?}: server read failed: {error}"),
                };
                if read == 0 {
                    break;
                }
                pending.extend_from_slice(&buffer[..read]);
                loop {
                    if pending.len() < HEADER_BYTES {
                        break;
                    }
                    let header =
                        FrameHeader::from_bytes(&pending[..HEADER_BYTES]).unwrap_or_else(|error| {
                            panic!(
                                "{backend:?}: corrupt frame header after a resumed write: {error}"
                            )
                        });
                    assert_eq!(
                        header.kind,
                        FrameKind::Audio,
                        "{backend:?}: only audio is fed"
                    );
                    assert_eq!(header.sample_rate, 48_000, "{backend:?}: negotiated rate");
                    let payload = header.payload_bytes();
                    if pending.len() < HEADER_BYTES + payload {
                        break;
                    }
                    frames.push((header.position, header.frames));
                    for chunk in pending[HEADER_BYTES..HEADER_BYTES + payload]
                        .as_chunks::<4>()
                        .0
                    {
                        received.push(f32::from_le_bytes(*chunk));
                    }
                    pending.drain(..HEADER_BYTES + payload);
                }
            }
            if received.len() >= expected.len()
                && client.pcm_write.is_empty()
                && client.shared.input.queued_frames() == 0
            {
                break;
            }
            client
                .pump_input(0)
                .expect("the resumed write must keep going");
        }
        assert!(
            pending.is_empty(),
            "{backend:?}: {} trailing bytes after the last frame",
            pending.len()
        );
        assert_eq!(
            received.len(),
            expected.len(),
            "{backend:?}: the stream length changed across the resume"
        );
        assert_eq!(
            received, expected,
            "{backend:?}: a resumed write must not duplicate or lose a byte"
        );
        let mut position = 0u64;
        for (at, count) in frames {
            assert_eq!(
                at, position,
                "{backend:?}: frame positions must stay contiguous"
            );
            position += u64::from(count);
        }
    }

    /// The partial-write contract on the two shipped backends, not a synthetic
    /// transport: a full socket accepts part of a frame and the next tick must
    /// resume at that exact byte.
    /// Sabotage: `ABRAS_SABOTAGE_RELAY_PARTIAL_WRITE=1` rewinds the offset and
    /// this goes red.
    #[test]
    fn partial_pcm_writes_resume_exactly_on_a_real_backend() {
        run_partial_write_real_backend(Backend::Pipe);
        #[cfg(unix)]
        run_partial_write_real_backend(Backend::Local);
    }

    /// A control plane that accepts and never answers must time out as a
    /// retryable disconnect.
    /// Sabotage: `ABRAS_SABOTAGE_RELAY_HANDSHAKE_TIMEOUT=1` makes it terminal.
    #[test]
    fn a_silent_control_handshake_times_out_and_retries() {
        let (clock, now) = manual_clock();
        let attempts = Arc::new(AtomicUsize::new(0));
        let mut control = Vec::new();
        let mut threads = Vec::new();
        for _ in 0..2 {
            let (client_transport, mut server_transport) =
                PipeTransport::pair().expect("control pair");
            threads.push(std::thread::spawn(move || {
                let _ = read_line(&mut server_transport);
                std::thread::sleep(Duration::from_millis(200));
            }));
            control.push(Box::new(client_transport) as Box<dyn Transport>);
        }
        let mut config = ClientConfig::new(PathBuf::from("control"), PathBuf::from("pcm"), 48_000);
        config.handshake_timeout = Duration::from_millis(50);
        let mut client = RelayClient::with_connector(
            config,
            Box::new(clock),
            Box::new(ScriptedConnector::new(
                control,
                Vec::new(),
                attempts.clone(),
            )),
        );
        assert_eq!(client.tick(), ClientState::Disconnected);
        assert!(
            client
                .last_error()
                .is_some_and(|error| error.message.contains("handshake reply timed out")),
            "unexpected error: {:?}",
            client.last_error()
        );
        assert_eq!(attempts.load(Ordering::Relaxed), 1);
        now.store(250, Ordering::Relaxed);
        assert_eq!(client.tick(), ClientState::Disconnected);
        assert_eq!(
            attempts.load(Ordering::Relaxed),
            2,
            "a timed-out handshake must be retried"
        );
        for thread in threads {
            thread.join().unwrap();
        }
    }

    /// A control plane that answers while the PCM plane stays silent must
    /// report the typed timeout and retry on the backoff clock.
    /// Sabotage: `ABRAS_SABOTAGE_RELAY_HANDSHAKE_TIMEOUT=1` makes it terminal.
    #[test]
    fn a_silent_pcm_open_times_out_and_retries() {
        let (clock, now) = manual_clock();
        let attempts = Arc::new(AtomicUsize::new(0));
        let plan = DaemonPlan::live(48_000);
        let mut controls = Vec::new();
        let mut pcms = Vec::new();
        let mut threads = Vec::new();
        for _ in 0..2 {
            let (client_control, mut server_control) = PipeTransport::pair().expect("control pair");
            let (client_pcm, mut server_pcm) = PipeTransport::pair().expect("pcm pair");
            let hello_plan = plan.clone();
            threads.push(std::thread::spawn(move || {
                let Ok(hello) = read_line(&mut server_control) else {
                    return;
                };
                let id = serde_json::from_str::<Value>(&hello)
                    .ok()
                    .and_then(|value| value.get("id").and_then(Value::as_u64))
                    .unwrap_or(0);
                let _ = server_control.write_all(hello_plan.hello_line(id).as_bytes());
                std::thread::sleep(Duration::from_millis(300));
            }));
            threads.push(std::thread::spawn(move || {
                let _ = read_line(&mut server_pcm);
                std::thread::sleep(Duration::from_millis(200));
            }));
            controls.push(Box::new(client_control) as Box<dyn Transport>);
            pcms.push(Box::new(client_pcm) as Box<dyn Transport>);
        }
        let mut config = ClientConfig::new(PathBuf::from("control"), PathBuf::from("pcm"), 48_000);
        config.handshake_timeout = Duration::from_millis(50);
        let mut client = RelayClient::with_connector(
            config,
            Box::new(clock),
            Box::new(ScriptedConnector::new(controls, pcms, attempts.clone())),
        );
        assert_eq!(client.tick(), ClientState::Connecting);
        assert!(
            client
                .last_error()
                .is_some_and(|error| error.message.contains("pcm_open reply timed out")),
            "unexpected error: {:?}",
            client.last_error()
        );
        assert_eq!(
            attempts.load(Ordering::Relaxed),
            2,
            "one control and one PCM connect"
        );
        now.store(250, Ordering::Relaxed);
        assert_eq!(client.tick(), ClientState::Connecting);
        assert_eq!(
            attempts.load(Ordering::Relaxed),
            4,
            "both planes must retry after a silent handshake"
        );
        for thread in threads {
            thread.join().unwrap();
        }
    }

    /// A peer close on the shipped Unix transport is a retryable disconnect:
    /// `Ok(0)`/`BrokenPipe` must not become a terminal error, and the backoff
    /// attempt must reconnect.
    /// Sabotage: `ABRAS_SABOTAGE_RELAY_EOF_FATAL=1` makes the close terminal.
    #[cfg(unix)]
    #[test]
    fn a_closed_local_peer_reconnects_instead_of_going_terminal() {
        let (clock, now) = manual_clock();
        let rate = 48_000;
        let mut closing = DaemonPlan::live(rate);
        closing.close_pcm_after_frames = Some(4 * 512);
        let first = spawn_session_on(closing, rate, Backend::Local);
        let second = spawn_session_on(DaemonPlan::live(rate), rate, Backend::Local);
        let attempts = Arc::new(AtomicUsize::new(0));
        let mut client = RelayClient::with_connector(
            ClientConfig::new(PathBuf::from("control"), PathBuf::from("pcm"), rate),
            Box::new(clock),
            Box::new(ScriptedConnector::new(
                vec![first.control, second.control],
                vec![first.pcm, second.pcm],
                attempts.clone(),
            )),
        );
        assert_eq!(client.tick(), ClientState::Priming);
        for _ in 0..4 {
            std::thread::sleep(Duration::from_millis(2));
            client.tick();
        }

        // Feed frames until the daemon hits its close limit and the client
        // observes the dead peer.
        let deadline = Instant::now() + Duration::from_secs(3);
        while matches!(client.state(), ClientState::Priming | ClientState::Live)
            && Instant::now() < deadline
        {
            client.shared.input.push(&vec![0.5f32; 512 * 2]);
            std::thread::sleep(Duration::from_millis(2));
            client.tick();
        }
        assert_eq!(
            client.state(),
            ClientState::Disconnected,
            "a closed peer must be retried, not terminal: {:?}",
            client.last_error().map(|error| error.message.clone())
        );
        now.store(250, Ordering::Relaxed);
        assert_eq!(
            client.tick(),
            ClientState::Priming,
            "the backoff attempt must reconnect: {:?}",
            client.last_error().map(|error| error.message.clone())
        );
        assert_eq!(client.pdc_frames(), Some(484));
        assert_eq!(
            attempts.load(Ordering::Relaxed),
            4,
            "two planes per attempt"
        );
    }
}
