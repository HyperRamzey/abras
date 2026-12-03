//! ABRAS relay wire contract, version 2.
//!
//! This crate is the single definition of every relay message string, the
//! version-2 PCM handshake, the `ABR1` frame header with its keepalive kind,
//! the named error codes, the PPM Type II display law, and the transport the
//! plugin shell and the daemon both speak over. It deliberately depends on
//! nothing but `serde_json` and `thiserror`: the daemon links `libspa`, the
//! Windows shell does not, and both must agree byte for byte.
//!
//! The contract itself is `docs/handoffs/windows-relay-design-2026-12-02.md`
//! §2. Version 1 of the control/PCM planes stays exactly as the daemon serves
//! it today; everything here is additive.
//!
//! # Rate and queue arithmetic
//!
//! The pre-roll clamp, queue capacity and minimum are pure functions of the
//! negotiated rate, the daemon quantum, and the client's request, so the
//! daemon's reply and the shell's expectation cannot drift:
//!
//! ```text
//! queue_frames(rate)   = ceil64(rate * 100 / 1000)      (100 ms capacity)
//! min_queue(rate)      = ceil64(rate * 5 / 1000)        (5 ms floor)
//! pre-roll bounds      = [ceil64(2*quantum + 256), queue/2 rounded down to 64]
//! clamp_pre_roll(r)    = the honored value, itself on the 64-frame grid
//! pdc_frames           = pre_roll_frames + latency_samples
//! ```
//!
//! # Named-pipe transport decision (open decision 2)
//!
//! The Linux side is [`transport::LocalTransport`], a thin wrapper over
//! `std::os::unix::net::UnixStream`. For the Windows named-pipe backend the
//! decision is the [`interprocess`](https://crates.io/crates/interprocess)
//! crate, version 2.4.11, whose crates.io metadata states
//! `license = "0BSD OR Apache-2.0"` — both permissive and compatible with this
//! workspace's AGPL-3.0-only release. It provides safe byte-stream `Read`/`Write` over
//! named pipes, so the protocol crate keeps its `forbid(unsafe_code)` posture.
//! Hand-rolling over `CreateNamedPipeW` would add a `windows-sys` FFI surface
//! the protocol does not otherwise need. The dependency is target-gated to
//! Windows: a Linux release build never resolves it, and the Linux test build
//! takes it as a dev-dependency so the loopback suite exercises the identical
//! `interprocess` local-socket code path the Windows plugin runs.
//!
//! # Frame header ownership
//!
//! The daemon's v1 `PcmFrameHeader` (`abras-pipewire/src/ipc.rs`) is kept where
//! it is: its `to_bytes` carries the audited payload-overflow refusal and its
//! test-only sabotage switch, which cannot live in a dependency compiled
//! without `cfg(test)`. [`frame::FrameHeader`] here is the shared v2 definition
//! both shells use, and `abras-pipewire`'s contract test
//! `relay_frame_header_matches_the_daemon_header` pins the two encodings
//! byte-identical so they cannot drift.

#![forbid(unsafe_code)]

pub mod client;
pub mod frame;
pub mod ppm;
pub mod transport;
pub mod wire;

use std::time::Duration;

/// Relay wire version this crate speaks. The control plane's `v` field and the
/// PCM handshake both carry it.
pub const RELAY_PROTOCOL_VERSION: u64 = 2;

/// Rates the relay may advertise. The daemon intersects this set with what its
/// configured chain can build (a single configured rate in M1); it never
/// resamples a relay session silently.
pub const SUPPORTED_RATES: [u32; 6] = [44_100, 48_000, 88_200, 96_000, 176_400, 192_000];

/// Largest audio payload one frame may carry (8192 stereo f32 frames).
pub const MAX_PAYLOAD_BYTES: usize = 64 * 1024;

/// A relay PCM session that delivers no complete frame for this long is
/// closed. Six times the file-player window (10 s), because a DAW can pause.
pub const RELAY_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// How often an idle relay sends a `kind=2` keepalive.
pub const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(5);

/// Default `meter_subscribe` rate.
pub const METER_DEFAULT_HZ: u32 = 30;

/// Highest accepted `meter_subscribe` rate.
pub const METER_MAX_HZ: u32 = 60;

/// Default `relay_stats` rate.
pub const STATS_DEFAULT_HZ: u32 = 10;

/// Highest accepted `relay_stats` rate.
pub const STATS_MAX_HZ: u32 = 10;

/// Every queue/pre-roll quantity is a whole number of these frames.
pub const GRID_FRAMES: u32 = 64;

/// Queue minimum, milliseconds.
pub const QUEUE_MIN_MS: u32 = 5;

/// Queue capacity, milliseconds.
pub const QUEUE_CAPACITY_MS: u32 = 100;

/// Round `frames` up to the next [`GRID_FRAMES`] boundary.
///
/// Saturates at the largest grid multiple representable in `u32` instead of
/// overflowing: `frames.div_ceil(64) * 64` panics in a debug build and wraps to
/// zero in release once `frames` is within 63 of `u32::MAX`. Values that close
/// to the top cannot be rounded up, so they round down to that multiple; every
/// real quantum is many orders of magnitude smaller.
#[must_use]
pub fn ceil_to_grid(frames: u32) -> u32 {
    if grid_overflow_sabotage() {
        return frames.div_ceil(GRID_FRAMES) * GRID_FRAMES;
    }
    frames.saturating_add(GRID_FRAMES - 1) / GRID_FRAMES * GRID_FRAMES
}

/// `ABRAS_SABOTAGE_RELAY_GRID_OVERFLOW=1`: restore the unchecked
/// `div_ceil * GRID_FRAMES`, which overflows at the top of the range, so
/// `grid_rounding_saturates_instead_of_overflowing` goes red.
#[cfg(any(test, debug_assertions))]
fn grid_overflow_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_RELAY_GRID_OVERFLOW")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Release twin: the shipped protocol ignores the switch, so the name string
/// above is not compiled into the artifact.
#[cfg(not(any(test, debug_assertions)))]
fn grid_overflow_sabotage() -> bool {
    false
}

/// Queue capacity for a session rate: 100 ms, rounded up to the 64-frame grid.
#[must_use]
pub fn queue_frames(rate: u32) -> u32 {
    let frames = u64::from(rate) * u64::from(QUEUE_CAPACITY_MS) / 1000;
    ceil_to_grid(u32::try_from(frames).unwrap_or(u32::MAX))
}

/// Minimum queue for a session rate: 5 ms, rounded up to the 64-frame grid.
#[must_use]
pub fn minimum_queue_frames(rate: u32) -> u32 {
    let frames = u64::from(rate) * u64::from(QUEUE_MIN_MS) / 1000;
    ceil_to_grid(u32::try_from(frames).unwrap_or(u32::MAX))
}

/// The honored pre-roll bounds `[2*quantum + 256, queue/2]`, both on the
/// 64-frame grid. The lower bound wins if the two would cross.
#[must_use]
pub fn pre_roll_bounds(quantum: u32, queue_frames: u32) -> (u32, u32) {
    let lower = ceil_to_grid(quantum.saturating_mul(2).saturating_add(256));
    let upper = (queue_frames / 2) / GRID_FRAMES * GRID_FRAMES;
    (lower, upper.max(lower))
}

/// The pre-roll the daemon honors for a client request. `requested == 0` means
/// the client asked for nothing in particular, which honors the lower bound.
#[must_use]
pub fn clamp_pre_roll(requested: u32, quantum: u32, queue_frames: u32) -> u32 {
    let (lower, upper) = pre_roll_bounds(quantum, queue_frames);
    let wanted = requested.max(lower).min(upper);
    ceil_to_grid(wanted).min(upper)
}

/// `pdc_frames`, the only latency number a plugin reports to its host.
#[must_use]
pub fn pdc_frames(pre_roll_frames: u32, latency_samples: u32) -> u32 {
    pre_roll_frames.saturating_add(latency_samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_and_pre_roll_arithmetic_is_on_the_64_frame_grid() {
        assert_eq!(queue_frames(48_000), 4_800);
        assert_eq!(minimum_queue_frames(48_000), 256); // 240 rounded up
        assert_eq!(queue_frames(44_100), 4_416); // 4410 rounded up to 4416
        assert_eq!(queue_frames(192_000), 19_200);

        // 48 kHz / 1024 quantum: lower 2304, upper 2368 (2400 rounded down).
        assert_eq!(pre_roll_bounds(1024, queue_frames(48_000)), (2_304, 2_368));
        assert_eq!(clamp_pre_roll(960, 1024, 4_800), 2_304);
        assert_eq!(clamp_pre_roll(9_999, 1024, 4_800), 2_368);
        assert_eq!(clamp_pre_roll(0, 1024, 4_800), 2_304);
        assert_eq!(clamp_pre_roll(2_304, 1024, 4_800), 2_304);

        // A quantum so large the bounds cross keeps the lower bound.
        let (lower, upper) = pre_roll_bounds(4_096, 4_800);
        assert_eq!(lower, 8_448);
        assert_eq!(upper, 8_448);
        assert_eq!(clamp_pre_roll(1, 4_096, 4_800), 8_448);

        assert_eq!(pdc_frames(2_304, 721), 3_025);
    }

    /// `ceil_to_grid(u32::MAX)` used to be `div_ceil(64) * 64`, which panics in
    /// debug and wraps to 0 in release. Sabotage:
    /// `ABRAS_SABOTAGE_RELAY_GRID_OVERFLOW=1` restores it and this goes red.
    #[test]
    fn grid_rounding_saturates_instead_of_overflowing() {
        let top = u32::MAX / GRID_FRAMES * GRID_FRAMES;
        assert_eq!(ceil_to_grid(u32::MAX), top);
        assert_eq!(ceil_to_grid(u32::MAX - 1), top);
        assert_eq!(ceil_to_grid(top), top);
        assert_eq!(ceil_to_grid(0), 0);
        assert_eq!(ceil_to_grid(1), GRID_FRAMES);

        let queue = queue_frames(48_000);
        let (lower, upper) = pre_roll_bounds(u32::MAX, queue);
        assert_eq!((lower, upper), (top, top));
        assert_eq!(clamp_pre_roll(u32::MAX, u32::MAX, queue), top);
    }
}
