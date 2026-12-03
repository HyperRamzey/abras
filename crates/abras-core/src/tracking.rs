//! Real-time head-tracking input: OpenTrack UDP pose receiver.
//!
//! Protocol, fetched 2026-11-28 from
//! <https://github.com/opentrack/opentrack/wiki/UDP-protocol>: each datagram is
//! exactly 48 bytes, six IEEE-754 binary64 values in little-endian byte order,
//! in the order `x, y, z` (centimetres) followed by `yaw, pitch, roll`
//! (degrees), at byte offsets 0, 8, 16, 24, 32 and 40. The sender's default UDP
//! port is 4242; [`OPENTRACK_DEFAULT_ADDR`] binds it on loopback.
//!
//! The receiver is designed for the audio thread: [`TrackingReceiver::poll`]
//! never blocks, uses fixed stack buffers, allocates nothing, and keeps the
//! latest packet (latest-arrival-wins). UDP polls drain a non-blocking socket;
//! a TCP receiver binds a non-blocking listener, accepts at most one tracker
//! client, and reads only the bytes already available. Timestamps are supplied
//! by the caller as monotonic nanoseconds, so the state machine is testable
//! without a clock.
//!
//! Tracking v2 adds: a 56-byte datagram (48-byte payload + f64 LE confidence,
//! backward compatible with 48), TCP framing (`0x01` = 48-byte payload,
//! `0x02` = 56-byte payload) for the Android lane, where the phone connects to
//! the host's listener (the device loopback reaches it through
//! `adb reverse tcp:PORT tcp:PORT`), an internal
//! SO(3) quaternion state (no gimbal lock, continuous through +179 -> -179),
//! a 3-tap geodesic median + angular-speed outlier gate, a 1-euro filter on
//! SO(3), smart-stale staging (Active/Hold/Decay), `recenter()` and damped
//! linear prediction ([`PoseFilter`], [`TrackingState::staged_pose`]).
//!
//! The protocol carries no endianness tag, so [`parse_packet`] decodes
//! little-endian as specified and then rejects values that no tracker can
//! report (non-finite, or a non-zero magnitude below `1e-9`, which is where an
//! ordinary big-endian packet lands when read as little-endian).

use crate::hoa::{HOA_CH, HoARotation};
use std::io::{self, Read};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::time::Instant;

/// Exact OpenTrack UDP datagram length in bytes.
pub const OPENTRACK_PACKET_BYTES: usize = 48;

/// Default bind address (`127.0.0.1:4242`).
pub const OPENTRACK_DEFAULT_ADDR: &str = "127.0.0.1:4242";

/// Default age after which a pose is considered stale (100 ms).
pub const DEFAULT_STALE_AFTER_NS: u64 = 100_000_000;

/// Non-zero values below this magnitude are treated as a decoding error.
const MIN_NONZERO_MAGNITUDE: f64 = 1.0e-9;

/// Translation limit (centimetres); 1e6 cm = 10 km.
const MAX_TRANSLATION_CM: f64 = 1.0e6;

/// Rotation limit (degrees).
const MAX_ROTATION_DEG: f64 = 1.0e6;

/// A six-degree-of-freedom head pose in the OpenTrack units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    pub x_cm: f64,
    pub y_cm: f64,
    pub z_cm: f64,
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    pub roll_deg: f64,
}

impl Pose {
    /// Neutral pose at the origin with zero rotation.
    pub const ZERO: Self = Self {
        x_cm: 0.0,
        y_cm: 0.0,
        z_cm: 0.0,
        yaw_deg: 0.0,
        pitch_deg: 0.0,
        roll_deg: 0.0,
    };

    /// Orientation as a unit quaternion (translation is not part of the rotation).
    pub fn quat(self) -> Quat {
        Quat::from_yaw_pitch_roll_deg(self.yaw_deg, self.pitch_deg, self.roll_deg)
    }

    /// This pose's translation with the rotation replaced by `q`.
    pub fn with_quat(self, q: Quat) -> Pose {
        let [yaw_deg, pitch_deg, roll_deg] = q.to_yaw_pitch_roll_deg();
        Pose {
            yaw_deg,
            pitch_deg,
            roll_deg,
            ..self
        }
    }
}

/// Unit quaternion `w + xi + yj + zk` in the same Z-Y-X (yaw-pitch-roll)
/// convention as [`HoARotation::from_yaw_pitch_roll`]:
/// `R = Rz(yaw) * Ry(pitch) * Rx(roll)`.
///
/// This is the internal rotation state for tracking v2: unit-norm, no Euler
/// singularity in the filter, and `q`/`-q` are the same rotation, so the
/// +179 -> -179 degree step is continuous (it is a 2 degree rotation, not a
/// 358 degree one).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quat {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Quat {
    pub const IDENTITY: Self = Self {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    pub const fn new(w: f64, x: f64, y: f64, z: f64) -> Self {
        Self { w, x, y, z }
    }

    /// Convert yaw/pitch/roll degrees (OpenTrack order) to a unit quaternion.
    pub fn from_yaw_pitch_roll_deg(yaw_deg: f64, pitch_deg: f64, roll_deg: f64) -> Self {
        let (sy, cy) = (0.5 * yaw_deg.to_radians()).sin_cos();
        let (sp, cp) = (0.5 * pitch_deg.to_radians()).sin_cos();
        let (sr, cr) = (0.5 * roll_deg.to_radians()).sin_cos();
        Self {
            w: cy * cp * cr + sy * sp * sr,
            x: cy * cp * sr - sy * sp * cr,
            y: cy * sp * cr + sy * cp * sr,
            z: sy * cp * cr - cy * sp * sr,
        }
        .normalized()
    }

    /// Yaw/pitch/roll degrees of this rotation, matched to
    /// [`HoARotation::from_yaw_pitch_roll`]'s Z-Y-X convention.
    pub fn to_yaw_pitch_roll_deg(self) -> [f64; 3] {
        let q = self.normalized();
        let (w, x, y, z) = (q.w, q.x, q.y, q.z);
        let r00 = 1.0 - 2.0 * (y * y + z * z);
        let r01 = 2.0 * (x * y - w * z);
        let r10 = 2.0 * (x * y + w * z);
        let r11 = 1.0 - 2.0 * (x * x + z * z);
        let r20 = 2.0 * (x * z - w * y);
        let r21 = 2.0 * (y * z + w * x);
        let r22 = 1.0 - 2.0 * (x * x + y * y);
        let pitch = (-r20).clamp(-1.0, 1.0).asin();
        let (yaw, roll) = if pitch.cos() > 1e-9 {
            (r10.atan2(r00), r21.atan2(r22))
        } else if r20 >= 0.0 {
            // Pitch = -90 deg: only roll + yaw is observable; gauge yaw = 0.
            (0.0, (-r01).atan2(r11))
        } else {
            // Pitch = +90 deg: only roll - yaw is observable; gauge yaw = 0.
            (0.0, r01.atan2(r11))
        };
        [yaw.to_degrees(), pitch.to_degrees(), roll.to_degrees()]
    }

    pub fn norm(self) -> f64 {
        (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    pub fn normalized(self) -> Self {
        let n = self.norm();
        if n > 0.0 {
            let inv = 1.0 / n;
            Self::new(self.w * inv, self.x * inv, self.y * inv, self.z * inv)
        } else {
            Self::IDENTITY
        }
    }

    pub fn dot(self, other: Self) -> f64 {
        self.w * other.w + self.x * other.x + self.y * other.y + self.z * other.z
    }

    #[allow(clippy::should_implement_trait)]
    pub fn neg(self) -> Self {
        Self::new(-self.w, -self.x, -self.y, -self.z)
    }

    pub fn conj(self) -> Self {
        Self::new(self.w, -self.x, -self.y, -self.z)
    }

    /// Hamilton product `self * rhs` (apply `rhs`, then `self`).
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        }
    }

    /// Geodesic angle to `other` in radians, on `[0, pi]` (q and -q are equal).
    ///
    /// `atan2(|vector|, |w|)` of the relative quaternion, not `acos(dot)`: near
    /// the identity `acos(1 - eps)` loses the angle to cancellation
    /// (`~ sqrt(2 eps)`), while the vector part is formed directly and `atan2`
    /// is well-conditioned over the whole range.
    pub fn angle_to(self, other: Self) -> f64 {
        let rel = self.conj().mul(other);
        let sin_half = (rel.x * rel.x + rel.y * rel.y + rel.z * rel.z).sqrt();
        2.0 * sin_half.atan2(rel.w.abs())
    }

    /// Rotation vector `Log(self)` in radians: direction is the axis, length the
    /// angle, on `[0, pi]`. `q` and `-q` give the same vector.
    pub fn log(self) -> [f64; 3] {
        let q = if self.w < 0.0 { self.neg() } else { self };
        let sin_half = (q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
        let angle = 2.0 * sin_half.atan2(q.w);
        if sin_half > 1e-12 {
            let scale = angle / sin_half;
            [q.x * scale, q.y * scale, q.z * scale]
        } else {
            // First-order: Log(1 + v) = 2v * (1 + |v|^2 / 6 + ...).
            let scale = 2.0 * (1.0 + sin_half * sin_half / 6.0);
            [q.x * scale, q.y * scale, q.z * scale]
        }
    }

    /// Exponential map of a rotation vector (radians) back to a unit quaternion.
    pub fn exp(v: [f64; 3]) -> Self {
        let angle = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if angle < 1e-12 {
            Self::new(1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]).normalized()
        } else {
            let axis = 1.0 / angle;
            let (s, c) = (0.5 * angle).sin_cos();
            Self::new(c, v[0] * axis * s, v[1] * axis * s, v[2] * axis * s)
        }
    }

    /// Shortest-arc spherical interpolation, `t` clamped to `[0, 1]`.
    pub fn slerp(self, other: Self, t: f64) -> Self {
        let t = t.clamp(0.0, 1.0);
        let mut b = other;
        let mut dot = self.dot(b);
        if dot < 0.0 {
            b = b.neg();
            dot = -dot;
        }
        if dot > 0.9995 {
            let lerp = Self::new(
                self.w + t * (b.w - self.w),
                self.x + t * (b.x - self.x),
                self.y + t * (b.y - self.y),
                self.z + t * (b.z - self.z),
            );
            return lerp.normalized();
        }
        let theta0 = dot.min(1.0).acos();
        let theta = theta0 * t;
        let sin0 = theta0.sin();
        // Canonical weights sin((1-t)*theta0)/sin(theta0) and
        // sin(t*theta0)/sin(theta0). Dividing the angle by sin0 *inside* the
        // sine is not the geodesic: it deviated by up to 0.98 degrees on the
        // interior (endpoints and midpoint stayed exact, which hid it).
        let s0 = (theta0 - theta).sin() / sin0;
        let s1 = theta.sin() / sin0;
        Self::new(
            self.w * s0 + b.w * s1,
            self.x * s0 + b.x * s1,
            self.y * s0 + b.y * s1,
            self.z * s0 + b.z * s1,
        )
        .normalized()
    }

    pub fn is_finite(self) -> bool {
        self.w.is_finite() && self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
}

/// Why an OpenTrack datagram was not accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacketError {
    /// The packet length is not one the called parser accepts: 48 bytes for
    /// [`parse_packet`], 48 or 56 for [`parse_sample`], 56 for
    /// [`parse_packet_v2`].
    WrongLength { len: usize },
    /// At least one field was NaN or infinite.
    NonFinite,
    /// At least one field was outside the plausible range (including a
    /// non-zero sub-resolution magnitude, the signature of a big-endian
    /// packet read as little-endian).
    Implausible,
}

impl std::fmt::Display for PacketError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WrongLength { len } => {
                write!(
                    f,
                    "tracking packet length {len} is not accepted by this parser \
                     (OpenTrack datagrams are {OPENTRACK_PACKET_BYTES} bytes, v2 datagrams \
                     {OPENTRACK_PACKET_V2_BYTES})"
                )
            }
            Self::NonFinite => f.write_str("OpenTrack packet contains a non-finite value"),
            Self::Implausible => f.write_str("OpenTrack packet contains an implausible value"),
        }
    }
}

impl std::error::Error for PacketError {}

/// Parse one OpenTrack datagram (documented little-endian layout).
///
/// Returns [`PacketError::WrongLength`] unless `bytes.len() == 48`; the parser
/// never silently zero-fills a short packet.
pub fn parse_packet(bytes: &[u8]) -> Result<Pose, PacketError> {
    if bytes.len() != OPENTRACK_PACKET_BYTES {
        return Err(PacketError::WrongLength { len: bytes.len() });
    }
    let mut v = [0.0_f64; 6];
    for (i, slot) in v.iter_mut().enumerate() {
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
        *slot = f64::from_le_bytes(raw);
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(PacketError::NonFinite);
    }
    for (i, &x) in v.iter().enumerate() {
        let limit = if i < 3 {
            MAX_TRANSLATION_CM
        } else {
            MAX_ROTATION_DEG
        };
        if x != 0.0 && x.abs() < MIN_NONZERO_MAGNITUDE {
            return Err(PacketError::Implausible);
        }
        if x.abs() > limit {
            return Err(PacketError::Implausible);
        }
    }
    Ok(Pose {
        x_cm: v[0],
        y_cm: v[1],
        z_cm: v[2],
        yaw_deg: v[3],
        pitch_deg: v[4],
        roll_deg: v[5],
    })
}

/// Exact tracking-v2 UDP datagram length: 48-byte OpenTrack + confidence.
pub const OPENTRACK_PACKET_V2_BYTES: usize = 56;

/// TCP frame version byte for a 48-byte OpenTrack payload.
pub const TRACKING_FRAME_V1: u8 = 0x01;
/// TCP frame version byte for a 48-byte payload + f64 LE confidence.
pub const TRACKING_FRAME_V2: u8 = 0x02;

/// A pose sample with the v2 detector confidence (`1.0` for a legacy 48-byte
/// packet). Confidence is clamped to `0..=1` at parse time; out-of-range
/// values are rejected as implausible, never silently clamped.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    pub pose: Pose,
    pub confidence: f64,
}

impl Sample {
    pub const fn new(pose: Pose, confidence: f64) -> Self {
        Self { pose, confidence }
    }

    /// Legacy UDP packet: 48 bytes, confidence 1.0.
    pub fn legacy(pose: Pose) -> Self {
        Self::new(pose, 1.0)
    }
}

/// Parse either UDP datagram size: 48 bytes (confidence 1.0) or 56 bytes
/// (48-byte OpenTrack payload + f64 LE confidence). The size disambiguates.
pub fn parse_sample(bytes: &[u8]) -> Result<Sample, PacketError> {
    match bytes.len() {
        OPENTRACK_PACKET_BYTES => Ok(Sample::legacy(parse_packet(bytes)?)),
        OPENTRACK_PACKET_V2_BYTES => parse_packet_v2(bytes),
        len => Err(PacketError::WrongLength { len }),
    }
}

/// Parse a 56-byte v2 datagram (48-byte OpenTrack payload + f64 LE confidence).
pub fn parse_packet_v2(bytes: &[u8]) -> Result<Sample, PacketError> {
    if bytes.len() != OPENTRACK_PACKET_V2_BYTES {
        return Err(PacketError::WrongLength { len: bytes.len() });
    }
    let pose = parse_packet(&bytes[..OPENTRACK_PACKET_BYTES])?;
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&bytes[OPENTRACK_PACKET_BYTES..]);
    let confidence = f64::from_le_bytes(raw);
    if !confidence.is_finite() {
        return Err(PacketError::NonFinite);
    }
    if !(0.0..=1.0).contains(&confidence) {
        return Err(PacketError::Implausible);
    }
    Ok(Sample::new(pose, confidence))
}

/// Encode a v2 UDP datagram (48-byte OpenTrack payload + f64 LE confidence).
pub fn encode_sample(sample: Sample) -> [u8; OPENTRACK_PACKET_V2_BYTES] {
    let mut out = [0u8; OPENTRACK_PACKET_V2_BYTES];
    let fields = [
        sample.pose.x_cm,
        sample.pose.y_cm,
        sample.pose.z_cm,
        sample.pose.yaw_deg,
        sample.pose.pitch_deg,
        sample.pose.roll_deg,
    ];
    for (i, f) in fields.iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&f.to_le_bytes());
    }
    out[OPENTRACK_PACKET_BYTES..].copy_from_slice(&sample.confidence.to_le_bytes());
    out
}

// ---------------------------------------------------------------------------
// Tracking v2: SO(3) outlier gate, 1-euro filter, smart stale, recenter.
// ---------------------------------------------------------------------------

/// Default 1-euro minimum cutoff (Hz).
pub const DEFAULT_MIN_CUTOFF_HZ: f64 = 0.8;
/// Default 1-euro speed coefficient.
pub const DEFAULT_BETA: f64 = 0.04;
/// Default 1-euro derivative cutoff (Hz).
pub const DEFAULT_D_CUTOFF_HZ: f64 = 1.0;
/// Default human angular-speed cap (degrees/second).
pub const DEFAULT_MAX_SPEED_DPS: f64 = 500.0;
/// Active stage: poses younger than this are fresh (350 ms).
pub const DEFAULT_ACTIVE_NS: u64 = 350_000_000;
/// Hold stage end: the last pose is held until this age (2000 ms).
pub const DEFAULT_HOLD_NS: u64 = 2_000_000_000;
/// Decay duration after Hold: SLERP to `Pose::ZERO` over this span (1500 ms).
pub const DEFAULT_DECAY_NS: u64 = 1_500_000_000;
/// Default damped linear prediction horizon (seconds).
pub const DEFAULT_PREDICT_HORIZON_S: f64 = 0.010;
/// Maximum accepted prediction horizon (seconds).
pub const MAX_PREDICT_HORIZON_S: f64 = 0.015;

/// Configuration for [`PoseFilter`]. All fields have the documented v2 defaults;
/// every threshold is caller-configurable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackingFilterConfig {
    pub min_cutoff_hz: f64,
    pub beta: f64,
    pub d_cutoff_hz: f64,
    /// Angular-speed cap in degrees/second (the flyaway gate).
    pub max_speed_dps: f64,
    /// Active (fresh) stage length in nanoseconds.
    pub active_ns: u64,
    /// Hold stage end in nanoseconds (age from the last accepted sample).
    pub hold_ns: u64,
    /// SLERP decay duration in nanoseconds after the Hold stage.
    pub decay_ns: u64,
    /// Damped linear prediction horizon in seconds, `0..=0.015`; 0 disables.
    pub predict_horizon_s: f64,
}

impl Default for TrackingFilterConfig {
    fn default() -> Self {
        Self {
            min_cutoff_hz: DEFAULT_MIN_CUTOFF_HZ,
            beta: DEFAULT_BETA,
            d_cutoff_hz: DEFAULT_D_CUTOFF_HZ,
            max_speed_dps: DEFAULT_MAX_SPEED_DPS,
            active_ns: DEFAULT_ACTIVE_NS,
            hold_ns: DEFAULT_HOLD_NS,
            decay_ns: DEFAULT_DECAY_NS,
            predict_horizon_s: DEFAULT_PREDICT_HORIZON_S,
        }
    }
}

impl TrackingFilterConfig {
    /// Reject a configuration the filter cannot honor (non-positive cutoffs,
    /// a negative speed cap, a zero-length decay, or a horizon above the cap).
    pub fn validate(&self) -> Result<(), String> {
        let positive = [
            ("min_cutoff_hz", self.min_cutoff_hz),
            ("d_cutoff_hz", self.d_cutoff_hz),
            ("max_speed_dps", self.max_speed_dps),
        ];
        for (name, v) in positive {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{name} must be finite and > 0, got {v}"));
            }
        }
        if !self.beta.is_finite() || self.beta < 0.0 {
            return Err(format!("beta must be finite and >= 0, got {}", self.beta));
        }
        if self.decay_ns == 0 {
            return Err("decay_ns must be non-zero".into());
        }
        if !self.predict_horizon_s.is_finite()
            || !(0.0..=MAX_PREDICT_HORIZON_S).contains(&self.predict_horizon_s)
        {
            return Err(format!(
                "predict_horizon_s must be finite and 0..={MAX_PREDICT_HORIZON_S}, got {}",
                self.predict_horizon_s
            ));
        }
        Ok(())
    }
}

/// Smart-stale stage of the last filtered pose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaleStage {
    /// 0..=`active_ns`: fresh, filtered and (optionally) predicted pose.
    Active,
    /// `active_ns`..`hold_ns`: the last emitted pose, held with no jump.
    Hold,
    /// `hold_ns`..`hold_ns + decay_ns`: monotonic SLERP from the held pose to
    /// `Pose::ZERO`.
    Decay,
}

/// One staged pose: the pose to render and which smart-stale stage produced it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StagedPose {
    pub pose: Pose,
    pub stage: StaleStage,
}

/// Outcome of feeding one sample to [`PoseFilter::update`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterOutcome {
    /// The sample passed the median/speed gate and updated the filter.
    Accepted,
    /// A single flyaway sample was dropped by the geodesic median gate.
    Outlier,
    /// The sample implied an angular speed above `max_speed_dps`.
    SpeedRejected,
}

impl PoseFilter {
    /// Alpha for a first-order lowpass with cutoff `cutoff_hz` and step `dt`.
    fn alpha(cutoff_hz: f64, dt: f64) -> f64 {
        let tau = 1.0 / (2.0 * std::f64::consts::PI * cutoff_hz);
        1.0 / (1.0 + tau / dt.max(1e-9))
    }
}

/// The geodesic median of three unit quaternions: the sample that minimizes the
/// sum of geodesic distances to the other two (the middle sample).
fn geodesic_median3(a: Quat, b: Quat, c: Quat) -> Quat {
    let da = a.angle_to(b) + a.angle_to(c);
    let db = b.angle_to(a) + b.angle_to(c);
    let dc = c.angle_to(a) + c.angle_to(b);
    if da <= db && da <= dc {
        a
    } else if db <= dc {
        b
    } else {
        c
    }
}

/// The eight `ABRAS_SABOTAGE_*` switches in force for this process.
///
/// Read once per process by [`tracking_sabotage`]: the filter, staging and
/// recenter entry points run per packet/block, and re-reading the environment
/// there is a hot-path load (an `environ` scan, plus a heap allocation
/// whenever a switch is set, which perturbs the very path the switch is meant
/// to observe).
#[derive(Debug, Clone, Copy)]
struct TrackingSabotage {
    euro_off: bool,
    hard_stale: bool,
    median_gate_off: bool,
    predict_off: bool,
    recenter_off: bool,
    tcp_accept_off: bool,
    tcp_client_setup_ignore: bool,
    burst_gate: bool,
}

/// Environment reads performed by [`read_sabotage_flag`]. Test-only: lets
/// `sabotage_flags_are_read_once_per_process` prove the hot path never
/// re-reads the environment.
#[cfg(test)]
static SABOTAGE_ENV_READS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// One `ABRAS_SABOTAGE_*` read: an explicit `1` or `true` enables it; `0`,
/// empty or any other value does not, matching the repo-wide
/// `sabotage_flag_value` rule in `abras-verify/src/checks.rs`.
#[cfg(test)]
fn read_sabotage_flag(name: &str) -> bool {
    SABOTAGE_ENV_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    matches!(std::env::var(name).as_deref(), Ok("1") | Ok("true"))
}

/// `ABRAS_SABOTAGE_TRACKING_UNCACHED=1`: restore the old per-call environment
/// reads, so `sabotage_flags_are_read_once_per_process` reds. Test-only (that
/// test is a unit test in this module), read once per process, and only an
/// explicit `1`/`true` enables it: `0`, empty or any other value keeps the
/// per-process cache, so an all-zero sabotage matrix cannot perturb the hot
/// path.
#[cfg(test)]
fn uncached_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_TRACKING_UNCACHED")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(test)]
fn tracking_sabotage() -> TrackingSabotage {
    static FLAGS: std::sync::OnceLock<TrackingSabotage> = std::sync::OnceLock::new();
    let read = || TrackingSabotage {
        euro_off: read_sabotage_flag("ABRAS_SABOTAGE_EURO_OFF"),
        hard_stale: read_sabotage_flag("ABRAS_SABOTAGE_HARD_STALE"),
        median_gate_off: read_sabotage_flag("ABRAS_SABOTAGE_MEDIAN_GATE_OFF"),
        predict_off: read_sabotage_flag("ABRAS_SABOTAGE_PREDICT_OFF"),
        recenter_off: read_sabotage_flag("ABRAS_SABOTAGE_RECENTER_OFF"),
        tcp_accept_off: read_sabotage_flag("ABRAS_SABOTAGE_TCP_ACCEPT_OFF"),
        tcp_client_setup_ignore: read_sabotage_flag("ABRAS_SABOTAGE_TCP_CLIENT_SETUP_IGNORE"),
        burst_gate: read_sabotage_flag("ABRAS_SABOTAGE_BURST_GATE"),
    };
    if uncached_sabotage() {
        return read();
    }
    *FLAGS.get_or_init(read)
}

#[cfg(not(test))]
#[inline]
fn tracking_sabotage() -> TrackingSabotage {
    TrackingSabotage {
        euro_off: false,
        hard_stale: false,
        median_gate_off: false,
        predict_off: false,
        recenter_off: false,
        tcp_accept_off: false,
        tcp_client_setup_ignore: false,
        burst_gate: false,
    }
}

/// Sabotage: bypass the 1-euro lowpass (raw quaternion passthrough).
fn euro_off_sabotage() -> bool {
    tracking_sabotage().euro_off
}

/// Sabotage: restore the old hard stale cutoff (`fresh_pose` 100 ms semantics)
/// in the staged output instead of Active/Hold/Decay.
fn hard_stale_sabotage() -> bool {
    tracking_sabotage().hard_stale
}

/// Sabotage: bypass the 3-tap geodesic median / angular-speed gate.
fn median_gate_off_sabotage() -> bool {
    tracking_sabotage().median_gate_off
}

/// Sabotage: disable damped linear prediction in the Active stage.
fn predict_off_sabotage() -> bool {
    tracking_sabotage().predict_off
}

/// Sabotage: make `recenter()` a no-op.
fn recenter_off_sabotage() -> bool {
    tracking_sabotage().recenter_off
}

/// Sabotage: skip the TCP `accept`, so a bound listener never admits a client
/// and the loopback receive tests red.
fn tcp_accept_off_sabotage() -> bool {
    tracking_sabotage().tcp_accept_off
}

/// Sabotage: restore the pre-fix `let _ =` client setup, which ignored
/// `set_nonblocking`/`set_nodelay` failures and admitted the stream anyway, so
/// `accepted_client_setup_failures_are_classified_not_ignored` reds.
fn tcp_client_setup_ignore_sabotage() -> bool {
    tracking_sabotage().tcp_client_setup_ignore
}

/// Test hook: `ABRAS_SABOTAGE_E17_TCP_NODELAY_UNREPORTED=1` restores the
/// pre-E17 accept wiring, which installed a client whose `TCP_NODELAY` failed
/// but dropped the warning, reddening
/// `accepted_nodelay_failure_is_installed_and_reported`. Read once per process,
/// only in test builds; only `1`/`true` enable it.
fn e17_tcp_nodelay_unreported_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_E17_TCP_NODELAY_UNREPORTED")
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

/// Outcome of configuring an accepted TCP tracker client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClientSetup {
    /// Non-blocking mode and `TCP_NODELAY` are both in force.
    Ready,
    /// `set_nonblocking` failed. The stream must be refused: `poll_tcp`'s
    /// `stream.read` would block on a stream the peer has no pending bytes for,
    /// stalling the tracking thread.
    Blocking(io::ErrorKind),
    /// `set_nonblocking` succeeded but `TCP_NODELAY` failed. Nagle only adds
    /// latency to small tracker frames; keep the stream and report the error.
    NodelayFailed(io::ErrorKind),
}

/// Classify an accepted client's socket setup.
///
/// Extracted from [`TrackingReceiver::accept_tcp`] so both failure branches are
/// testable deterministically: an OS cannot be made to fail `set_nonblocking`
/// on demand. `ABRAS_SABOTAGE_TCP_CLIENT_SETUP_IGNORE=1` restores the old
/// behaviour of ignoring every setup error and reds the classifier test.
fn classify_client_setup(nonblocking: io::Result<()>, nodelay: io::Result<()>) -> ClientSetup {
    if tcp_client_setup_ignore_sabotage() {
        return ClientSetup::Ready;
    }
    if let Err(err) = nonblocking {
        return ClientSetup::Blocking(err.kind());
    }
    match nodelay {
        Ok(()) => ClientSetup::Ready,
        Err(err) => ClientSetup::NodelayFailed(err.kind()),
    }
}

/// Apply a classified client setup to the idle stream slot: admit the client
/// unless it could not be made non-blocking, and carry a kept client's
/// `TCP_NODELAY` warning through to the poll report.
///
/// Extracted from [`TrackingReceiver::accept_tcp`] for the same reason as
/// [`classify_client_setup`]: the OS cannot be made to fail `set_nodelay` on
/// demand, so the branch that installs the client and reports the warning is
/// driven directly by `accepted_nodelay_failure_is_installed_and_reported`.
/// `ABRAS_SABOTAGE_E17_TCP_NODELAY_UNREPORTED=1` restores the pre-E17 wiring
/// that installed the client but dropped the warning.
fn apply_client_setup(
    slot: &mut Option<TcpStream>,
    setup: ClientSetup,
    client: TcpStream,
) -> AcceptOutcome {
    match setup {
        ClientSetup::Ready => {
            *slot = Some(client);
            AcceptOutcome::Accepted(None)
        }
        ClientSetup::NodelayFailed(kind) => {
            *slot = Some(client);
            if e17_tcp_nodelay_unreported_sabotage() {
                AcceptOutcome::Accepted(None)
            } else {
                AcceptOutcome::Accepted(Some(kind))
            }
        }
        ClientSetup::Blocking(kind) => AcceptOutcome::Failed(io::Error::new(
            kind,
            "accepted tracking client could not be made non-blocking",
        )),
    }
}

/// Sabotage: gate and differentiate packets that share one poll timestamp (no
/// elapsed time), restoring the pre-fix zero-step behaviour, so
/// `packets_sharing_a_poll_timestamp_are_not_speed_outliers` reds.
fn burst_gate_sabotage() -> bool {
    tracking_sabotage().burst_gate
}

/// Zero-allocation SO(3) tracking filter: 3-tap geodesic median outlier gate,
/// human angular-speed cap, 1-euro lowpass, smart-stale staging, recenter and
/// damped linear prediction.
///
/// The 1-euro filter is Casiez, Roussel & Vogel (CHI 2012) lifted to SO(3): the
/// derivative is `omega = Log(q_t * q_{t-1}^-1) / dt`, lowpassed at
/// `d_cutoff_hz`; the cutoff `min_cutoff_hz + beta * ||omega_hat||` sets the
/// positional lowpass, applied as `q_hat = Exp(alpha * Log(q * q_hat^-1)) *
/// q_hat`. Prediction is the documented exponential-map transform
/// `q_pred = Exp(h * confidence * omega_hat) * q_hat` with
/// `h = predict_horizon_s`; it is disabled during Hold/Decay.
#[derive(Debug, Clone)]
pub struct PoseFilter {
    cfg: TrackingFilterConfig,
    /// Last two accepted raw quaternions (oldest first) for the 3-tap median.
    window: [Quat; 2],
    window_len: usize,
    prev_raw: Option<Quat>,
    prev_ns: u64,
    filtered: Quat,
    d_hat: [f64; 3],
    started: bool,
    last_ns: u64,
    q_ref: Quat,
    last_emitted: Quat,
    last_translation: [f64; 3],
    last_confidence: f64,
    has_output: bool,
    outliers: u64,
    speed_rejected: u64,
    low_confidence: u64,
}

impl PoseFilter {
    pub fn new(cfg: TrackingFilterConfig) -> Self {
        Self {
            cfg,
            window: [Quat::IDENTITY; 2],
            window_len: 0,
            prev_raw: None,
            prev_ns: 0,
            filtered: Quat::IDENTITY,
            d_hat: [0.0; 3],
            started: false,
            last_ns: 0,
            q_ref: Quat::IDENTITY,
            last_emitted: Quat::IDENTITY,
            last_translation: [0.0; 3],
            last_confidence: 1.0,
            has_output: false,
            outliers: 0,
            speed_rejected: 0,
            low_confidence: 0,
        }
    }

    pub fn config(&self) -> TrackingFilterConfig {
        self.cfg
    }

    /// Feed one sample. `now_ns` is monotonic; a non-positive step is clamped to
    /// 1 ns so the derivative never divides by zero.
    pub fn update(&mut self, sample: Sample, now_ns: u64) -> FilterOutcome {
        let q = sample.pose.quat();
        if !q.is_finite() {
            self.outliers += 1;
            return FilterOutcome::Outlier;
        }
        // One poll drains a burst of packets stamped with that poll's `now_ns`,
        // so the packets after the first share a timestamp and no time elapsed
        // between them. A zero-length step carries no rate: judging it by
        // `max_speed_dps * dt` (dt floored at 1 ns -> a ~5e-7 deg cap) would
        // reject every moving packet of the burst as a speed outlier, and
        // differentiating it would divide by 1 ns. `timed` is false for such a
        // packet: it is recorded as the latest arrival without moving the
        // filter.
        let timed = now_ns > self.prev_ns || burst_gate_sabotage();
        let dt = ((now_ns.saturating_sub(self.prev_ns)).max(1)) as f64 * 1e-9;

        // 1. Three-tap geodesic median + angular-speed cap. With fewer than two
        //    history samples there is no median to compare against.
        if self.window_len == 2 && timed && !median_gate_off_sabotage() {
            let median = geodesic_median3(self.window[0], self.window[1], q);
            let cap = self.cfg.max_speed_dps.to_radians() * dt;
            if q.angle_to(median) > cap {
                self.speed_rejected += 1;
                return FilterOutcome::SpeedRejected;
            }
        }

        // 2. 1-euro derivative and positional lowpass on SO(3).
        if timed && let Some(prev) = self.prev_raw {
            let alpha_d = Self::alpha(self.cfg.d_cutoff_hz, dt);
            let omega = q.mul(prev.conj()).log();
            let inv_dt = 1.0 / dt;
            for (i, w) in omega.iter().enumerate() {
                self.d_hat[i] += alpha_d * (w * inv_dt - self.d_hat[i]);
            }
        }
        let speed = (self.d_hat[0] * self.d_hat[0]
            + self.d_hat[1] * self.d_hat[1]
            + self.d_hat[2] * self.d_hat[2])
            .sqrt();
        let confidence = sample.confidence.clamp(0.0, 1.0);
        if confidence < 1.0 {
            self.low_confidence += 1;
        }
        // Low confidence tightens the cutoff (a lower cutoff is smoother), so a
        // weak detector reading can never inject a fast jitter step.
        let cutoff = (self.cfg.min_cutoff_hz + self.cfg.beta * speed) * confidence.clamp(0.05, 1.0);
        if !self.started {
            // First sample initializes the state: the filter must not ramp from
            // the identity quaternion (that would look like a slow head turn).
            self.filtered = q;
        } else if timed {
            if euro_off_sabotage() {
                self.filtered = q;
            } else {
                let alpha = Self::alpha(cutoff, dt);
                let step = q.mul(self.filtered.conj()).log();
                self.filtered = Quat::exp([step[0] * alpha, step[1] * alpha, step[2] * alpha])
                    .mul(self.filtered)
                    .normalized();
            }
        }
        // else: the packet shares the previous timestamp, so no time elapsed and
        // the filtered pose cannot advance. The bookkeeping below still records
        // it as the latest arrival (window, translation, confidence).

        // 3. Bookkeeping for the gate window, derivative and staged output.
        self.window[0] = self.window[1];
        self.window[1] = q;
        self.window_len = (self.window_len + 1).min(2);
        self.prev_raw = Some(q);
        self.prev_ns = now_ns;
        self.last_ns = now_ns;
        self.last_translation = [sample.pose.x_cm, sample.pose.y_cm, sample.pose.z_cm];
        self.last_confidence = confidence;
        self.started = true;
        self.has_output = true;
        FilterOutcome::Accepted
    }

    /// The filtered pose at the last update (no prediction, current reference).
    pub fn filtered_pose(&self) -> Option<Pose> {
        if !self.started {
            return None;
        }
        Some(self.pose_of(self.filtered, self.last_translation))
    }

    /// Confidence of the last accepted sample, `None` before the first one.
    pub fn last_confidence(&self) -> Option<f64> {
        self.has_output.then_some(self.last_confidence)
    }

    /// The filtered angular velocity in the measurement frame (rad/s).
    pub fn angular_velocity(&self) -> [f64; 3] {
        self.d_hat
    }

    /// Smart-stale staged pose at `now_ns`:
    /// `Active` for `0..=active_ns` (predicted), `Hold` up to `hold_ns` (the last
    /// emitted pose, no jump), then a monotonic SLERP to `Pose::ZERO` over
    /// `decay_ns`. `None` before the first sample and after the decay completes.
    pub fn staged(&mut self, now_ns: u64) -> Option<StagedPose> {
        if !self.has_output {
            return None;
        }
        let age = now_ns.saturating_sub(self.last_ns);
        if hard_stale_sabotage() && age > DEFAULT_STALE_AFTER_NS {
            return None;
        }
        if age <= self.cfg.active_ns {
            let horizon = if predict_off_sabotage() {
                0.0
            } else {
                self.cfg.predict_horizon_s.clamp(0.0, MAX_PREDICT_HORIZON_S)
            };
            let q_pred = if horizon > 0.0 {
                let h = horizon * self.last_confidence;
                Quat::exp([self.d_hat[0] * h, self.d_hat[1] * h, self.d_hat[2] * h])
                    .mul(self.filtered)
                    .normalized()
            } else {
                self.filtered
            };
            self.last_emitted = self.relative(q_pred);
            Some(StagedPose {
                pose: self.pose_of(q_pred, self.last_translation),
                stage: StaleStage::Active,
            })
        } else if age <= self.cfg.hold_ns {
            Some(StagedPose {
                pose: self.pose_of_relative(self.last_emitted, self.last_translation),
                stage: StaleStage::Hold,
            })
        } else if age <= self.cfg.hold_ns.saturating_add(self.cfg.decay_ns) {
            let t = (age - self.cfg.hold_ns) as f64 / self.cfg.decay_ns as f64;
            let q = self.last_emitted.slerp(Quat::IDENTITY, t);
            let translation = [
                self.last_translation[0] * (1.0 - t),
                self.last_translation[1] * (1.0 - t),
                self.last_translation[2] * (1.0 - t),
            ];
            Some(StagedPose {
                pose: self.pose_of_relative(q, translation),
                stage: StaleStage::Decay,
            })
        } else {
            None
        }
    }

    /// Make the current filtered orientation the reference: the next staged pose
    /// reports `q_rel = q_meas * q_ref^-1`, which is identity right now.
    pub fn recenter(&mut self) {
        if recenter_off_sabotage() {
            return;
        }
        self.q_ref = self.filtered;
        if self.has_output {
            self.last_emitted = Quat::IDENTITY;
        }
    }

    /// Install an explicit reference orientation (unit-normalized).
    pub fn set_reference(&mut self, reference: Quat) {
        self.q_ref = reference.normalized();
        if self.has_output {
            self.last_emitted = self.relative(self.filtered);
        }
    }

    pub fn reference(&self) -> Quat {
        self.q_ref
    }

    pub fn outliers(&self) -> u64 {
        self.outliers
    }

    pub fn speed_rejected(&self) -> u64 {
        self.speed_rejected
    }

    pub fn low_confidence(&self) -> u64 {
        self.low_confidence
    }

    fn relative(&self, q: Quat) -> Quat {
        q.mul(self.q_ref.conj()).normalized()
    }

    fn pose_of(&self, q: Quat, translation: [f64; 3]) -> Pose {
        self.pose_of_relative(self.relative(q), translation)
    }

    fn pose_of_relative(&self, q_rel: Quat, translation: [f64; 3]) -> Pose {
        let [yaw_deg, pitch_deg, roll_deg] = q_rel.to_yaw_pitch_roll_deg();
        Pose {
            x_cm: translation[0],
            y_cm: translation[1],
            z_cm: translation[2],
            yaw_deg,
            pitch_deg,
            roll_deg,
        }
    }
}

/// Packet counters for one [`TrackingState`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TrackingStats {
    pub accepted: u64,
    pub rejected: u64,
    pub io_errors: u64,
    /// Samples dropped by the 3-tap geodesic median gate.
    pub outliers: u64,
    /// Samples dropped by the angular-speed cap.
    pub speed_rejected: u64,
    /// Samples whose confidence was below 1.0 (cutoff tightened).
    pub low_confidence: u64,
}

/// Latest accepted pose plus arrival time, staleness policy and the SO(3)
/// filter/staging pipeline.
///
/// `pose()`/`fresh_pose()`/`rotation_plan()` keep their pre-v2 raw semantics
/// (measurement frame, hard `stale_after_ns`); the staging API
/// [`TrackingState::staged_pose`] adds the filtered, recentered,
/// preferred-latest pose used by the render path.
#[derive(Debug, Clone)]
pub struct TrackingState {
    pose: Pose,
    last_update_ns: u64,
    has_pose: bool,
    stale_after_ns: u64,
    stats: TrackingStats,
    filter: PoseFilter,
}

impl TrackingState {
    /// New empty state; poses older than `stale_after_ns` are not fresh.
    pub fn new(stale_after_ns: u64) -> Self {
        Self::with_filter(stale_after_ns, TrackingFilterConfig::default())
    }

    /// New empty state with an explicit filter configuration.
    pub fn with_filter(stale_after_ns: u64, cfg: TrackingFilterConfig) -> Self {
        Self {
            pose: Pose::ZERO,
            last_update_ns: 0,
            has_pose: false,
            stale_after_ns,
            stats: TrackingStats::default(),
            filter: PoseFilter::new(cfg),
        }
    }

    /// Record a valid pose. `now_ns` must be monotonic; a packet whose
    /// timestamp is older than the previous one still wins (latest arrival),
    /// but does not rewind the freshness clock.
    pub fn update(&mut self, pose: Pose, now_ns: u64) {
        self.update_sample(Sample::legacy(pose), now_ns);
    }

    /// Record a valid v2 sample (pose + confidence). The raw latest pose is
    /// kept for the legacy accessors and the sample is fed to the SO(3) filter.
    pub fn update_sample(&mut self, sample: Sample, now_ns: u64) {
        self.pose = sample.pose;
        if self.has_pose {
            self.last_update_ns = self.last_update_ns.max(now_ns);
        } else {
            self.last_update_ns = now_ns;
            self.has_pose = true;
        }
        self.stats.accepted += 1;
        self.filter.update(sample, self.last_update_ns);
    }

    fn note_rejected(&mut self) {
        self.stats.rejected += 1;
    }

    fn note_io_error(&mut self) {
        self.stats.io_errors += 1;
    }

    /// Latest accepted pose, regardless of age (measurement frame, raw).
    pub fn pose(&self) -> Option<Pose> {
        self.has_pose.then_some(self.pose)
    }

    /// Timestamp of the latest accepted pose.
    pub fn last_update_ns(&self) -> Option<u64> {
        self.has_pose.then_some(self.last_update_ns)
    }

    /// Age of the latest pose at `now_ns`.
    pub fn age_ns(&self, now_ns: u64) -> Option<u64> {
        if self.has_pose {
            Some(now_ns.saturating_sub(self.last_update_ns))
        } else {
            None
        }
    }

    /// Whether a pose exists and is no older than `stale_after_ns`.
    pub fn is_fresh(&self, now_ns: u64) -> bool {
        self.age_ns(now_ns)
            .is_some_and(|age| age <= self.stale_after_ns)
    }

    /// Latest pose if it is fresh at `now_ns` (raw, hard stale cutoff).
    pub fn fresh_pose(&self, now_ns: u64) -> Option<Pose> {
        self.is_fresh(now_ns).then_some(self.pose)
    }

    pub fn stats(&self) -> TrackingStats {
        TrackingStats {
            outliers: self.filter.outliers(),
            speed_rejected: self.filter.speed_rejected(),
            low_confidence: self.filter.low_confidence(),
            ..self.stats
        }
    }

    /// Rotation plan for the fresh pose, or `None` when stale or absent.
    pub fn rotation_plan(&self, now_ns: u64) -> Option<RotationPlan> {
        self.fresh_pose(now_ns).map(RotationPlan::from_pose)
    }

    /// The filter configuration in force.
    pub fn filter_config(&self) -> TrackingFilterConfig {
        self.filter.config()
    }

    /// The filtered pose at the last accepted sample (no prediction, current
    /// reference). `None` before the first sample.
    pub fn filtered_pose(&self) -> Option<Pose> {
        self.filter.filtered_pose()
    }

    /// Confidence of the last accepted sample, `None` before the first one.
    pub fn last_confidence(&self) -> Option<f64> {
        self.filter.last_confidence()
    }

    /// Filtered angular velocity in the measurement frame (rad/s).
    pub fn angular_velocity(&self) -> [f64; 3] {
        self.filter.angular_velocity()
    }

    /// Smart-stale staged pose at `now_ns`: `Active` (filtered + damped linear
    /// prediction) up to `active_ns`, `Hold` (last emitted pose, no jump) up to
    /// `hold_ns`, then a monotonic SLERP to `Pose::ZERO` over `decay_ns`.
    /// `None` before the first sample and after the decay completes.
    pub fn staged_pose(&mut self, now_ns: u64) -> Option<StagedPose> {
        self.filter.staged(now_ns)
    }

    /// Make the current filtered orientation the rotation reference
    /// (`q_rel = q_meas * q_ref^-1`), i.e. "this is forward now".
    pub fn recenter(&mut self) {
        self.filter.recenter();
    }

    /// Install an explicit reference orientation for the staged output.
    pub fn set_reference(&mut self, reference: Quat) {
        self.filter.set_reference(reference);
    }

    /// The current reference orientation.
    pub fn reference(&self) -> Quat {
        self.filter.reference()
    }
}

/// Head orientation converted to a real-SH rotation for the NUPOLA stage.
///
/// Keeps the full pose (including translation, unused here) so a later
/// `plus.rs` wiring can add distance compensation without changing this type.
#[derive(Clone)]
pub struct RotationPlan {
    pose: Pose,
    rotation: HoARotation,
}

impl RotationPlan {
    /// Build the plan from a pose; angles are converted from degrees.
    pub fn from_pose(pose: Pose) -> Self {
        Self {
            pose,
            rotation: HoARotation::from_yaw_pitch_roll(
                pose.yaw_deg.to_radians(),
                pose.pitch_deg.to_radians(),
                pose.roll_deg.to_radians(),
            ),
        }
    }

    pub fn pose(&self) -> Pose {
        self.pose
    }

    pub fn rotation(&self) -> &HoARotation {
        &self.rotation
    }

    /// Rotate one audio hop (for example 128 or 256 frames) in place.
    pub fn rotate_hop(&self, hop: &mut [[f64; HOA_CH]]) {
        self.rotation.apply_hop(hop);
    }
}

/// Result of one [`TrackingReceiver::poll`] call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PollReport {
    pub accepted: usize,
    pub rejected: usize,
    /// First socket I/O error other than `WouldBlock` seen while reading or
    /// accepting, if any. Accept failures and refused clients whose
    /// `set_nonblocking` failed are also counted in
    /// [`TrackingStats::io_errors`]: the listener stays open and the next poll
    /// retries, so they are not a reason to fail the poll. A `TCP_NODELAY`
    /// failure is reported here but the client is kept (Nagle only adds
    /// latency).
    pub io_error: Option<io::ErrorKind>,
}

/// Transport scheme of a tracking address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackingTransport {
    Udp,
    Tcp,
}

impl TrackingTransport {
    /// Wire name used by the daemon's `state.tracking.transport`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Udp => "udp",
            Self::Tcp => "tcp",
        }
    }
}

/// Split a tracking address into its transport and endpoint.
///
/// `udp://host:port` and a bare `host:port` mean UDP (OpenTrack's native
/// transport, the default). `tcp://host:port` means a non-blocking TCP listener
/// that accepts a tracker client; this is the Android lane's path, where the
/// phone connects to the host's listener and the device loopback reaches it
/// through `adb reverse tcp:PORT tcp:PORT`.
pub fn parse_tracking_addr(addr: &str) -> Result<(TrackingTransport, &str), String> {
    if let Some(rest) = addr.strip_prefix("udp://") {
        Ok((TrackingTransport::Udp, rest))
    } else if let Some(rest) = addr.strip_prefix("tcp://") {
        Ok((TrackingTransport::Tcp, rest))
    } else if addr.contains("://") {
        Err(format!(
            "unknown tracking transport in {addr:?}; use udp:// or tcp://"
        ))
    } else {
        Ok((TrackingTransport::Udp, addr))
    }
}

enum TrackingSocket {
    Udp(UdpSocket),
    Tcp {
        listener: TcpListener,
        stream: Option<TcpStream>,
    },
}

/// Result of one non-blocking `accept` attempt in [`TrackingReceiver::accept_tcp`].
enum AcceptOutcome {
    /// No pending client (`WouldBlock`); nothing changed.
    Idle,
    /// The client is installed; the `Some` kind is a non-fatal `TCP_NODELAY`
    /// failure that must still be reported.
    Accepted(Option<io::ErrorKind>),
    /// The accept failed or the client could not be made non-blocking. The
    /// listener stays open and the next poll retries.
    Failed(io::Error),
}

/// Non-blocking OpenTrack receiver with latest-packet-wins state.
///
/// UDP accepts raw 48-byte and raw 56-byte (v2) datagrams, disambiguated by
/// size. TCP binds a listener and accepts one tracker client at a time; each
/// connection carries the framed wire format: one version byte (`0x01` =
/// 48-byte payload, `0x02` = 56-byte payload) followed by the payload. Partial
/// frames are retained across polls in the fixed buffer and complete frames are
/// processed in arrival order. Raw (unframed) datagrams stay UDP-only: a raw
/// 48-byte pose's first byte can collide with the `0x01`/`0x02` version bytes,
/// so a TCP stream has exactly one interpretation.
pub struct TrackingReceiver {
    socket: TrackingSocket,
    state: TrackingState,
    buf: [u8; 64],
    frame: [u8; 64],
    frame_len: usize,
}

impl TrackingReceiver {
    /// Bind `addr` (for example [`OPENTRACK_DEFAULT_ADDR`]). Accepts `udp://`,
    /// `tcp://` and a bare `host:port` (UDP). UDP binds the datagram socket;
    /// TCP binds a listener and accepts its first client on the next
    /// [`Self::poll`]. Both sockets are set non-blocking here, so a poll never
    /// waits for a client or a packet. An occupied port fails here with the OS
    /// error kind and a message naming the address; for TCP the bound address
    /// (including an ephemeral `:0` port) comes from [`Self::local_addr`].
    pub fn bind(addr: &str, stale_after_ns: u64) -> io::Result<Self> {
        let (transport, endpoint) = parse_tracking_addr(addr)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        match transport {
            TrackingTransport::Udp => Self::from_socket(UdpSocket::bind(endpoint)?, stale_after_ns),
            TrackingTransport::Tcp => {
                // `TcpListener::bind` resolves `host:port` like the old
                // connect path did, so `tcp://localhost:4242` keeps working.
                let listener = TcpListener::bind(endpoint).map_err(|e| {
                    io::Error::new(e.kind(), format!("tcp tracking bind {endpoint}: {e}"))
                })?;
                listener.set_nonblocking(true)?;
                Ok(Self {
                    socket: TrackingSocket::Tcp {
                        listener,
                        stream: None,
                    },
                    state: TrackingState::new(stale_after_ns),
                    buf: [0u8; 64],
                    frame: [0u8; 64],
                    frame_len: 0,
                })
            }
        }
    }

    /// Take ownership of an already bound UDP socket and set it non-blocking.
    pub fn from_socket(socket: UdpSocket, stale_after_ns: u64) -> io::Result<Self> {
        socket.set_nonblocking(true)?;
        Ok(Self {
            socket: TrackingSocket::Udp(socket),
            state: TrackingState::new(stale_after_ns),
            buf: [0u8; 64],
            frame: [0u8; 64],
            frame_len: 0,
        })
    }

    pub fn transport(&self) -> TrackingTransport {
        match self.socket {
            TrackingSocket::Udp(_) => TrackingTransport::Udp,
            TrackingSocket::Tcp { .. } => TrackingTransport::Tcp,
        }
    }

    /// The bound local address: the UDP socket's or the TCP listener's (an
    /// ephemeral `:0` port resolves here).
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        match &self.socket {
            TrackingSocket::Udp(socket) => socket.local_addr(),
            TrackingSocket::Tcp { listener, .. } => listener.local_addr(),
        }
    }

    /// Whether a TCP connection is currently established (always true for UDP).
    pub fn is_connected(&self) -> bool {
        match &self.socket {
            TrackingSocket::Udp(_) => true,
            TrackingSocket::Tcp { stream, .. } => stream.is_some(),
        }
    }

    pub fn state(&self) -> &TrackingState {
        &self.state
    }

    /// Mutable state, for callers that own the receiver and need the staged
    /// API (which tracks the last emitted pose) or `recenter()`.
    pub fn state_mut(&mut self) -> &mut TrackingState {
        &mut self.state
    }

    /// Accept one pending client if the listener is idle. Non-blocking: a poll
    /// with no client is a single `accept` returning `WouldBlock`.
    ///
    /// A client whose stream cannot be made non-blocking is refused and the
    /// failure is reported: admitting it would make `poll_tcp`'s `read` block
    /// the tracking thread. A `TCP_NODELAY` failure only adds latency, so that
    /// client is kept and the error is still reported.
    fn accept_tcp(&mut self, report: &mut PollReport) {
        if tcp_accept_off_sabotage() {
            return;
        }
        let outcome = {
            let TrackingSocket::Tcp { listener, stream } = &mut self.socket else {
                return;
            };
            if stream.is_some() {
                return;
            }
            match listener.accept() {
                Ok((client, _peer)) => {
                    let setup = classify_client_setup(
                        client.set_nonblocking(true),
                        client.set_nodelay(true),
                    );
                    apply_client_setup(stream, setup, client)
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => AcceptOutcome::Idle,
                Err(err) => AcceptOutcome::Failed(err),
            }
        };
        self.record_accept_outcome(outcome, report);
    }

    /// Fold one accept outcome into the receiver state and the poll report:
    /// a fresh connection resets the frame stream, a refused client or a kept
    /// client's `TCP_NODELAY` warning counts an I/O error, and the first
    /// error of the poll lands in `report.io_error`.
    fn record_accept_outcome(&mut self, outcome: AcceptOutcome, report: &mut PollReport) {
        match outcome {
            AcceptOutcome::Idle => {}
            // A fresh connection starts a fresh frame stream.
            AcceptOutcome::Accepted(warning) => {
                self.frame_len = 0;
                if let Some(kind) = warning {
                    self.state.note_io_error();
                    if report.io_error.is_none() {
                        report.io_error = Some(kind);
                    }
                }
            }
            AcceptOutcome::Failed(err) => {
                // The listener stays open; the next poll retries. An accept or
                // client-setup failure (for example a transient EMFILE) must
                // not take the tracker down.
                self.state.note_io_error();
                if report.io_error.is_none() {
                    report.io_error = Some(err.kind());
                }
            }
        }
    }

    /// Drain at most `max_packets` datagrams or TCP frames. Never blocks: UDP
    /// reads what the socket holds; TCP accepts a pending client and reads only
    /// the bytes already available. Each valid packet overwrites the previous
    /// raw pose, so a burst ends on the latest arrival. Uses only fixed stack
    /// buffers: no allocation.
    pub fn poll(&mut self, now_ns: u64, max_packets: usize) -> PollReport {
        if self.transport() == TrackingTransport::Udp {
            self.poll_udp(now_ns, max_packets)
        } else {
            self.poll_tcp(now_ns, max_packets)
        }
    }

    fn poll_udp(&mut self, now_ns: u64, max_packets: usize) -> PollReport {
        let mut report = PollReport::default();
        let TrackingSocket::Udp(socket) = &self.socket else {
            return report;
        };
        for _ in 0..max_packets {
            match socket.recv_from(&mut self.buf) {
                Ok((len, _)) => match parse_sample(&self.buf[..len]) {
                    Ok(sample) => {
                        self.state.update_sample(sample, now_ns);
                        report.accepted += 1;
                    }
                    Err(_) => {
                        self.state.note_rejected();
                        report.rejected += 1;
                    }
                },
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) => {
                    self.state.note_io_error();
                    report.io_error = Some(err.kind());
                    break;
                }
            }
        }
        report
    }

    fn poll_tcp(&mut self, now_ns: u64, max_packets: usize) -> PollReport {
        let mut report = PollReport::default();
        if max_packets == 0 {
            return report;
        }
        self.accept_tcp(&mut report);
        let mut closed = false;
        if let TrackingSocket::Tcp {
            stream: Some(stream),
            ..
        } = &mut self.socket
            && self.frame_len < self.frame.len()
        {
            match stream.read(&mut self.frame[self.frame_len..]) {
                Ok(0) => closed = true,
                Ok(n) => self.frame_len += n,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {}
                Err(err) => {
                    self.state.note_io_error();
                    report.io_error = Some(err.kind());
                    closed = true;
                }
            }
        }
        if closed {
            if let TrackingSocket::Tcp { stream, .. } = &mut self.socket {
                *stream = None;
            }
            self.frame_len = 0;
            // A tracker that reconnects immediately (a phone restart) is
            // accepted on this poll rather than one audio block later.
            self.accept_tcp(&mut report);
        }
        // Process complete frames; a partial tail stays buffered for the next
        // poll (mid-frame partial reads).
        while report.accepted + report.rejected < max_packets && self.frame_len > 0 {
            let payload = match self.frame[0] {
                TRACKING_FRAME_V1 => OPENTRACK_PACKET_BYTES,
                TRACKING_FRAME_V2 => OPENTRACK_PACKET_V2_BYTES,
                _ => {
                    // Unknown version: the stream cannot be resynchronized
                    // reliably, so drop the buffered bytes and count the frame.
                    self.state.note_rejected();
                    report.rejected += 1;
                    self.frame_len = 0;
                    break;
                }
            };
            let total = 1 + payload;
            if self.frame_len < total {
                break;
            }
            match parse_sample(&self.frame[1..total]) {
                Ok(sample) => {
                    self.state.update_sample(sample, now_ns);
                    report.accepted += 1;
                }
                Err(_) => {
                    self.state.note_rejected();
                    report.rejected += 1;
                }
            }
            self.frame.copy_within(total..self.frame_len, 0);
            self.frame_len -= total;
        }
        report
    }
}

/// Process-local monotonic clock returning nanoseconds since construction.
#[derive(Debug, Clone, Copy)]
pub struct TrackingClock {
    start: Instant,
}

impl TrackingClock {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }

    pub fn now_ns(&self) -> u64 {
        self.start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
    }
}

impl Default for TrackingClock {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hoa::eval_sh_order7;
    use std::f64::consts::PI;
    use std::io::Write;
    use std::time::Duration;

    fn test_pose() -> Pose {
        Pose {
            x_cm: 11.0,
            y_cm: -22.0,
            z_cm: 33.5,
            yaw_deg: 1.25,
            pitch_deg: -0.5,
            roll_deg: 2.75,
        }
    }

    fn fields(p: Pose) -> [f64; 6] {
        [p.x_cm, p.y_cm, p.z_cm, p.yaw_deg, p.pitch_deg, p.roll_deg]
    }

    fn encode(fields: [f64; 6], big_endian: bool) -> [u8; OPENTRACK_PACKET_BYTES] {
        let mut out = [0u8; OPENTRACK_PACKET_BYTES];
        for (i, f) in fields.iter().enumerate() {
            let raw = if big_endian {
                f.to_be_bytes()
            } else {
                f.to_le_bytes()
            };
            out[i * 8..i * 8 + 8].copy_from_slice(&raw);
        }
        out
    }

    /// Drain `rx` until `want_accepted` and `want_rejected` are reached, or a
    /// two-second deadline expires (loopback UDP is FIFO but scheduling is not).
    fn drain(rx: &mut TrackingReceiver, want_accepted: usize, want_rejected: usize) -> PollReport {
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut total = PollReport::default();
        while Instant::now() < deadline {
            let r = rx.poll(1_000, 8);
            assert!(r.io_error.is_none(), "unexpected io error {:?}", r.io_error);
            total.accepted += r.accepted;
            total.rejected += r.rejected;
            if total.accepted >= want_accepted && total.rejected >= want_rejected {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        total
    }

    #[test]
    fn parses_documented_packet_layout() {
        let p = test_pose();
        let parsed = parse_packet(&encode(fields(p), false)).unwrap();
        assert_eq!(parsed, p);
    }

    #[test]
    fn rejects_wrong_lengths() {
        for len in [0usize, 1, 8, 47, 49, 64] {
            let buf = vec![0u8; len];
            assert_eq!(
                parse_packet(&buf),
                Err(PacketError::WrongLength { len }),
                "length {len} must be rejected"
            );
        }
    }

    #[test]
    fn rejects_big_endian_packet_as_implausible() {
        let p = test_pose();
        assert_eq!(
            parse_packet(&encode(fields(p), true)),
            Err(PacketError::Implausible)
        );
    }

    #[test]
    fn rejects_non_finite_values() {
        for idx in 0..6 {
            let mut f = fields(test_pose());
            f[idx] = f64::NAN;
            assert_eq!(
                parse_packet(&encode(f, false)),
                Err(PacketError::NonFinite),
                "NaN field {idx}"
            );
            f[idx] = f64::INFINITY;
            assert_eq!(
                parse_packet(&encode(f, false)),
                Err(PacketError::NonFinite),
                "infinite field {idx}"
            );
        }
    }

    #[test]
    fn rejects_implausible_magnitudes() {
        let mut f = fields(test_pose());
        f[0] = 1.0e7;
        assert_eq!(
            parse_packet(&encode(f, false)),
            Err(PacketError::Implausible)
        );
        let mut f = fields(test_pose());
        f[1] = 1.0e-30;
        assert_eq!(
            parse_packet(&encode(f, false)),
            Err(PacketError::Implausible)
        );
        let mut f = fields(test_pose());
        f[3] = 1.0e7;
        assert_eq!(
            parse_packet(&encode(f, false)),
            Err(PacketError::Implausible)
        );
    }

    #[test]
    fn state_tracks_freshness() {
        let mut st = TrackingState::new(100);
        assert_eq!(st.pose(), None);
        assert!(!st.is_fresh(0));
        assert!(st.rotation_plan(0).is_none());
        st.update(test_pose(), 1_000);
        assert_eq!(st.pose(), Some(test_pose()));
        assert_eq!(st.age_ns(1_050), Some(50));
        assert!(st.is_fresh(1_100), "age 100 ns is exactly at the limit");
        assert!(!st.is_fresh(1_101));
        assert_eq!(st.fresh_pose(1_101), None);
        assert_eq!(st.stats().accepted, 1);
    }

    #[test]
    fn late_timestamp_does_not_rewind_freshness() {
        let mut st = TrackingState::new(100);
        let mut late = test_pose();
        late.yaw_deg = 45.0;
        st.update(test_pose(), 1_000);
        st.update(late, 500);
        assert_eq!(st.pose(), Some(late), "latest arrival wins");
        assert_eq!(st.last_update_ns(), Some(1_000));
        assert!(st.is_fresh(1_050));
    }

    #[test]
    fn rejected_packet_does_not_replace_last_pose() {
        let mut rx = TrackingReceiver::bind("127.0.0.1:0", DEFAULT_STALE_AFTER_NS).unwrap();
        let addr = rx.local_addr().unwrap();
        let tx = UdpSocket::bind("127.0.0.1:0").unwrap();
        let a = test_pose();
        tx.send_to(&encode(fields(a), false), addr).unwrap();
        tx.send_to(&encode(fields(a), true), addr).unwrap();
        let report = drain(&mut rx, 1, 1);
        assert_eq!(report.accepted, 1, "{report:?}");
        assert_eq!(report.rejected, 1, "{report:?}");
        assert_eq!(rx.state().pose(), Some(a));
    }

    #[test]
    fn receiver_keeps_latest_packet_from_a_burst() {
        let mut rx = TrackingReceiver::bind("127.0.0.1:0", DEFAULT_STALE_AFTER_NS).unwrap();
        let addr = rx.local_addr().unwrap();
        let tx = UdpSocket::bind("127.0.0.1:0").unwrap();
        let a = test_pose();
        let mut b = test_pose();
        b.yaw_deg = 45.0;
        tx.send_to(&encode(fields(a), false), addr).unwrap();
        tx.send_to(&[0u8; 47], addr).unwrap();
        tx.send_to(&encode(fields(b), false), addr).unwrap();
        let report = drain(&mut rx, 2, 1);
        assert_eq!(report.accepted, 2, "{report:?}");
        assert_eq!(report.rejected, 1, "{report:?}");
        assert_eq!(rx.state().pose(), Some(b));
    }

    #[test]
    fn poll_without_data_is_bounded_and_non_blocking() {
        let mut rx = TrackingReceiver::bind("127.0.0.1:0", DEFAULT_STALE_AFTER_NS).unwrap();
        let report = rx.poll(0, 1_000_000);
        assert_eq!(report, PollReport::default());
    }

    #[test]
    fn rotation_plan_maps_pose_to_hoa_rotation() {
        let mut p = Pose::ZERO;
        p.yaw_deg = 90.0;
        let plan = RotationPlan::from_pose(p);
        let got = plan.rotation().apply(&eval_sh_order7(0.0, 0.0));
        let want = eval_sh_order7(PI / 2.0, 0.0);
        let err = got
            .iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(err < 1e-12, "plan rotation error {err:e}");
    }

    #[test]
    fn rotation_plan_is_none_when_stale() {
        let mut st = TrackingState::new(100);
        st.update(test_pose(), 0);
        assert!(st.rotation_plan(50).is_some());
        assert!(st.rotation_plan(101).is_none());
    }

    // -- tracking v2 -------------------------------------------------------

    fn pose_at(yaw: f64, pitch: f64, roll: f64) -> Pose {
        Pose {
            x_cm: 0.0,
            y_cm: 0.0,
            z_cm: 0.0,
            yaw_deg: yaw,
            pitch_deg: pitch,
            roll_deg: roll,
        }
    }

    const V2_DT_NS: u64 = 8_333_333; // 120 Hz

    /// Deterministic uniform noise in `[-a, a]`: the green and sabotage legs see
    /// the identical sequence.
    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn uniform(&mut self, a: f64) -> f64 {
            (self.next_unit() * 2.0 - 1.0) * a
        }
    }

    /// Feed `n` samples of `base + per-axis uniform noise` at 120 Hz and return
    /// the RMS of the filtered yaw/pitch/roll deviation from their means
    /// (degrees), discarding the first two seconds as filter warm-up.
    ///
    /// Two seconds, not one: the lowest shipped cutoff after confidence
    /// scaling is 0.8 Hz * 0.2 = 0.16 Hz (tau ~ 0.94 s), so a 1 s warm-up
    /// leaves the start-up transient in the low-confidence leg and inflates its
    /// measured RMS by ~40% (0.16 deg instead of the steady-state 0.11 deg).
    fn jitter_rms(noise_deg: f64, confidence: f64, seed: u64, n: usize) -> f64 {
        let cfg = TrackingFilterConfig {
            // The dark-jitter gate measures the 1-euro stage; the speed cap has
            // its own test, and ±3 deg at 120 Hz is faster than any human head.
            max_speed_dps: 1.0e6,
            ..TrackingFilterConfig::default()
        };
        let mut st = TrackingState::with_filter(DEFAULT_STALE_AFTER_NS, cfg);
        let mut rng = Lcg::new(seed);
        let base = pose_at(10.0, 5.0, -3.0);
        let mut yaw = Vec::with_capacity(n);
        let mut pitch = Vec::with_capacity(n);
        let mut roll = Vec::with_capacity(n);
        let mut t = 1_000_000_000u64;
        for i in 0..n {
            let pose = pose_at(
                base.yaw_deg + rng.uniform(noise_deg),
                base.pitch_deg + rng.uniform(noise_deg),
                base.roll_deg + rng.uniform(noise_deg),
            );
            st.update_sample(Sample::new(pose, confidence), t);
            t += V2_DT_NS;
            if i >= 240 {
                let f = st.filtered_pose().unwrap();
                yaw.push(f.yaw_deg);
                pitch.push(f.pitch_deg);
                roll.push(f.roll_deg);
            }
        }
        let mut sq = 0.0;
        for series in [&yaw, &pitch, &roll] {
            let mean = series.iter().sum::<f64>() / series.len() as f64;
            sq += series.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>();
        }
        (sq / (3 * yaw.len()) as f64).sqrt()
    }

    #[test]
    fn quaternion_round_trips_and_wraps_without_a_step() {
        for &(yaw, pitch, roll) in &[
            (179.0, 20.0, -10.0),
            (181.0, -20.0, 10.0),
            (-179.5, 0.0, 0.0),
            (35.0, 60.0, -45.0),
            (85.0, 95.0, 20.0),
        ] {
            let q = Quat::from_yaw_pitch_roll_deg(yaw, pitch, roll);
            let [y2, p2, r2] = q.to_yaw_pitch_roll_deg();
            let q2 = Quat::from_yaw_pitch_roll_deg(y2, p2, r2);
            let err = q.angle_to(q2).to_degrees();
            assert!(
                err < 1e-9,
                "round trip ({yaw},{pitch},{roll}) err {err:e} deg"
            );
        }
        let a = Quat::from_yaw_pitch_roll_deg(179.0, 0.0, 0.0);
        let b = Quat::from_yaw_pitch_roll_deg(181.0, 0.0, 0.0);
        let step = a.angle_to(b).to_degrees();
        assert!(
            (step - 2.0).abs() < 1e-6,
            "+179 -> -179 must be a 2 deg rotation, got {step}"
        );
    }

    #[test]
    fn slerp_is_the_canonical_geodesic_on_the_interior() {
        // A fixed-axis pair at 88 deg, where the old trig branch (the angle
        // divided by sin(theta0) inside the sine) deviated by up to 0.98 deg;
        // t = 0.21 was the measured worst case. The reference is the log/exp
        // geodesic, derived independently of the trig weights.
        // Components, not `angle_to`: the assertion is on the quaternion the
        // weights produce, independent of how an angle is later extracted.
        let max_diff = |a: Quat, b: Quat| {
            [a.w - b.w, a.x - b.x, a.y - b.y, a.z - b.z]
                .iter()
                .fold(0.0_f64, |m, d| m.max(d.abs()))
        };
        let q0 = Quat::from_yaw_pitch_roll_deg(35.0, 60.0, -45.0);
        let angle = 88.0_f64.to_radians();
        let axis = [0.3, 0.5, 0.812_403_840_463_596_1];
        let rel = Quat::exp([axis[0] * angle, axis[1] * angle, axis[2] * angle]);
        let q1 = q0.mul(rel);
        for &t in &[0.0, 0.1, 0.21, 0.25, 0.5, 0.75, 0.9, 1.0] {
            let got = q0.slerp(q1, t);
            let want = q0.mul(Quat::exp(rel.log().map(|c| c * t)));
            let err = max_diff(got, want);
            assert!(err < 1e-12, "t={t}: slerp is {err:e} off the geodesic");
        }
        // Readable pin: one third of a 120 deg yaw is 40 deg. (At 90 deg the
        // old branch was accidentally exact because sin(theta0) == 1.)
        let third = Quat::IDENTITY.slerp(Quat::from_yaw_pitch_roll_deg(120.0, 0.0, 0.0), 1.0 / 3.0);
        let want = Quat::from_yaw_pitch_roll_deg(40.0, 0.0, 0.0);
        let err = max_diff(third, want);
        assert!(err < 1e-12, "120 deg / 3 must be 40 deg, got {err:e} off");
    }

    #[test]
    fn filtered_yaw_sweeps_through_179_with_two_degree_steps() {
        let mut st = TrackingState::new(DEFAULT_STALE_AFTER_NS);
        let mut prev: Option<Quat> = None;
        let mut max_step = 0.0_f64;
        for i in 0..=20 {
            let yaw = 170.0 + i as f64;
            st.update(pose_at(yaw, 0.0, 0.0), 1_000_000_000 + i as u64 * V2_DT_NS);
            let q = st.filtered_pose().unwrap().quat();
            if let Some(p) = prev {
                max_step = max_step.max(p.angle_to(q).to_degrees());
            }
            prev = Some(q);
        }
        assert!(
            max_step <= 2.0,
            "filtered step {max_step} deg exceeds the 2 deg wraparound bound"
        );
        // The sweep must actually move (no frozen filter) and stay on the arc.
        let swept = prev
            .unwrap()
            .angle_to(Quat::from_yaw_pitch_roll_deg(170.0, 0.0, 0.0));
        assert!(swept.to_degrees() > 1.0, "sweep moved only {swept} rad");
    }

    #[test]
    fn dark_jitter_stays_below_the_015_degree_gate() {
        // 20 s of ±3 deg uniform noise per axis at 120 Hz with the 3-lux
        // confidence (0.2): the shipped 1-euro attenuates it to ~0.11 deg RMS.
        // Sabotage ABRAS_SABOTAGE_EURO_OFF=1 passes the raw samples through:
        // RMS 1.73 deg (the gate's red leg).
        let rms = jitter_rms(3.0, 0.2, 7, 2_400);
        assert!(
            rms < 0.15,
            "dark-jitter RMS {rms:.4} deg exceeds the 0.15 deg gate"
        );
        assert!(rms > 0.0, "filter did not run");
    }

    #[test]
    fn low_confidence_tightens_the_cutoff() {
        // Both legs see the identical raw sequence; only confidence differs.
        // Steady-state first-order scaling is sqrt(0.2) ~ 0.45 (0.46 measured);
        // 0.6 leaves headroom for the residual derivative term beta * speed.
        let high = jitter_rms(3.0, 1.0, 11, 1_200);
        let low = jitter_rms(3.0, 0.2, 11, 1_200);
        assert!(
            low < 0.6 * high,
            "confidence 0.2 RMS {low:.4} is not tighter than confidence 1.0 RMS {high:.4}"
        );
        // Under ABRAS_SABOTAGE_EURO_OFF both legs report the raw jitter and the
        // ratio is 1.0, so this assertion is the low-confidence sabotage leg.
    }

    #[test]
    fn last_confidence_is_none_before_the_first_sample() {
        let mut filter = PoseFilter::new(TrackingFilterConfig::default());
        assert_eq!(filter.last_confidence(), None);
        assert_eq!(
            filter.update(Sample::new(pose_at(0.0, 0.0, 0.0), 0.4), 1_000),
            FilterOutcome::Accepted
        );
        assert_eq!(filter.last_confidence(), Some(0.4));
        filter.update(Sample::new(pose_at(0.0, 0.0, 0.0), 0.9), 2_000_000_000);
        assert_eq!(filter.last_confidence(), Some(0.9));
    }

    #[test]
    fn a_single_flyaway_frame_is_dropped() {
        let mut st = TrackingState::new(DEFAULT_STALE_AFTER_NS);
        let mut t = 1_000_000_000u64;
        for i in 0..10 {
            st.update(pose_at(i as f64 * 0.5, 0.0, 0.0), t);
            t += V2_DT_NS;
        }
        let before = st.filtered_pose().unwrap();
        st.update(pose_at(80.0, 0.0, 0.0), t);
        t += V2_DT_NS;
        let stats = st.stats();
        assert_eq!(
            stats.speed_rejected, 1,
            "the 80 deg flyaway must be gated: {stats:?}"
        );
        st.update(pose_at(5.0, 0.0, 0.0), t);
        let after = st.filtered_pose().unwrap();
        let step = before.quat().angle_to(after.quat()).to_degrees();
        assert!(
            step < 1.5,
            "the flyaway moved the filtered pose by {step} deg"
        );
        // Sabotage ABRAS_SABOTAGE_MEDIAN_GATE_OFF=1 accepts the flyaway: the
        // filtered pose jumps by ~19 deg and this assertion is red.
    }

    /// One poll drains every pending datagram with that poll's `now_ns`, so a
    /// burst's packets after the first share a timestamp: no time has elapsed
    /// between them. The speed cap is `max_speed_dps * dt`, so a zero-length
    /// step gets a ~5e-7 deg cap and every moving packet of the burst would be
    /// classified as a speed outlier.
    /// `ABRAS_SABOTAGE_BURST_GATE=1` restores the pre-fix zero-step gating: the
    /// fourth packet is counted `speed_rejected` and this test reds.
    #[test]
    fn packets_sharing_a_poll_timestamp_are_not_speed_outliers() {
        let mut st = TrackingState::new(DEFAULT_STALE_AFTER_NS);
        let t0 = 1_000_000_000u64;
        st.update(pose_at(0.0, 0.0, 0.0), t0);
        st.update(pose_at(1.0, 0.0, 0.0), t0 + V2_DT_NS);
        let burst = t0 + 2 * V2_DT_NS;
        // Two datagrams delivered by one poll: identical timestamps.
        st.update(pose_at(2.0, 0.0, 0.0), burst);
        st.update(pose_at(3.0, 0.0, 0.0), burst);
        let stats = st.stats();
        assert_eq!(stats.accepted, 4, "{stats:?}");
        assert_eq!(
            stats.speed_rejected, 0,
            "a same-instant burst packet tripped the speed gate: {stats:?}"
        );
        assert_eq!(
            st.pose().unwrap().yaw_deg,
            3.0,
            "the latest packet of the burst must win"
        );
        assert_eq!(st.last_update_ns(), Some(burst));
    }

    #[test]
    fn a_200ms_dropout_holds_the_pose_without_a_jump() {
        let mut st = TrackingState::new(DEFAULT_STALE_AFTER_NS);
        let mut t = 1_000_000_000u64;
        for i in 0..30 {
            st.update(pose_at(i as f64, 0.0, 0.0), t);
            t += V2_DT_NS;
        }
        let last = t - V2_DT_NS;
        let active = st.staged_pose(last).unwrap();
        assert_eq!(active.stage, StaleStage::Active);
        let dropped = st.staged_pose(last + 200_000_000).unwrap();
        assert_eq!(
            dropped.stage,
            StaleStage::Active,
            "200 ms is inside the 350 ms Active window"
        );
        let jump = active
            .pose
            .quat()
            .angle_to(dropped.pose.quat())
            .to_degrees();
        assert!(jump == 0.0, "200 ms dropout jumped {jump} deg");
        let hold = st.staged_pose(last + 500_000_000).unwrap();
        assert_eq!(hold.stage, StaleStage::Hold);
        let jump = active.pose.quat().angle_to(hold.pose.quat()).to_degrees();
        assert!(jump == 0.0, "Active -> Hold jumped {jump} deg");
    }

    #[test]
    fn a_3s_dropout_decays_to_zero_monotonically() {
        let mut st = TrackingState::new(DEFAULT_STALE_AFTER_NS);
        let t0 = 1_000_000_000u64;
        for i in 0..10 {
            st.update(pose_at(30.0, 0.0, 0.0), t0 + i * V2_DT_NS);
        }
        let last = t0 + 9 * V2_DT_NS;
        let held = st.staged_pose(last).unwrap();
        assert_eq!(held.stage, StaleStage::Active);
        let held_angle = held.pose.quat().angle_to(Quat::IDENTITY).to_degrees();
        assert!((held_angle - 30.0).abs() < 1e-6, "held {held_angle} deg");

        let mut prev = held.pose;
        let mut prev_angle = held_angle;
        let mut saw_decay = false;
        for step in 1..=35u64 {
            let now = last + step * 100_000_000;
            // The old hard-stale consumer behaviour is "no pose -> neutral".
            let staged = st.staged_pose(now).unwrap_or(StagedPose {
                pose: Pose::ZERO,
                stage: StaleStage::Decay,
            });
            let jump = prev.quat().angle_to(staged.pose.quat()).to_degrees();
            assert!(
                jump < 30.0,
                "dropout step at +{} ms jumped {jump} deg (stage {:?})",
                step * 100,
                staged.stage
            );
            let angle = staged.pose.quat().angle_to(Quat::IDENTITY).to_degrees();
            if staged.stage == StaleStage::Decay {
                saw_decay = true;
                // SLERP to zero: the angle must never grow.
                assert!(
                    angle <= prev_angle + 1e-9,
                    "decay grew from {prev_angle} to {angle} deg"
                );
                assert!(
                    (prev_angle - angle) < 10.0,
                    "decay step {} -> {} deg is not smooth",
                    prev_angle,
                    angle
                );
            }
            prev = staged.pose;
            prev_angle = angle;
        }
        assert!(saw_decay, "3 s dropout never reached the Decay stage");
        assert!(
            prev_angle < 1e-6,
            "decay ended at {prev_angle} deg instead of zero"
        );
        assert!(
            st.staged_pose(last + 3_600_000_000).is_none(),
            "staging must end after Hold + Decay"
        );
        // Sabotage ABRAS_SABOTAGE_HARD_STALE=1 returns None after 100 ms; the
        // None -> Pose::ZERO fallback then shows a 30 deg jump at +200 ms.
    }

    #[test]
    fn active_prediction_advances_the_pose_along_the_motion() {
        let mut st = TrackingState::new(DEFAULT_STALE_AFTER_NS);
        let mut t = 1_000_000_000u64;
        for i in 0..=120 {
            st.update(pose_at(i as f64, 0.0, 0.0), t);
            t += V2_DT_NS;
        }
        let last = t - V2_DT_NS;
        let filtered = st.filtered_pose().unwrap();
        let staged = st.staged_pose(last).unwrap();
        assert_eq!(staged.stage, StaleStage::Active);
        let advance = filtered.quat().angle_to(staged.pose.quat()).to_degrees();
        // h = 10 ms at 120 deg/s = 1.2 deg (d_hat converged after 1 s).
        assert!(
            (0.8..=1.6).contains(&advance),
            "prediction advance {advance} deg, expected ~1.2"
        );
        assert!(
            staged.pose.yaw_deg > filtered.yaw_deg,
            "prediction must lead the filtered pose along +yaw"
        );
        // Sabotage ABRAS_SABOTAGE_PREDICT_OFF=1: advance 0 deg, red.
    }

    #[test]
    fn recenter_zeroes_the_staged_rotation_and_keeps_the_raw_pose() {
        let mut st = TrackingState::new(DEFAULT_STALE_AFTER_NS);
        let mut t = 1_000_000_000u64;
        for _ in 0..5 {
            st.update(pose_at(40.0, 0.0, 0.0), t);
            t += V2_DT_NS;
        }
        let last = t - V2_DT_NS;
        let before = st.staged_pose(last).unwrap();
        assert!((before.pose.yaw_deg - 40.0).abs() < 1e-6, "{before:?}");
        st.recenter();
        let after = st.staged_pose(last).unwrap();
        assert!(
            after.pose.quat().angle_to(Quat::IDENTITY).to_degrees() < 1e-6,
            "recenter left {} deg",
            after.pose.yaw_deg
        );
        assert_eq!(st.pose().unwrap().yaw_deg, 40.0, "raw pose must not move");
        let want = Quat::from_yaw_pitch_roll_deg(40.0, 0.0, 0.0);
        assert!(st.reference().angle_to(want).to_degrees() < 1e-6);
        // Sabotage ABRAS_SABOTAGE_RECENTER_OFF=1: the staged yaw stays 40 deg.
    }

    #[test]
    fn filter_config_validates_and_the_defaults_match_the_spec() {
        let cfg = TrackingFilterConfig::default();
        assert_eq!(cfg.min_cutoff_hz, 0.8);
        assert_eq!(cfg.beta, 0.04);
        assert_eq!(cfg.d_cutoff_hz, 1.0);
        assert_eq!(cfg.max_speed_dps, 500.0);
        assert_eq!(cfg.active_ns, 350_000_000);
        assert_eq!(cfg.hold_ns, 2_000_000_000);
        assert_eq!(cfg.decay_ns, 1_500_000_000);
        assert_eq!(cfg.predict_horizon_s, 0.010);
        assert!(cfg.validate().is_ok());
        assert!(
            TrackingFilterConfig {
                min_cutoff_hz: 0.0,
                ..cfg
            }
            .validate()
            .is_err()
        );
        assert!(
            TrackingFilterConfig {
                predict_horizon_s: 0.02,
                ..cfg
            }
            .validate()
            .is_err()
        );
        assert!(
            TrackingFilterConfig { decay_ns: 0, ..cfg }
                .validate()
                .is_err()
        );

        // Even an unvalidated horizon is clamped to MAX_PREDICT_HORIZON_S:
        // 15 ms at 120 deg/s advances at most 1.8 deg, never 120 deg.
        let mut st = TrackingState::with_filter(
            DEFAULT_STALE_AFTER_NS,
            TrackingFilterConfig {
                predict_horizon_s: 1.0,
                ..cfg
            },
        );
        let mut t = 1_000_000_000u64;
        for i in 0..=120 {
            st.update(pose_at(i as f64, 0.0, 0.0), t);
            t += V2_DT_NS;
        }
        let last = t - V2_DT_NS;
        let filtered = st.filtered_pose().unwrap();
        let staged = st.staged_pose(last).unwrap();
        let advance = filtered.quat().angle_to(staged.pose.quat()).to_degrees();
        assert!(
            advance <= 1.8 + 1e-6,
            "unclamped prediction advanced {advance} deg"
        );
    }

    /// The filter/staging/recenter hot path must not re-read the environment:
    /// the eight sabotage switches are read once per process. The filter's own
    /// contract is "zero-allocation", and `std::env::var` allocates whenever a
    /// switch is set, so a per-call read makes sabotage runs measure a
    /// different path than production.
    /// `ABRAS_SABOTAGE_TRACKING_UNCACHED=1` restores the per-call reads and
    /// reds this test.
    #[test]
    fn sabotage_flags_are_read_once_per_process() {
        // Warm the per-process cache before counting.
        let _ = tracking_sabotage();
        SABOTAGE_ENV_READS.store(0, std::sync::atomic::Ordering::Relaxed);
        let mut filter = PoseFilter::new(TrackingFilterConfig::default());
        let mut t = 1_000_000_000u64;
        for i in 0..1_000 {
            filter.update(Sample::legacy(pose_at(i as f64 * 0.1, 0.0, 0.0)), t);
            let _ = filter.staged(t);
            t += V2_DT_NS;
        }
        filter.recenter();
        assert_eq!(
            SABOTAGE_ENV_READS.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "the hot path re-read the environment; the sabotage switches must be \
             cached per process (ABRAS_SABOTAGE_TRACKING_UNCACHED=1 restores the \
             per-call reads)"
        );
    }

    #[test]
    fn tracking_address_schemes_parse_and_tcp_binds_a_listener() {
        assert_eq!(
            parse_tracking_addr("127.0.0.1:4242").unwrap(),
            (TrackingTransport::Udp, "127.0.0.1:4242")
        );
        assert_eq!(
            parse_tracking_addr("udp://127.0.0.1:4242").unwrap(),
            (TrackingTransport::Udp, "127.0.0.1:4242")
        );
        assert_eq!(
            parse_tracking_addr("tcp://127.0.0.1:5555").unwrap(),
            (TrackingTransport::Tcp, "127.0.0.1:5555")
        );
        assert!(parse_tracking_addr("http://127.0.0.1:1").is_err());
        assert!(TrackingReceiver::bind("tcp://not-an-address", 100).is_err());
        let err = TrackingReceiver::bind("http://127.0.0.1:1", 100)
            .err()
            .expect("an unknown scheme must be refused");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

        // An ephemeral listener: bind succeeds, reports the port the OS chose,
        // and starts disconnected until a client connects.
        let mut rx = TrackingReceiver::bind("tcp://127.0.0.1:0", 100).unwrap();
        assert_eq!(rx.transport(), TrackingTransport::Tcp);
        assert_ne!(rx.local_addr().unwrap().port(), 0);
        assert!(!rx.is_connected());
        let report = rx.poll(0, 8);
        assert_eq!(report.accepted, 0, "{report:?}");
        assert_eq!(report.rejected, 0, "{report:?}");
        assert_eq!(report.io_error, None, "{report:?}");
    }

    /// A client modeled on the Android `TcpTransport`: bounded connect,
    /// `TCP_NODELAY`, then poll until the listener accepts it. Bounded so a
    /// regression cannot hang the test binary.
    fn connect_tcp_client(rx: &mut TrackingReceiver) -> TcpStream {
        let addr = rx.local_addr().expect("listener addr");
        let tx = TcpStream::connect_timeout(&addr, Duration::from_secs(1)).expect("client connect");
        tx.set_nodelay(true).expect("nodelay");
        let deadline = Instant::now() + Duration::from_secs(2);
        while !rx.is_connected() {
            assert!(
                Instant::now() < deadline,
                "the listener never accepted the client"
            );
            let _ = rx.poll(1_000, 8);
            std::thread::sleep(Duration::from_millis(1));
        }
        tx
    }

    fn tcp_receiver_pair() -> (TrackingReceiver, TcpStream) {
        let mut rx = TrackingReceiver::bind("tcp://127.0.0.1:0", DEFAULT_STALE_AFTER_NS).unwrap();
        let tx = connect_tcp_client(&mut rx);
        assert_eq!(rx.transport(), TrackingTransport::Tcp);
        (rx, tx)
    }

    #[test]
    fn tcp_receiver_reads_both_frame_versions() {
        let (mut rx, mut tx) = tcp_receiver_pair();
        let a = test_pose();
        let mut v1 = [0u8; 1 + OPENTRACK_PACKET_BYTES];
        v1[0] = TRACKING_FRAME_V1;
        v1[1..].copy_from_slice(&encode(fields(a), false));
        tx.write_all(&v1).unwrap();
        let report = drain(&mut rx, 1, 0);
        assert_eq!(report.accepted, 1, "{report:?}");
        assert_eq!(rx.state().pose(), Some(a));
        assert_eq!(rx.state().stats().accepted, 1);

        let mut b = test_pose();
        b.yaw_deg = -77.5;
        let sample = Sample::new(b, 0.35);
        let mut v2 = [0u8; 1 + OPENTRACK_PACKET_V2_BYTES];
        v2[0] = TRACKING_FRAME_V2;
        v2[1..].copy_from_slice(&encode_sample(sample));
        tx.write_all(&v2).unwrap();
        let report = drain(&mut rx, 1, 0);
        assert_eq!(report.accepted, 1, "{report:?}");
        assert_eq!(rx.state().pose(), Some(b));
        let stats = rx.state().stats();
        assert_eq!(stats.accepted, 2, "{stats:?}");
        assert_eq!(stats.low_confidence, 1, "{stats:?}");
    }

    #[test]
    fn tcp_receiver_keeps_a_partial_frame_across_polls() {
        let (mut rx, mut tx) = tcp_receiver_pair();
        let p = test_pose();
        let mut frame = [0u8; 1 + OPENTRACK_PACKET_V2_BYTES];
        frame[0] = TRACKING_FRAME_V2;
        frame[1..].copy_from_slice(&encode_sample(Sample::new(p, 1.0)));
        tx.write_all(&frame[..20]).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        let report = rx.poll(1_000, 8);
        assert_eq!(
            report.accepted, 0,
            "a partial frame must not parse: {report:?}"
        );
        assert_eq!(report.rejected, 0, "{report:?}");
        assert_eq!(rx.state().pose(), None);
        tx.write_all(&frame[20..]).unwrap();
        let report = drain(&mut rx, 1, 0);
        assert_eq!(report.accepted, 1, "{report:?}");
        assert_eq!(rx.state().pose(), Some(p));
    }

    #[test]
    fn tcp_receiver_rejects_an_unknown_frame_version() {
        let (mut rx, mut tx) = tcp_receiver_pair();
        tx.write_all(&[0x03u8; 10]).unwrap();
        let report = drain(&mut rx, 0, 1);
        assert_eq!(report.rejected, 1, "{report:?}");
        assert_eq!(report.accepted, 0, "{report:?}");
        // The stream resynchronizes on the next valid frame.
        let p = test_pose();
        let mut v1 = [0u8; 1 + OPENTRACK_PACKET_BYTES];
        v1[0] = TRACKING_FRAME_V1;
        v1[1..].copy_from_slice(&encode(fields(p), false));
        tx.write_all(&v1).unwrap();
        let report = drain(&mut rx, 1, 0);
        assert_eq!(report.accepted, 1, "{report:?}");
        assert_eq!(rx.state().pose(), Some(p));
    }

    #[test]
    fn tcp_listener_reports_a_bind_conflict_with_the_address() {
        let held = TrackingReceiver::bind("tcp://127.0.0.1:0", 100).unwrap();
        let addr = held.local_addr().unwrap();
        let err = TrackingReceiver::bind(&format!("tcp://{addr}"), 100)
            .err()
            .expect("the occupied port must be refused");
        assert_eq!(err.kind(), io::ErrorKind::AddrInUse);
        assert!(
            err.to_string().contains(&addr.to_string()),
            "bind error must name the address: {err}"
        );
    }

    /// A failed `set_nonblocking` on an accepted client must refuse the stream
    /// (a blocking `read` would stall the tracking thread) and report the
    /// error; a failed `TCP_NODELAY` keeps the stream but reports it. The old
    /// code ignored both with `let _ =`.
    ///
    /// `ABRAS_SABOTAGE_TCP_CLIENT_SETUP_IGNORE=1` restores the old ignore and
    /// reds this test.
    #[test]
    fn accepted_client_setup_failures_are_classified_not_ignored() {
        let nonblocking_err = io::Error::from(io::ErrorKind::WouldBlock);
        let nodelay_err = io::Error::from(io::ErrorKind::PermissionDenied);
        assert_eq!(
            classify_client_setup(Err(nonblocking_err), Ok(())),
            ClientSetup::Blocking(io::ErrorKind::WouldBlock),
            "a client that cannot be made non-blocking must be refused"
        );
        assert_eq!(
            classify_client_setup(Ok(()), Err(nodelay_err)),
            ClientSetup::NodelayFailed(io::ErrorKind::PermissionDenied),
            "a TCP_NODELAY failure must be reported but the client kept"
        );
        assert_eq!(classify_client_setup(Ok(()), Ok(())), ClientSetup::Ready);
    }

    /// A kept client whose `TCP_NODELAY` failed must be installed and the
    /// warning must reach the poll report and the I/O-error counter; a client
    /// that cannot be made non-blocking must be refused. The OS cannot be made
    /// to fail either call on demand, so the classified setup is fed to the
    /// same two functions `accept_tcp` uses.
    ///
    /// `ABRAS_SABOTAGE_E17_TCP_NODELAY_UNREPORTED=1` restores the pre-E17
    /// wiring that dropped the warning and reds this test.
    #[test]
    fn accepted_nodelay_failure_is_installed_and_reported() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client_a = std::net::TcpStream::connect(addr).unwrap();
        let (peer_a, _) = listener.accept().unwrap();
        let client_b = std::net::TcpStream::connect(addr).unwrap();
        let _ = listener.accept().unwrap();

        // A kept client's nodelay failure installs the stream and carries the
        // warning.
        let mut slot = None;
        let outcome = apply_client_setup(
            &mut slot,
            ClientSetup::NodelayFailed(io::ErrorKind::PermissionDenied),
            peer_a,
        );
        assert!(
            matches!(
                outcome,
                AcceptOutcome::Accepted(Some(io::ErrorKind::PermissionDenied))
            ),
            "a kept client's TCP_NODELAY failure must carry its warning"
        );
        assert!(
            slot.is_some(),
            "the client must be installed despite the nodelay failure"
        );

        // A client that cannot be made non-blocking is refused, not installed.
        let mut refused = None;
        let outcome = apply_client_setup(
            &mut refused,
            ClientSetup::Blocking(io::ErrorKind::WouldBlock),
            client_a,
        );
        assert!(
            matches!(outcome, AcceptOutcome::Failed(err) if err.kind() == io::ErrorKind::WouldBlock)
        );
        assert!(refused.is_none(), "a blocking client must not be installed");

        // The full wiring: the warning resets the frame stream, counts an I/O
        // error and lands in the poll report.
        let mut rx = TrackingReceiver::bind("tcp://127.0.0.1:0", DEFAULT_STALE_AFTER_NS).unwrap();
        rx.frame_len = 9;
        let before = rx.state().stats().io_errors;
        let mut installed = None;
        let outcome = apply_client_setup(
            &mut installed,
            ClientSetup::NodelayFailed(io::ErrorKind::PermissionDenied),
            client_b,
        );
        let mut report = PollReport::default();
        rx.record_accept_outcome(outcome, &mut report);
        assert_eq!(
            report.io_error,
            Some(io::ErrorKind::PermissionDenied),
            "the kept client's nodelay failure must be reported"
        );
        assert_eq!(
            rx.frame_len, 0,
            "a fresh connection resets the frame stream"
        );
        assert_eq!(
            rx.state().stats().io_errors,
            before + 1,
            "the nodelay warning is an I/O error event"
        );
    }

    #[test]
    fn tcp_receiver_accepts_a_replacement_connection() {
        let (mut rx, tx) = tcp_receiver_pair();
        drop(tx);

        // Observe the peer close; the listener keeps running.
        let deadline = Instant::now() + Duration::from_secs(2);
        while rx.is_connected() {
            assert!(Instant::now() < deadline, "receiver never saw the close");
            let _ = rx.poll(1_000, 8);
            std::thread::sleep(Duration::from_millis(1));
        }

        // A restarted phone reconnects; the next poll accepts it and the new
        // stream decodes from its first byte (no stale frame state).
        let mut tx2 = connect_tcp_client(&mut rx);
        let p = test_pose();
        let mut v1 = [0u8; 1 + OPENTRACK_PACKET_BYTES];
        v1[0] = TRACKING_FRAME_V1;
        v1[1..].copy_from_slice(&encode(fields(p), false));
        tx2.write_all(&v1).unwrap();
        let report = drain(&mut rx, 1, 0);
        assert_eq!(report.accepted, 1, "{report:?}");
        assert_eq!(rx.state().pose(), Some(p));
    }

    #[test]
    fn v2_packets_are_size_disambiguated_and_confidence_validated() {
        let p = test_pose();
        assert_eq!(
            parse_sample(&encode(fields(p), false)).unwrap(),
            Sample::legacy(p)
        );
        let sample = Sample::new(p, 0.25);
        let bytes = encode_sample(sample);
        assert_eq!(bytes.len(), OPENTRACK_PACKET_V2_BYTES);
        assert_eq!(parse_sample(&bytes).unwrap(), sample);
        for len in [0usize, 47, 49, 55, 57, 64] {
            assert_eq!(
                parse_sample(&vec![0u8; len]),
                Err(PacketError::WrongLength { len }),
                "length {len} must be rejected"
            );
        }
        let mut far = bytes;
        far[OPENTRACK_PACKET_BYTES..].copy_from_slice(&1.5f64.to_le_bytes());
        assert_eq!(parse_sample(&far), Err(PacketError::Implausible));
        far[OPENTRACK_PACKET_BYTES..].copy_from_slice(&f64::NAN.to_le_bytes());
        assert_eq!(parse_sample(&far), Err(PacketError::NonFinite));
    }
}
