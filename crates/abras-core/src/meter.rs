//! Peak meters with a fixed level-to-parameter curve, so a level read here is
//! comparable across sessions and screenshots. The meter *curve* (instant
//! attack, `exp(-n / (0.30 * sr))` release) is kept identical, because that is
//! what makes logged levels comparable run to run.
//!
//! ```c
//! decay_for(n)   = exp(-n / (0.30 * sample_rate))     /* 0.30 s peak-hold release */
//! hold_level(p)  = peak > prev*decay ? peak : prev*decay  /* instant attack */
//! level_to_param = (clamp(20*log10(v), -60, 0) + 60) / 60
//! ```
//!
//! Meters are the ten the DSP exposes: eight inputs mapped to the slot
//! table `{0,1,2,3,4,5,9,10}` plus the two outputs. Single writer (the audio
//! thread), many readers (GUI), so each meter is one `AtomicU32` holding `f32`
//! bits — no lock, and a torn read is impossible.
//!
//! A renderer that addresses the six above-horizon slots additionally meters
//! every one of the 18 planar slots ([`Meters::slot_peak`]). That array is
//! display-only and additive: the ten plugin meters keep their indices,
//! values and release exactly, so a 12-slot render's card is unchanged.

use crate::dsp::{Real, SLOTS};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering as AtomicOrd};

/// `true` only for an explicit `1`/`true`. `0`, empty or any other value keeps the
/// shipped path, so an all-zero sabotage matrix cannot perturb a meter reading.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// One `ABRAS_SABOTAGE_*` leg: a cached read under `cfg(test)` and a stub that
/// returns `false` in every production build, so a stray environment variable
/// cannot change a render's metering or telemetry.
macro_rules! sabotage_leg {
    ($(#[$doc:meta])* $name:ident, $env:literal) => {
        $(#[$doc])* #[cfg(test)] #[inline]
        fn $name() -> bool {
            static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FLAG.get_or_init(|| {
                sabotage_flag_enabled(std::env::var($env).ok().as_deref())
            })
        }
        $(#[$doc])* #[cfg(not(test))] #[inline]
        fn $name() -> bool { false }
    };
}

sabotage_leg!(
    /// `ABRAS_SABOTAGE_METER_DECAY_TAU=1`: use a 0.5 s release constant, so
    /// `decay_matches_the_vst_formula` reds.
    meter_decay_tau_sabotage,
    "ABRAS_SABOTAGE_METER_DECAY_TAU"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_PPM_STEP_FALL=1`: step the bar to its input with no PPM
    /// fall, so `ppm_type_ii_falls_24_db_in_2_8_seconds_at_any_update_rate` reds.
    ppm_step_fall_sabotage,
    "ABRAS_SABOTAGE_PPM_STEP_FALL"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_PPM_HOLD_OFF=1`: drop the independent peak hold, so
    /// `ppm_peak_hold_holds_then_falls_and_never_dips_below_the_bar` reds.
    ppm_hold_off_sabotage,
    "ABRAS_SABOTAGE_PPM_HOLD_OFF"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_PPM_INTEGRATE_ATTACK=1`: charge the bar only to 12 dB
    /// below the input instead of to the input — a stand-in for the Type II
    /// integrating attack this follower deliberately does not have — so
    /// `ppm_attack_is_instant_and_the_type_ii_integration_divergence_is_bounded`
    /// reds at every burst duration.
    ppm_integrate_attack_sabotage,
    "ABRAS_SABOTAGE_PPM_INTEGRATE_ATTACK"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_METER_PARAM_FLOOR=1`: compute the parameter straight from
    /// `log10`, so `param_scale_matches_plugin` reds at the -60 dBFS floor.
    meter_param_floor_sabotage,
    "ABRAS_SABOTAGE_METER_PARAM_FLOOR"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_METER_CORR_SIGN=1`: flip the live correlation sign, so
    /// `live_phase_correlation_tracks_in_phase_and_inverted_stereo` reds.
    meter_corr_sign_sabotage,
    "ABRAS_SABOTAGE_METER_CORR_SIGN"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_METER_PEAK_CAST=1`: cast a peak instead of clamping it,
    /// so `non_finite_samples_are_skipped` reds (an f64 beyond `f32::MAX`
    /// becomes `+inf` instead of `f32::MAX`).
    meter_peak_cast_sabotage,
    "ABRAS_SABOTAGE_METER_PEAK_CAST"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_DISPLAY_MAX_FOLLOW=1`: let the max-reduction readout
    /// follow the current frame instead of latching, so
    /// `limiter_display_latches_the_peak_of_the_window_not_the_last_block`
    /// reds (a silence frame erases the 9 dB latch).
    display_max_follow_sabotage,
    "ABRAS_SABOTAGE_DISPLAY_MAX_FOLLOW"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_DISPLAY_CLAMP_0DB=1`: clamp the display dB reading at
    /// 0 dBFS, so `limiter_display_shows_inputs_above_zero_dbfs` reds.
    display_clamp_0db_sabotage,
    "ABRAS_SABOTAGE_DISPLAY_CLAMP_0DB"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_METER_PPM_TYPE_IGNORE=1`: ignore the selected PPM type
    /// and always fall at the Type II rate, so
    /// `ppm_type_selects_the_fall_rate` reds.
    meter_ppm_type_ignore_sabotage,
    "ABRAS_SABOTAGE_METER_PPM_TYPE_IGNORE"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_METER_HOLD_IGNORE=1`: ignore the selected hold and always
    /// use the 1.5 s window, so `meter_hold_selects_timed_or_infinite` reds.
    meter_hold_ignore_sabotage,
    "ABRAS_SABOTAGE_METER_HOLD_IGNORE"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_METER_SCALE_IGNORE=1`: ignore the selected scale and
    /// always use the wide -60..+6 dB window, so
    /// `meter_scale_selects_the_bar_floor` reds.
    meter_scale_ignore_sabotage,
    "ABRAS_SABOTAGE_METER_SCALE_IGNORE"
);

/// Peak-hold release time constant, seconds. Matches `METER_FALL_S`.
pub const METER_FALL_S: f64 = 0.30;

/// Input meters: VST channel -> DSP slot, matching the plugin's `g_slot`.
pub const IN_SLOTS: [usize; 8] = [0, 1, 2, 3, 4, 5, 9, 10];

pub const IN_CHANNELS: usize = 8;
pub const OUT_CHANNELS: usize = 2;
pub const TOTAL: usize = IN_CHANNELS + OUT_CHANNELS;

pub const IN_LABELS: [&str; IN_CHANNELS] = [
    "In1 FL", "In2 FR", "In3 FC", "In4 LFE", "In5 BL", "In6 BR", "In7 SL", "In8 SR",
];
pub const OUT_LABELS: [&str; OUT_CHANNELS] = ["OutL", "OutR"];

/// Live meter state, shared between the audio/callback thread and the UI.
#[derive(Debug, Default)]
pub struct Meters {
    values: [AtomicU32; TOTAL],
    /// Peaks for every renderer slot (heights included), indexed by DSP slot.
    /// Display-only: the plugin's ten above are the compatibility contract.
    slots: [AtomicU32; SLOTS],
    /// `f32` sample rate and last block size, packed as bits, for [`Self::decay`].
    rate_bits: AtomicU32,
    block: AtomicU64,
    frames: AtomicU64,
    /// Smoothed L/R output phase correlation (`-1.0 ..= +1.0`), packed as `f32` bits.
    corr_bits: AtomicU32,
    /// Limiter telemetry written by the render thread and consumed by the display.
    limiter: LimiterMeters,
}

impl Meters {
    pub fn new() -> Self {
        Self {
            values: std::array::from_fn(|_| AtomicU32::new(0)),
            slots: std::array::from_fn(|_| AtomicU32::new(0)),
            rate_bits: AtomicU32::new(0),
            block: AtomicU64::new(0),
            frames: AtomicU64::new(0),
            corr_bits: AtomicU32::new(0.0f32.to_bits()),
            limiter: LimiterMeters::default(),
        }
    }

    /// Tell the meters the working rate and the block size they are fed, which
    /// is what sets the decay per call.
    pub fn set_format(&self, sample_rate: f32, block: usize) {
        self.rate_bits
            .store(sample_rate.to_bits(), AtomicOrd::Relaxed);
        self.block.store(block as u64, AtomicOrd::Relaxed);
    }

    fn decay(&self) -> f32 {
        let sr = f32::from_bits(self.rate_bits.load(AtomicOrd::Relaxed));
        let sr = if sr > 0.0 { sr as f64 } else { 48000.0 };
        let n = self.block.load(AtomicOrd::Relaxed).max(1) as f64;
        let tau = if meter_decay_tau_sabotage() {
            0.5
        } else {
            METER_FALL_S
        };
        (-(n / (tau * sr))).exp() as f32
    }

    fn hold(&self, index: usize, peak: f32) {
        Self::hold_cell(&self.values[index], self.decay(), peak);
    }

    fn hold_slot(&self, slot: usize, peak: f32) {
        Self::hold_cell(&self.slots[slot], self.decay(), peak);
    }

    fn hold_cell(cell: &AtomicU32, decay: f32, peak: f32) {
        let prev = f32::from_bits(cell.load(AtomicOrd::Relaxed));
        // A non-finite previous value is decayed to silence rather than multiplied: inf ×
        // 0.99 is inf, so one bad sample used to latch the bar at full scale for the rest
        // of the session, and only reset() would free it.
        let fall = if prev.is_finite() { prev * decay } else { 0.0 };
        // `peak_of` already skips non-finite samples, so a non-finite value here
        // is a direct caller's error, not a level. Treat it the same way: ignore
        // it and let the hold decay, instead of latching full scale.
        let peak = if peak.is_finite() {
            peak
        } else if meter_nonfinite_max_sabotage() {
            f32::MAX
        } else {
            0.0
        };
        let v = if peak > fall { peak } else { fall };
        cell.store(v.to_bits(), AtomicOrd::Relaxed);
    }

    /// Peak of one buffer, in the `f32` domain exactly as the plugin measured it
    /// (`(float)fabs((double)x[i])`).
    fn peak_of<T: Real>(buf: &[T], n: usize) -> f32 {
        let mut peak = 0.0f32;
        for &x in buf.iter().take(n) {
            // Clamped, not cast. The plugin this reproduces stored the peak in a float too,
            // but its samples came from a float buffer, so it could not meet an f64 above
            // f32::MAX; a bare `as f32` of one yields +inf, which [`Self::hold`] would then
            // latch. A non-finite sample is skipped, not clamped: `f64::min` returns the
            // other operand when one is NaN, so clamping turned a NaN into f32::MAX.
            let a = x.to_f64().abs();
            if !a.is_finite() {
                continue;
            }
            let v = if meter_peak_cast_sabotage() {
                a as f32
            } else {
                a.min(f64::from(f32::MAX)) as f32
            };
            if v > peak {
                peak = v;
            }
        }
        peak
    }

    /// Feed one processed block: `planar` is indexed by DSP slot, `n` frames.
    pub fn observe_block<T: Real>(
        &self,
        planar: &[Option<&[T]>; crate::dsp::SLOTS],
        l: &[T],
        r: &[T],
        n: usize,
    ) {
        let freeze_missing = meter_freeze_missing_sabotage();
        for (i, &slot) in IN_SLOTS.iter().enumerate() {
            match planar[slot] {
                Some(buf) => self.hold(i, Self::peak_of(buf, n)),
                // A slot this stream does not carry is silence, not a hold: without
                // this the meter of a slot that an earlier layout carried stays
                // latched at its last peak for the rest of the session.
                None if !freeze_missing => self.hold(i, 0.0),
                None => {}
            }
        }
        // Every slot, heights included: display-only, and independent of the
        // plugin-compatible ten above. `planar` is `None` for a slot this
        // stream does not carry, and a missing slot is left to decay.
        for (slot, buf) in planar.iter().enumerate() {
            match buf {
                Some(buf) => self.hold_slot(slot, Self::peak_of(buf, n)),
                None if !freeze_missing => self.hold_slot(slot, 0.0),
                None => {}
            }
        }
        self.hold(IN_CHANNELS, Self::peak_of(l, n));
        self.hold(IN_CHANNELS + 1, Self::peak_of(r, n));
        self.update_correlation(l, r, n);
        self.frames.fetch_add(n as u64, AtomicOrd::Relaxed);
    }

    fn update_correlation<T: Real>(&self, l: &[T], r: &[T], n: usize) {
        let mut s_ll = 0.0_f64;
        let mut s_rr = 0.0_f64;
        let mut s_lr = 0.0_f64;
        for (&xl, &xr) in l.iter().zip(r.iter()).take(n) {
            let fl = xl.to_f64();
            let fr = xr.to_f64();
            if fl.is_finite() && fr.is_finite() {
                s_ll += fl * fl;
                s_rr += fr * fr;
                s_lr += fl * fr;
            }
        }
        let denom = (s_ll * s_rr).sqrt();
        let prev = f32::from_bits(self.corr_bits.load(AtomicOrd::Relaxed));
        let prev = if prev.is_finite() { prev } else { 0.0 };
        let d = self.decay();
        let next = if denom > 1e-18 {
            let inst = (s_lr / denom).clamp(-1.0, 1.0) as f32;
            let inst = if meter_corr_sign_sabotage() {
                -inst
            } else {
                inst
            };
            prev * d + inst * (1.0 - d)
        } else {
            prev * d
        };
        self.corr_bits
            .store(next.clamp(-1.0, 1.0).to_bits(), AtomicOrd::Relaxed);
    }

    /// Linear peak, 0.0 .. >1.0 (above 1.0 means the encoder will clip).
    pub fn peak(&self, index: usize) -> f32 {
        self.values
            .get(index)
            .map(|v| f32::from_bits(v.load(AtomicOrd::Relaxed)))
            .unwrap_or(0.0)
    }

    pub fn peaks(&self) -> [f32; TOTAL] {
        std::array::from_fn(|i| self.peak(i))
    }

    /// Linear peak for one renderer slot (`0..SLOTS`, heights included).
    /// Display only; the ten plugin meters are [`Meters::peak`].
    pub fn slot_peak(&self, slot: usize) -> f32 {
        self.slots
            .get(slot)
            .map(|v| f32::from_bits(v.load(AtomicOrd::Relaxed)))
            .unwrap_or(0.0)
    }

    /// Every renderer slot's linear peak, in DSP slot order.
    pub fn slot_peaks(&self) -> [f32; SLOTS] {
        std::array::from_fn(|i| self.slot_peak(i))
    }

    /// Host-visible parameter for one renderer slot, `-60..0 dB` on `0..1`.
    pub fn slot_param(&self, slot: usize) -> f32 {
        level_to_param(self.slot_peak(slot))
    }

    /// Host-visible parameter, `-60..0 dB` mapped onto `0..1`.
    pub fn param(&self, index: usize) -> f32 {
        level_to_param(self.peak(index))
    }

    /// Live smoothed stereo L/R phase correlation in `[-1.0, +1.0]`.
    pub fn correlation(&self) -> f32 {
        let v = f32::from_bits(self.corr_bits.load(AtomicOrd::Relaxed));
        if v.is_finite() {
            v.clamp(-1.0, 1.0)
        } else {
            0.0
        }
    }

    pub fn frames(&self) -> u64 {
        self.frames.load(AtomicOrd::Relaxed)
    }

    pub fn reset(&self) {
        for v in &self.values {
            v.store(0, AtomicOrd::Relaxed);
        }
        for v in &self.slots {
            v.store(0, AtomicOrd::Relaxed);
        }
        self.frames.store(0, AtomicOrd::Relaxed);
        self.corr_bits.store(0.0f32.to_bits(), AtomicOrd::Relaxed);
        self.limiter.clear();
    }

    /// Live limiter telemetry: block maxima of pre-limiter true peak, gain
    /// reduction, and post-limiter true peak, per channel.
    ///
    /// Empty (all zero) unless the render ran a limiter and its tap implements
    /// [`crate::pipeline::SampleTap::limiter_block`].
    pub fn limiter(&self) -> &LimiterMeters {
        &self.limiter
    }
}

// ---------------------------------------------------------------------------
// Limiter telemetry and display ballistics
// ---------------------------------------------------------------------------

/// PPM Type II fall rate: 24 dB in 2.8 s, i.e. 8.571 dB/s (IEC 60268-10 IIb,
/// EBU Tech 3205-E). The exponential amplitude fall with the same initial slope
/// has a time constant of [`PPM_TYPE_II_TAU_S`].
pub const PPM_TYPE_II_DB_PER_S: f64 = 24.0 / 2.8;

/// Time constant of that fall: `20/ln(10) / rate`, about 1.013 s.
pub const PPM_TYPE_II_TAU_S: f64 = 8.685_889_638_065_035 / PPM_TYPE_II_DB_PER_S;

/// How long a peak hold stays at its maximum before it starts to fall, seconds.
pub const PPM_HOLD_S: f64 = 1.5;

/// IEC 60268-10 Type II tone-burst under-indication, `(burst ms, dB)`: the
/// standard defines the integration time as the 5 kHz burst duration that reads
/// 2 dB low (10 ms) and tabulates the rest (5 ms -4, 1.5 ms -9, 0.5 ms -17;
/// 100 ms is the reference indication).
///
/// [`PpmFollower`] has instantaneous attack and therefore does not lose these
/// readings: it compares against this table by reading 0 dB short at every
/// duration, i.e. high against a Type II QPPM by exactly the tabulated amount.
pub const PPM_TYPE_II_BURST_SHORTFALL_DB: [(f64, f64); 5] = [
    (0.5, -17.0),
    (1.5, -9.0),
    (5.0, -4.0),
    (10.0, -2.0),
    (100.0, 0.0),
];

/// Resting level of a display follower, dB.
pub const PPM_FLOOR_DB: f64 = -60.0;

/// PPM Type I fall rate: 20 dB in 1.7 s, i.e. 11.765 dB/s (IEC 60268-10 Type I,
/// DIN / Nordic).
pub const PPM_TYPE_I_DB_PER_S: f64 = 20.0 / 1.7;

/// "Fast" fall rate: 20 dB in 1.0 s, i.e. 20 dB/s.
///
/// This is **not** an IEC 60268-10 type — the standard defines Type I and
/// Type II only, and no meter manual gives a canonical "Fast" ballistic. It is
/// an explicit project choice, documented here so the Options popover's third
/// entry has a measured meaning: faster than both IEC types, slower than a step.
pub const PPM_FAST_DB_PER_S: f64 = 20.0 / 1.0;

/// PPM ballistic selected in the meter Options popover.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PpmType {
    /// IEC 60268-10 Type I: 20 dB fall in 1.7 s (DIN / Nordic).
    I,
    /// IEC 60268-10 Type II: 24 dB fall in 2.8 s (BBC / EBU). Shipped default.
    #[default]
    Ii,
    /// Project "Fast" ballistic: 20 dB fall in 1.0 s. Not an IEC type.
    Fast,
}

impl PpmType {
    /// Linear-in-dB fall rate of this ballistic, dB per second.
    #[must_use]
    pub const fn db_per_s(self) -> f64 {
        match self {
            Self::I => PPM_TYPE_I_DB_PER_S,
            Self::Ii => PPM_TYPE_II_DB_PER_S,
            Self::Fast => PPM_FAST_DB_PER_S,
        }
    }

    /// Text for the Options popover, with the rate the selector stands for.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::I => "PPM Type I (11.76 dB/s)",
            Self::Ii => "PPM Type II (8.57 dB/s)",
            Self::Fast => "Fast (20 dB/s)",
        }
    }
}

/// Peak-hold behaviour selected in the meter Options popover.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MeterHold {
    /// Hold the peak for [`PPM_HOLD_S`] (1.5 s), then fall at the ballistic
    /// rate. The shipped default.
    #[default]
    OnePointFiveSeconds,
    /// Hold the peak indefinitely: only a louder peak or [`PpmFollower::reset`]
    /// moves the hold tick. The bar itself still falls.
    Infinite,
}

impl MeterHold {
    /// Hold length in seconds, or `None` for an infinite hold.
    #[must_use]
    pub const fn seconds(self) -> Option<f64> {
        match self {
            Self::OnePointFiveSeconds => Some(PPM_HOLD_S),
            Self::Infinite => None,
        }
    }
}

/// A dB display window: `min_db` is the bottom of the bar (and the follower's
/// resting floor), `max_db` is the top of the scale.
///
/// The two presets the Options popover offers are [`Self::RACK`] (-36..+6,
/// today's limiter rack) and [`Self::FULL`] (-60..+6). [`Self::LEGACY`] is the
/// original ten-meter -60..0 dBFS mapping; [`level_to_param`] keeps using it and
/// is unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeterScale {
    /// Bottom of the scale, dB. Also the ballistic follower's resting floor.
    pub min_db: f64,
    /// Top of the scale, dB. Display-only: above-zero values are not clamped by
    /// the follower, only by the drawing.
    pub max_db: f64,
}

impl MeterScale {
    /// -36..+6 dBTP: the limiter rack's shipped scale.
    pub const RACK: Self = Self {
        min_db: -36.0,
        max_db: 6.0,
    };
    /// -60..+6 dB: the full plugin range, with the rack's +6 dBTP top.
    pub const FULL: Self = Self {
        min_db: PPM_FLOOR_DB,
        max_db: 6.0,
    };
    /// -60..0 dBFS: the original ten-meter mapping.
    pub const LEGACY: Self = Self {
        min_db: PPM_FLOOR_DB,
        max_db: 0.0,
    };

    /// A scale from `min_db` (bar floor) to `max_db` (bar top).
    #[must_use]
    pub const fn new(min_db: f64, max_db: f64) -> Self {
        Self { min_db, max_db }
    }

    /// dB -> `0..=1` position on this scale. NaN and an empty span read as the
    /// floor, so egui geometry never receives a non-finite value.
    #[must_use]
    pub fn to_param(self, db: f64) -> f32 {
        let span = self.max_db - self.min_db;
        if db.is_nan() || span.is_nan() || span <= 0.0 {
            return 0.0;
        }
        ((db - self.min_db) / span).clamp(0.0, 1.0) as f32
    }

    /// `0..=1` position -> dB, for axis labels.
    #[must_use]
    pub fn from_param(self, p: f32) -> f64 {
        let p = if p.is_nan() {
            0.0
        } else {
            f64::from(p.clamp(0.0, 1.0))
        };
        self.min_db + p * (self.max_db - self.min_db)
    }

    /// Linear amplitude -> `0..=1` position on this scale. The endpoints are
    /// exact: at or below `min_db` reads 0, at or above `max_db` reads 1, so a
    /// signal sitting on the floor rests at zero instead of `1e-15`.
    #[must_use]
    pub fn to_linear_param(self, v: f32) -> f32 {
        if v.is_nan() || v <= 0.0 {
            return 0.0; // silence, negative values, and NaN all read as the floor
        }
        let floor_lin = 10f64.powf(self.min_db / 20.0) as f32;
        if v <= floor_lin {
            return 0.0;
        }
        let ceil_lin = 10f64.powf(self.max_db / 20.0) as f32;
        if v >= ceil_lin {
            return 1.0;
        }
        let db = 20.0 * f64::from(v).log10();
        self.to_param(db)
    }
}

impl Default for MeterScale {
    fn default() -> Self {
        Self::FULL
    }
}

/// The three meter selectors, resolved together so a follower is configured
/// from one value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeterOptions {
    /// Ballistic of the falling bar and of the hold tick.
    pub ppm_type: PpmType,
    /// How long the independent peak hold stays at its peak.
    pub hold: MeterHold,
    /// Display window; `scale.min_db` is also the bar's resting floor.
    pub scale: MeterScale,
}

impl MeterOptions {
    /// The shipped behaviour: PPM Type II, 1.5 s hold, -60..+6 dB scale.
    pub const DEFAULT: Self = Self {
        ppm_type: PpmType::Ii,
        hold: MeterHold::OnePointFiveSeconds,
        scale: MeterScale::FULL,
    };

    /// Apply the test-only sabotage matrix. In a production build every leg is
    /// the identity.
    fn effective(self) -> Self {
        Self {
            ppm_type: if meter_ppm_type_ignore_sabotage() {
                PpmType::Ii
            } else {
                self.ppm_type
            },
            hold: if meter_hold_ignore_sabotage() {
                MeterHold::OnePointFiveSeconds
            } else {
                self.hold
            },
            scale: if meter_scale_ignore_sabotage() {
                MeterScale::FULL
            } else {
                self.scale
            },
        }
    }
}

impl Default for MeterOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One ballistic needle: instant attack, linear-in-dB fall at the selected PPM
/// rate, with an independent peak hold.
///
/// **Integration.** IEC 60268-10 defines a Type II integration time of 10 ms as
/// "the duration of a burst of sinusoidal voltage of 5000 Hz at reference level
/// that results in an indication 2 dB below reference indication", with a burst
/// table of -4 dB at 5 ms, -9 dB at 1.5 ms and -17 dB at 0.5 ms. This follower
/// deliberately does not integrate: it is a digital peak hold, so it indicates
/// the true frame peak and reads high against a Type II QPPM by exactly that
/// table ([`PPM_TYPE_II_BURST_SHORTFALL_DB`], 0 dB shortfall here). The choice is
/// measured and pinned by
/// `ppm_attack_is_instant_and_the_type_ii_integration_divergence_is_bounded`; the
/// Type II return time (24 dB in 2.8 s) and the 1.5 s hold are exact. A
/// workstation meter is asked for the sample the limiter will act on, and an
/// integrating attack would hide the sub-10 ms overs the lookahead path exists
/// to catch.
///
/// The fall is driven by the caller's *wall-clock* interval — the GUI frame time
/// — not by the audio block length. An offline batch renders eight to twenty
/// times faster than real time, so a bar that decayed per audio block would
/// collapse between two frames and read as noise instead of as a level.
///
/// [`Self::new`] keeps the shipped Type II / 1.5 s behaviour; [`Self::with_options`]
/// takes the meter selectors ([`MeterOptions`]). The default options resolve to
/// exactly the same arithmetic as `new`, which is asserted bit for bit by
/// `meter_options_default_to_the_shipped_ballistics`.
#[derive(Clone, Copy, Debug)]
pub struct PpmFollower {
    db: f64,
    hold_db: f64,
    hold_left_s: f64,
    floor_db: f64,
    fall_db_per_s: f64,
    /// `None` = infinite hold.
    hold_s: Option<f64>,
}

impl PpmFollower {
    /// A follower that rests at `floor_db` and holds peaks for [`PPM_HOLD_S`],
    /// with the shipped Type II fall rate.
    #[must_use]
    pub fn new(floor_db: f64) -> Self {
        let defaults = MeterOptions::default();
        Self {
            db: floor_db,
            hold_db: floor_db,
            hold_left_s: 0.0,
            floor_db,
            fall_db_per_s: defaults.ppm_type.db_per_s(),
            hold_s: defaults.hold.seconds(),
        }
    }

    /// A follower configured by the meter selectors. Its resting floor is
    /// `options.scale.min_db`, and both the bar and the hold tick fall at
    /// `options.ppm_type.db_per_s()`.
    #[must_use]
    pub fn with_options(options: MeterOptions) -> Self {
        let options = options.effective();
        let floor_db = options.scale.min_db;
        Self {
            db: floor_db,
            hold_db: floor_db,
            hold_left_s: 0.0,
            floor_db,
            fall_db_per_s: options.ppm_type.db_per_s(),
            hold_s: options.hold.seconds(),
        }
    }

    /// Feed one frame's block maximum in dB, with the wall-clock time since the
    /// previous frame. The exact law is
    /// `display = max(input, display - rate * dt)`; the hold is separate state
    /// and never reads below the bar it marks.
    pub fn update_db(&mut self, input_db: f64, dt_s: f64) {
        let dt = if dt_s.is_finite() { dt_s.max(0.0) } else { 0.0 };
        let fall = if ppm_step_fall_sabotage() {
            f64::NEG_INFINITY
        } else {
            self.db - self.fall_db_per_s * dt
        };
        let target = if ppm_integrate_attack_sabotage() {
            input_db - 12.0
        } else {
            input_db
        };
        self.db = if target > fall { target } else { fall };
        self.db = self.db.max(self.floor_db);

        if ppm_hold_off_sabotage() {
            self.hold_db = self.db;
        } else if input_db >= self.hold_db {
            self.hold_db = input_db;
            if let Some(hold_s) = self.hold_s {
                self.hold_left_s = hold_s;
            }
        } else if self.hold_s.is_some() {
            if self.hold_left_s > 0.0 {
                self.hold_left_s -= dt;
            } else {
                let fall = self.hold_db - self.fall_db_per_s * dt;
                self.hold_db = if input_db > fall { input_db } else { fall };
            }
        }
        self.hold_db = self.hold_db.max(self.floor_db).max(self.db);
    }

    /// Linear-peak convenience: a block maximum in the amplitude domain.
    pub fn update_linear(&mut self, input_lin: f32, dt_s: f64) {
        let db = if input_lin.is_finite() && input_lin > 0.0 {
            20.0 * f64::from(input_lin).log10()
        } else {
            f64::NEG_INFINITY
        };
        self.update_db(db, dt_s);
    }

    /// The decaying bar, dB.
    #[must_use]
    pub fn db(&self) -> f64 {
        self.db
    }

    /// The floating peak-hold tick, dB.
    #[must_use]
    pub fn hold_db(&self) -> f64 {
        self.hold_db
    }

    /// Fall rate of this follower, dB per second.
    #[must_use]
    pub fn fall_db_per_s(&self) -> f64 {
        self.fall_db_per_s
    }

    /// Hold window in seconds, or `None` when the hold is infinite.
    #[must_use]
    pub fn hold_seconds(&self) -> Option<f64> {
        self.hold_s
    }

    /// Resting floor of the bar, dB (the selected scale's `min_db`).
    #[must_use]
    pub fn floor_db(&self) -> f64 {
        self.floor_db
    }

    pub fn reset(&mut self) {
        self.db = self.floor_db;
        self.hold_db = self.floor_db;
        self.hold_left_s = 0.0;
    }
}

/// One channel of a limiter telemetry read, in render channel order.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LimiterChannel {
    /// Pre-limiter true peak, linear.
    pub pre_tp_lin: f32,
    /// Gain reduction in positive dB.
    pub gr_db: f32,
    /// Post-limiter true peak, linear.
    pub post_tp_lin: f32,
}

/// One read of the limiter telemetry: block maxima accumulated since the
/// previous read.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LimiterReading {
    /// First two channels, linear. The stereo relay wire protocol
    /// (`abras-relay-protocol`) carries exactly these two; the full render is in
    /// [`Self::channels`].
    pub pre_tp_lin: [f32; 2],
    /// Gain reduction in positive dB, first two channels.
    pub gr_db: [f32; 2],
    /// Post-limiter true peak, linear, first two channels.
    pub post_tp_lin: [f32; 2],
    /// Blocks observed since the previous read.
    pub blocks: u64,
    /// Every channel of the read, in the render's channel order. Empty when no
    /// render has published since the last read.
    pub channels: Vec<LimiterChannel>,
}

/// Widest render the engine hands the limiter: `dsp::SLOTS` (22).
///
/// The bank is a fixed inline array rather than a heap `Vec` so `observe` stays
/// allocation-free and lock-free on the render thread; the live channel count
/// is [`LimiterMeters::channels`], so a stereo render is N = 2, not a separate
/// type.
pub const MAX_LIMITER_CHANNELS: usize = crate::dsp::SLOTS;

/// Lock-free limiter telemetry: written per block on the render thread, read per
/// GUI frame.
///
/// The render thread accumulates block maxima with `fetch_max`; the UI thread
/// swaps the cells to zero when it reads them. That is what keeps a transient
/// visible when a batch renders ten times faster than real time: a peak between
/// two frames is not overwritten, only consumed late.
#[derive(Debug)]
pub struct LimiterMeters {
    pre_tp_lin: [AtomicU32; MAX_LIMITER_CHANNELS],
    gr_db: [AtomicU32; MAX_LIMITER_CHANNELS],
    post_tp_lin: [AtomicU32; MAX_LIMITER_CHANNELS],
    /// Channel count of the most recent block; 0 before the first `observe`.
    channels: AtomicUsize,
    blocks: AtomicU64,
}

impl Default for LimiterMeters {
    fn default() -> Self {
        Self {
            pre_tp_lin: std::array::from_fn(|_| AtomicU32::new(0)),
            gr_db: std::array::from_fn(|_| AtomicU32::new(0)),
            post_tp_lin: std::array::from_fn(|_| AtomicU32::new(0)),
            channels: AtomicUsize::new(0),
            blocks: AtomicU64::new(0),
        }
    }
}

/// `fetch_max` on non-negative `f32` bits: for IEEE-754 floats with the sign bit
/// clear, the bit pattern orders exactly like the value.
fn max_non_negative(cell: &AtomicU32, v: f32) {
    if v.is_finite() && v > 0.0 {
        cell.fetch_max(v.to_bits(), AtomicOrd::Relaxed);
    }
}

sabotage_leg!(
    /// `ABRAS_SABOTAGE_LIMITER_LAST_BLOCK=1`: make `observe` keep the last block
    /// instead of the window maximum, so
    /// `limiter_meters_keep_block_maxima_until_read` reds. The production stub
    /// is `false`: no environment variable reaches a shipped render.
    last_block_sabotage,
    "ABRAS_SABOTAGE_LIMITER_LAST_BLOCK"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_LIMITER_STEREO_ONLY=1`: truncate every observation to the
    /// legacy two channels, so
    /// `limiter_meters_carry_every_channel_and_pad_short_slices` reds. The
    /// production stub is `false`.
    stereo_only_sabotage,
    "ABRAS_SABOTAGE_LIMITER_STEREO_ONLY"
);

impl LimiterMeters {
    /// Render-thread side: one block's maxima per channel.
    ///
    /// The bank grows to the widest block seen since [`Self::clear`]; a shorter
    /// slice is padded with zero, never allowed to inherit or overwrite another
    /// channel's value. A layout change downward therefore reads as zeroed extra
    /// lanes until the caller clears (the GUI clears on a new render), never as
    /// a stale peak under a new channel's label.
    pub fn observe(&self, pre_tp_lin: &[f32], gr_db: &[f32], post_tp_lin: &[f32]) {
        let mut n = pre_tp_lin.len().max(gr_db.len()).max(post_tp_lin.len());
        if stereo_only_sabotage() {
            n = n.min(2);
        }
        n = n.min(MAX_LIMITER_CHANNELS);

        if n > 0 {
            let prev = self.channels.load(AtomicOrd::Acquire);
            if n > prev {
                self.channels.store(n, AtomicOrd::Release);
            }
        }

        let last_block = last_block_sabotage();
        for c in 0..n {
            let pre = pre_tp_lin.get(c).copied().unwrap_or(0.0);
            let gr = gr_db.get(c).copied().unwrap_or(0.0);
            let post = post_tp_lin.get(c).copied().unwrap_or(0.0);
            if last_block {
                self.pre_tp_lin[c].store(pre.max(0.0).to_bits(), AtomicOrd::Relaxed);
                self.gr_db[c].store(gr.max(0.0).to_bits(), AtomicOrd::Relaxed);
                self.post_tp_lin[c].store(post.max(0.0).to_bits(), AtomicOrd::Relaxed);
            } else {
                max_non_negative(&self.pre_tp_lin[c], pre);
                max_non_negative(&self.gr_db[c], gr);
                max_non_negative(&self.post_tp_lin[c], post);
            }
        }
        self.blocks.fetch_add(1, AtomicOrd::Relaxed);
    }

    /// UI-thread side: everything since the previous read, then zero.
    pub fn take(&self) -> LimiterReading {
        let n = self
            .channels
            .load(AtomicOrd::Acquire)
            .min(MAX_LIMITER_CHANNELS);
        let mut reading = LimiterReading {
            blocks: self.blocks.swap(0, AtomicOrd::Relaxed),
            ..LimiterReading::default()
        };
        reading.channels.reserve(n);
        for c in 0..n {
            let pre = f32::from_bits(self.pre_tp_lin[c].swap(0, AtomicOrd::Relaxed));
            let gr = f32::from_bits(self.gr_db[c].swap(0, AtomicOrd::Relaxed));
            let post = f32::from_bits(self.post_tp_lin[c].swap(0, AtomicOrd::Relaxed));
            if c < 2 {
                reading.pre_tp_lin[c] = pre;
                reading.gr_db[c] = gr;
                reading.post_tp_lin[c] = post;
            }
            reading.channels.push(LimiterChannel {
                pre_tp_lin: pre,
                gr_db: gr,
                post_tp_lin: post,
            });
        }
        reading
    }

    pub fn clear(&self) {
        for c in 0..MAX_LIMITER_CHANNELS {
            self.pre_tp_lin[c].store(0, AtomicOrd::Relaxed);
            self.gr_db[c].store(0, AtomicOrd::Relaxed);
            self.post_tp_lin[c].store(0, AtomicOrd::Relaxed);
        }
        self.channels.store(0, AtomicOrd::Release);
        self.blocks.store(0, AtomicOrd::Relaxed);
    }
}

/// The three ballistic banks of one limiter card, in display units.
///
/// The input and output banks obey PPM Type II on their true peaks; the
/// reduction bank is the same law on a positive attenuation magnitude, so it
/// rises instantly to the reduction in force and falls back toward 0 dB at
/// 8.571 dB/s. The maximum-reduction readout is a latch that only a reset
/// clears, which is what a "max GR" number is for.
///
/// The banks are per channel and sized by [`LimiterReading::channels`]: a
/// stereo render has two followers, a 7.1.4 render twelve. `peak_input_db` and
/// `peak_output_db` are separate latches: they record the largest block maximum
/// seen since the last reset, even after the ballistic bar and its hold tick
/// have fallen. That is the "peak frame, not last frame" guarantee the rack's
/// failing-peak marker reads.
#[derive(Clone, Debug)]
pub struct LimiterDisplay {
    pub input: Vec<PpmFollower>,
    pub reduction: Vec<PpmFollower>,
    pub output: Vec<PpmFollower>,
    peak_input_db: Vec<f64>,
    peak_output_db: Vec<f64>,
    max_reduction_db: f64,
}

impl Default for LimiterDisplay {
    fn default() -> Self {
        Self {
            input: vec![PpmFollower::new(PPM_FLOOR_DB); 2],
            reduction: vec![PpmFollower::new(0.0); 2],
            output: vec![PpmFollower::new(PPM_FLOOR_DB); 2],
            peak_input_db: vec![f64::NEG_INFINITY; 2],
            peak_output_db: vec![f64::NEG_INFINITY; 2],
            max_reduction_db: 0.0,
        }
    }
}

sabotage_leg!(
    /// `ABRAS_SABOTAGE_DISPLAY_LAST_FRAME=1`: let the latches follow only the
    /// current reading, the way a last-frame display would, so
    /// `limiter_display_latches_the_peak_of_the_window_not_the_last_block`
    /// reds. The production stub is `false`.
    display_last_frame_sabotage,
    "ABRAS_SABOTAGE_DISPLAY_LAST_FRAME"
);

fn linear_to_db(v: f32) -> f64 {
    if v.is_finite() && v > 0.0 {
        let db = 20.0 * f64::from(v).log10();
        if display_clamp_0db_sabotage() {
            db.min(0.0)
        } else {
            db
        }
    } else {
        f64::NEG_INFINITY
    }
}

impl LimiterDisplay {
    /// Number of channels the last consumed reading carried.
    #[must_use]
    pub fn channel_count(&self) -> usize {
        self.input.len()
    }

    /// Latched pre-limiter peak for one channel, dB since the last reset.
    #[must_use]
    pub fn peak_input_db(&self, channel: usize) -> f64 {
        self.peak_input_db
            .get(channel)
            .copied()
            .unwrap_or(f64::NEG_INFINITY)
    }

    /// Latched post-limiter peak for one channel, dB since the last reset.
    #[must_use]
    pub fn peak_output_db(&self, channel: usize) -> f64 {
        self.peak_output_db
            .get(channel)
            .copied()
            .unwrap_or(f64::NEG_INFINITY)
    }

    fn resize_banks(&mut self, n: usize) {
        if self.input.len() == n {
            return;
        }
        self.input.resize_with(n, || PpmFollower::new(PPM_FLOOR_DB));
        self.reduction.resize_with(n, || PpmFollower::new(0.0));
        self.output
            .resize_with(n, || PpmFollower::new(PPM_FLOOR_DB));
        self.peak_input_db.resize(n, f64::NEG_INFINITY);
        self.peak_output_db.resize(n, f64::NEG_INFINITY);
    }

    /// Consume one GUI frame of telemetry with the wall-clock frame interval.
    ///
    /// `reading` already holds the maximum of every render block since the
    /// previous frame (including a batch's final flush), so the peak of the
    /// window is what reaches the followers and the latches; nothing here keeps
    /// only the last block.
    pub fn consume(&mut self, reading: &LimiterReading, dt_s: f64) {
        let n = if reading.channels.is_empty() {
            // A default/empty reading carries no layout information: keep the
            // banks the display already has (a mono display stays mono) so a
            // silence frame cannot resize it.
            self.input.len().max(1)
        } else {
            reading.channels.len()
        };
        self.resize_banks(n);
        let last_frame = display_last_frame_sabotage();
        let fresh = !reading.channels.is_empty();
        for c in 0..n {
            let (pre, gr, post) = match reading.channels.get(c) {
                Some(ch) => (ch.pre_tp_lin, ch.gr_db, ch.post_tp_lin),
                None => (
                    reading.pre_tp_lin.get(c).copied().unwrap_or(0.0),
                    reading.gr_db.get(c).copied().unwrap_or(0.0),
                    reading.post_tp_lin.get(c).copied().unwrap_or(0.0),
                ),
            };
            self.input[c].update_linear(pre, dt_s);
            self.reduction[c].update_db(f64::from(gr), dt_s);
            self.output[c].update_linear(post, dt_s);
            if fresh {
                let in_db = linear_to_db(pre);
                let out_db = linear_to_db(post);
                self.peak_input_db[c] = if last_frame {
                    in_db
                } else {
                    self.peak_input_db[c].max(in_db)
                };
                self.peak_output_db[c] = if last_frame {
                    out_db
                } else {
                    self.peak_output_db[c].max(out_db)
                };
            }
        }
        if reading.blocks > 0 {
            // The reduction latch spans every channel, not just the first two:
            // a 7.1 render can reduce a surround channel hardest.
            let max = self
                .reduction
                .iter()
                .map(PpmFollower::hold_db)
                .fold(0.0_f64, f64::max);
            if display_max_follow_sabotage() || max > self.max_reduction_db {
                self.max_reduction_db = max;
            }
        }
    }

    /// Largest gain reduction seen since the last reset, dB.
    #[must_use]
    pub fn max_reduction_db(&self) -> f64 {
        self.max_reduction_db
    }

    pub fn reset(&mut self) {
        for f in self
            .input
            .iter_mut()
            .chain(self.reduction.iter_mut())
            .chain(self.output.iter_mut())
        {
            f.reset();
        }
        for v in self.peak_input_db.iter_mut() {
            *v = f64::NEG_INFINITY;
        }
        for v in self.peak_output_db.iter_mut() {
            *v = f64::NEG_INFINITY;
        }
        self.max_reduction_db = 0.0;
    }
}

/// Meter value -> normalised dB parameter: `-60..0 dB` mapped onto `0..1`.
///
/// The VST plugin computed this as `20*log10(v)` and clamped the result to
/// `[-60, 0]`. That has a defect worth not inheriting: `log10(0.001)` is
/// `-2.9999999999999996`, so a signal sitting exactly at the -60 dB floor read
/// `6.9e-9` instead of `0`, and the floor was therefore unreachable — a meter
/// that never quite rests. The floor and ceiling are defined here by what they
/// *mean* (`-60 dBFS` is exactly `0.001`, `0 dBFS` is exactly `1.0`), which
/// reaches the same endpoints exactly and is monotone between them.
///
/// Only the meter scale changed. Nothing in [`crate::dsp`] is adjusted this way:
/// reproducing the module's transfer function is the point of the port.
pub fn level_to_param(v: f32) -> f32 {
    // Written as a failed `>` rather than `<=` so that NaN takes this branch: both
    // comparisons with NaN are false, and a NaN reaching egui's geometry panics on the
    // first Rect built from it. A meter has no honest answer for NaN; the floor is the
    // safe one, and the value is still visible in the numeric report.
    if meter_param_floor_sabotage() {
        if v <= 0.0 || v.is_nan() {
            return 0.0;
        }
        let db = 20.0 * (v as f64).log10();
        return ((db + 60.0) / 60.0).clamp(0.0, 1.0) as f32;
    }
    if v.partial_cmp(&0.001).is_none_or(|o| o.is_le()) {
        return 0.0; // at or below the -60 dBFS floor, and anything unmeasurable
    }
    if v >= 1.0 {
        return 1.0; // full scale and above
    }
    let db = 20.0 * (v as f64).log10();
    ((db + 60.0) / 60.0) as f32
}

/// Inverse, for axis labels.
pub fn param_to_db(p: f32) -> f64 {
    (p as f64) * 60.0 - 60.0
}

/// A [`SampleTap`](crate::pipeline::SampleTap) that only meters — no device, no
/// output, no `cpal`.
///
/// This is what keeps a GUI's levels alive during a batch. A render is the only
/// thing that can say what the downmixer produced, so the meters are fed by the
/// render itself rather than by a parallel "just measure it" path that would
/// drift from the real one the first time a filter changed.
///
/// One of these per file, not one per batch: two files sharing a meter show a
/// third level that belongs to neither.
pub struct MeterTap {
    meters: std::sync::Arc<Meters>,
    rate: AtomicU32,
}

impl MeterTap {
    pub fn new(meters: std::sync::Arc<Meters>) -> Self {
        Self {
            meters,
            // Until `will_render` says otherwise, assume the rate the plugin ran
            // at; a wrong guess only moves the release constant, never a sample.
            rate: AtomicU32::new(48_000),
        }
    }

    pub fn meters(&self) -> &std::sync::Arc<Meters> {
        &self.meters
    }

    /// The rate this tap last rendered at, for the meter caption.
    pub fn rate(&self) -> u32 {
        self.rate.load(AtomicOrd::Relaxed)
    }
}

impl crate::pipeline::SampleTap for MeterTap {
    fn will_render(&self, sample_rate: u32) {
        if sample_rate > 0 {
            self.rate.store(sample_rate, AtomicOrd::Relaxed);
        }
    }

    fn tap(&self, planar: &[Option<&[f64]>; crate::dsp::SLOTS], l: &[f64], r: &[f64], n: usize) {
        // Block sizes vary along a file (the queue delivers what the decoder
        // produced), so the release constant is recomputed per block — that is
        // what keeps `exp(-n / (0.30 * sr))` exact instead of approximated.
        self.meters.set_format(self.rate() as f32, n);
        self.meters.observe_block(planar, l, r, n);
    }

    fn limiter_block(&self, pre_tp_lin: &[f32], gr_db: &[f32], post_tp_lin: &[f32]) {
        self.meters
            .limiter()
            .observe(pre_tp_lin, gr_db, post_tp_lin);
    }
}

/// Test hook: `ABRAS_SABOTAGE_METER_NONFINITE_MAX=1` restores the pre-fix
/// full-scale latch for a non-finite peak passed straight to `hold`/`hold_slot`.
fn meter_nonfinite_max_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_METER_NONFINITE_MAX")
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

/// Test hook: `ABRAS_SABOTAGE_METER_FREEZE_MISSING=1` restores the pre-fix
/// freeze: a slot the stream does not carry keeps its last held peak instead of
/// decaying like the silence it is.
fn meter_freeze_missing_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_METER_FREEZE_MISSING")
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decay_matches_the_vst_formula() {
        let m = Meters::new();
        m.set_format(48000.0, 1024);
        // exp(-1024 / (0.30 * 48000))
        let want = (-(1024.0f64 / (METER_FALL_S * 48000.0))).exp() as f32;
        assert_eq!(m.decay().to_bits(), want.to_bits());
    }

    #[test]
    fn attack_is_instant_release_is_exponential() {
        let m = Meters::new();
        m.set_format(48000.0, 480);
        m.hold(0, 0.5);
        assert_eq!(m.peak(0), 0.5);
        // A quieter block must not pull the meter down instantly: it falls by
        // exactly exp(-n / (0.30 * sr)) per block, which at 480 frames is 3.3 %.
        m.hold(0, 0.1);
        let one_step = 0.5 * (-(480.0f64 / (METER_FALL_S * 48000.0))).exp() as f32;
        assert_eq!(
            m.peak(0).to_bits(),
            one_step.to_bits(),
            "release must follow the VST curve"
        );
        m.hold(0, 0.9); // above -> instant
        assert_eq!(m.peak(0), 0.9);
    }

    #[test]
    fn param_scale_matches_plugin() {
        assert_eq!(level_to_param(1.0), 1.0);
        assert_eq!(level_to_param(0.0), 0.0);
        // level_to_param(v) = (clamp(20*log10(v), -60, 0) + 60) / 60, so half
        // scale (-6.0206 dB) sits at 0.8997, not near zero.
        assert!(
            (level_to_param(0.5) - 0.8997).abs() < 0.0002,
            "{}",
            level_to_param(0.5)
        );
        // The floor is reachable and exact, which is the behaviour the plugin
        // intended and could not express.
        assert_eq!(level_to_param(0.001), 0.0, "-60 dBFS reads zero");
        assert_eq!(level_to_param(0.0000001), 0.0);
        assert_eq!(level_to_param(0.0), 0.0);
        // overshoot past full scale clamps, like the plugin's parameter
        assert_eq!(level_to_param(2.0), 1.0);
        assert!(level_to_param(0.9) < level_to_param(0.95), "monotone");
        // the inverse of the -60..0 dB scale
        assert_eq!(param_to_db(0.5), -30.0);
        assert_eq!(param_to_db(0.0), -60.0);
        assert_eq!(param_to_db(1.0), 0.0);
    }

    #[test]
    fn block_observation_uses_the_slot_map() {
        let m = Meters::new();
        m.set_format(48000.0, 4);
        let loud = [-0.25f64, 0.75, 0.0, 0.0];
        let quiet = [0.05f64, 0.0, 0.0, 0.0];
        let mut planar: [Option<&[f64]>; crate::dsp::SLOTS] = [None; crate::dsp::SLOTS];
        planar[0] = Some(&loud); // FL -> In1
        planar[10] = Some(&quiet); // SR -> In8
        m.observe_block(&planar, &loud, &quiet, 4);
        assert_eq!(m.peak(0), 0.75);
        assert_eq!(m.peak(7), 0.05);
        assert_eq!(m.peak(8), 0.75);
        assert_eq!(m.peak(9), 0.05);
        assert_eq!(m.frames(), 4);
    }

    /// A slot the stream does not carry is silence, not a hold. Without this a meter
    /// for a slot that an earlier layout carried (the 5.1-to-stereo switch, or the
    /// all-`None` end-of-stream flush) stays latched at its last peak all session.
    #[test]
    fn a_missing_slot_decays_instead_of_freezing() {
        let m = Meters::new();
        m.set_format(48_000.0, 1024);
        let loud = [1.0f32; 1024];
        let silent = [0.0f32; 1024];
        let mut planar: [Option<&[f32]>; crate::dsp::SLOTS] = [None; crate::dsp::SLOTS];
        planar[0] = Some(&loud); // FL: both a plugin meter (In1) and a display slot
        planar[12] = Some(&loud); // display-only slot, not one of the plugin ten
        m.observe_block(&planar, &silent, &silent, 1024);
        assert_eq!(m.peak(0), 1.0);
        assert_eq!(m.slot_peak(0), 1.0);
        assert_eq!(m.slot_peak(12), 1.0);

        // The next block carries no slots at all, as the end-of-stream flush does.
        // Each meter must fall by exactly the per-block release, not stay at 1.0.
        let empty: [Option<&[f32]>; crate::dsp::SLOTS] = [None; crate::dsp::SLOTS];
        m.observe_block(&empty, &silent, &silent, 1024);
        let decay = (-(1024.0f64 / (METER_FALL_S * 48_000.0))).exp() as f32;
        assert_eq!(
            m.peak(0).to_bits(),
            decay.to_bits(),
            "plugin meter for a missing slot froze at {}",
            m.peak(0)
        );
        assert_eq!(
            m.slot_peak(0).to_bits(),
            decay.to_bits(),
            "display slot for a missing slot froze at {}",
            m.slot_peak(0)
        );
        assert_eq!(
            m.slot_peak(12).to_bits(),
            decay.to_bits(),
            "display-only slot for a missing slot froze at {}",
            m.slot_peak(12)
        );
    }

    /// A non-finite sample is not a level: it must neither become the peak nor hide
    /// the finite samples around it.
    #[test]
    fn non_finite_samples_are_skipped() {
        let m = Meters::new();
        m.set_format(48000.0, 4);
        let l = [f64::NAN, 0.25, 0.0, 0.0];
        let r = [0.5f64, f64::INFINITY, f64::NEG_INFINITY, 0.0];
        let planar: [Option<&[f64]>; crate::dsp::SLOTS] = [None; crate::dsp::SLOTS];
        m.observe_block(&planar, &l, &r, 4);
        assert_eq!(m.peak(IN_CHANNELS), 0.25);
        assert_eq!(m.peak(IN_CHANNELS + 1), 0.5);
        // An f64 beyond f32 range is still clamped rather than skipped.
        m.reset();
        let big = [1e300f64, 0.0, 0.0, 0.0];
        m.observe_block(&planar, &big, &big, 4);
        assert_eq!(m.peak(IN_CHANNELS), f32::MAX);
    }

    /// A direct `hold`/`hold_slot` caller can pass a non-finite peak without
    /// going through `peak_of`; that must decay the hold, not latch full scale.
    /// Sabotage `ABRAS_SABOTAGE_METER_NONFINITE_MAX=1` restores the latch, so
    /// this test fails.
    #[test]
    fn direct_non_finite_peak_does_not_latch_full_scale() {
        let cell = AtomicU32::new(0.5f32.to_bits());
        Meters::hold_cell(&cell, 0.5, f32::NAN);
        assert_eq!(f32::from_bits(cell.load(AtomicOrd::Relaxed)), 0.25);
        Meters::hold_cell(&cell, 0.5, f32::INFINITY);
        assert_eq!(f32::from_bits(cell.load(AtomicOrd::Relaxed)), 0.125);
    }

    #[test]
    fn meter_tap_measures_without_a_device() {
        use crate::pipeline::SampleTap;
        let m = std::sync::Arc::new(Meters::new());
        let tap = MeterTap::new(m.clone());
        assert_eq!(
            tap.rate(),
            48_000,
            "a tap that has not rendered yet still meters"
        );

        let loud = [0.5f64, -0.75, 0.0, 0.0];
        let zero = [0.0f64; 4];
        let mut planar: [Option<&[f64]>; crate::dsp::SLOTS] = [None; crate::dsp::SLOTS];
        planar[3] = Some(&loud); // LFE -> In4
        tap.tap(&planar, &loud, &zero, 4);
        assert_eq!(m.peak(3), 0.75);
        assert_eq!(m.peak(8), 0.75, "the pair follows the input it was given");
        assert_eq!(m.peak(9), 0.0);
    }

    #[test]
    fn meter_tap_releases_at_the_rate_it_was_told() {
        use crate::pipeline::SampleTap;
        let m = std::sync::Arc::new(Meters::new());
        let tap = MeterTap::new(m.clone());
        tap.will_render(44_100);
        assert_eq!(tap.rate(), 44_100);

        let buf = [0.8f64; 8];
        let mut planar: [Option<&[f64]>; crate::dsp::SLOTS] = [None; crate::dsp::SLOTS];
        planar[0] = Some(&buf);
        tap.tap(&planar, &buf, &buf, 8);
        assert_eq!(m.peak(0), 0.8);

        // Silence next: the fall must use 44 100, not the 48 000 default.
        let quiet = [0.0f64; 8];
        planar[0] = Some(&quiet);
        tap.tap(&planar, &quiet, &quiet, 8);
        let at_441 = (0.8 * (-(8.0 / (METER_FALL_S * 44_100.0))).exp()) as f32;
        let at_480 = (0.8 * (-(8.0 / (METER_FALL_S * 48_000.0))).exp()) as f32;
        assert_eq!(m.peak(0).to_bits(), at_441.to_bits());
        assert_ne!(
            at_441.to_bits(),
            at_480.to_bits(),
            "the two are meant to differ"
        );
    }

    #[test]
    fn zero_rate_is_ignored_not_stored() {
        use crate::pipeline::SampleTap;
        let tap = MeterTap::new(std::sync::Arc::new(Meters::new()));
        tap.will_render(0);
        assert_eq!(
            tap.rate(),
            48_000,
            "a zero rate would divide the decay by zero"
        );
    }

    #[test]
    fn live_phase_correlation_tracks_in_phase_and_inverted_stereo() {
        let m = Meters::new();
        m.set_format(48_000.0, 4096);
        let empty: [Option<&[f64]>; crate::dsp::SLOTS] = [None; crate::dsp::SLOTS];
        let l: Vec<f64> = (0..4096)
            .map(|i| (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 48_000.0).sin())
            .collect();
        let inv: Vec<f64> = l.iter().map(|&x| -x).collect();
        for _ in 0..20 {
            m.observe_block(&empty, &l, &l, l.len());
        }
        assert!(
            m.correlation() > 0.99,
            "in-phase mono should approach +1, got {}",
            m.correlation()
        );
        m.reset();
        assert_eq!(m.correlation(), 0.0);
        for _ in 0..20 {
            m.observe_block(&empty, &l, &inv, l.len());
        }
        assert!(
            m.correlation() < -0.99,
            "inverted stereo should approach -1, got {}",
            m.correlation()
        );
    }

    /// The 18-slot display meters are additive: a height plane lights its own
    /// slot, and the ten plugin meters keep their values and indices.
    #[test]
    fn height_slots_are_metered_without_moving_the_ten() {
        let m = Meters::new();
        m.set_format(48_000.0, 4);
        let height = [0.5f64, -0.25, 0.0, 0.0];
        let dumb = [0.0f64; 4];
        let mut planar: [Option<&[f64]>; crate::dsp::SLOTS] = [None; crate::dsp::SLOTS];
        planar[crate::dsp::slot_of(crate::dsp::CH_TBL)] = Some(&height);
        m.observe_block(&planar, &dumb, &dumb, 4);
        // TBL is slot 15; the plugin's eight inputs map to other slots and must
        // stay dark, as must the TBL alias in that ten-entry table.
        assert_eq!(m.slot_peak(crate::dsp::slot_of(crate::dsp::CH_TBL)), 0.5);
        assert_eq!(
            m.slot_param(crate::dsp::slot_of(crate::dsp::CH_TBL)),
            level_to_param(0.5)
        );
        assert!(m.peaks().iter().all(|p| *p == 0.0), "{:?}", m.peaks());
        assert_eq!(m.slot_peaks().len(), crate::dsp::SLOTS);
        m.reset();
        assert_eq!(m.slot_peak(crate::dsp::slot_of(crate::dsp::CH_TBL)), 0.0);
    }

    /// A bed render's display rows are the same arithmetic as the ten plugin
    /// meters, slot for slot — this is what keeps the legacy card unchanged.
    #[test]
    fn bed_slot_levels_are_the_plugin_ten() {
        let m = Meters::new();
        m.set_format(48_000.0, 4);
        let planes: Vec<[f64; 4]> = (0..IN_SLOTS.len())
            .map(|k| [(k as f64 + 1.0) * 0.1, 0.0, 0.0, 0.0])
            .collect();
        let mut planar: [Option<&[f64]>; crate::dsp::SLOTS] = [None; crate::dsp::SLOTS];
        for (i, &slot) in IN_SLOTS.iter().enumerate() {
            planar[slot] = Some(&planes[i]);
        }
        let silence = [0.0f64; 4];
        m.observe_block(&planar, &silence, &silence, 4);
        for (i, &slot) in IN_SLOTS.iter().enumerate() {
            assert_eq!(m.slot_peak(slot), m.peak(i), "input {i} slot {slot}");
            assert_eq!(m.slot_param(slot), m.param(i), "input {i} slot {slot}");
        }
    }

    /// The Type II law is 24 dB in 2.8 s, and it must not depend on how often the
    /// display asks: a 60 fps GUI and a 1 kHz test loop have to agree inside the
    /// half-dB tolerance.
    #[test]
    fn ppm_type_ii_falls_24_db_in_2_8_seconds_at_any_update_rate() {
        let mut at_60 = PpmFollower::new(f64::NEG_INFINITY);
        at_60.update_db(0.0, 1.0 / 60.0);
        for _ in 0..168 {
            at_60.update_db(f64::NEG_INFINITY, 1.0 / 60.0);
        }
        assert!(
            (at_60.db() + 24.0).abs() < 0.5,
            "60 fps fall: {} dB, want -24 dB in 2.8 s",
            at_60.db()
        );

        let mut at_1k = PpmFollower::new(f64::NEG_INFINITY);
        at_1k.update_db(0.0, 1.0 / 1000.0);
        for _ in 0..2800 {
            at_1k.update_db(f64::NEG_INFINITY, 1.0 / 1000.0);
        }
        assert!(
            (at_1k.db() + 24.0).abs() < 0.5,
            "1 kHz fall: {} dB, want -24 dB in 2.8 s",
            at_1k.db()
        );
        assert!((PPM_TYPE_II_DB_PER_S - 8.571_428_571_428_571).abs() < 1e-12);
        assert!((PPM_TYPE_II_TAU_S - 1.013_353_791_107_587_4).abs() < 1e-12);
    }

    /// The Type II integration divergence, measured at the standard's own
    /// table points.
    ///
    /// IEC 60268-10 Type II under-indicates a 5 kHz burst by 2 dB at 10 ms,
    /// 4 dB at 5 ms, 9 dB at 1.5 ms and 17 dB at 0.5 ms. This follower has an
    /// instantaneous attack, so at every one of those durations it reads the
    /// true burst peak: 0 dB shortfall, i.e. exactly the table's amount high
    /// against a Type II QPPM. That is the documented bound this test pins.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_PPM_INTEGRATE_ATTACK=1` charges the bar 12 dB
    /// below its input, and every assertion here reds.
    #[test]
    fn ppm_attack_is_instant_and_the_type_ii_integration_divergence_is_bounded() {
        let level_db = -6.0;
        let dt = 0.0001; // 0.1 ms grid
        for (burst_ms, type_ii_db) in PPM_TYPE_II_BURST_SHORTFALL_DB {
            let mut f = PpmFollower::new(PPM_FLOOR_DB);
            let n = (burst_ms / 1000.0 / dt).round() as usize;
            for _ in 0..n {
                f.update_db(level_db, dt);
            }
            assert!(
                (f.db() - level_db).abs() < 0.05,
                "{burst_ms} ms burst: indication {:.3} dB, want the instant-attack true \
                 peak {level_db} dB (a Type II QPPM reads {:+.0} dB)",
                f.db(),
                type_ii_db
            );
        }
    }

    /// The peak hold holds for its window and then falls at the same rate; it never
    /// reads below the decaying bar it marks.
    #[test]
    fn ppm_peak_hold_holds_then_falls_and_never_dips_below_the_bar() {
        let mut f = PpmFollower::new(PPM_FLOOR_DB);
        f.update_db(0.0, 1.0 / 60.0);
        // 1.4 s of silence: the hold is still at the peak.
        for _ in 0..84 {
            f.update_db(f64::NEG_INFINITY, 1.0 / 60.0);
        }
        assert_eq!(f.hold_db(), 0.0, "hold fell inside its window");

        // Exhaust the last 0.1 s of the hold, then one second of fall.
        for _ in 0..6 {
            f.update_db(f64::NEG_INFINITY, 1.0 / 60.0);
        }
        let held = f.hold_db();
        for _ in 0..60 {
            f.update_db(f64::NEG_INFINITY, 1.0 / 60.0);
        }
        let want = held - PPM_TYPE_II_DB_PER_S;
        assert!(
            (f.hold_db() - want).abs() < 0.2,
            "hold after its window: {}, want {want}",
            f.hold_db()
        );
        assert!(f.hold_db() >= f.db() - 1e-9, "hold dipped below the bar");
    }

    /// The atomics keep the maximum of every block until the frame that reads it:
    /// two blocks between reads must not overwrite each other.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_LIMITER_LAST_BLOCK=1` makes the second block
    /// overwrite the first, and this test then reads 0.25 instead of 0.5.
    #[test]
    fn limiter_meters_keep_block_maxima_until_read() {
        let m = LimiterMeters::default();
        m.observe(&[0.5, 0.25], &[0.0, 0.0], &[0.4, 0.2]);
        m.observe(&[0.25, 1.0], &[3.0, 1.0], &[0.3, 0.9]);
        let r = m.take();
        assert_eq!(r.pre_tp_lin, [0.5, 1.0]);
        assert_eq!(r.gr_db, [3.0, 1.0]);
        assert_eq!(r.post_tp_lin, [0.4, 0.9]);
        assert_eq!(r.blocks, 2);
        assert_eq!(
            r.channels.len(),
            2,
            "the reading carries the block's layout"
        );
        assert_eq!(r.channels[0].pre_tp_lin, 0.5);
        assert_eq!(r.channels[1].gr_db, 1.0);

        let empty = m.take();
        assert_eq!(empty.blocks, 0, "the read must reset");
        assert_eq!(empty.pre_tp_lin, [0.0, 0.0]);
        assert!(
            empty
                .channels
                .iter()
                .all(|c| c.pre_tp_lin == 0.0 && c.gr_db == 0.0 && c.post_tp_lin == 0.0)
        );
    }

    /// Every render channel is carried, not only the first two, and a short
    /// slice pads with zero rather than inheriting a wider block's peaks.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_LIMITER_STEREO_ONLY=1` truncates the bank to two
    /// channels and the eight-channel assertions go red.
    #[test]
    fn limiter_meters_carry_every_channel_and_pad_short_slices() {
        let m = LimiterMeters::default();
        let pre: Vec<f32> = (1..=8).map(|c| c as f32 * 0.1).collect();
        let gr: Vec<f32> = (1..=8).map(|c| c as f32).collect();
        let post: Vec<f32> = (1..=8).map(|c| c as f32 * 0.05).collect();
        m.observe(&pre, &gr, &post);
        let r = m.take();
        assert_eq!(r.channels.len(), 8, "8-channel block lost its layout");
        for (c, ch) in r.channels.iter().enumerate() {
            assert_eq!(ch.pre_tp_lin, (c + 1) as f32 * 0.1);
            assert_eq!(ch.gr_db, (c + 1) as f32);
        }
        assert_eq!(
            r.pre_tp_lin,
            [0.1, 0.2],
            "the stereo mirror is channels 0..2"
        );

        // A short slice into the same bank: channel 0 only. The missing
        // channels are padded with zero, never with the previous window's value.
        m.observe(&[0.9], &[0.0], &[0.9]);
        let r = m.take();
        assert_eq!(
            r.channels.len(),
            8,
            "a short block must not shrink the bank"
        );
        assert_eq!(r.channels[0].pre_tp_lin, 0.9);
        for ch in r.channels.iter().skip(1) {
            assert_eq!(ch.pre_tp_lin, 0.0, "a padded channel went stale");
        }

        // clear() is the one way down; a new, narrower render starts clean.
        m.clear();
        m.observe(&[0.3, 0.4], &[0.0, 0.0], &[0.3, 0.4]);
        let narrow = m.take();
        assert_eq!(narrow.channels.len(), 2);
        assert_eq!(narrow.channels[1].pre_tp_lin, 0.4);

        // The engine's widest layout fits the bank.
        let wide: Vec<f32> = vec![0.25; crate::dsp::SLOTS];
        m.observe(&wide, &wide, &wide);
        assert_eq!(m.take().channels.len(), crate::dsp::SLOTS);
    }

    fn reading(channels: &[(f32, f32, f32)], blocks: u64) -> LimiterReading {
        let mut r = LimiterReading {
            blocks,
            ..LimiterReading::default()
        };
        for (c, &(pre, gr, post)) in channels.iter().enumerate() {
            if c < 2 {
                r.pre_tp_lin[c] = pre;
                r.gr_db[c] = gr;
                r.post_tp_lin[c] = post;
            }
            r.channels.push(LimiterChannel {
                pre_tp_lin: pre,
                gr_db: gr,
                post_tp_lin: post,
            });
        }
        r
    }

    /// The display banks obey the Type II law on telemetry: the reduction bank
    /// falls back to 0 dB at 8.571 dB/s, and the max readout latches until reset.
    #[test]
    fn limiter_display_tracks_reduction_and_latches_its_maximum() {
        let mut d = LimiterDisplay::default();
        d.consume(&reading(&[(1.0, 6.0, 0.5), (1.0, 6.0, 0.5)], 1), 1.0 / 60.0);
        assert!((d.reduction[0].db() - 6.0).abs() < 1e-9);
        assert!((d.max_reduction_db() - 6.0).abs() < 1e-9);
        // One second of silence: 8.571 dB of fall, floored at 0 dB.
        for _ in 0..60 {
            d.consume(&LimiterReading::default(), 1.0 / 60.0);
        }
        assert_eq!(d.reduction[0].db(), 0.0);
        assert!(
            (d.max_reduction_db() - 6.0).abs() < 1e-9,
            "the max readout is a latch, not a decaying bar"
        );
        d.reset();
        assert_eq!(d.max_reduction_db(), 0.0);
    }

    /// The latch that the rack's failing-peak marker reads is the maximum of
    /// every block in the frame window, not the last block: a quiet block after
    /// a loud one must not erase the loud one, and neither the ballistic fall
    /// nor a reset-free silence may lower it.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_DISPLAY_LAST_FRAME=1` overwrites the latch with
    /// the current reading, and the quiet block then reads -inf.
    #[test]
    fn limiter_display_latches_the_peak_of_the_window_not_the_last_block() {
        let mut d = LimiterDisplay::default();
        // One frame window: a loud first block (+3.5 dBTP linear 1.5) and a
        // quiet second block (0.1) arrive before the GUI consumes them. The
        // reading already holds the window maximum, and the hardest reduction
        // sits on channel 4 — outside the stereo pair the old latch read.
        d.consume(
            &reading(
                &[
                    (1.5, 0.0, 1.2),
                    (0.1, 0.0, 0.1),
                    (0.0, 0.0, 0.0),
                    (0.0, 9.0, 0.0),
                ],
                2,
            ),
            1.0 / 60.0,
        );
        let peak_in = d.peak_input_db(0);
        let peak_out = d.peak_output_db(0);
        assert!(
            (peak_in - 20.0 * 1.5_f64.log10()).abs() < 1e-9,
            "input latch is {peak_in} dB"
        );
        assert!(peak_out > 0.0, "output latch is {peak_out} dB");
        // Three seconds of silence: the bar and its hold fall, the latch does not.
        let silence = [(0.0, 0.0, 0.0); 4];
        for _ in 0..180 {
            d.consume(&reading(&silence, 1), 1.0 / 60.0);
        }
        assert!((d.peak_input_db(0) - peak_in).abs() < 1e-12);
        assert!((d.peak_output_db(0) - peak_out).abs() < 1e-12);
        assert!(
            (d.max_reduction_db() - 9.0).abs() < 1e-9,
            "a surround channel's reduction must reach the max latch"
        );
        d.reset();
        assert!(d.peak_input_db(0).is_infinite() && d.peak_input_db(0) < 0.0);
        assert!(d.peak_output_db(0).is_infinite() && d.peak_output_db(0) < 0.0);
    }

    /// A source hotter than 0 dBFS stays above 0 dB on the display: the rack's
    /// +6 dBTP scale must show it, not clamp it at full scale.
    #[test]
    fn limiter_display_shows_inputs_above_zero_dbfs() {
        let mut d = LimiterDisplay::default();
        // +12 dBFS is linear 3.981; +6.02 dBFS is 2.0.
        d.consume(&reading(&[(3.981_071_7, 0.0, 2.0)], 1), 1.0 / 60.0);
        assert!(d.input[0].db() > 11.9, "bar is {} dB", d.input[0].db());
        assert!(d.peak_input_db(0) > 11.9);
        assert!(d.output[0].db() > 6.0, "bar is {} dB", d.output[0].db());
    }

    /// The selector defaults are today's shipped behaviour: PPM Type II, a
    /// 1.5 s hold, and the -60..+6 dB scale. `new()` and
    /// `with_options(default())` must agree bit for bit over a varied sequence,
    /// so adding the selectors changed no reading.
    #[test]
    fn meter_options_default_to_the_shipped_ballistics() {
        let defaults = MeterOptions::default();
        assert_eq!(defaults.ppm_type, PpmType::Ii);
        assert_eq!(defaults.hold, MeterHold::OnePointFiveSeconds);
        assert_eq!(defaults.scale, MeterScale::FULL);
        assert_eq!(
            defaults.ppm_type.db_per_s().to_bits(),
            PPM_TYPE_II_DB_PER_S.to_bits()
        );
        assert_eq!(defaults.hold.seconds(), Some(PPM_HOLD_S));
        assert_eq!(defaults.scale.min_db, PPM_FLOOR_DB);
        assert_eq!(defaults.scale.max_db, 6.0);

        let mut legacy = PpmFollower::new(PPM_FLOOR_DB);
        let mut selected = PpmFollower::with_options(MeterOptions::default());
        let script = [
            (0.0, 1.0 / 60.0),
            (f64::NEG_INFINITY, 1.0 / 60.0),
            (-6.0, 1.0 / 30.0),
            (f64::NEG_INFINITY, 0.25),
            (-12.5, 1.0 / 120.0),
            (f64::NEG_INFINITY, 2.0),
        ];
        for &(input, dt) in &script {
            legacy.update_db(input, dt);
            selected.update_db(input, dt);
            assert_eq!(
                legacy.db().to_bits(),
                selected.db().to_bits(),
                "db diverged at {input} dB over {dt} s"
            );
            assert_eq!(
                legacy.hold_db().to_bits(),
                selected.hold_db().to_bits(),
                "hold diverged at {input} dB over {dt} s"
            );
        }
    }

    /// The PPM type selector picks the fall rate: IEC Type I falls 20 dB in
    /// 1.7 s, IEC Type II 24 dB in 2.8 s, and the documented project Fast rate
    /// 20 dB in 1.0 s. All three are measured over the same 1.7 s of silence.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_METER_PPM_TYPE_IGNORE=1` forces Type II, and
    /// the Type I and Fast assertions then red at -14.57 dB.
    #[test]
    fn ppm_type_selects_the_fall_rate() {
        fn fall_after_1_7_s(ppm_type: PpmType) -> f64 {
            let mut f = PpmFollower::with_options(MeterOptions {
                ppm_type,
                ..MeterOptions::default()
            });
            f.update_db(0.0, 1.0 / 60.0);
            for _ in 0..102 {
                f.update_db(f64::NEG_INFINITY, 1.0 / 60.0);
            }
            f.db()
        }
        let type_i = fall_after_1_7_s(PpmType::I);
        let type_ii = fall_after_1_7_s(PpmType::Ii);
        let fast = fall_after_1_7_s(PpmType::Fast);
        assert!(
            (type_i + 20.0).abs() < 0.5,
            "Type I fell {type_i} dB in 1.7 s"
        );
        assert!(
            (type_ii + 14.571_428_571_428_571).abs() < 0.5,
            "Type II fell {type_ii} dB in 1.7 s"
        );
        assert!((fast + 34.0).abs() < 0.5, "Fast fell {fast} dB in 1.7 s");
        assert!((PpmType::I.db_per_s() - 20.0 / 1.7).abs() < 1e-12);
        assert!((PpmType::Fast.db_per_s() - 20.0).abs() < 1e-12);
        // Fast is a project choice, not an IEC type: it is strictly faster than I.
        assert!(PpmType::Fast.db_per_s() > PpmType::I.db_per_s());
        assert_eq!(PpmType::Ii.label(), "PPM Type II (8.57 dB/s)");
    }

    /// The hold selector: the shipped 1.5 s window, or an infinite hold that
    /// only a louder peak (or reset) moves. The bar itself still falls.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_METER_HOLD_IGNORE=1` forces the 1.5 s window,
    /// and the infinite hold then falls to the floor within 10 s.
    #[test]
    fn meter_hold_selects_timed_or_infinite() {
        let mut timed = PpmFollower::with_options(MeterOptions::default());
        assert_eq!(timed.hold_seconds(), Some(PPM_HOLD_S));
        timed.update_db(-3.0, 1.0 / 60.0);
        for _ in 0..600 {
            timed.update_db(f64::NEG_INFINITY, 1.0 / 60.0);
        }
        assert!(
            timed.hold_db() < -3.0,
            "the 1.5 s hold stayed at {} dB after 10 s",
            timed.hold_db()
        );

        let mut infinite = PpmFollower::with_options(MeterOptions {
            hold: MeterHold::Infinite,
            ..MeterOptions::default()
        });
        assert_eq!(infinite.hold_seconds(), None);
        infinite.update_db(-3.0, 1.0 / 60.0);
        for _ in 0..600 {
            infinite.update_db(f64::NEG_INFINITY, 1.0 / 60.0);
        }
        assert_eq!(infinite.hold_db(), -3.0, "an infinite hold fell after 10 s");
        assert!(infinite.db() < -50.0, "the bar must still fall");
        infinite.update_db(-1.0, 1.0 / 60.0);
        assert_eq!(infinite.hold_db(), -1.0, "a louder peak moves the hold");
        infinite.reset();
        assert_eq!(infinite.hold_db(), PPM_FLOOR_DB);
    }

    /// The scale selector moves the bar's resting floor: a -40 dB input rests
    /// on the -36 dB rack scale's floor but is shown in full on the wide
    /// -60 dB scale.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_METER_SCALE_IGNORE=1` forces the -60..+6
    /// window, and the rack follower then reads -40 dB instead of -36 dB.
    #[test]
    fn meter_scale_selects_the_bar_floor() {
        let mut rack = PpmFollower::with_options(MeterOptions {
            scale: MeterScale::RACK,
            ..MeterOptions::default()
        });
        rack.update_db(-40.0, 1.0 / 60.0);
        assert_eq!(rack.floor_db(), -36.0);
        assert_eq!(
            rack.db(),
            -36.0,
            "a -40 dB input must rest on the -36 dB floor"
        );

        let mut full = PpmFollower::with_options(MeterOptions::default());
        full.update_db(-40.0, 1.0 / 60.0);
        assert_eq!(full.floor_db(), -60.0);
        assert_eq!(full.db(), -40.0);
    }

    /// The scale endpoints and inverse are exact, including the +6 dBTP top,
    /// and NaN reads the floor rather than poisoning egui geometry.
    #[test]
    fn meter_scale_maps_the_configured_window() {
        assert_eq!(MeterScale::FULL.to_param(-60.0), 0.0);
        assert_eq!(MeterScale::FULL.to_param(6.0), 1.0);
        assert_eq!(MeterScale::FULL.to_param(-100.0), 0.0);
        assert_eq!(MeterScale::FULL.to_param(12.0), 1.0);
        assert_eq!(MeterScale::FULL.to_param(f64::NAN), 0.0);
        let zero = MeterScale::FULL.to_param(0.0);
        assert!(
            (zero - 60.0f32 / 66.0).abs() < 1e-6,
            "0 dBFS sits at {zero}, want 60/66"
        );
        assert_eq!(MeterScale::FULL.from_param(0.0), -60.0);
        assert_eq!(MeterScale::FULL.from_param(1.0), 6.0);
        assert_eq!(MeterScale::FULL.from_param(f32::NAN), -60.0);
        assert_eq!(MeterScale::RACK.to_param(-36.0), 0.0);
        assert_eq!(MeterScale::RACK.to_param(6.0), 1.0);
        // The legacy -60..0 mapping agrees with `level_to_param` at its exact
        // floor, top, and midpoint; only the +6 top is new.
        assert_eq!(MeterScale::LEGACY.to_linear_param(0.001), 0.0);
        assert_eq!(MeterScale::LEGACY.to_linear_param(1.0), 1.0);
        assert_eq!(MeterScale::LEGACY.to_linear_param(0.0), 0.0);
        assert_eq!(MeterScale::LEGACY.to_linear_param(f32::NAN), 0.0);
        assert!(
            (MeterScale::LEGACY.to_linear_param(0.5) - level_to_param(0.5)).abs() < 1e-6,
            "legacy midpoint"
        );
    }

    /// Every leg must be off unless the value is an explicit `1`/`true`, so an
    /// all-zero sabotage matrix measures the shipped path.
    #[test]
    fn meter_sabotage_requires_an_explicit_affirmative() {
        assert!(sabotage_flag_enabled(Some("1")));
        assert!(sabotage_flag_enabled(Some("true")));
        for v in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
        ] {
            assert!(
                !sabotage_flag_enabled(v),
                "value {v:?} must not enable a sabotage leg"
            );
        }
    }

    // Red/green matrix (each test is red under the named leg, green without it):
    //   decay_matches_the_vst_formula                        -> METER_DECAY_TAU
    //   ppm_type_ii_falls_24_db_in_2_8_seconds_at_any_update_rate -> PPM_STEP_FALL
    //   ppm_peak_hold_holds_then_falls_and_never_dips_below_the_bar -> PPM_HOLD_OFF
    //   param_scale_matches_plugin                           -> METER_PARAM_FLOOR
    //   live_phase_correlation_tracks_in_phase_and_inverted_stereo -> METER_CORR_SIGN
    //   non_finite_samples_are_skipped                       -> METER_PEAK_CAST
    //   limiter_display_latches_the_peak_of_the_window_not_the_last_block
    //                                                        -> DISPLAY_MAX_FOLLOW,
    //                                                           DISPLAY_LAST_FRAME
    //   limiter_display_shows_inputs_above_zero_dbfs         -> DISPLAY_CLAMP_0DB
    //   limiter_meters_keep_block_maxima_until_read          -> LIMITER_LAST_BLOCK
    //   limiter_meters_carry_every_channel_and_pad_short_slices -> LIMITER_STEREO_ONLY
    //   direct_non_finite_peak_does_not_latch_full_scale     -> METER_NONFINITE_MAX
    //   a_missing_slot_decays_instead_of_freezing            -> METER_FREEZE_MISSING
    //   ppm_type_selects_the_fall_rate                       -> METER_PPM_TYPE_IGNORE
    //   meter_hold_selects_timed_or_infinite                 -> METER_HOLD_IGNORE
    //   meter_scale_selects_the_bar_floor                    -> METER_SCALE_IGNORE
    //   meter_options_default_to_the_shipped_ballistics      -> (none: this is the
    //                                                           unperturbed path)
    //   meter_scale_maps_the_configured_window               -> (pure mapping; none)
}
