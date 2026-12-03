//! Virtual bass enhancement (VBE): zero-latency, time-domain low-frequency extension.
//!
//! Clean-room implementation of the signal flow published in expired patent
//! **US5930373A** (Shashoua & Glotter, *Method and system for enhancing quality of
//! sound signal*; filed 1997-04-04, expired). The patent describes:
//!
//! 1. a frequency unit splitting the input into a low-frequency signal of interest
//!    and a high-frequency signal ([`Lr4`] low/high pass at [`VbeCfg::cutoff_hz`]);
//! 2. a residue-harmonics generator producing, for every fundamental in the low
//!    band, a sequence containing **at least three consecutive harmonics** of the
//!    primary group, with higher ("secondary") harmonics significantly lower;
//! 3. a loudness/dynamics stage matching the harmonic signal to the low band
//!    (the patent's upward compressor with `r ~= 0.75..0.80`; here the descendant
//!    soft-knee compressor plus soft limiter);
//! 4. a summation unit mixing the harmonics with the high-frequency signal, with
//!    the low band optionally kept ("Original Bass" in/out in the RBass lineage).
//!
//! ## Level-invariant harmonic generator
//!
//! The patent lists rectification, clipping, non-linear gain curves and higher-order
//! polynomials as known harmonic-generation techniques. This module uses an
//! envelope-normalised carrier followed by a **Chebyshev polynomial bank**:
//! with `u = sin(theta)`, `T_n(u)` is exactly the `n`-th harmonic (no fundamental,
//! no DC, no intermodulation products above `n` for a pure tone). Harmonic `n`
//! gets weight `10^(-decay_db_oct * log2(n/2) / 20)`, so the spectral decay is the
//! configured 3..=6 dB/octave *by construction*, and because the carrier is
//! divided by a linear envelope estimate and the envelope is re-applied, the
//! relative harmonic spectrum does not move with input level.
//!
//! `T_n` is bounded by 1 only on `[-1, 1]`; outside that interval it grows
//! hyperbolically (`T_6(1.25) ~= 32`). The sliding RMS estimate lags an attack,
//! so the normalised carrier can exceed 1 on a transient; `fit_domain` clamps it
//! back into the bank's valid domain before shaping, which bounds the harmonic
//! send by `drive * amplitude` without touching the steady-state response.
//!
//! ## Band and dynamics
//!
//! The harmonics pass through a 4th-order Linkwitz-Riley bandpass whose corners
//! sit `band_lo_oct..=band_hi_oct` octaves above `cutoff_hz` (default 1.0 and
//! 2.5). A soft-knee RMS compressor (quadratic knee, attack/release) and a C1
//! soft limiter shape the harmonic bell. Defaults leave a steady sine untouched:
//! the harmonic send is normalised so a full-scale sine peaks at -6 dBFS in the
//! band, below the -3 dBFS compressor threshold and its 6 dB knee.
//!
//! ## Latency and bypass
//!
//! Every stage is a causal IIR or a memoryless function: **zero added latency**,
//! no FFT and no delay line ([`Vbe::latency_samples`] is 0). With
//! `amount = 0` and `original_bass = 1` the module returns its input bit-exactly
//! while its internal state keeps running, so enabling it later is click-free.
//! With `enable = false` [`Vbe::process`] returns its input untouched.
//!
//! ## Sabotage
//!
//! Test-only `ABRAS_SABOTAGE_VBE=1` feeds the raw low band to the harmonic shaper
//! instead of the envelope-normalised carrier, so
//! `vbe_harmonic_levels_are_invariant_across_60_db_of_input` reds.
//! `ABRAS_SABOTAGE_VBE_DOMAIN=1` restores the template's +/-1.25 carrier clamp,
//! so `overdriven_attack_keeps_the_harmonic_send_within_the_drive_bound` reds.
//! Production builds compile both switches out.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for [`Vbe`] (one per channel).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VbeCfg {
    /// Opt-in flag; `false` is a bit-exact passthrough.
    pub enable: bool,
    /// Crossover frequency between the bass band and the dry upper band, in Hz
    /// (`20.0 ..= 300.0`, default `120.0`).
    pub cutoff_hz: f64,
    /// Wet harmonic send (`0.0 ..= 1.0`, default `0.5`); `0.0` with
    /// `original_bass = 1.0` is an exact bypass.
    pub amount: f64,
    /// Dry low-band level (`0.0 ..= 1.0`, default `1.0`): `1.0` keeps the
    /// original bass ("Original Bass In"), `0.0` removes it ("Out").
    pub original_bass: f64,
    /// Harmonic-generator drive in dB (`-24.0 ..= +24.0`, default `0.0`).
    pub drive_db: f64,
    /// Harmonic spectral decay in dB per octave (`3.0 ..= 6.0`, default `4.5`).
    pub decay_db_oct: f64,
    /// Highest harmonic generated, inclusive (`4 ..= 8`, default `6`, i.e. 2nd..6th).
    pub harmonics: u8,
    /// Lower bandpass corner in octaves above `cutoff_hz` (`0.5 ..= 2.0`, default `1.0`).
    pub band_lo_oct: f64,
    /// Upper bandpass corner in octaves above `cutoff_hz` (`1.5 ..= 4.0`, default `2.5`).
    pub band_hi_oct: f64,
    /// Envelope-normalisation time constant in ms (`5.0 ..= 500.0`, default `50.0`).
    pub env_ms: f64,
    /// Compressor threshold in dBFS RMS (`-60.0 ..= +12.0`, default `-3.0`).
    pub comp_threshold_db: f64,
    /// Compressor ratio (`1.0 ..= 20.0`, default `3.0`; `1.0` is transparent).
    pub comp_ratio: f64,
    /// Soft-knee width in dB (`0.0 ..= 24.0`, default `6.0`).
    pub comp_knee_db: f64,
    /// Compressor attack in ms (`0.1 ..= 100.0`, default `5.0`).
    pub comp_attack_ms: f64,
    /// Compressor release in ms (`1.0 ..= 1000.0`, default `120.0`).
    pub comp_release_ms: f64,
    /// Soft-limiter ceiling in dBFS (`-12.0 ..= +6.0`, default `0.0`).
    pub limit_db: f64,
    /// Output trim in dB (`-24.0 ..= +24.0`, default `0.0`).
    pub output_db: f64,
}

impl Default for VbeCfg {
    fn default() -> Self {
        Self {
            enable: false,
            cutoff_hz: 120.0,
            amount: 0.5,
            original_bass: 1.0,
            drive_db: 0.0,
            decay_db_oct: 4.5,
            harmonics: 6,
            band_lo_oct: 1.0,
            band_hi_oct: 2.5,
            env_ms: 50.0,
            comp_threshold_db: -3.0,
            comp_ratio: 3.0,
            comp_knee_db: 6.0,
            comp_attack_ms: 5.0,
            comp_release_ms: 120.0,
            limit_db: 0.0,
            output_db: 0.0,
        }
    }
}

impl VbeCfg {
    /// Check every range and the sample-rate-dependent band limits.
    pub fn validate(&self, sample_rate: u32) -> Result<(), VbeError> {
        if !(8_000..=768_000).contains(&sample_rate) {
            return Err(VbeError::Invalid(format!(
                "sample rate {sample_rate} Hz outside 8000..=768000"
            )));
        }
        if !finite_in(self.cutoff_hz, 20.0, 300.0) {
            return Err(VbeError::Invalid(format!(
                "cutoff_hz must be in 20..=300 Hz, got {}",
                self.cutoff_hz
            )));
        }
        if !finite_in(self.amount, 0.0, 1.0) {
            return Err(VbeError::Invalid(format!(
                "amount must be in 0..=1, got {}",
                self.amount
            )));
        }
        if !finite_in(self.original_bass, 0.0, 1.0) {
            return Err(VbeError::Invalid(format!(
                "original_bass must be in 0..=1, got {}",
                self.original_bass
            )));
        }
        if !finite_in(self.drive_db, -24.0, 24.0) {
            return Err(VbeError::Invalid(format!(
                "drive_db must be in -24..=+24 dB, got {}",
                self.drive_db
            )));
        }
        if !finite_in(self.decay_db_oct, 3.0, 6.0) {
            return Err(VbeError::Invalid(format!(
                "decay_db_oct must be in 3..=6 dB/oct, got {}",
                self.decay_db_oct
            )));
        }
        if !(4..=8).contains(&self.harmonics) {
            return Err(VbeError::Invalid(format!(
                "harmonics must be in 4..=8, got {}",
                self.harmonics
            )));
        }
        if !finite_in(self.band_lo_oct, 0.5, 2.0) {
            return Err(VbeError::Invalid(format!(
                "band_lo_oct must be in 0.5..=2.0, got {}",
                self.band_lo_oct
            )));
        }
        if !finite_in(self.band_hi_oct, 1.5, 4.0) {
            return Err(VbeError::Invalid(format!(
                "band_hi_oct must be in 1.5..=4.0, got {}",
                self.band_hi_oct
            )));
        }
        if self.band_hi_oct <= self.band_lo_oct {
            return Err(VbeError::Invalid(format!(
                "band_hi_oct ({}) must exceed band_lo_oct ({})",
                self.band_hi_oct, self.band_lo_oct
            )));
        }
        if !finite_in(self.env_ms, 5.0, 500.0) {
            return Err(VbeError::Invalid(format!(
                "env_ms must be in 5..=500 ms, got {}",
                self.env_ms
            )));
        }
        if !finite_in(self.comp_threshold_db, -60.0, 12.0) {
            return Err(VbeError::Invalid(format!(
                "comp_threshold_db must be in -60..=+12 dBFS, got {}",
                self.comp_threshold_db
            )));
        }
        if !finite_in(self.comp_ratio, 1.0, 20.0) {
            return Err(VbeError::Invalid(format!(
                "comp_ratio must be in 1..=20, got {}",
                self.comp_ratio
            )));
        }
        if !finite_in(self.comp_knee_db, 0.0, 24.0) {
            return Err(VbeError::Invalid(format!(
                "comp_knee_db must be in 0..=24 dB, got {}",
                self.comp_knee_db
            )));
        }
        if !finite_in(self.comp_attack_ms, 0.1, 100.0) {
            return Err(VbeError::Invalid(format!(
                "comp_attack_ms must be in 0.1..=100 ms, got {}",
                self.comp_attack_ms
            )));
        }
        if !finite_in(self.comp_release_ms, 1.0, 1000.0) {
            return Err(VbeError::Invalid(format!(
                "comp_release_ms must be in 1..=1000 ms, got {}",
                self.comp_release_ms
            )));
        }
        if !finite_in(self.limit_db, -12.0, 6.0) {
            return Err(VbeError::Invalid(format!(
                "limit_db must be in -12..=+6 dBFS, got {}",
                self.limit_db
            )));
        }
        if !finite_in(self.output_db, -24.0, 24.0) {
            return Err(VbeError::Invalid(format!(
                "output_db must be in -24..=+24 dB, got {}",
                self.output_db
            )));
        }
        let fs = sample_rate as f64;
        let band_hi = self.cutoff_hz * 2f64.powf(self.band_hi_oct);
        if band_hi >= 0.45 * fs {
            return Err(VbeError::Invalid(format!(
                "harmonic band top {band_hi:.1} Hz must stay below 0.45 * {fs:.0} Hz"
            )));
        }
        Ok(())
    }

    /// True when the processor can change a sample.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.enable && (self.amount > 0.0 || self.original_bass < 1.0)
    }

    /// One-line description for the render report.
    pub fn summary(&self) -> String {
        format!(
            "vbe fc={:.0}Hz amt={:.2} drive={:+.1}dB decay={:.1}dB/oct band={:.1}-{:.1}oct orig={:.2}",
            self.cutoff_hz,
            self.amount,
            self.drive_db,
            self.decay_db_oct,
            self.band_lo_oct,
            self.band_hi_oct,
            self.original_bass
        )
    }
}

fn finite_in(value: f64, lo: f64, hi: f64) -> bool {
    value.is_finite() && (lo..=hi).contains(&value)
}

/// Validation error for [`VbeCfg`] / [`Vbe::new`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum VbeError {
    #[error("vbe: {0}")]
    Invalid(String),
}

// ---------------------------------------------------------------------------
// Test-only sabotage switch
// ---------------------------------------------------------------------------

/// `true` only for an explicit `1`/`true`, so an all-zero sabotage matrix runs the
/// shipped path.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// `ABRAS_SABOTAGE_VBE=1`: feed the raw low band to the shaper instead of the
/// envelope-normalised carrier, so the level-invariance test reds.
#[cfg(test)]
fn sabotage_no_normalization() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_VBE").ok().as_deref()))
}

#[cfg(not(test))]
#[inline]
fn sabotage_no_normalization() -> bool {
    false
}

/// `ABRAS_SABOTAGE_VBE_DOMAIN=1`: restore the template's +/-1.25 carrier clamp,
/// where the Chebyshev polynomials grow hyperbolically, so
/// `overdriven_attack_keeps_the_harmonic_send_within_the_drive_bound` reds.
#[cfg(test)]
fn sabotage_domain_template_clamp() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_VBE_DOMAIN").ok().as_deref())
    })
}

#[cfg(not(test))]
#[inline]
fn sabotage_domain_template_clamp() -> bool {
    false
}

// ---------------------------------------------------------------------------
// Biquad / Linkwitz-Riley
// ---------------------------------------------------------------------------

/// Direct Form II transposed biquad in strict `f64`.
#[derive(Clone, Copy, Debug, Default)]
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
    /// 2nd-order Butterworth low-pass, bilinear transform with frequency prewarp.
    fn butter2_lpf(fc_hz: f64, fs: f64) -> Self {
        let fc = fc_hz.clamp(10.0, 0.45 * fs);
        let k = (PI * fc / fs).tan();
        let k2 = k * k;
        let sq2 = std::f64::consts::SQRT_2;
        let norm = 1.0 / (1.0 + sq2 * k + k2);
        let b0 = k2 * norm;
        Self {
            b0,
            b1: 2.0 * b0,
            b2: b0,
            a1: 2.0 * (k2 - 1.0) * norm,
            a2: (1.0 - sq2 * k + k2) * norm,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// 2nd-order Butterworth high-pass, bilinear transform with frequency prewarp.
    fn butter2_hpf(fc_hz: f64, fs: f64) -> Self {
        let fc = fc_hz.clamp(10.0, 0.45 * fs);
        let k = (PI * fc / fs).tan();
        let k2 = k * k;
        let sq2 = std::f64::consts::SQRT_2;
        let norm = 1.0 / (1.0 + sq2 * k + k2);
        Self {
            b0: norm,
            b1: -2.0 * norm,
            b2: norm,
            a1: 2.0 * (k2 - 1.0) * norm,
            a2: (1.0 - sq2 * k + k2) * norm,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// 4th-order Linkwitz-Riley filter: two identical 2nd-order Butterworth sections.
/// `LP + HP` is an allpass with flat magnitude; at the cutoff both branches are
/// -6.02 dB and in phase, which the crossover phase test checks.
#[derive(Clone, Copy, Debug)]
struct Lr4 {
    s1: Biquad,
    s2: Biquad,
}

impl Lr4 {
    fn lpf(fc: f64, fs: f64) -> Self {
        let b = Biquad::butter2_lpf(fc, fs);
        Self { s1: b, s2: b }
    }

    fn hpf(fc: f64, fs: f64) -> Self {
        let b = Biquad::butter2_hpf(fc, fs);
        Self { s1: b, s2: b }
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        self.s2.tick(self.s1.tick(x))
    }

    fn reset(&mut self) {
        self.s1.reset();
        self.s2.reset();
    }
}

// ---------------------------------------------------------------------------
// Envelope and harmonic shaper
// ---------------------------------------------------------------------------

/// One-pole RMS envelope on the low band.
///
/// The detector is linear in `x^2`, so for any input scaling `a * x` the
/// normalised carrier `low / envelope` is identical: the harmonic spectrum is
/// level-invariant by construction, not by a level-dependent calibration.
#[derive(Clone, Copy, Debug)]
struct RmsEnvelope {
    state: f64,
    coeff: f64,
}

impl RmsEnvelope {
    fn new(fs: f64, time_ms: f64) -> Self {
        let tau = (time_ms * 1e-3).max(1e-9);
        Self {
            state: 0.0,
            coeff: 1.0 - (-1.0 / (fs * tau)).exp(),
        }
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        self.state += (x * x - self.state) * self.coeff;
        self.state
    }

    /// Sine-calibrated amplitude: a steady sine of amplitude `a` reads `a`.
    #[inline]
    fn amplitude(&self) -> f64 {
        (2.0 * self.state.max(0.0)).sqrt()
    }

    fn reset(&mut self) {
        self.state = 0.0;
    }
}

/// Fit the envelope-normalised carrier into the Chebyshev bank's valid domain.
///
/// `T_n` is bounded by 1 only on `[-1, 1]`; outside it the polynomials grow
/// hyperbolically (`T_6(1.25) ~= 32`, `T_8(1.25) ~= 128`). A steady tone gives
/// `u = sin(theta)`, but the sliding RMS estimate lags an attack, so a transient
/// can ask for `|u| > 1`. Clamping keeps `|shape(u)| <= 1` — and therefore the
/// harmonic send inside its documented `drive * amplitude` bound — while the
/// clamp is inactive for every `|u| <= 1`, so the steady-state and small-signal
/// response are unchanged. A soft saturator was rejected: one that is the
/// identity on `[0, 1]` and C1 at 1 must overshoot past 1, which breaks the
/// `shape(1) = 1` bound the send documentation relies on.
#[inline]
fn fit_domain(u: f64) -> f64 {
    if sabotage_domain_template_clamp() {
        return u.clamp(-1.25, 1.25);
    }
    u.clamp(-1.0, 1.0)
}

/// Chebyshev polynomial bank: `T_n(sin theta)` is exactly the `n`-th harmonic,
/// so harmonic weights are the harmonic amplitudes for a unit carrier.
#[derive(Clone, Debug)]
struct HarmonicShaper {
    weights: Vec<f64>,
    norm: f64,
}

impl HarmonicShaper {
    fn new(decay_db_oct: f64, harmonics: u8) -> Self {
        let mut weights = Vec::with_capacity(usize::from(harmonics).saturating_sub(1));
        for n in 2..=usize::from(harmonics) {
            let octaves = (n as f64 / 2.0).log2();
            weights.push(10f64.powf(-decay_db_oct * octaves / 20.0));
        }
        let norm = weights.iter().sum::<f64>().max(f64::MIN_POSITIVE);
        Self { weights, norm }
    }

    /// Normalised so `shape(1.0) = 1.0` (the peak for `|u| <= 1` with positive
    /// weights). For `u = sin(theta)` harmonic `n` has amplitude `w_n / sum(w)`.
    ///
    /// The domain is `[-1, 1]`; callers must pass a fitted carrier (see
    /// [`fit_domain`]) because `T_n` grows hyperbolically outside it.
    #[inline]
    fn shape(&self, u: f64) -> f64 {
        let mut t_prev = 1.0; // T_0
        let mut t_curr = u; // T_1
        let mut y = 0.0;
        for &w in &self.weights {
            let t_next = 2.0 * u * t_curr - t_prev;
            y += w * t_next;
            t_prev = t_curr;
            t_curr = t_next;
        }
        y / self.norm
    }
}

// ---------------------------------------------------------------------------
// Dynamics
// ---------------------------------------------------------------------------

/// Static soft-knee gain law in dB. `knee_db > 0` is a quadratic knee between
/// `threshold - knee/2` and `threshold + knee/2`; the curve is C1 continuous at
/// both edges and monotone non-increasing.
fn soft_knee_gain_db(level_db: f64, threshold_db: f64, ratio: f64, knee_db: f64) -> f64 {
    let over = level_db - threshold_db;
    let slope = 1.0 / ratio - 1.0;
    if knee_db <= 0.0 {
        return if over <= 0.0 { 0.0 } else { over * slope };
    }
    let half = 0.5 * knee_db;
    if over <= -half {
        0.0
    } else if over >= half {
        over * slope
    } else {
        slope * (over + half).powi(2) / (2.0 * knee_db)
    }
}

/// Soft-knee RMS compressor with attack/release smoothing on the gain.
#[derive(Clone, Copy, Debug)]
struct SoftKneeCompressor {
    threshold_db: f64,
    ratio: f64,
    knee_db: f64,
    detector: f64,
    gain_db: f64,
    attack: f64,
    release: f64,
}

impl SoftKneeCompressor {
    fn new(cfg: &VbeCfg, fs: f64) -> Self {
        let attack = 1.0 - (-1.0 / (fs * cfg.comp_attack_ms.max(1e-3) * 1e-3)).exp();
        let release = 1.0 - (-1.0 / (fs * cfg.comp_release_ms.max(1e-3) * 1e-3)).exp();
        Self {
            threshold_db: cfg.comp_threshold_db,
            ratio: cfg.comp_ratio,
            knee_db: cfg.comp_knee_db,
            detector: 0.0,
            gain_db: 0.0,
            attack,
            release,
        }
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let sq = x * x;
        let coeff = if sq > self.detector {
            self.attack
        } else {
            self.release
        };
        self.detector += (sq - self.detector) * coeff;
        let level_db = if self.detector > 1e-24 {
            10.0 * self.detector.log10()
        } else {
            -240.0
        };
        let target = soft_knee_gain_db(level_db, self.threshold_db, self.ratio, self.knee_db);
        let coeff = if target < self.gain_db {
            self.attack
        } else {
            self.release
        };
        self.gain_db += (target - self.gain_db) * coeff;
        x * 10f64.powf(self.gain_db / 20.0)
    }

    /// Test probe of the compressor state; the processing path reads `gain_db`
    /// directly, so this accessor is compiled only for the dynamic-shaping tests.
    #[cfg(test)]
    fn gain_reduction_db(&self) -> f64 {
        self.gain_db
    }

    fn reset(&mut self) {
        self.detector = 0.0;
        self.gain_db = 0.0;
    }
}

/// C1 soft limiter: linear below `ceiling/2`, cubic Hermite knee to `ceiling`,
/// hard ceiling above it. `ceiling` is positive (validated at construction).
fn soft_limit(x: f64, ceiling: f64) -> f64 {
    let a = x.abs();
    let knee = 0.5 * ceiling;
    if a <= knee {
        return x;
    }
    if a >= ceiling {
        return x.signum() * ceiling;
    }
    let u = (a - knee) / (ceiling - knee);
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let y = h00 * knee + h10 * (ceiling - knee) + h01 * ceiling;
    x.signum() * y
}

// ---------------------------------------------------------------------------
// Processor
// ---------------------------------------------------------------------------

/// One-channel virtual bass enhancer. Zero added latency; all state is `f64`.
#[derive(Clone, Debug)]
pub struct Vbe {
    cfg: VbeCfg,
    lp: Lr4,
    hp: Lr4,
    band_hp: Lr4,
    band_lp: Lr4,
    env: RmsEnvelope,
    shaper: HarmonicShaper,
    comp: SoftKneeCompressor,
    drive: f64,
    ceiling: f64,
    output_gain: f64,
    /// Test-only tap: the pre-band-pass harmonic send, the envelope estimate
    /// that drove it, and the carrier the shaper actually saw (plus the raw
    /// request before [`fit_domain`]), for the overdrive-bound test.
    #[cfg(test)]
    last_send: f64,
    #[cfg(test)]
    last_amplitude: f64,
    #[cfg(test)]
    last_u: f64,
    #[cfg(test)]
    last_u_raw: f64,
}

impl Vbe {
    /// Build a processor for `sample_rate`. With `cfg.enable = false` the
    /// processor is inert and [`Vbe::process`] returns its input bit-exactly.
    pub fn new(cfg: VbeCfg, sample_rate: u32) -> Result<Self, VbeError> {
        cfg.validate(sample_rate)?;
        let fs = sample_rate as f64;
        let band_lo = cfg.cutoff_hz * 2f64.powf(cfg.band_lo_oct);
        let band_hi = cfg.cutoff_hz * 2f64.powf(cfg.band_hi_oct);
        Ok(Self {
            lp: Lr4::lpf(cfg.cutoff_hz, fs),
            hp: Lr4::hpf(cfg.cutoff_hz, fs),
            band_hp: Lr4::hpf(band_lo, fs),
            band_lp: Lr4::lpf(band_hi, fs),
            env: RmsEnvelope::new(fs, cfg.env_ms),
            shaper: HarmonicShaper::new(cfg.decay_db_oct, cfg.harmonics),
            comp: SoftKneeCompressor::new(&cfg, fs),
            drive: 10f64.powf(cfg.drive_db / 20.0),
            ceiling: 10f64.powf(cfg.limit_db / 20.0),
            output_gain: 10f64.powf(cfg.output_db / 20.0),
            #[cfg(test)]
            last_send: 0.0,
            #[cfg(test)]
            last_amplitude: 0.0,
            #[cfg(test)]
            last_u: 0.0,
            #[cfg(test)]
            last_u_raw: 0.0,
            cfg,
        })
    }

    /// Process one sample.
    ///
    /// `amount = 0` with `original_bass = 1` is a bit-exact bypass; the internal
    /// filters and detectors keep running so a later enable is click-free.
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        if !self.cfg.enable {
            return x;
        }
        let low = self.lp.tick(x);
        let high = self.hp.tick(x);

        self.env.tick(low);
        let amplitude = self.env.amplitude();
        let raw = if amplitude > 1e-12 {
            low / amplitude
        } else {
            0.0
        };
        let u = if amplitude > 1e-12 {
            if sabotage_no_normalization() {
                low
            } else {
                // Strictly inside the Chebyshev bank's valid domain: the
                // template clamps the raw carrier to +/-1.25, where T_n grows
                // hyperbolically and an attack overshoot explodes the send.
                fit_domain(raw)
            }
        } else {
            0.0
        };

        let mut wet = self.shaper.shape(u) * self.drive * amplitude;
        #[cfg(test)]
        {
            self.last_send = wet;
            self.last_amplitude = amplitude;
            self.last_u = u;
            self.last_u_raw = raw;
        }
        wet = self.band_lp.tick(self.band_hp.tick(wet));
        wet = self.comp.tick(wet);
        wet = soft_limit(wet, self.ceiling);

        if self.cfg.amount <= 0.0 && self.cfg.original_bass >= 1.0 {
            return x;
        }
        (high + self.cfg.original_bass * low + self.cfg.amount * wet) * self.output_gain
    }

    /// Process a block in place.
    pub fn process_block(&mut self, buf: &mut [f64]) {
        for sample in buf {
            *sample = self.process(*sample);
        }
    }

    /// Clear every filter, envelope and dynamics state.
    pub fn reset(&mut self) {
        self.lp.reset();
        self.hp.reset();
        self.band_hp.reset();
        self.band_lp.reset();
        self.env.reset();
        self.comp.reset();
    }

    /// Always zero: the module is causal IIR plus memoryless shaping.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        0
    }

    /// True when the processor can change a sample.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.cfg.is_active()
    }

    /// The configuration in force.
    #[inline]
    pub fn cfg(&self) -> &VbeCfg {
        &self.cfg
    }
}

/// Stereo convenience wrapper holding one independent [`Vbe`] per channel.
#[derive(Clone, Debug)]
pub struct VbeStereo {
    left: Vbe,
    right: Vbe,
}

impl VbeStereo {
    pub fn new(cfg: VbeCfg, sample_rate: u32) -> Result<Self, VbeError> {
        Ok(Self {
            left: Vbe::new(cfg, sample_rate)?,
            right: Vbe::new(cfg, sample_rate)?,
        })
    }

    /// Process equal-length channels in place (the shorter slice bounds the run).
    pub fn process(&mut self, left: &mut [f64], right: &mut [f64]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            *l = self.left.process(*l);
            *r = self.right.process(*r);
        }
    }

    pub fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
    }

    #[inline]
    pub fn latency_samples(&self) -> usize {
        0
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.left.is_active()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: u32 = 48_000;
    const FC: f64 = 120.0;

    fn db20(x: f64) -> f64 {
        20.0 * x.log10()
    }

    /// Single-bin DFT amplitude over a buffer holding an integer number of
    /// cycles of the analysis frequency (`cycles` per buffer).
    fn dft_amp(samples: &[f64], cycles: usize) -> f64 {
        let n = samples.len() as f64;
        let mut re = 0.0;
        let mut im = 0.0;
        for (i, &s) in samples.iter().enumerate() {
            let phase = 2.0 * PI * (cycles as f64) * (i as f64) / n;
            re += s * phase.cos();
            im -= s * phase.sin();
        }
        2.0 * re.hypot(im) / n
    }

    /// Single-bin DFT phase (same sign convention as [`dft_amp`]).
    fn dft_phase(samples: &[f64], cycles: usize) -> f64 {
        let n = samples.len() as f64;
        let mut re = 0.0;
        let mut im = 0.0;
        for (i, &s) in samples.iter().enumerate() {
            let phase = 2.0 * PI * (cycles as f64) * (i as f64) / n;
            re += s * phase.cos();
            im -= s * phase.sin();
        }
        im.atan2(re)
    }

    fn run_sine(vbe: &mut Vbe, freq: f64, amp: f64, seconds: f64) -> Vec<f64> {
        let n = (FS as f64 * seconds).round() as usize;
        let fs = FS as f64;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(vbe.process(amp * (2.0 * PI * freq * i as f64 / fs).sin()));
        }
        out
    }

    // ------------------------------------------------------------------
    // LR4 crossover
    // ------------------------------------------------------------------

    #[test]
    fn lr4_branches_are_phase_aligned_and_sum_flat_at_the_cutoff() {
        let fs = FS as f64;
        let mut lp = Lr4::lpf(FC, fs);
        let mut hp = Lr4::hpf(FC, fs);
        let n = 400 * 200; // 200 cycles at 120 Hz
        let mut lo = Vec::with_capacity(n);
        let mut hi = Vec::with_capacity(n);
        let mut sum = Vec::with_capacity(n);
        for i in 0..n {
            let x = (2.0 * PI * FC * i as f64 / fs).sin();
            let l = lp.tick(x);
            let h = hp.tick(x);
            lo.push(l);
            hi.push(h);
            sum.push(l + h);
        }
        // Settle 20 cycles, measure 160.
        let a = 400 * 20;
        let b = 400 * 180;
        let lo_amp = dft_amp(&lo[a..b], 160);
        let hi_amp = dft_amp(&hi[a..b], 160);
        assert!(
            db20(lo_amp / hi_amp).abs() < 0.01,
            "LR4 branches must both be -6.02 dB at the cutoff: LP {lo_amp}, HP {hi_amp}"
        );
        let lo_ph = dft_phase(&lo[a..b], 160);
        let hi_ph = dft_phase(&hi[a..b], 160);
        let dphi = (lo_ph - hi_ph + PI).rem_euclid(2.0 * PI) - PI;
        assert!(
            dphi.abs() < 1e-6,
            "LR4 branches must be in phase at the cutoff, got {dphi} rad"
        );
        let sum_amp = dft_amp(&sum[a..b], 160);
        assert!(
            (sum_amp - 1.0).abs() < 1e-6,
            "LR4 LP+HP must be an allpass of unity magnitude, got {sum_amp}"
        );
        println!(
            "LR4@{FC} Hz: LP {:.4} dB, HP {:.4} dB, phase diff {:.3e} rad, sum {:.6}",
            db20(lo_amp),
            db20(hi_amp),
            dphi,
            sum_amp
        );
    }

    #[test]
    fn lr4_sum_is_magnitude_flat_across_the_band() {
        let fs = FS as f64;
        for freq in [30.0, 60.0, 120.0, 240.0, 480.0, 1000.0, 4000.0] {
            let mut lp = Lr4::lpf(FC, fs);
            let mut hp = Lr4::hpf(FC, fs);
            let spc = (fs / freq).round() as usize;
            let n = spc * 120;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let x = (2.0 * PI * freq * i as f64 / fs).sin();
                out.push(lp.tick(x) + hp.tick(x));
            }
            let amp = dft_amp(&out[spc * 20..spc * 100], 80);
            assert!(
                db20(amp).abs() < 0.01,
                "LR4 sum deviation at {freq} Hz: {amp}"
            );
        }
    }

    // ------------------------------------------------------------------
    // Harmonic generator
    // ------------------------------------------------------------------

    #[test]
    fn chebyshev_shaper_emits_exactly_h2_through_h6_with_the_configured_decay() {
        for decay in [3.0, 4.5, 6.0] {
            let shaper = HarmonicShaper::new(decay, 6);
            let n = 4_800;
            let y: Vec<f64> = (0..n)
                .map(|i| shaper.shape((2.0 * PI * i as f64 / n as f64).sin()))
                .collect();
            let h = |k: usize| dft_amp(&y, k);
            assert!(h(1) < 1e-12, "T_n(sin) must not leak a fundamental");
            assert!(h(7) < 1e-12 && h(8) < 1e-12, "no harmonics above the bank");
            for k in 2..=6 {
                let expected = 10f64.powf(-decay * (k as f64 / 2.0).log2() / 20.0) / shaper.norm;
                assert!(
                    (h(k) - expected).abs() < 1e-12,
                    "decay {decay}: H{k} {} != {expected}",
                    h(k)
                );
            }
            let slope = db20(h(6) / h(2)) / (6f64 / 2.0).log2();
            assert!(
                (slope + decay).abs() < 1e-9,
                "configured {decay} dB/oct, measured {slope} dB/oct"
            );
        }
    }

    /// Closed-form Chebyshev polynomial of the first kind, `T_2..=T_8`.
    /// Independent of the recurrence in [`HarmonicShaper::shape`].
    fn cheb_closed(n: usize, x: f64) -> f64 {
        let x2 = x * x;
        match n {
            2 => 2.0 * x2 - 1.0,
            3 => 4.0 * x2 * x - 3.0 * x,
            4 => 8.0 * x2 * x2 - 8.0 * x2 + 1.0,
            5 => 16.0 * x2 * x2 * x - 20.0 * x2 * x + 5.0 * x,
            6 => 32.0 * x2 * x2 * x2 - 48.0 * x2 * x2 + 18.0 * x2 - 1.0,
            7 => 64.0 * x2 * x2 * x2 * x - 112.0 * x2 * x2 * x + 56.0 * x2 * x - 7.0 * x,
            8 => {
                128.0 * x2 * x2 * x2 * x2 - 256.0 * x2 * x2 * x2 + 160.0 * x2 * x2 - 32.0 * x2 + 1.0
            }
            _ => unreachable!("cheb_closed covers T_2..=T_8"),
        }
    }

    #[test]
    fn overdriven_attack_keeps_the_harmonic_send_within_the_drive_bound() {
        // 0.5 s of quiet 40 Hz settles a slow (200 ms) RMS detector; the signal
        // then jumps 4x at a zero crossing, so for most of the burst the raw
        // carrier low/amplitude asks for |u| ~ 4. The bank is bounded only on
        // [-1, 1]; the pre-fix +/-1.25 clamp drove shape(1.25) to ~9.8
        // (harmonics 6) and ~25.5 (harmonics 8), tens of times above the
        // documented send bound of drive * amplitude.
        for harmonics in [6u8, 8] {
            let cfg = VbeCfg {
                enable: true,
                amount: 1.0,
                original_bass: 0.0,
                env_ms: 200.0,
                harmonics,
                ..VbeCfg::default()
            };
            let mut vbe = Vbe::new(cfg, FS).expect("valid vbe cfg");
            let drive = 10f64.powf(cfg.drive_db / 20.0);
            let fs = FS as f64;
            let quiet_end = 24_000usize; // 0.5 s at 48 kHz = 20 cycles at 40 Hz
            let total = 36_000usize; // 0.25 s of 4x burst after the switch
            let mut worst_ratio = 0.0_f64;
            let mut worst_sample = 0usize;
            let mut peak_out = 0.0_f64;
            let mut max_abs_u = 0.0_f64;
            let mut max_abs_raw = 0.0_f64;
            let mut burst_abs_u = 0.0_f64;
            let mut burst_abs_raw = 0.0_f64;
            for i in 0..total {
                let amp = if i < quiet_end { 0.05 } else { 0.2 };
                let x = amp * (2.0 * PI * 40.0 * i as f64 / fs).sin();
                let y = vbe.process(x);
                assert!(y.is_finite(), "VBE output must stay finite at sample {i}");
                assert!(
                    y.abs() <= vbe.ceiling * (1.0 + 1e-12),
                    "the soft limiter must bound the output: {y} at sample {i}"
                );
                if vbe.last_amplitude > 1e-9 {
                    let ratio = vbe.last_send.abs() / (drive * vbe.last_amplitude);
                    if ratio > worst_ratio {
                        worst_ratio = ratio;
                        worst_sample = i;
                    }
                    max_abs_u = max_abs_u.max(vbe.last_u.abs());
                    max_abs_raw = max_abs_raw.max(vbe.last_u_raw.abs());
                    if i >= quiet_end {
                        burst_abs_u = burst_abs_u.max(vbe.last_u.abs());
                        burst_abs_raw = burst_abs_raw.max(vbe.last_u_raw.abs());
                    }
                }
                peak_out = peak_out.max(y.abs());
            }
            println!(
                "4x overdrive, harmonics {harmonics}: peak |send|/(drive*amp) = {worst_ratio:.3} at sample {worst_sample}, max |u| = {max_abs_u:.6} (raw request {max_abs_raw:.3}; burst max |u| = {burst_abs_u:.6}, burst raw request {burst_abs_raw:.3}), peak |out| = {peak_out:.6}"
            );
            assert!(
                worst_ratio <= 1.0 + 1e-9,
                "harmonic send exceeded its documented drive*amplitude bound: ratio {worst_ratio:.3} at sample {worst_sample} (harmonics {harmonics})"
            );
        }
    }

    #[test]
    fn small_signal_shaper_response_is_unchanged_by_the_domain_fit() {
        // The fit must be exactly transparent across the polynomial's domain:
        // every steady-state carrier value passes through bit-identically.
        for &u in &[-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0] {
            assert_eq!(
                fit_domain(u).to_bits(),
                u.to_bits(),
                "fit_domain must be the identity at {u}"
            );
        }
        // Outside it the carrier is bounded without being reversed, and the
        // 0..1 drive law stays monotone over the full input range.
        assert_eq!(fit_domain(1.25), 1.0);
        assert_eq!(fit_domain(-4.0), -1.0);
        assert_eq!(fit_domain(f64::INFINITY), 1.0);
        assert_eq!(fit_domain(f64::NEG_INFINITY), -1.0);
        let mut prev = f64::NEG_INFINITY;
        let mut u = -4.0;
        while u <= 4.0 {
            let fitted = fit_domain(u);
            assert!(
                fitted >= prev,
                "fit_domain must not fall: {prev} -> {fitted}"
            );
            prev = fitted;
            u += 0.001;
        }

        // Small-signal harmonic weights: shape(0.5) must still equal the
        // closed-form weighted Chebyshev sum for every configured decay/bank.
        for decay in [3.0, 4.5, 6.0] {
            for harmonics in [4u8, 6, 8] {
                let shaper = HarmonicShaper::new(decay, harmonics);
                let mut weights = Vec::new();
                for n in 2..=usize::from(harmonics) {
                    weights.push(10f64.powf(-decay * (n as f64 / 2.0).log2() / 20.0));
                }
                let norm: f64 = weights.iter().sum();
                let expected: f64 = weights
                    .iter()
                    .enumerate()
                    .map(|(k, w)| w * cheb_closed(k + 2, 0.5))
                    .sum::<f64>()
                    / norm;
                let actual = shaper.shape(0.5);
                assert!(
                    (actual - expected).abs() < 1e-12,
                    "decay {decay}, harmonics {harmonics}: shape(0.5) {actual} != {expected}"
                );
                assert!((shaper.shape(1.0) - 1.0).abs() < 1e-12);
            }
        }
        // Pinned pre-fix value for the default bank (measured before the
        // domain fix): the small-signal response must not move.
        let shaper = HarmonicShaper::new(4.5, 6);
        assert!(
            (shaper.shape(0.5) - (-0.257_565_538_176_570_85)).abs() < 1e-15,
            "default shape(0.5) moved: {}",
            shaper.shape(0.5)
        );
    }

    #[test]
    fn vbe_harmonic_levels_are_invariant_across_60_db_of_input() {
        let mut rows: Vec<[f64; 4]> = Vec::new();
        for level_db in [-60.0, -20.0, 0.0] {
            let amp = 10f64.powf(level_db / 20.0);
            let cfg = VbeCfg {
                enable: true,
                amount: 1.0,
                original_bass: 0.0,
                ..VbeCfg::default()
            };
            let mut vbe = Vbe::new(cfg, FS).expect("valid vbe cfg");
            let out = run_sine(&mut vbe, FC, amp, 1.5);
            let a = 48_000;
            let b = a + 24_000; // 60 cycles at 120 Hz
            let fund = dft_amp(&out[a..b], 60);
            let mut row = [0.0; 4];
            for (i, k) in (2..=5).enumerate() {
                row[i] = db20(dft_amp(&out[a..b], 60 * k) / fund);
            }
            rows.push(row);
            println!(
                "level {level_db:+.0} dBFS: H2 {:+.3} H3 {:+.3} H4 {:+.3} H5 {:+.3} dB re fundamental",
                row[0], row[1], row[2], row[3]
            );
        }
        for k in 0..4 {
            let min = rows.iter().map(|r| r[k]).fold(f64::INFINITY, f64::min);
            let max = rows.iter().map(|r| r[k]).fold(f64::NEG_INFINITY, f64::max);
            assert!(
                max - min < 0.05,
                "H{} drifts {:.3} dB across 60 dB of input",
                k + 2,
                max - min
            );
        }
    }

    #[test]
    fn vbe_in_band_harmonics_decay_within_three_to_six_db_per_octave() {
        let cfg = VbeCfg {
            enable: true,
            amount: 1.0,
            original_bass: 0.0,
            ..VbeCfg::default()
        };
        let mut vbe = Vbe::new(cfg, FS).expect("valid vbe cfg");
        let out = run_sine(&mut vbe, FC, 1.0, 1.5);
        let a = 48_000;
        let b = a + 24_000;
        let h3 = dft_amp(&out[a..b], 60 * 3);
        let h4 = dft_amp(&out[a..b], 60 * 4);
        assert!(h3 > 1e-5 && h4 > 1e-5, "harmonics must be present");
        let slope = db20(h4 / h3) / (4f64 / 3.0).log2();
        println!(
            "full chain @ {FC} Hz: H3 {:.3} dB, H4 {:.3} dB, H3->H4 {slope:+.3} dB/oct",
            db20(h3),
            db20(h4)
        );
        assert!(
            (-6.0..=-3.0).contains(&slope),
            "in-band H3->H4 slope {slope:.3} dB/oct outside 3..=6"
        );
    }

    // ------------------------------------------------------------------
    // Dynamics
    // ------------------------------------------------------------------

    #[test]
    fn soft_knee_gain_law_is_monotonic_and_c1_at_the_knee_edges() {
        let (threshold, ratio, knee) = (-12.0, 4.0, 6.0);
        let g = |level: f64| soft_knee_gain_db(level, threshold, ratio, knee);
        let slope = 1.0 / ratio - 1.0;
        assert_eq!(g(-30.0), 0.0, "below the knee the law is transparent");
        assert!((g(-9.0) - slope * 3.0).abs() < 1e-12, "upper knee edge");
        assert!((g(0.0) - slope * 12.0).abs() < 1e-12, "above the knee");
        let mut prev = 0.0;
        let mut level = -40.0;
        while level <= 20.0 {
            let cur = g(level);
            assert!(
                cur <= prev + 1e-12,
                "gain law must not rise: {prev} -> {cur} at {level} dB"
            );
            prev = cur;
            level += 0.05;
        }
        for edge in [-15.0, -9.0] {
            let left = g(edge - 1e-9);
            let right = g(edge + 1e-9);
            assert!(
                (left - right).abs() < 1e-8,
                "gain law jumps at the knee edge {edge}: {left} vs {right}"
            );
        }
    }

    #[test]
    fn compressor_reduces_hot_harmonics_and_leaves_quiet_ones_alone() {
        let cfg = VbeCfg {
            comp_threshold_db: -20.0,
            comp_ratio: 4.0,
            comp_knee_db: 6.0,
            ..VbeCfg::default()
        };
        let run = |level_db: f64| {
            let mut comp = SoftKneeCompressor::new(&cfg, FS as f64);
            let amp = 10f64.powf(level_db / 20.0);
            let fs = FS as f64;
            for i in 0..48_000 {
                let _ = comp.tick(amp * (2.0 * PI * 440.0 * i as f64 / fs).sin());
            }
            comp.gain_reduction_db()
        };
        let quiet = run(-40.0);
        let hot = run(0.0);
        println!("compressor GR: -40 dBFS {quiet:+.3} dB, 0 dBFS {hot:+.3} dB");
        assert!(
            quiet > -0.1,
            "quiet sine must pass uncompressed: {quiet} dB"
        );
        assert!(hot < -8.0, "hot sine must be compressed: {hot} dB");
        assert!(hot < quiet);
    }

    #[test]
    fn soft_limiter_is_linear_below_the_knee_and_bounded_above() {
        let ceiling = 1.0;
        assert_eq!(soft_limit(0.4, ceiling), 0.4);
        assert!((soft_limit(0.75, ceiling) - 0.75).abs() < 0.5);
        assert!(soft_limit(1.0, ceiling) <= ceiling);
        assert!(soft_limit(8.0, ceiling) <= ceiling);
        assert!((soft_limit(8.0, ceiling) - ceiling).abs() < 1e-12);
        let mut prev = 0.0;
        let mut x = 0.0;
        while x <= 1.5 {
            let y = soft_limit(x, ceiling);
            assert!(y >= prev - 1e-12, "soft limiter must be monotone");
            prev = y;
            x += 0.001;
        }
    }

    // ------------------------------------------------------------------
    // Latency, bypass and band routing
    // ------------------------------------------------------------------

    #[test]
    fn impulse_response_starts_at_sample_zero() {
        let cfg = VbeCfg {
            enable: true,
            amount: 1.0,
            original_bass: 0.0,
            ..VbeCfg::default()
        };
        let mut vbe = Vbe::new(cfg, FS).expect("valid vbe cfg");
        let y0 = vbe.process(1.0);
        assert!(
            y0.abs() > 1e-6,
            "first output sample must respond at zero lag, got {y0}"
        );
        assert_eq!(vbe.latency_samples(), 0);
    }

    #[test]
    fn disabled_vbe_is_bit_exact() {
        let mut vbe = Vbe::new(VbeCfg::default(), FS).expect("valid vbe cfg");
        assert!(!vbe.is_active());
        for x in [-0.75, 0.0, 0.3, 1.0] {
            assert_eq!(vbe.process(x).to_bits(), x.to_bits());
        }
    }

    #[test]
    fn unity_mix_with_original_bass_in_is_bit_exact_bypass() {
        let cfg = VbeCfg {
            enable: true,
            amount: 0.0,
            original_bass: 1.0,
            ..VbeCfg::default()
        };
        let mut vbe = Vbe::new(cfg, FS).expect("valid vbe cfg");
        let mut x: f64 = 0.314_159;
        for _ in 0..1_000 {
            x = (x * std::f64::consts::GOLDEN_RATIO).sin() * 0.9;
            assert_eq!(vbe.process(x).to_bits(), x.to_bits());
        }
    }

    #[test]
    fn original_bass_out_rejects_the_low_band() {
        let cfg = VbeCfg {
            enable: true,
            amount: 0.0,
            original_bass: 0.0,
            ..VbeCfg::default()
        };
        let mut vbe = Vbe::new(cfg, FS).expect("valid vbe cfg");
        let out = run_sine(&mut vbe, 40.0, 1.0, 1.5);
        let low = dft_amp(&out[48_000..72_000], 20); // 0.5 s at 40 Hz
        assert!(
            low < 0.02,
            "40 Hz must be rejected by the LR4 high-pass: {low}"
        );
        let mut vbe2 = Vbe::new(cfg, FS).expect("valid vbe cfg");
        let out2 = run_sine(&mut vbe2, 1000.0, 1.0, 1.5);
        let high = dft_amp(&out2[48_000..72_000], 500);
        assert!(
            db20(high).abs() < 0.05,
            "1 kHz must pass the LR4 high-pass, got {high}"
        );
    }

    #[test]
    fn dc_is_rejected_when_the_dry_low_band_is_out() {
        let cfg = VbeCfg {
            enable: true,
            amount: 0.0,
            original_bass: 0.0,
            ..VbeCfg::default()
        };
        let mut vbe = Vbe::new(cfg, FS).expect("valid vbe cfg");
        let mut last = 0.0;
        for _ in 0..24_000 {
            last = vbe.process(1.0);
        }
        assert!(
            last.abs() < 1e-6,
            "DC must not survive the high-pass: {last}"
        );
    }

    #[test]
    fn stereo_wrapper_processes_both_channels() {
        let cfg = VbeCfg {
            enable: true,
            amount: 0.5,
            ..VbeCfg::default()
        };
        let mut stereo = VbeStereo::new(cfg, FS).expect("valid vbe cfg");
        let mut left: Vec<f64> = (0..4_800)
            .map(|i| (2.0 * PI * 120.0 * i as f64 / FS as f64).sin())
            .collect();
        let mut right: Vec<f64> = (0..4_800)
            .map(|i| (2.0 * PI * 80.0 * i as f64 / FS as f64).sin())
            .collect();
        let left0 = left.clone();
        let right0 = right.clone();
        stereo.process(&mut left, &mut right);
        assert!(left.iter().zip(&left0).any(|(a, b)| (a - b).abs() > 1e-12));
        assert!(
            right
                .iter()
                .zip(&right0)
                .any(|(a, b)| (a - b).abs() > 1e-12)
        );
        assert_eq!(stereo.latency_samples(), 0);
    }

    // ------------------------------------------------------------------
    // Validation and sabotage semantics
    // ------------------------------------------------------------------

    #[test]
    fn validation_rejects_out_of_range_configuration() {
        let base = VbeCfg {
            enable: true,
            ..VbeCfg::default()
        };
        for bad in [
            VbeCfg {
                cutoff_hz: 10.0,
                ..base
            },
            VbeCfg {
                decay_db_oct: 2.0,
                ..base
            },
            VbeCfg {
                harmonics: 3,
                ..base
            },
            VbeCfg {
                band_hi_oct: 0.5,
                ..base
            },
            VbeCfg {
                amount: 1.5,
                ..base
            },
        ] {
            assert!(Vbe::new(bad, FS).is_err(), "must reject {bad:?}");
        }
        assert!(Vbe::new(base, 4_000).is_err(), "must reject a 4 kHz rate");
        assert!(
            Vbe::new(
                VbeCfg {
                    cutoff_hz: 300.0,
                    band_hi_oct: 4.0,
                    ..base
                },
                8_000
            )
            .is_err(),
            "band top must stay below 0.45 fs"
        );
    }

    #[test]
    fn sabotage_switch_is_affirmative_only() {
        for on in [Some("1"), Some("true")] {
            assert!(sabotage_flag_enabled(on), "{on:?} must enable the leg");
        }
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
        ] {
            assert!(!sabotage_flag_enabled(off), "{off:?} must disable the leg");
        }
    }
}
