//! INTENSITY-style multi-scale Retinex micro-detail enhancer (clean-room).
//!
//! ## Behavioral reference
//!
//! * Zynaptiq INTENSITY 2 (US11079418 / EP3271736B1) — sample-accurate feature
//!   tracking across adjacent bands without FFT-smeared transients. This module
//!   realizes the same behavior with a zero-lookahead minimum-phase IIR bank and
//!   per-sample envelope tracking: no FFT, no block buffering.
//! * Jobson, Rahman & Woodell, "A Multiscale Retinex for Bridging the Gap Between
//!   Color Images and the Human Observation of Scenes", *IEEE Trans. Image
//!   Processing* 6(7):965–976, 1997. The Multi-Scale Retinex is
//!   `R = Σ_n w_n · [log I − log(F_n * I)]` with three scales and equal weights
//!   (the paper fixes σ = 15, 80 and 250 px for 512×512 frames; Petro, Sbert &
//!   Morel, *Image Processing On Line* 4 (2014) 71–88, restates the same formula
//!   and constants). The logarithm is placed after the surround, as the authors
//!   found preferable.
//!
//! No proprietary code was read or copied; the mapping below is derived from the
//! published Retinex equations.
//!
//! ## Image → audio mapping
//!
//! | Retinex (image)             | this module (audio)                                    |
//! |-----------------------------|--------------------------------------------------------|
//! | intensity `I(x,y)`          | per-band envelope of a 24-band ERB-spaced biquad bank  |
//! | Gaussian surround `F_n * I` | asymmetric one-pole envelope follower, 3 time scales   |
//! | spatial Gaussian            | Gaussian kernel across adjacent ERB bands              |
//! | `log R = log I − log L`     | `r_b = 20log10(env_fast) − Σ_n w_n 20log10(env_n)`     |
//! | MSR gain/offset             | `g_b = max_boost · intensity · bias_b · tanh(r_b/range)` |
//! | display clipping            | ADAA2 soft-knee clipper ([`crate::limiter`])           |
//!
//! The three MSR surrounds are the medium (15/80 ms), slow (60/400 ms) and very
//! slow (150/1500 ms) envelope followers; the "current intensity" is the fast
//! (0.2/1.5 ms) follower, so `r_b` is positive on an onset and negative on the
//! trailing edge. The gain is signed (`tanh` of `r_b`), exactly as MSR adds a
//! signed log-reflectance: transients are lifted and their decay is tucked, which
//! is a contrast operation rather than a broadband level boost.
//!
//! ## Low latency
//!
//! The analysis bank and the synthesis cascade are sample-by-sample recursions;
//! the only latency is the 1-sample delay of the [`AdaaClipper`] output stage
//! ([`RETINEX_LATENCY_SAMPLES`]). The ERB band filters are minimum-phase RBJ
//! biquads (poles inside the unit circle, zeros on it), and the synthesis is a
//! cascade of minimum-phase peaking biquads whose coefficient set is the exact
//! identity whenever a band's detail term is zero; the filter state is preserved
//! across that transition, so a smoothed gain crossing zero decays smoothly
//! instead of stepping.
//!
//! ## Statistical outlier guard
//!
//! Three layers keep silence, hiss and isolated outliers from exploding:
//!
//! 1. an absolute silence gate on the broadband power estimate (the gain is
//!    exactly unity below `silence_gate_db`);
//! 2. winsorization of `r_b` to ±4·`detail_range_db` and the saturating `tanh`
//!    curve, so a single outlier bin cannot demand unbounded gain;
//! 3. a long-term (300 ms) statistic of the applied linear gain, removed in
//!    full: sustained hiss or a sustained timbre returns to unity while
//!    genuinely transient detail keeps its lift.
//!
//! The output stage is a soft-knee clipper with an asymptotic ceiling of 1.0.
//!
//! ## SABOTAGE
//!
//! `ABRAS_SABOTAGE_RETINEX=1` restores the plausible pre-audit behavior of the
//! core invariant — a single fast surround instead of the multi-scale one, which
//! collapses `r_b` to zero and disables the detail path. The
//! `retinex_separates_micro_texture_from_macro_dynamics` test must go red under
//! that flag. `ABRAS_SABOTAGE_RETINEX_ZERO_STATE=1` restores the state-clearing
//! identity assignment at a zero band gain, so
//! `zero_gain_update_preserves_the_synth_filter_state` reds. Production builds
//! compile both switches out.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::limiter::AdaaClipper;
use crate::unmask::{cam_to_hz, hz_to_cam};

/// Number of ERB-spaced analysis/synthesis bands (the brief's 16–32 range).
pub const RETINEX_BANDS: usize = 24;

/// Algorithmic latency of the enhancer when engaged: the [`AdaaClipper`] output
/// stage's single-sample delay. The analysis and synthesis recursions are causal
/// and add no lookahead.
pub const RETINEX_LATENCY_SAMPLES: usize = 1;

/// Lowest band center in Hz.
pub const RETINEX_LOW_HZ: f64 = 55.0;
/// Nominal highest band center in Hz (clamped below Nyquist at low rates).
pub const RETINEX_HIGH_HZ: f64 = 16_000.0;

/// Control-rate hop in samples (≈0.67 ms at 48 kHz).
const HOP: usize = 32;

/// Fast ("current intensity") envelope attack, seconds.
const FAST_ATTACK_S: f64 = 0.000_2;
/// Fast envelope release, seconds.
const FAST_RELEASE_S: f64 = 0.001_5;
/// Medium MSR surround attack, seconds.
const MED_ATTACK_S: f64 = 0.015;
/// Medium MSR surround release, seconds.
const MED_RELEASE_S: f64 = 0.080;
/// Slow MSR surround attack, seconds.
const SLOW_ATTACK_S: f64 = 0.060;
/// Slow MSR surround release, seconds.
const SLOW_RELEASE_S: f64 = 0.400;
/// Very-slow MSR surround attack, seconds.
const VSLOW_ATTACK_S: f64 = 0.150;
/// Very-slow MSR surround release, seconds.
const VSLOW_RELEASE_S: f64 = 1.500;

/// Equal MSR scale weights (`w_n = 1/3` in Jobson et al. 1997).
const MSR_WEIGHTS: [f64; 3] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];

/// Cross-band Gaussian radius in bands.
const GAUSS_RADIUS: usize = 3;
/// Cross-band Gaussian standard deviation in bands.
const GAUSS_SIGMA_BANDS: f64 = 1.2;

/// Long-term gain-statistic time constant, seconds.
const GAIN_MEAN_TAU_S: f64 = 0.30;
/// Exponent of the long-term gain statistic removed from the applied gain.
/// `1.0` makes the sustained gain exactly unity in the mean: a hiss floor or a
/// steady timbre returns to neutral, while detail faster than the 300 ms
/// statistic keeps its lift.
const GAIN_MEAN_REMOVAL: f64 = 1.0;
/// Coefficient-smoothing time constant, seconds.
const GAIN_SMOOTH_TAU_S: f64 = 0.008;
/// Broadband power-estimate time constant for the silence gate, seconds.
const GATE_TAU_S: f64 = 0.10;

/// Values below this magnitude are flushed to zero, keeping decay tails and
/// digital silence exactly zero (and free of denormal work).
const DENORMAL_FLOOR: f64 = 1e-30;

/// Envelope floor used before the logarithm: −240 dBFS.
const ENV_FLOOR: f64 = 1e-12;

/// Soft-clip knee: below this magnitude the output stage is a 1-sample delay.
const CLIP_KNEE: f64 = 0.85;
/// Soft-clip asymptotic ceiling.
const CLIP_CEILING: f64 = 1.0;

/// Test-only sabotage predicate, read once per process.
#[cfg(test)]
fn sabotage_env(name: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok("1") | Ok("true"))
}

/// `ABRAS_SABOTAGE_RETINEX=1`: replace the multi-scale MSR surround with the
/// fast follower itself, collapsing the detail term to zero.
#[cfg(test)]
fn retinex_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_RETINEX"))
}

#[cfg(not(test))]
fn retinex_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_RETINEX_ZERO_STATE=1`: restore the state-clearing identity
/// assignment on the zero-gain branch, so
/// `zero_gain_update_preserves_the_synth_filter_state` reds.
#[cfg(test)]
fn retinex_zero_state_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_RETINEX_ZERO_STATE"))
}

#[cfg(not(test))]
#[inline]
fn retinex_zero_state_sabotage() -> bool {
    false
}

/// Configuration for the multi-scale Retinex detail enhancer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RetinexCfg {
    /// Opt-in flag (default `false` so the stock chain stays bit-exact).
    pub enable: bool,
    /// Detail intensity (`0.0 ..= 1.0`, default `0.35`; `0.0` = exact bypass).
    /// Scales the signed log-reflectance, so the effect grows monotonically with
    /// it for positive detail.
    pub intensity: f64,
    /// Per-band BIAS curve (`-1.0 ..= 1.0`, default `0.0`): positive values
    /// weight the 1–6 kHz presence region, negative values weight the lows.
    pub bias: f64,
    /// Per-band boost cap in dB (`0.0 ..= 15.0`, default `9.0`); also the
    /// absolute clamp of the applied gain.
    pub max_boost_db: f64,
    /// Detail range in dB (`3.0 ..= 24.0`, default `9.0`): the `tanh`
    /// knee of the log-reflectance-to-gain curve. `r_b` is winsorized to
    /// ±4× this value.
    pub detail_range_db: f64,
    /// Absolute silence gate in dBFS (`-100.0 ..= -40.0`, default `-80.0`):
    /// below this broadband level the gain is exactly unity; it opens over the
    /// following 10 dB.
    pub silence_gate_db: f64,
}

impl Default for RetinexCfg {
    fn default() -> Self {
        Self {
            enable: false,
            intensity: 0.35,
            bias: 0.0,
            max_boost_db: 9.0,
            detail_range_db: 9.0,
            silence_gate_db: -80.0,
        }
    }
}

impl RetinexCfg {
    /// Validate the ranges accepted by [`RetinexProcessor`].
    pub fn validate(&self) -> Result<(), String> {
        if !self.enable {
            return Ok(());
        }
        if !self.intensity.is_finite() || !(0.0..=1.0).contains(&self.intensity) {
            return Err(format!(
                "retinex.intensity must be in 0.0..=1.0, got {}",
                self.intensity
            ));
        }
        if !self.bias.is_finite() || !(-1.0..=1.0).contains(&self.bias) {
            return Err(format!(
                "retinex.bias must be in -1.0..=1.0, got {}",
                self.bias
            ));
        }
        if !self.max_boost_db.is_finite() || !(0.0..=15.0).contains(&self.max_boost_db) {
            return Err(format!(
                "retinex.max_boost_db must be in 0.0..=15.0 dB, got {}",
                self.max_boost_db
            ));
        }
        if !self.detail_range_db.is_finite() || !(3.0..=24.0).contains(&self.detail_range_db) {
            return Err(format!(
                "retinex.detail_range_db must be in 3.0..=24.0 dB, got {}",
                self.detail_range_db
            ));
        }
        if !self.silence_gate_db.is_finite() || !(-100.0..=-40.0).contains(&self.silence_gate_db) {
            return Err(format!(
                "retinex.silence_gate_db must be in -100.0..=-40.0 dBFS, got {}",
                self.silence_gate_db
            ));
        }
        Ok(())
    }

    /// True when the processor should run at all.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.enable && self.intensity > 0.0
    }

    /// Log-reflectance → per-band gain in dB (the MSR gain/offset stage).
    ///
    /// `r_db` is the signed detail term, `bias_weight` the BIAS-curve weight of
    /// the band ([`retinex_bias_weight`]). The mapping is monotone in `r_db`,
    /// saturates at `±max_boost_db · intensity · bias_weight`, and is exactly
    /// zero at `intensity == 0`.
    #[inline]
    pub fn band_boost_db(&self, r_db: f64, bias_weight: f64) -> f64 {
        if !r_db.is_finite() || !bias_weight.is_finite() || self.intensity <= 0.0 {
            return 0.0;
        }
        let range = self.detail_range_db.max(1e-3);
        let x = (r_db / range).clamp(-60.0, 60.0);
        self.max_boost_db * self.intensity * bias_weight * x.tanh()
    }

    /// One-line configuration summary for stage logging.
    pub fn summary(&self) -> String {
        if !self.is_active() {
            return "off".to_string();
        }
        format!(
            "retinex int={:.2} bias={:+.2} max={:.1}dB range={:.1}dB gate={:.0}dB",
            self.intensity,
            self.bias,
            self.max_boost_db,
            self.detail_range_db,
            self.silence_gate_db
        )
    }
}

/// Per-band BIAS-curve weight in `[0.25, 1.75]`.
///
/// `bias = 0` is flat; `bias > 0` favours the 1–6 kHz presence region
/// (Gaussian in log-frequency centred at 3 kHz, σ = 1.25 octaves), `bias < 0`
/// favours the low bands. The weight multiplies the per-band boost.
#[inline]
pub fn retinex_bias_weight(f_hz: f64, bias: f64) -> f64 {
    let oct = (f_hz.max(1.0) / 3_000.0).log2();
    let presence = (-0.5 * (oct / 1.25).powi(2)).exp();
    1.0 + 0.75 * bias.clamp(-1.0, 1.0) * (2.0 * presence - 1.0)
}

/// ERB-spaced band centers from [`RETINEX_LOW_HZ`] to
/// `min(RETINEX_HIGH_HZ, 0.45·fs)`, using the ISO 532-2 ERB-rate scale
/// (Glasberg & Moore 1990) from [`crate::unmask`].
pub fn band_centers(sample_rate: u32) -> [f64; RETINEX_BANDS] {
    let fs = sample_rate.max(8_000) as f64;
    let hi = RETINEX_HIGH_HZ.min(0.45 * fs);
    let lo = RETINEX_LOW_HZ.min(0.5 * hi);
    let cam_lo = hz_to_cam(lo);
    let cam_hi = hz_to_cam(hi);
    let span = (RETINEX_BANDS - 1) as f64;
    std::array::from_fn(|i| cam_to_hz(cam_lo + (cam_hi - cam_lo) * (i as f64) / span))
}

/// Glasberg & Moore (1990) equivalent rectangular bandwidth at `f_hz`.
#[inline]
fn erb_bandwidth_hz(f_hz: f64) -> f64 {
    24.7 * (4.368e-3 * f_hz + 1.0)
}

/// Convert a linear amplitude to dB with the module's −240 dBFS floor.
#[inline]
fn amp_to_db(v: f64) -> f64 {
    20.0 * v.max(ENV_FLOOR).log10()
}

/// Smoothstep on `[e0, e1]`, clamped outside.
#[inline]
fn smoothstep(x: f64, e0: f64, e1: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0).max(1e-9)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Direct Form II transposed biquad in strict `f64` arithmetic, with a denormal
/// flush on its state so decay tails reach exact zero.
#[derive(Clone, Copy, Debug)]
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
    const IDENTITY: Self = Self {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
        z1: 0.0,
        z2: 0.0,
    };

    /// RBJ constant-0-dB-peak band-pass (minimum phase: zeros at DC and Nyquist,
    /// poles inside the unit circle).
    fn bandpass(f0_hz: f64, q: f64, fs: f64) -> Self {
        let w0 = 2.0 * PI * (f0_hz / fs).clamp(1e-6, 0.49);
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q.max(1e-3));
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: -2.0 * cos_w0 / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Update an RBJ peaking-EQ section to `gain_db` at the fixed band centre,
    /// preserving the filter state. A gain of exactly 0 dB installs the identity
    /// coefficients **without** clearing `z1`/`z2`: a smoothed band gain crossing
    /// zero must not step the live IIR state to zero. With identity coefficients
    /// the residual decays over two samples (`z1' = z2`, `z2' = 0`), which is
    /// continuous; a reset would discard it as a click. The bit-exact bypass is
    /// the chain-level job ([`RetinexProcessor::process`] returns early when the
    /// stage is inactive), never this method.
    fn set_peaking(&mut self, sin_w0: f64, cos_w0: f64, q: f64, gain_db: f64) {
        if gain_db.abs() < 1e-9 {
            if retinex_zero_state_sabotage() {
                *self = Self::IDENTITY;
                return;
            }
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }
        let alpha = sin_w0 / (2.0 * q.max(1e-3));
        let a = 10f64.powf(gain_db / 40.0);
        let a0 = 1.0 + alpha / a;
        self.b0 = (1.0 + alpha * a) / a0;
        self.b1 = -2.0 * cos_w0 / a0;
        self.b2 = (1.0 - alpha * a) / a0;
        self.a1 = -2.0 * cos_w0 / a0;
        self.a2 = (1.0 - alpha / a) / a0;
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        if self.z1.abs() < DENORMAL_FLOOR {
            self.z1 = 0.0;
        }
        if self.z2.abs() < DENORMAL_FLOOR {
            self.z2 = 0.0;
        }
        y
    }
}

/// Asymmetric one-pole envelope follower (attack/release), the time-domain
/// analogue of a Gaussian surround.
#[derive(Clone, Copy, Debug, Default)]
struct EnvFollower {
    state: f64,
    atk: f64,
    rel: f64,
}

impl EnvFollower {
    fn new(attack_s: f64, release_s: f64, fs: f64) -> Self {
        Self {
            state: 0.0,
            atk: 1.0 - (-1.0 / (attack_s.max(1e-6) * fs)).exp(),
            rel: 1.0 - (-1.0 / (release_s.max(1e-6) * fs)).exp(),
        }
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let a = x.abs();
        let c = if a > self.state { self.atk } else { self.rel };
        self.state += (a - self.state) * c;
        if self.state < DENORMAL_FLOOR {
            self.state = 0.0;
        }
        self.state
    }
}

/// One channel's ERB analysis bank: 24 band-pass sections, each with the fast
/// follower and the three MSR surround followers.
struct ChannelBank {
    filters: [Biquad; RETINEX_BANDS],
    fast: [EnvFollower; RETINEX_BANDS],
    med: [EnvFollower; RETINEX_BANDS],
    slow: [EnvFollower; RETINEX_BANDS],
    vslow: [EnvFollower; RETINEX_BANDS],
}

impl ChannelBank {
    fn new(centers: &[f64; RETINEX_BANDS], fs: f64) -> Self {
        let filters = std::array::from_fn(|i| {
            let f = centers[i];
            Biquad::bandpass(f, f / erb_bandwidth_hz(f), fs)
        });
        Self {
            filters,
            fast: std::array::from_fn(|_| EnvFollower::new(FAST_ATTACK_S, FAST_RELEASE_S, fs)),
            med: std::array::from_fn(|_| EnvFollower::new(MED_ATTACK_S, MED_RELEASE_S, fs)),
            slow: std::array::from_fn(|_| EnvFollower::new(SLOW_ATTACK_S, SLOW_RELEASE_S, fs)),
            vslow: std::array::from_fn(|_| EnvFollower::new(VSLOW_ATTACK_S, VSLOW_RELEASE_S, fs)),
        }
    }

    #[inline]
    fn tick(&mut self, x: f64) {
        for b in 0..RETINEX_BANDS {
            let y = self.filters[b].tick(x);
            self.fast[b].tick(y);
            self.med[b].tick(y);
            self.slow[b].tick(y);
            self.vslow[b].tick(y);
        }
    }

    /// `(fast, medium, slow, very-slow)` band levels in dB, called at hop rate.
    #[inline]
    fn levels(&self, b: usize) -> (f64, f64, f64, f64) {
        (
            amp_to_db(self.fast[b].state),
            amp_to_db(self.med[b].state),
            amp_to_db(self.slow[b].state),
            amp_to_db(self.vslow[b].state),
        )
    }
}

/// Stereo multi-scale Retinex micro-detail enhancer.
///
/// The processor is sample-aligned and adds no block latency; when engaged its
/// only delay is the output soft-clipper's one sample
/// ([`RETINEX_LATENCY_SAMPLES`]). When `cfg.is_active()` is false,
/// [`RetinexProcessor::process`] is an exact no-op and
/// [`RetinexProcessor::latency_samples`] is zero.
pub struct RetinexProcessor {
    cfg: RetinexCfg,
    fs: f64,
    centers: [f64; RETINEX_BANDS],
    q: [f64; RETINEX_BANDS],
    sin_w0: [f64; RETINEX_BANDS],
    cos_w0: [f64; RETINEX_BANDS],
    bias_weight: [f64; RETINEX_BANDS],
    gauss: [f64; 2 * GAUSS_RADIUS + 1],
    left: ChannelBank,
    right: ChannelBank,
    left_synth: [Biquad; RETINEX_BANDS],
    right_synth: [Biquad; RETINEX_BANDS],
    /// Long-term statistic of the applied linear gain (the outlier guard).
    g_mean: [f64; RETINEX_BANDS],
    /// Control-rate smoothed applied gain in dB.
    g_smooth_db: [f64; RETINEX_BANDS],
    /// Broadband power estimate for the silence gate.
    gate_power: f64,
    hop_fill: usize,
    clip_l: AdaaClipper,
    clip_r: AdaaClipper,
}

impl RetinexProcessor {
    /// Build a stereo processor for `sample_rate` and `cfg`.
    pub fn new(sample_rate: u32, cfg: RetinexCfg) -> Self {
        let fs = sample_rate.max(8_000) as f64;
        let centers = band_centers(sample_rate);
        let mut q = [1.0_f64; RETINEX_BANDS];
        let mut sin_w0 = [0.0_f64; RETINEX_BANDS];
        let mut cos_w0 = [0.0_f64; RETINEX_BANDS];
        let mut bias_weight = [1.0_f64; RETINEX_BANDS];
        for b in 0..RETINEX_BANDS {
            let f = centers[b];
            q[b] = (f / erb_bandwidth_hz(f)).clamp(0.5, 12.0);
            let w0 = 2.0 * PI * (f / fs).clamp(1e-6, 0.49);
            let (s, c) = w0.sin_cos();
            sin_w0[b] = s;
            cos_w0[b] = c;
            bias_weight[b] = retinex_bias_weight(f, cfg.bias);
        }
        let mut gauss = [0.0_f64; 2 * GAUSS_RADIUS + 1];
        let mut sum = 0.0;
        for (k, w) in gauss.iter_mut().enumerate() {
            let off = k as f64 - GAUSS_RADIUS as f64;
            *w = (-0.5 * (off / GAUSS_SIGMA_BANDS).powi(2)).exp();
            sum += *w;
        }
        for w in &mut gauss {
            *w /= sum;
        }
        let left = ChannelBank::new(&centers, fs);
        let right = ChannelBank::new(&centers, fs);
        Self {
            cfg,
            fs,
            centers,
            q,
            sin_w0,
            cos_w0,
            bias_weight,
            gauss,
            left,
            right,
            left_synth: [Biquad::IDENTITY; RETINEX_BANDS],
            right_synth: [Biquad::IDENTITY; RETINEX_BANDS],
            g_mean: [1.0; RETINEX_BANDS],
            g_smooth_db: [0.0; RETINEX_BANDS],
            gate_power: 0.0,
            hop_fill: 0,
            clip_l: AdaaClipper::new(CLIP_KNEE, CLIP_CEILING),
            clip_r: AdaaClipper::new(CLIP_KNEE, CLIP_CEILING),
        }
    }

    /// Algorithmic latency in samples: 0 when bypassed, 1 when engaged.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        if self.cfg.is_active() {
            RETINEX_LATENCY_SAMPLES
        } else {
            0
        }
    }

    /// Band centers in Hz (read-only, for metering and tests).
    #[inline]
    pub fn band_centers_hz(&self) -> &[f64; RETINEX_BANDS] {
        &self.centers
    }

    /// Configured band weights after the BIAS curve (read-only, for tests).
    #[inline]
    pub fn bias_weights(&self) -> &[f64; RETINEX_BANDS] {
        &self.bias_weight
    }

    /// Process one stereo block in place. Exact no-op when inactive.
    pub fn process(&mut self, l: &mut [f64], r: &mut [f64]) {
        debug_assert_eq!(l.len(), r.len());
        if !self.cfg.is_active() {
            return;
        }
        let gate_coef = 1.0 - (-1.0 / (GATE_TAU_S * self.fs)).exp();
        let n = l.len().min(r.len());
        for i in 0..n {
            let xl = l[i];
            let xr = r[i];
            self.left.tick(xl);
            self.right.tick(xr);

            let power = 0.5 * (xl * xl + xr * xr);
            self.gate_power += (power - self.gate_power) * gate_coef;
            if self.gate_power < DENORMAL_FLOOR {
                self.gate_power = 0.0;
            }

            self.hop_fill += 1;
            if self.hop_fill >= HOP {
                self.hop_fill = 0;
                self.update_gains();
            }

            let mut yl = xl;
            for bq in self.left_synth.iter_mut() {
                yl = bq.tick(yl);
            }
            let mut yr = xr;
            for bq in self.right_synth.iter_mut() {
                yr = bq.tick(yr);
            }
            // ADAA2 suppresses aliasing but can leave a sub-LSB overshoot of the
            // static curve; the hard ceiling keeps the soft-clip contract exact.
            l[i] = self.clip_l.tick(yl).clamp(-CLIP_CEILING, CLIP_CEILING);
            r[i] = self.clip_r.tick(yr).clamp(-CLIP_CEILING, CLIP_CEILING);
        }
    }

    /// Emit the output stage's one-sample tail. Empty when bypassed.
    pub fn flush(&mut self) -> (Vec<f64>, Vec<f64>) {
        if !self.cfg.is_active() {
            return (Vec::new(), Vec::new());
        }
        let mut l = [0.0_f64];
        let mut r = [0.0_f64];
        self.process(&mut l, &mut r);
        (l.to_vec(), r.to_vec())
    }

    /// One control-rate update: MSR decomposition → per-band gain → coefficients.
    fn update_gains(&mut self) {
        let cfg = self.cfg;
        let mut fast_db = [0.0_f64; RETINEX_BANDS];
        let mut illum = [0.0_f64; RETINEX_BANDS];
        for b in 0..RETINEX_BANDS {
            let (fl, ml, sl, vl) = self.left.levels(b);
            let (fr, mr, sr, vr) = self.right.levels(b);
            // Stereo link: average the two channels in the log domain so the
            // applied gain is shared and the stereo image is preserved.
            fast_db[b] = 0.5 * (fl + fr);
            let med = 0.5 * (ml + mr);
            let slow = 0.5 * (sl + sr);
            let vslow = 0.5 * (vl + vr);
            illum[b] = MSR_WEIGHTS[0] * med + MSR_WEIGHTS[1] * slow + MSR_WEIGHTS[2] * vslow;
        }
        let smoothed = self.gaussian_across_bands(&illum);

        let power_db = 10.0 * self.gate_power.max(1e-30).log10();
        let gate = smoothstep(power_db, cfg.silence_gate_db, cfg.silence_gate_db + 10.0);
        let c_mean = 1.0 - (-(HOP as f64) / (GAIN_MEAN_TAU_S * self.fs)).exp();
        let c_smooth = 1.0 - (-(HOP as f64) / (GAIN_SMOOTH_TAU_S * self.fs)).exp();
        let sabotage = retinex_sabotage();
        let range = cfg.detail_range_db.max(1e-3);

        for b in 0..RETINEX_BANDS {
            let r_db = if sabotage {
                0.0
            } else {
                (fast_db[b] - smoothed[b]).clamp(-4.0 * range, 4.0 * range)
            };
            let boost_db = cfg.band_boost_db(r_db, self.bias_weight[b]) * gate;
            let g_lin = 10f64.powf(boost_db / 20.0);
            self.g_mean[b] += (g_lin - self.g_mean[b]) * c_mean;

            // Remove the long-term gain statistic: sustained hiss or a steady
            // timbre returns to unity, transients keep their lift. The gate
            // forces exact unity in silence.
            let normalized = g_lin / self.g_mean[b].max(1e-9).powf(GAIN_MEAN_REMOVAL);
            let target_db =
                (20.0 * normalized.max(1e-9).log10()).clamp(-cfg.max_boost_db, cfg.max_boost_db);
            let target_db = target_db * gate;
            self.g_smooth_db[b] += (target_db - self.g_smooth_db[b]) * c_smooth;
        }
        self.install_gains();
    }

    /// Gaussian smoothing of a per-band dB array across adjacent ERB bands.
    fn gaussian_across_bands(&self, input: &[f64; RETINEX_BANDS]) -> [f64; RETINEX_BANDS] {
        let mut out = [0.0_f64; RETINEX_BANDS];
        for (b, slot) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (k, &w) in self.gauss.iter().enumerate() {
                let off = k as isize - GAUSS_RADIUS as isize;
                let idx = (b as isize + off).clamp(0, (RETINEX_BANDS - 1) as isize) as usize;
                acc += w * input[idx];
            }
            *slot = acc;
        }
        out
    }

    /// Install the smoothed per-band gains into both synthesis cascades.
    fn install_gains(&mut self) {
        for b in 0..RETINEX_BANDS {
            let g = self.g_smooth_db[b];
            self.left_synth[b].set_peaking(self.sin_w0[b], self.cos_w0[b], self.q[b], g);
            self.right_synth[b].set_peaking(self.sin_w0[b], self.cos_w0[b], self.q[b], g);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: u32 = 48_000;

    /// Rectified asymmetric envelope used only by the test metrics.
    fn envelope(signal: &[f64], attack_s: f64, release_s: f64) -> Vec<f64> {
        let mut f = EnvFollower::new(attack_s, release_s, FS as f64);
        signal.iter().map(|&x| f.tick(x)).collect()
    }

    /// Envelope coefficient of variation (std / mean): a scale-free measure of
    /// micro-texture depth.
    fn texture_index(signal: &[f64]) -> f64 {
        let e = envelope(signal, 0.002, 0.020);
        let mean = e.iter().sum::<f64>() / e.len() as f64;
        let var = e.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / e.len() as f64;
        var.sqrt() / mean
    }

    fn active_cfg() -> RetinexCfg {
        RetinexCfg {
            enable: true,
            intensity: 1.0,
            ..Default::default()
        }
    }

    /// Run a mono signal through the stereo processor and return the
    /// latency-compensated left output.
    fn run(signal: &[f64], cfg: RetinexCfg) -> Vec<f64> {
        let mut l = signal.to_vec();
        let mut r = signal.to_vec();
        let mut p = RetinexProcessor::new(FS, cfg);
        let lat = p.latency_samples();
        p.process(&mut l, &mut r);
        let (tail, _) = p.flush();
        l.extend_from_slice(&tail);
        l[lat..].to_vec()
    }

    fn tone(freq: f64, amp: f64, len: usize) -> Vec<f64> {
        (0..len)
            .map(|i| amp * (2.0 * PI * freq * i as f64 / FS as f64).sin())
            .collect()
    }

    #[test]
    fn band_bank_is_erb_spaced_and_strictly_increasing() {
        let centers = band_centers(FS);
        assert_eq!(centers.len(), RETINEX_BANDS);
        assert!((17..=32).contains(&RETINEX_BANDS));
        for w in centers.windows(2) {
            assert!(w[1] > w[0], "band centers must increase: {w:?}");
        }
        assert!((centers[0] - RETINEX_LOW_HZ).abs() < 1e-9);
        assert!((centers[RETINEX_BANDS - 1] - RETINEX_HIGH_HZ).abs() < 1e-9);
        // Equal ERB-rate spacing (Cam) across the bank.
        let cams: Vec<f64> = centers.iter().map(|&f| hz_to_cam(f)).collect();
        let step = cams[1] - cams[0];
        for pair in cams.windows(2) {
            assert!(
                (pair[1] - pair[0] - step).abs() < 1e-9,
                "ERB spacing must be uniform: {pair:?}"
            );
        }
        // Low sample rates clamp the top band below Nyquist.
        let low = band_centers(8_000);
        assert!(low[RETINEX_BANDS - 1] <= 0.45 * 8_000.0 + 1e-9);
        assert!(low[0] >= RETINEX_LOW_HZ - 1e-9);
    }

    #[test]
    fn boost_curve_is_monotonic_bounded_and_zero_at_zero_intensity() {
        let cfg = RetinexCfg {
            enable: true,
            intensity: 1.0,
            max_boost_db: 9.0,
            detail_range_db: 9.0,
            ..Default::default()
        };
        let weight = 1.0;
        // Non-decreasing in r.
        let mut prev = f64::NEG_INFINITY;
        for k in -80..=80 {
            let r = k as f64 * 0.5;
            let g = cfg.band_boost_db(r, weight);
            assert!(
                g >= prev - 1e-12,
                "boost must not decrease at r={r}: {g} < {prev}"
            );
            prev = g;
            assert!(g.abs() <= cfg.max_boost_db + 1e-12, "boost capped at {g}");
        }
        // Zero detail -> zero gain.
        assert_eq!(cfg.band_boost_db(0.0, weight), 0.0);
        // Monotone in intensity for positive detail.
        let r = 6.0;
        let mut prev = f64::NEG_INFINITY;
        for k in 0..=10 {
            let c = RetinexCfg {
                intensity: k as f64 / 10.0,
                ..cfg
            };
            let g = c.band_boost_db(r, weight);
            assert!(
                g >= prev - 1e-12,
                "boost must rise with intensity: {g} < {prev}"
            );
            prev = g;
        }
        // Intensity 0 is exactly zero for every r.
        let off = RetinexCfg {
            intensity: 0.0,
            ..cfg
        };
        for k in -80..=80 {
            assert_eq!(off.band_boost_db(k as f64 * 0.5, weight), 0.0);
        }
        // Saturation is the configured product.
        let sat = cfg.band_boost_db(1e6, weight);
        assert!((sat - cfg.max_boost_db).abs() < 1e-6);
    }

    #[test]
    fn bias_curve_tilts_between_presence_and_low_bands() {
        let presence = retinex_bias_weight(3_000.0, 1.0);
        let low = retinex_bias_weight(60.0, 1.0);
        assert!(presence > 1.0 && low < 1.0, "bias=+1 favours presence");
        let presence_neg = retinex_bias_weight(3_000.0, -1.0);
        let low_neg = retinex_bias_weight(60.0, -1.0);
        assert!(presence_neg < 1.0 && low_neg > 1.0, "bias=-1 favours lows");
        assert!((retinex_bias_weight(3_000.0, 0.0) - 1.0).abs() < 1e-12);
        // Monotone in bias at a fixed frequency.
        let mut prev = f64::NEG_INFINITY;
        for k in -10..=10 {
            let w = retinex_bias_weight(3_000.0, k as f64 / 10.0);
            assert!(w >= prev - 1e-12);
            prev = w;
        }
        // Per-band weights follow the curve.
        let p = RetinexProcessor::new(
            FS,
            RetinexCfg {
                enable: true,
                bias: 1.0,
                ..Default::default()
            },
        );
        let w = p.bias_weights();
        let at_3k = (0..RETINEX_BANDS)
            .min_by(|&a, &b| {
                (p.band_centers_hz()[a] - 3_000.0)
                    .abs()
                    .total_cmp(&(p.band_centers_hz()[b] - 3_000.0).abs())
            })
            .unwrap();
        assert!(
            w[at_3k] > w[0],
            "the presence band must outweigh the lowest band"
        );
    }

    #[test]
    fn retinex_separates_micro_texture_from_macro_dynamics() {
        let len = 3 * FS as usize;
        let mut x = vec![0.0_f64; len];

        // 0.30..1.50 s: 1 kHz tone, 20 Hz amplitude modulation, depth 0.5.
        let a0 = (0.30 * FS as f64) as usize;
        let a1 = (1.50 * FS as f64) as usize;
        for (i, slot) in x.iter_mut().enumerate().take(a1).skip(a0) {
            let t = i as f64 / FS as f64;
            let am = 1.0 + 0.5 * (2.0 * PI * 20.0 * t).sin();
            *slot = 0.2 * am * (2.0 * PI * 1_000.0 * t).sin();
        }

        // 1.80..3.00 s: 300 Hz tone with a macro level step 0.1 -> 0.5 at 2.4 s.
        let b0 = (1.80 * FS as f64) as usize;
        let step = (2.40 * FS as f64) as usize;
        for (i, slot) in x.iter_mut().enumerate().take(len).skip(b0) {
            let amp = if i < step { 0.1 } else { 0.5 };
            *slot = amp * (2.0 * PI * 300.0 * i as f64 / FS as f64).sin();
        }

        let y = run(&x, active_cfg());
        assert_eq!(y.len(), x.len());

        // Micro texture: the AM envelope's coefficient of variation must rise.
        let m0 = (0.60 * FS as f64) as usize;
        let m1 = (1.40 * FS as f64) as usize;
        let tex_in = texture_index(&x[m0..m1]);
        let tex_out = texture_index(&y[m0..m1]);
        assert!(
            tex_out > tex_in * 1.10,
            "micro texture must be enhanced: in={tex_in:.4} out={tex_out:.4}"
        );

        // Macro dynamics: 0.2..0.55 s after the step the sustained level must
        // be preserved (the step is illumination, not detail).
        let w0 = (2.60 * FS as f64) as usize;
        let w1 = (2.95 * FS as f64) as usize;
        let rms = |s: &[f64]| (s.iter().map(|v| v * v).sum::<f64>() / s.len() as f64).sqrt();
        let ratio_db = 20.0 * (rms(&y[w0..w1]) / rms(&x[w0..w1])).log10();
        assert!(
            ratio_db.abs() < 1.5,
            "macro level must be preserved, got {ratio_db:+.2} dB"
        );

        // The output stage bounds the result.
        assert!(y.iter().all(|v| v.is_finite() && v.abs() <= 1.0 + 1e-9));
    }

    #[test]
    fn silence_is_exact_zero_and_hiss_does_not_explode() {
        // Exact digital silence stays exactly zero after the tails flush.
        let mut z = vec![0.0_f64; (2.5 * FS as f64) as usize];
        let mut zr = z.clone();
        let mut p = RetinexProcessor::new(FS, active_cfg());
        assert_eq!(p.latency_samples(), RETINEX_LATENCY_SAMPLES);
        p.process(&mut z, &mut zr);
        assert!(
            z.iter().all(|&v| v == 0.0),
            "digital silence must stay zero"
        );

        // A -60 dBFS white-noise floor over 3 s must not gain more than 1 dB.
        let len = 3 * FS as usize;
        let mut noise = vec![0.0_f64; len];
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        for slot in &mut noise {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *slot = (((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0) * 0.0015;
        }
        let out = run(&noise, active_cfg());
        let tail = (2.0 * FS as f64) as usize;
        let rms = |s: &[f64]| (s.iter().map(|v| v * v).sum::<f64>() / s.len() as f64).sqrt();
        let delta_db = 20.0 * (rms(&out[tail..]) / rms(&noise[tail..])).log10();
        assert!(
            delta_db.abs() < 1.0,
            "hiss must stay within 1 dB, got {delta_db:+.2} dB"
        );
        assert!(out.iter().all(|v| v.is_finite()));

        // Hot material is caught by the soft clip.
        let hot = tone(1_000.0, 0.99, FS as usize);
        let y = run(&hot, active_cfg());
        assert!(
            y.iter().all(|v| v.is_finite() && v.abs() <= 1.0 + 1e-9),
            "the soft clip must bound the output"
        );
    }

    #[test]
    fn bypass_is_exact_and_latency_is_one_sample() {
        let x = tone(440.0, 0.5, 4_096);
        let mut l = x.clone();
        let mut r = x.clone();
        let mut p = RetinexProcessor::new(FS, RetinexCfg::default());
        assert_eq!(p.latency_samples(), 0);
        p.process(&mut l, &mut r);
        assert_eq!(l, x, "disabled processor must be an exact no-op");
        assert_eq!(r, x);

        // An impulse first appears one sample later: the clipper's delay, and
        // nothing else.
        let mut imp = vec![0.0_f64; 256];
        imp[100] = 0.5;
        // `run` compensates the processor's one-sample latency, so the impulse
        // must land back on its input index with nothing before it.
        let y = run(&imp, active_cfg());
        assert_eq!(y.len(), imp.len());
        assert!(
            y[..100].iter().all(|&v| v == 0.0),
            "no output may precede the impulse"
        );
        assert!(y[100].abs() > 0.0, "the impulse must arrive aligned");
    }

    #[test]
    fn zero_gain_update_preserves_the_synth_filter_state() {
        // Settle a +6 dB synthesis section so z1/z2 are non-trivial, then walk
        // the smoothed band gain through the zero crossing: 1e-6 -> 0 -> -1e-6
        // dB. The 0 dB hop installs identity coefficients; it must not discard
        // the live IIR state (the old `*self = IDENTITY` did, stepping the
        // output by |z1|).
        let fs = FS as f64;
        let f0 = 1_000.0;
        let q = (f0 / erb_bandwidth_hz(f0)).clamp(0.5, 12.0);
        let w0 = 2.0 * PI * (f0 / fs);
        let (sin_w0, cos_w0) = w0.sin_cos();
        let sig = |i: usize| 0.5 * (2.0 * PI * f0 * i as f64 / fs).sin();

        let mut bq = Biquad::IDENTITY;
        bq.set_peaking(sin_w0, cos_w0, q, 6.0);
        for i in 0..4_891 {
            let _ = bq.tick(sig(i));
        }
        assert!(
            bq.z1.abs() > 0.1,
            "fixture must leave non-trivial state, got z1={} z2={}",
            bq.z1,
            bq.z2
        );

        // One hop at a near-zero (but not branch-triggering) gain, then zero.
        bq.set_peaking(sin_w0, cos_w0, q, 1e-6);
        let _ = bq.tick(sig(4_891));
        let z1_before = bq.z1;
        let z2_before = bq.z2;

        bq.set_peaking(sin_w0, cos_w0, q, 0.0);
        // The update may not move the state at all: the only motion allowed is
        // the identity-coefficient two-sample decay asserted below.
        let decay_bound = z1_before.abs() + z2_before.abs();
        assert!(
            (bq.z1 - z1_before).abs() + (bq.z2 - z2_before).abs() < decay_bound,
            "zero-gain update moved the state by more than the two-sample decay: \
             z1 {z1_before} -> {}, z2 {z2_before} -> {}",
            bq.z1,
            bq.z2
        );
        assert_eq!(
            (bq.z1.to_bits(), bq.z2.to_bits()),
            (z1_before.to_bits(), z2_before.to_bits()),
            "identity coefficients must keep z1/z2 bit-exactly"
        );

        // Identity coefficients: y = x + z1, then z1 <- z2 and z2 <- 0. The
        // first sample carries the preserved state (continuous), and the
        // residual is gone after exactly two samples.
        let x = sig(4_892);
        let y = bq.tick(x);
        assert!(
            (y - (x + z1_before)).abs() < 1e-15,
            "output must carry the preserved state: y={y}, x+z1={}",
            x + z1_before
        );
        assert!(
            (bq.z1 - z2_before).abs() < 1e-15,
            "first decay step must install the old z2: {} vs {z2_before}",
            bq.z1
        );
        assert_eq!(bq.z2, 0.0, "identity coefficients zero z2 after one sample");
        let _ = bq.tick(sig(4_893));
        assert_eq!(bq.z1, 0.0, "the two-sample residual must reach exact zero");

        // Re-arm at -1e-6 dB with the state settled: no step either side.
        bq.set_peaking(sin_w0, cos_w0, q, -1e-6);
        assert_eq!((bq.z1, bq.z2), (0.0, 0.0));
        let x = sig(4_894);
        let y = bq.tick(x);
        assert!(
            (y - x).abs() < 1e-8,
            "a near-zero re-arm must not step the output: {y} vs {x}"
        );
        println!(
            "zero-gain state preserved: z1={z1_before:+.6} z2={z2_before:+.6} \
             (old identity reset dropped |z1|={:.6})",
            z1_before.abs()
        );
    }

    #[test]
    fn disabled_stage_bypass_is_sample_for_sample_bit_exact() {
        // The documented bypass lives at the chain level: a disabled stage (or
        // intensity 0) returns the input untouched and reports zero latency,
        // independent of the synthesis-filter state handling.
        let x = tone(440.0, 0.5, 4_096);
        for cfg in [
            RetinexCfg::default(),
            RetinexCfg {
                enable: true,
                intensity: 0.0,
                ..Default::default()
            },
        ] {
            assert!(!cfg.is_active(), "config must be inactive: {cfg:?}");
            let mut l = x.clone();
            let mut r = x.clone();
            let mut p = RetinexProcessor::new(FS, cfg);
            assert_eq!(p.latency_samples(), 0);
            p.process(&mut l, &mut r);
            assert_eq!(l, x, "disabled processor must be a bit-exact no-op");
            assert_eq!(r, x);
            assert_eq!(p.flush(), (Vec::new(), Vec::new()));
        }
    }

    #[test]
    fn config_validation_rejects_out_of_range_values() {
        let ok = RetinexCfg {
            enable: true,
            ..Default::default()
        };
        assert!(ok.validate().is_ok());
        for bad in [
            RetinexCfg {
                intensity: 1.5,
                ..ok
            },
            RetinexCfg {
                intensity: f64::NAN,
                ..ok
            },
            RetinexCfg { bias: 2.0, ..ok },
            RetinexCfg {
                max_boost_db: -1.0,
                ..ok
            },
            RetinexCfg {
                detail_range_db: 1.0,
                ..ok
            },
            RetinexCfg {
                silence_gate_db: -20.0,
                ..ok
            },
        ] {
            assert!(bad.validate().is_err(), "must reject {bad:?}");
        }
        // Disabled configs skip validation, matching the other stages.
        assert!(
            RetinexCfg {
                enable: false,
                intensity: f64::NAN,
                ..ok
            }
            .validate()
            .is_ok()
        );
    }
}
