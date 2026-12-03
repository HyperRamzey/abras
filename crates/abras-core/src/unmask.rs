//! Auditory-model perceptual unmasking dynamic EQ based on Moore, Glasberg,
//! Varathanathan & Schlittenlacher (Trends in Hearing 2016; JASA 2018;
//! standardized in ISO 532-2:2017 / ISO 532-3:2023).
//!
//! ## 100% Patent-Clean Perceptual Architecture
//!
//! Instead of proprietary filterbanks or naive multiband pumping, this module
//! implements the open ISO-standardized human auditory loudness model:
//!
//! 1. **Outer + middle ear combined transfer** (ANSI S3.4-2007 / ISO 532-2 Tables A.1 &
//!    A.2, the 39/40-entry `tfOuterMiddle2007` grid in AMT `data_glasberg2002.m`).
//! 2. **75-band ERB-rate cochlear excitation pattern** (`1.75..=38.75 Cam`, `0.5 Cam`
//!    spacing) with level-dependent asymmetric `roex(p_l, p_u)` auditory filters and the
//!    ANSI S3.4 `InputLevelPerERB` level driving the upward-spread skirt.
//! 3. **ISO 532-2 specific loudness `N'(ERB)`** with the Moore 2016 `get_G` /
//!    `excitationthreshold` curves, the `N1`/`N2`/`N3` regimes of
//!    `moore2016_monauralinstspecloudness.m`, and **Moore 2016 binaural inhibition**:
//!    `INHIB_ipsi = 2 / (1 + sech(N'_contra_sm / N'_ipsi_sm)^1.5978)` using the
//!    `W(g) = exp(-(0.08 g)^2)` ERB smoothing over `+/-18 Cam` (equivalent Gaussian
//!    `sigma ~ 8.84 Cam`) of the **short-term** specific loudness
//!    (`N'_ipsi_inh = N'_ipsi / INHIB_ipsi`, yielding the exact `1.500x`
//!    diotic-to-monaural binaural summation ratio).
//! 4. **Dual temporal integration** (short-term `22 ms / 30 ms` on the monaural specific
//!    loudness, then inhibition; long-term `99 ms / 751 ms`). These are the Moore et al.
//!    (2018) revised constants used by AMT `moore2016.m` and ISO 532-3:2023; the 2016
//!    original release times were 50 ms and 2000 ms.
//! 5. **Perceptual unmasking target & minimum-phase FIR realization**: combines the
//!    equal-information (pink-noise) ERB loudness reference with a local
//!    Zwicker/MPEG-1 Model 2 masking-imbalance stage, clamps bounded loudness-neutral
//!    gains to `±max_gain_db`, guards against single-band notches, and synthesizes a
//!    strictly causal minimum-phase FIR via [`crate::fft::minimum_phase_spectrum`]
//!    with [`crate::fft::half_kaiser_tail_apply`] in zero-padded linear-convolution OLA.
//!
//! # Gullfoss-Master audibility stage (clean-room, 2026-12-03)
//!
//! Reused unchanged from the ISO 532-2 path above: the 75-band ERB filter bank,
//! destination-centred asymmetric `roex(p_l, p_u)` excitation, ISO 532-2 specific
//! loudness, binaural inhibition, dual temporal integration, and the minimum-phase
//! FIR/OLA synthesis. Those already answer "how loud is each band".
//!
//! What was missing for a Gullfoss-Master-like audibility EQ, and is added here:
//!
//! 1. **Explicit simultaneous-masking analysis.** The `roex` excitation is a loudness
//!    spread, not a masking threshold, and nothing labelled maskers against hidden
//!    bands. [`AuditoryModel::analyse_audibility`] composes a threshold from the
//!    narrow-band energies with the Zwicker/Schroeder spreading function
//!    `15.81 + 7.5 (dz+0.474) - 17.5 sqrt(1+(dz+0.474)^2)` dB, where
//!    `dz = z_eval - z_masker` in Bark; contributions are power-summed and floored
//!    by Terhardt's threshold in quiet. Upward spread has a shallow `-10 dB/Bark`
//!    asymptote and downward spread a steep `+25 dB/Bark` one, matching MPEG-1
//!    Psychoacoustic Model 2 / Zwicker & Fastl.
//! 2. **Local masking-imbalance gain, not a global spectrum target.** The previous
//!    law compared each band with one pink-noise reference (plus a scalar
//!    total-vs-self spread ratio), so a 350 Hz boxy peak was judged against the whole
//!    programme. The gain now also uses the local `hidden_db` (lift a band under its
//!    neighbours' masking skirt) and `excess_db` (cut a band above the local masking
//!    floor).
//! 3. **Loud lead vs narrow resonance.** `dominance_db` compares each band with the
//!    loudest band 2-12 Bark away. A resonance is a narrow peak with no spectral
//!    support and scores `resonance ~ 1`; an intentional lead (harmonic series or
//!    broadband) has neighbours within a few dB and scores ~0, so the taming branch
//!    leaves it alone. The likelihood is smoothed over 150 ms, so only persistent
//!    peaks are tamed.
//! 4. **No-notch guard and `±6 dB` clamp.** The ERB gain curve is 3-tap smoothed, then
//!    a notch guard prevents any band sitting more than 3 dB below both neighbours;
//!    the loudness-neutral mean removal preserves programme level. `max_gain_db = 6.0`
//!    is the clamp exercised by the tests, and the CLI's `0.5..=12.0` range admits it.
//!
//! ## Non-finite input contract
//!
//! A `NaN`/`Inf` input sample contaminates the output for up to one OLA window
//! (`win_len + hop` samples): this module does not scrub the programme. It cannot
//! poison the model, though — [`AuditoryModel::specific_loudness_monaural`] zeroes
//! non-finite excitation, so `smooth_gain_db`, the loudness integrators and
//! [`UnmaskEq::max_abs_gain_db`] stay finite, and the stage returns to finite
//! output after one window of clean input. Callers must not rely on the EQ to
//! sanitize non-finite programme.
//!
//! Not implemented, because it is patented and not needed here: the Tell
//! (US11158341B2 / WO2019119028A1) synthesis. This module uses only open published
//! formulas and its own minimum-phase OLA.
//!
//! Pure deterministic `f64` DSP: no external DSP or numerics crates (only the
//! `serde` derives on the config), zero FMA contraction.

use std::cmp::Ordering;
use std::f64::consts::PI;

use crate::fft::{Complex, FftPlan, half_kaiser_tail_apply, minimum_phase_spectrum};
use crate::stn::sr_scale;

/// Number of ERB bands on the ISO 532-2 ERB-rate scale (`1.75` to `38.75 Cam`
/// in `0.5 Cam` steps). AMT evaluates the same model on `0.25 Cam` steps (150
/// bands); the coarser grid halves the per-hop excitation cost, and the header
/// documents it as this module's resolution.
pub const ERB_BANDS: usize = 75;
/// Starting ERB-rate number in Cam.
pub const ERB_START_CAM: f64 = 1.75;
/// ERB-rate step in Cam.
pub const ERB_STEP_CAM: f64 = 0.5;
/// Moore et al. (2016) binaural inhibition calibration constant `C` so a 1 kHz 40 dB SPL
/// diotic tone integrates to `~1.0 sone` after binaural inhibition (`1.500x` summation).
pub const MOORE_2016_C: f64 = 0.0631;
/// Moore et al. (2016) binaural inhibition exponent `p`.
pub const MOORE_2016_INHIB_P: f64 = 1.5978;
/// Moore et al. (2016) binaural-inhibition smoothing rate of `W(g) = exp(-(0.08 g)^2)`
/// (`g` in Cam; AMT `moore2016_binauralloudness.m`).
pub const MOORE_2016_INHIB_KERNEL_RATE: f64 = 0.08;
/// Moore et al. (2016) binaural-inhibition smoothing support in Cam (`g = -18..=18`).
pub const MOORE_2016_INHIB_SUPPORT_CAM: f64 = 18.0;
/// Equivalent Gaussian standard deviation of that kernel in Cam: `1 / (0.08 sqrt(2))`.
pub const MOORE_2016_INHIB_SIGMA_CAM: f64 = 8.838_834_764_831_844;
/// Nominal mastering SPL calibration corresponding to `0 dBFS` sinusoidal peak.
pub const NOMINAL_FULL_SCALE_SPL_DB: f64 = 100.0;

/// Short-term loudness attack time constant, ms (`aA = 0.045` at the 1 ms frame
/// step of AMT `moore2016_shorttermspecloudness.m`).
const ST_ATTACK_MS: f64 = 22.0;
/// Short-term release time constant, ms (`aR = 0.033`). The 2016 model used
/// 50 ms (`aR = 0.02`); the Moore et al. (2018) revision, standardized in
/// ISO 532-3:2023, shortened it to 30 ms.
const ST_RELEASE_MS: f64 = 30.0;
/// Long-term loudness attack time constant, ms (`aA = 0.01`).
const LT_ATTACK_MS: f64 = 99.0;
/// Long-term release time constant, ms (`aR = 0.00133`). The 2016 model used
/// 2000 ms (`aR = 0.0005`); the 2018 revision shortened it to 751 ms.
const LT_RELEASE_MS: f64 = 751.0;

/// Sabotage switches accept only an explicit affirmative: exactly `1` or `true`
/// enables a leg. `0`, `false`, empty, or any other value is disabled, so a gate
/// or profiling matrix that exports every flag as `0` cannot perturb a shipped
/// binary.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Read one sabotage switch from the environment with the affirmative-only
/// predicate. Test-only: a shipped build compiles the read out, and the stub
/// ignores the name, so a stray variable cannot perturb an unmasking gain.
#[cfg(test)]
fn sabotage_flag(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

#[cfg(not(test))]
#[inline]
fn sabotage_flag(_name: &str) -> bool {
    false
}

/// Configuration for the auditory-model perceptual unmasking dynamic EQ.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct UnmaskCfg {
    /// Opt-in switch (`false` by default to preserve bit-exact default downmix).
    pub enable: bool,
    /// Recovery strength for masked auditory bands (`0.0..=1.0`, default `0.35`).
    pub recover: f64,
    /// Taming strength for overly dominant masking bands (`0.0..=1.0`, default `0.35`).
    pub tame: f64,
    /// Maximum per-band cut or boost magnitude in dB (`0.5..=12.0`, default `4.5`).
    pub max_gain_db: f64,
    /// Balance bias between recovery and taming: `+1.0` tames dominant bands `1.75x`
    /// harder, so the loudness-neutral mean removal lifts masked bands further
    /// (toward recovery); `-1.0` tames them `0.25x` (toward taming). It changes which
    /// bands move, not the net loudness.
    pub bias: f64,
    /// Spectral tilt of the equal-information ERB reference (`-1.0..=1.0`, `±3 dB`).
    pub brighten: f64,
}

impl Default for UnmaskCfg {
    fn default() -> Self {
        Self {
            enable: false,
            recover: 0.35,
            tame: 0.35,
            max_gain_db: 4.5,
            bias: 0.0,
            brighten: 0.0,
        }
    }
}

impl UnmaskCfg {
    /// Validate a config for a caller that honours `enable` (the CLI and pipeline
    /// skip the unmasker entirely when it is off, so a disabled config's field
    /// values are ignored). [`UnmaskEq::try_new`] uses
    /// [`Self::validate_ranges`] instead: it builds an active EQ regardless of
    /// `enable`, so it must reject out-of-range fields even when disabled.
    pub fn validate(&self) -> Result<(), String> {
        if !self.enable {
            return Ok(());
        }
        self.validate_ranges()
    }

    /// Range checks for every DSP-relevant field, regardless of `enable`.
    pub fn validate_ranges(&self) -> Result<(), String> {
        if !(self.recover.is_finite() && (0.0..=1.0).contains(&self.recover)) {
            return Err(format!(
                "unmask recover must be in 0.0..=1.0 (got {})",
                self.recover
            ));
        }
        if !(self.tame.is_finite() && (0.0..=1.0).contains(&self.tame)) {
            return Err(format!(
                "unmask tame must be in 0.0..=1.0 (got {})",
                self.tame
            ));
        }
        if !(self.max_gain_db.is_finite() && (0.5..=12.0).contains(&self.max_gain_db)) {
            return Err(format!(
                "unmask max_gain_db must be in 0.5..=12.0 dB (got {})",
                self.max_gain_db
            ));
        }
        if !(self.bias.is_finite() && (-1.0..=1.0).contains(&self.bias)) {
            return Err(format!(
                "unmask bias must be in -1.0..=1.0 (got {})",
                self.bias
            ));
        }
        if !(self.brighten.is_finite() && (-1.0..=1.0).contains(&self.brighten)) {
            return Err(format!(
                "unmask brighten must be in -1.0..=1.0 (got {})",
                self.brighten
            ));
        }
        Ok(())
    }

    pub fn summary(&self) -> String {
        if !self.enable {
            return "off".to_string();
        }
        format!(
            "Moore-2016 ERB unmasking (recover {:.0}%, tame {:.0}%, max ±{:.1} dB, bias {:+.2}, brighten {:+.2})",
            self.recover * 100.0,
            self.tame * 100.0,
            self.max_gain_db,
            self.bias,
            self.brighten
        )
    }
}

/// Convert frequency in Hz to ERB-rate number (Cam) per Glasberg & Moore (1990) / ISO 532-2.
#[inline]
pub fn hz_to_cam(f_hz: f64) -> f64 {
    21.366 * (0.004368 * f_hz.max(0.0) + 1.0).log10()
}

/// Convert ERB-rate number (Cam) to frequency in Hz per ISO 532-2.
#[inline]
pub fn cam_to_hz(cam: f64) -> f64 {
    (10.0_f64.powf(cam / 21.366) - 1.0) / 0.004368
}

/// Zwicker (1980) / Terhardt critical-band rate in Bark:
/// `z = 13 atan(0.00076 f) + 3.5 atan((f / 7500)^2)`.
///
/// Returns `0.0` at `f = 0` and is monotone across the audio band (1 kHz is
/// `8.51 Bark`, the ERB grid's 1 kHz band sits at `8.64 Bark`).
#[inline]
pub fn hz_to_bark(f_hz: f64) -> f64 {
    let f = f_hz.max(0.0);
    13.0 * (0.00076 * f).atan() + 3.5 * ((f / 7500.0).powi(2)).atan()
}

/// Terhardt's absolute threshold in quiet, as used by MPEG-1 Psychoacoustic
/// Model 2 (ISO/IEC 11172-3 Annex D), in dB SPL for a free-field frontal tone:
///
/// `L_TQ = 3.64 (f/1k)^-0.8 - 6.5 exp(-0.6 (f/1k - 3.3)^2) + 1e-3 (f/1k)^4`.
///
/// Pinned values: `3.369 dB` at 1 kHz, `22.953 dB` at 100 Hz, `-3.388 dB` at 4 kHz.
#[inline]
pub fn threshold_in_quiet_db(f_hz: f64) -> f64 {
    let x = (f_hz.max(1.0) / 1000.0).max(1e-6);
    3.64 * x.powf(-0.8) - 6.5 * (-0.6 * (x - 3.3).powi(2)).exp() + 1e-3 * x.powi(4)
}

/// Zwicker/Schroeder simultaneous-masking spread attenuation in dB at
/// `dz_bark` Bark from the masker, where `dz_bark = z_eval - z_masker`:
///
/// `S(dz) = 15.81 + 7.5 (dz + 0.474) - 17.5 sqrt(1 + (dz + 0.474)^2)`.
///
/// The curve peaks at `dz = -0.474 Bark` and is ~0 dB at `dz = 0`. Its asymptotes
/// are `-10 dB/Bark` toward higher frequencies (upward spread, shallow) and
/// `+25 dB/Bark` toward lower frequencies (downward spread, steep), the asymmetry
/// stated by Zwicker & Fastl and used by MPEG-1 Psychoacoustic Model 2.
///
/// Pinned values: `S(0) = -0.001389`, `S(+1) = -4.306013`,
/// `S(-1) = -7.908265`, `S(+4) = -30.861910`, `S(-4) = -74.773577` dB.
#[inline]
pub fn zwicker_spreading_db(dz_bark: f64) -> f64 {
    let u = dz_bark + 0.474;
    15.81 + 7.5 * u - 17.5 * (1.0 + u * u).sqrt()
}

/// Smooth `0..=1` ramp with zero first derivative at both ends.
#[inline]
fn smoothstep(x: f64, lo: f64, hi: f64) -> f64 {
    // `!(hi > lo)`, including the NaN case where the pair is incomparable.
    if hi.partial_cmp(&lo) != Some(Ordering::Greater) {
        return if x >= hi { 1.0 } else { 0.0 };
    }
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Per-band result of the Zwicker/MPEG-1 masking analysis.
///
/// The analysis is deliberately separate from the ISO 532-2 loudness path: the
/// `roex` excitation in [`AuditoryModel::compute_excitation`] describes how much
/// loudness a component contributes to each band, while these fields describe
/// which bands are *masking* their neighbours (`excess_db` / `dominance_db`) and
/// which are *hidden* under a neighbour's skirt (`hidden_db`).
#[derive(Clone, Copy, Debug)]
pub struct AudibilityBands {
    /// Terhardt threshold in quiet at each band centre, dB SPL.
    pub threshold_quiet_db: [f64; ERB_BANDS],
    /// Masking threshold from *other* bands (power-summed Zwicker spread),
    /// floored by [`threshold_in_quiet_db`], dB SPL.
    pub masking_threshold_db: [f64; ERB_BANDS],
    /// `masking_threshold_db - own_db`, clamped at 0: how far the band is below
    /// the local masking floor. Positive = perceptually hidden.
    pub hidden_db: [f64; ERB_BANDS],
    /// `own_db - masking_threshold_db`, clamped at 0: how far the band sits above
    /// the local masking floor. Positive = a local masker.
    pub excess_db: [f64; ERB_BANDS],
    /// `own_db - max(own_db of bands 2..=12 Bark away)`, in dB. A narrow peak
    /// with no spectral support scores high; a harmonic or broadband lead has
    /// nearby support and scores low.
    pub dominance_db: [f64; ERB_BANDS],
    /// `max(0, max(own_db of bands 2..=12 Bark away) - own_db)`: how much a
    /// nearby band dominates this one. A diffuse noise floor has ~0; a component
    /// under a real masker has >10 dB. Gates the hidden-band recovery so a flat
    /// noise bed (every band "hidden" by the ensemble power sum) is not lifted.
    pub masker_contrast_db: [f64; ERB_BANDS],
    /// `own_db - max(own_db of bands 1..=3 Bark away)`: positive when the band
    /// is a local bump (a real masked component), negative on a masker's own
    /// decaying skirt. Gates recovery so the skirt is not boosted.
    pub local_bump_db: [f64; ERB_BANDS],
    /// Resonance likelihood in `0..=1` from `dominance_db` (0 below 8 dB,
    /// 1 above 20 dB). Multiplied into the taming branch so an intentional
    /// loud lead is not crushed.
    pub resonance: [f64; ERB_BANDS],
}

/// ISO 532-2 / Moore (2016) auditory filter sharpness `p_51(f)` at 51 dB SPL/ERB.
#[inline]
pub fn p51(f_hz: f64) -> f64 {
    let f = f_hz.max(1.0);
    4.0 * f / (24.673 * (0.004368 * f + 1.0))
}

fn interp_log_table(f_hz: f64, xs: &[f64], ys: &[f64]) -> f64 {
    debug_assert_eq!(xs.len(), ys.len());
    if f_hz <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if f_hz >= xs[last] {
        return ys[last];
    }
    let lf = f_hz.ln();
    for i in 0..last {
        if f_hz >= xs[i] && f_hz <= xs[i + 1] {
            let t = (lf - xs[i].ln()) / (xs[i + 1].ln() - xs[i].ln());
            return ys[i] + t * (ys[i + 1] - ys[i]);
        }
    }
    ys[last]
}

/// Linear interpolation of a frequency table with clamped ends, matching the AMT
/// `interpolation(..., 'linear')` convention (which pads the ends with the end values).
fn interp_linear_table(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    debug_assert_eq!(xs.len(), ys.len());
    if x <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    for i in 0..last {
        if x <= xs[i + 1] {
            let t = (x - xs[i]) / (xs[i + 1] - xs[i]);
            return ys[i] + t * (ys[i + 1] - ys[i]);
        }
    }
    ys[last]
}

/// ANSI S3.4-2007 / ISO 532-2 combined outer-ear (free-field frontal, Table A.1) minus
/// middle-ear attenuation (Table A.2) transfer function in dB.
///
/// The tables are the 39-entry `fOuter`/`tfOuter` and 40-entry
/// `fMiddle`/`tfMiddle` of AMT `data_glasberg2002.m` (`tfOuterMiddle2007`). AMT
/// interpolates them with pchip on a linear frequency axis; the log-frequency linear
/// interpolation used here is exact at every node and differs from the pchip
/// interpolant by at most 0.94 dB between nodes (0.66 dB outer at 2.3 kHz; 0.94 dB
/// middle-ear at 17.3 kHz, measured against scipy `PchipInterpolator` on the linear
/// frequency axis over 20 Hz..20 kHz).
pub fn outer_middle_ear_db(f_hz: f64) -> f64 {
    const FREQ_OUTER: [f64; 39] = [
        20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0,
        500.0, 630.0, 750.0, 800.0, 1000.0, 1250.0, 1500.0, 1600.0, 2000.0, 2500.0, 3000.0, 3150.0,
        4000.0, 5000.0, 6000.0, 6300.0, 8000.0, 9000.0, 10000.0, 11200.0, 12500.0, 14000.0,
        15000.0, 16000.0, 20000.0,
    ];
    // Free-field outer-ear gain (dB), ANSI S3.4-2007 Table A.1.
    const FREE_FIELD: [f64; 39] = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.3, 0.5, 0.9, 1.4, 1.6, 1.7, 2.5, 2.7, 2.6,
        2.6, 3.2, 5.2, 6.6, 12.0, 16.8, 15.3, 15.2, 14.2, 10.7, 7.1, 6.4, 1.8, -0.9, -1.6, 1.9,
        4.9, 2.0, -2.0, 2.5, 2.5,
    ];
    const FREQ_MIDDLE: [f64; 40] = [
        20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0,
        500.0, 630.0, 750.0, 800.0, 1000.0, 1250.0, 1500.0, 1600.0, 2000.0, 2500.0, 3000.0, 3150.0,
        4000.0, 5000.0, 6000.0, 6300.0, 8000.0, 9000.0, 10000.0, 11200.0, 12500.0, 14000.0,
        15000.0, 16000.0, 18000.0, 20000.0,
    ];
    // Middle-ear attenuation (dB, positive), ANSI S3.4-2007 Table A.2.
    const MIDDLE_EAR: [f64; 40] = [
        39.6, 32.0, 25.85, 21.4, 18.5, 15.9, 14.1, 12.4, 11.0, 9.6, 8.3, 7.4, 6.2, 4.8, 3.8, 3.3,
        2.9, 2.6, 2.6, 4.5, 5.4, 6.1, 8.5, 10.4, 7.3, 7.0, 6.6, 7.0, 9.2, 10.2, 12.2, 10.8, 10.1,
        12.7, 15.0, 18.2, 23.8, 32.3, 45.5, 50.0,
    ];
    let ff = interp_log_table(f_hz, &FREQ_OUTER, &FREE_FIELD);
    let me = interp_log_table(f_hz, &FREQ_MIDDLE, &MIDDLE_EAR);
    ff - me
}

/// ANSI S3.4-2007 excitation threshold `tQ(f)` in dB (AMT `excitationthreshold` in
/// `moore2016_monauralinstspecloudness.m`: linear interpolation below 500 Hz, flat
/// 3.63 dB above).
fn excitation_threshold_db(f_hz: f64) -> f64 {
    const FREQS: [f64; 11] = [
        50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0,
    ];
    const TQ_DB: [f64; 11] = [
        28.18, 23.90, 19.20, 15.68, 12.67, 10.09, 8.08, 6.30, 5.30, 4.50, 3.63,
    ];
    if f_hz >= 500.0 {
        return 3.63;
    }
    interp_linear_table(f_hz, &FREQS, &TQ_DB)
}

/// Low-level cochlear amplifier gain `G(f)` in dB relative to 500 Hz:
/// `10^(3.63/10) / 10^(tQ/10)` (AMT `get_G`).
fn g_low_db(f_hz: f64) -> f64 {
    3.63 - excitation_threshold_db(f_hz)
}

/// Compressive exponent `alpha(G_dB)` (AMT `get_Alpha`, linear interpolation of
/// `TableG2Alpha`).
fn alpha_for_g_db(g_db: f64) -> f64 {
    const G_DB: [f64; 6] = [-25.0, -20.0, -15.0, -10.0, -5.0, 0.0];
    const ALPHA: [f64; 6] = [0.26692, 0.25016, 0.23679, 0.22228, 0.21055, 0.20000];
    interp_linear_table(g_db, &G_DB, &ALPHA)
}

/// Linearization constant `A(G_dB)` (AMT `TableG2A`, 90-point table, linear
/// interpolation; AMT fits the same table with pchip, which at the 0.27 dB node
/// spacing agrees with linear interpolation to better than `1e-3`).
fn a_for_g_db(g_db: f64) -> f64 {
    const G_DB: [f64; 90] = [
        -24.54531, -23.78397, -22.78169, -21.76854, -20.74442, -19.78305, -18.90431, -18.01605,
        -17.11816, -16.21055, -15.32375, -14.59341, -13.91727, -13.29726, -12.73537, -12.23364,
        -11.75255, -11.23866, -10.75136, -10.29164, -9.86051, -9.45902, -9.08823, -8.72191,
        -8.35715, -8.01199, -7.68715, -7.38338, -7.10145, -6.84213, -6.60623, -6.39458, -6.14589,
        -5.89392, -5.65071, -5.41661, -5.19198, -4.97718, -4.77258, -4.57857, -4.39555, -4.20148,
        -4.00538, -3.81442, -3.62882, -3.27454, -3.10633, -2.94438, -2.78894, -2.64027, -2.50042,
        -2.37015, -2.24820, -2.13487, -2.03046, -1.93531, -1.84973, -1.77405, -1.70863, -1.65382,
        -1.60997, -1.57745, -1.51786, -1.44522, -1.37466, -1.30624, -1.24006, -1.17621, -1.11478,
        -1.05587, -0.99956, -0.94596, -0.89518, -0.84731, -0.80246, -0.75663, -0.69834, -0.64029,
        -0.58251, -0.52501, -0.46783, -0.41099, -0.35451, -0.29842, -0.24274, -0.18750, -0.13273,
        -0.07845, -0.02470, 0.0,
    ];
    const A: [f64; 90] = [
        8.85200, 8.63150, 8.35840, 8.10120, 7.85850, 7.65258, 7.49124, 7.32853, 7.16458, 6.99954,
        6.83957, 6.70559, 6.58115, 6.46869, 6.36813, 6.27970, 6.19583, 6.10719, 6.02404, 5.94640,
        5.87876, 5.82490, 5.77551, 5.72719, 5.67939, 5.63443, 5.59236, 5.55322, 5.51708, 5.48399,
        5.45402, 5.42723, 5.39588, 5.36425, 5.33386, 5.30472, 5.27688, 5.25064, 5.22800, 5.20667,
        5.18660, 5.16539, 5.14401, 5.12326, 5.10314, 5.06490, 5.04681, 5.02944, 5.01280, 4.99693,
        4.98203, 4.96818, 4.95524, 4.94324, 4.93219, 4.92215, 4.91312, 4.90515, 4.89827, 4.89251,
        4.88790, 4.88449, 4.87824, 4.87063, 4.86324, 4.85609, 4.84918, 4.84252, 4.83611, 4.82998,
        4.82412, 4.81854, 4.81327, 4.80830, 4.80365, 4.79890, 4.79286, 4.78685, 4.78088, 4.77494,
        4.76904, 4.76318, 4.75736, 4.75159, 4.74586, 4.74019, 4.73456, 4.72899, 4.72349, 4.72096,
    ];
    interp_linear_table(g_db, &G_DB, &A)
}

/// Precomputed ISO 532-2 / Moore et al. (2016) auditory model state.
#[derive(Debug, Clone)]
pub struct AuditoryModel {
    pub cams: [f64; ERB_BANDS],
    pub fc_hz: [f64; ERB_BANDS],
    pub p51_band: [f64; ERB_BANDS],
    pub g_lin: [f64; ERB_BANDS],
    pub alpha: [f64; ERB_BANDS],
    pub a_const: [f64; ERB_BANDS],
    pub a_pow_alpha: [f64; ERB_BANDS],
    pub e_thrq: [f64; ERB_BANDS],
    /// Binaural-inhibition smoothing kernel `exp(-(0.08 g)^2)` over `+/-18 Cam`.
    inhib_kernel: Vec<f64>,
    inhib_half: usize,
    /// Equal-information (pink-noise) normalized reference specific loudness profile.
    pub pink_ref_norm: [f64; ERB_BANDS],
    /// Zwicker critical-band rate of every band centre, Bark.
    pub bark: [f64; ERB_BANDS],
    /// Terhardt threshold in quiet at every band centre, dB SPL and linear power.
    pub ath_db: [f64; ERB_BANDS],
    ath_lin: [f64; ERB_BANDS],
    /// Flat `ERB_BANDS x ERB_BANDS` matrix of `10^(S(dz)/10)` Zwicker spreading
    /// weights, row = evaluation band, column = masker band, diagonal zeroed.
    /// Precomputed because the ERB grid is fixed: the per-hop threshold is then a
    /// 75x75 multiply-add with no `powf` calls.
    mask_spread_lin: Vec<f64>,
}

impl Default for AuditoryModel {
    fn default() -> Self {
        Self::new()
    }
}

impl AuditoryModel {
    pub fn new() -> Self {
        let mut cams = [0.0; ERB_BANDS];
        let mut fc_hz = [0.0; ERB_BANDS];
        let mut p51_band = [0.0; ERB_BANDS];
        let mut g_lin = [0.0; ERB_BANDS];
        let mut alpha = [0.0; ERB_BANDS];
        let mut a_const = [0.0; ERB_BANDS];
        let mut a_pow_alpha = [0.0; ERB_BANDS];
        let mut e_thrq = [0.0; ERB_BANDS];

        for i in 0..ERB_BANDS {
            let c = ERB_START_CAM + ERB_STEP_CAM * (i as f64);
            let f = cam_to_hz(c);
            cams[i] = c;
            fc_hz[i] = f;
            p51_band[i] = p51(f);
            let gdb = g_low_db(f);
            let g = 10.0_f64.powf(gdb / 10.0);
            let al = alpha_for_g_db(gdb);
            let ac = a_for_g_db(gdb);
            let eth = 10.0_f64.powf(excitation_threshold_db(f) / 10.0);
            let ac_pow = ac.powf(al);

            g_lin[i] = g;
            alpha[i] = al;
            a_const[i] = ac;
            a_pow_alpha[i] = ac_pow;
            e_thrq[i] = eth;
        }

        // Zwicker/MPEG-1 masking analysis grid: Bark rate, Terhardt threshold in
        // quiet, and the fixed 75x75 Zwicker spreading matrix. The diagonal is zero
        // so `analyse_audibility` measures the threshold contributed by *other*
        // bands, not the band's own excitation.
        let mut bark = [0.0_f64; ERB_BANDS];
        let mut ath_db = [0.0_f64; ERB_BANDS];
        let mut ath_lin = [0.0_f64; ERB_BANDS];
        for i in 0..ERB_BANDS {
            bark[i] = hz_to_bark(fc_hz[i]);
            ath_db[i] = threshold_in_quiet_db(fc_hz[i]);
            ath_lin[i] = 10.0_f64.powf(ath_db[i] / 10.0);
        }
        let mut mask_spread_lin = vec![0.0_f64; ERB_BANDS * ERB_BANDS];
        for i in 0..ERB_BANDS {
            for j in 0..ERB_BANDS {
                if i != j {
                    let s = zwicker_spreading_db(bark[i] - bark[j]);
                    mask_spread_lin[i * ERB_BANDS + j] = 10.0_f64.powf(s / 10.0);
                }
            }
        }

        // Moore 2016 binaural-inhibition smoothing kernel W(g) = exp(-(0.08 g)^2)
        // sampled on the ERB grid over the g = -18..=18 Cam support (145 taps at
        // AMT's 0.25-Cam spacing; 73 here at 0.5 Cam).
        let inhib_half = (MOORE_2016_INHIB_SUPPORT_CAM / ERB_STEP_CAM).round() as usize;
        let mut inhib_kernel = Vec::with_capacity(2 * inhib_half + 1);
        let mut ksum = 0.0;
        for d in -(inhib_half as isize)..=(inhib_half as isize) {
            let g_cam = d as f64 * ERB_STEP_CAM;
            let w = (-(MOORE_2016_INHIB_KERNEL_RATE * g_cam).powi(2)).exp();
            inhib_kernel.push(w);
            ksum += w;
        }
        for w in &mut inhib_kernel {
            *w /= ksum;
        }

        let mut model = Self {
            cams,
            fc_hz,
            p51_band,
            g_lin,
            alpha,
            a_const,
            a_pow_alpha,
            e_thrq,
            inhib_kernel,
            inhib_half,
            pink_ref_norm: [1.0 / (ERB_BANDS as f64); ERB_BANDS],
            bark,
            ath_db,
            ath_lin,
            mask_spread_lin,
        };

        // Precompute the equal-information (pink-noise) reference specific loudness.
        // The spectral density is 1/f on the `1e6` power scale; summed over the 75
        // half-Cam bands (which overlap the 1-ERB filters by 2x) that is ~70.7 dB
        // SPL overall before the outer/middle-ear weighting.
        let mut pink_e = [0.0_f64; ERB_BANDS];
        for (i, &f) in model.fc_hz.iter().enumerate() {
            let erb_w = 24.673 * (0.004368 * f + 1.0);
            // Pink noise spectral density ~ 1/f; power in 1 ERB ~ erb_w / f.
            let om_pow = 10.0_f64.powf(outer_middle_ear_db(f) / 10.0);
            pink_e[i] = 1e6 * (erb_w / f) * om_pow;
        }
        let mut n_pink = [0.0_f64; ERB_BANDS];
        for i in 0..ERB_BANDS {
            n_pink[i] = model.specific_loudness_monaural(i, pink_e[i]);
        }
        let sum_pink: f64 = n_pink.iter().sum::<f64>().max(1e-18);
        for (dst, &n) in model.pink_ref_norm.iter_mut().zip(n_pink.iter()) {
            *dst = n / sum_pink;
        }
        model
    }

    /// Monaural ISO 532-2 specific loudness `N'(i)` in sones/Cam from linear cochlear excitation `e`.
    ///
    /// The three regimes of AMT `moore2016_monauralinstspecloudness.m`:
    /// `N1 = C ((G E + A)^alpha - A^alpha)` for `T <= E < 1e10`,
    /// `N2 = C (2E/(E+T))^1.5 ((G E + A)^alpha - A^alpha)` for `E < T` (live `E`,
    /// not the value frozen at threshold), and `N3 = C (E/1.0707)^0.2` for
    /// `E >= 1e10`.
    ///
    /// Non-finite excitation is zeroed (see the module's non-finite input contract):
    /// without that guard `+Inf` takes the N3 branch and poisons the loudness and
    /// gain state. `ABRAS_SABOTAGE_UNMASK_NAN_GUARD_OFF` restores the poisoning path
    /// in test builds so the contract test can be shown red.
    #[inline]
    pub fn specific_loudness_monaural(&self, band: usize, e: f64) -> f64 {
        if e <= 1e-12 {
            return 0.0;
        }
        if !e.is_finite() && !sabotage_flag("ABRAS_SABOTAGE_UNMASK_NAN_GUARD_OFF") {
            return 0.0;
        }
        if e >= 1e10 {
            // N3: high-level compressive regime (AMT N3 = C (E / 1.0707)^0.2).
            return MOORE_2016_C * (e / 1.0707).powf(0.2);
        }
        let val = (self.g_lin[band] * e + self.a_const[band]).powf(self.alpha[band])
            - self.a_pow_alpha[band];
        if e < self.e_thrq[band] {
            // N2: sub-threshold, evaluated at the live excitation (continuous with
            // N1 at E == T, since 2E/(E+T) == 1 there).
            let r = 2.0 * e / (e + self.e_thrq[band]);
            (MOORE_2016_C * r.powf(1.5) * val).max(0.0)
        } else {
            (MOORE_2016_C * val).max(0.0)
        }
    }

    /// Apply Moore, Glasberg, Varathanathan & Schlittenlacher (2016) binaural inhibition
    /// to short-term specific loudness vectors `(n_l, n_r)`.
    ///
    /// Returns `(n_l_inhibited, n_r_inhibited, total_binaural_sones)`.
    ///
    /// Uses `INHIB_ipsi = 2 / (1 + sech(N'_contra_sm / N'_ipsi_sm)^1.5978)` with the
    /// `exp(-(0.08 g)^2)` smoothing over `+/-18 Cam`, and divides
    /// `N'_ipsi / INHIB_ipsi`, matching the exact `1.500x` diotic summation and
    /// `1.000x` monaural asymptote. Per AMT `moore2016.m` this is applied to
    /// the **short-term** specific loudness, after the 22/30 ms integration,
    /// not to the instantaneous pattern.
    pub fn apply_binaural_inhibition(
        &self,
        n_l: &[f64; ERB_BANDS],
        n_r: &[f64; ERB_BANDS],
        out_l: &mut [f64; ERB_BANDS],
        out_r: &mut [f64; ERB_BANDS],
    ) -> f64 {
        let mut sm_l = [0.0_f64; ERB_BANDS];
        let mut sm_r = [0.0_f64; ERB_BANDS];
        let hk = self.inhib_half as isize;
        for i in 0..ERB_BANDS {
            let mut acc_l = 0.0;
            let mut acc_r = 0.0;
            let mut wsum = 0.0;
            for (k_idx, &w) in self.inhib_kernel.iter().enumerate() {
                let j = (i as isize) + (k_idx as isize) - hk;
                if j >= 0 && (j as usize) < ERB_BANDS {
                    let ju = j as usize;
                    acc_l += w * n_l[ju];
                    acc_r += w * n_r[ju];
                    wsum += w;
                }
            }
            let inv = if wsum > 0.0 { 1.0 / wsum } else { 1.0 };
            sm_l[i] = acc_l * inv;
            sm_r[i] = acc_r * inv;
        }

        let mut total = 0.0;
        for i in 0..ERB_BANDS {
            let inhib_l = binaural_inhib_factor(sm_l[i], sm_r[i]);
            let inhib_r = binaural_inhib_factor(sm_r[i], sm_l[i]);
            out_l[i] = n_l[i] / inhib_l;
            out_r[i] = n_r[i] / inhib_r;
            total += (out_l[i] + out_r[i]) * ERB_STEP_CAM;
        }
        total
    }

    /// Compute cochlear excitation pattern (`E_total` with asymmetric level-dependent
    /// `roex(p_l, p_u)` plus narrow `E_self` local band energy) from one-sided FFT
    /// power bins (calibrated to linear SPL power units `10^(L_dB/10)`).
    pub fn compute_excitation(
        &self,
        bin_freqs: &[f64],
        bin_om_power: &[f64],
        e_total: &mut [f64; ERB_BANDS],
        e_self: &mut [f64; ERB_BANDS],
    ) {
        e_total.fill(0.0);
        e_self.fill(0.0);
        let p51_1k = p51(1000.0);

        // First aggregate FFT bins into the 75 ERB-band input levels (fast, O(nb)) so
        // the asymmetric level-dependent roex spread runs in O(75^2) = 5625 ops/hop.
        let mut band_in = [0.0_f64; ERB_BANDS];
        for (k, &p_om) in bin_om_power.iter().enumerate() {
            if p_om <= 0.0 {
                continue;
            }
            let f = bin_freqs[k];
            if f < 20.0 || f > 18_000.0 {
                continue;
            }
            let c = hz_to_cam(f);
            let idx_f = (c - ERB_START_CAM) / ERB_STEP_CAM;
            let idx = idx_f.round().clamp(0.0, (ERB_BANDS - 1) as f64) as usize;
            band_in[idx] += p_om;
        }

        // ANSI S3.4 Eq. 3.49 / AMT `InputLevelPerERB`: the level per ERB at each
        // component is the roex-weighted sum of every component, each through its own
        // filter (`p = p51(f_i)`, deviation normalised by the contributor's frequency,
        // `g <= 4`). It drives the level-dependent lower skirt below, so a loud
        // neighbour raises the upward spread of masking of a quiet component and the
        // excitation pattern is not additive in its components.
        let mut l_x_band = [0.0_f64; ERB_BANDS];
        for (j, l_x) in l_x_band.iter_mut().enumerate() {
            if band_in[j] <= 0.0 {
                continue;
            }
            let f_j = self.fc_hz[j];
            let mut acc = 0.0;
            for (i, &p_i) in band_in.iter().enumerate() {
                if p_i <= 0.0 {
                    continue;
                }
                let f_i = self.fc_hz[i];
                let g_rel = (f_j - f_i) / f_i;
                if g_rel > 4.0 {
                    continue;
                }
                let pg = self.p51_band[i] * g_rel.abs();
                acc += p_i * (1.0 + pg) * (-pg).exp();
            }
            if acc > 0.0 {
                *l_x = 10.0 * acc.log10();
            }
        }

        // Level-dependent asymmetric roex(p_l, p_u) cochlear excitation spread.
        for src in 0..ERB_BANDS {
            let p_src = band_in[src];
            if p_src <= 1e-18 {
                continue;
            }
            e_self[src] += p_src;
            let f_src = self.fc_hz[src];
            let l_x = l_x_band[src];

            for (dst, e_dst) in e_total.iter_mut().enumerate() {
                if dst == src {
                    *e_dst += p_src;
                    continue;
                }
                let f_dst = self.fc_hz[dst];
                // ISO 532-2 / ANSI S3.4: the auditory filter is centred on the analysis
                // band f_dst and evaluated at component f_src. `g` is normalised by
                // f_dst (Eq. 3.45), the level-dependent lower skirt `p_l` applies when
                // f_src < f_dst (upward spread of masking, Eq. 3.46), and both slopes
                // are those of the destination filter: p_u = p51(f_dst) (Eq. 3.47) and
                // p_l = p_u - 0.35 (p_u / p51(1 kHz)) (L_ERB[k] - 51) (Eq. 3.48).
                let p_u = self.p51_band[dst];
                let g_rel = (f_src - f_dst).abs() / f_dst;
                let p = if f_src < f_dst {
                    (p_u - 0.35 * (p_u / p51_1k) * (l_x - 51.0)).max(0.1 * p_u)
                } else {
                    p_u
                };
                let pg = p * g_rel;
                if pg < 20.0 {
                    let w = (1.0 + pg) * (-pg).exp();
                    *e_dst += p_src * w;
                }
            }
        }
    }

    /// Zwicker/MPEG-1 Model 2 simultaneous-masking analysis of one narrow-band
    /// excitation pattern (`e_self`, linear SPL power per ERB band, diotic mean of
    /// the two ears).
    ///
    /// For every evaluation band `i` the masking threshold is the power sum of
    /// every *other* band's level through the asymmetric Zwicker spread,
    /// `sum_{j != i} e_j 10^(S(z_i - z_j)/10)`, floored by the Terhardt threshold
    /// in quiet. `hidden_db` and `excess_db` then say how far band `i` sits below
    /// or above that local floor, and `dominance_db` compares it with the loudest
    /// band 2-12 Bark away, which separates a narrow resonance from a supported
    /// harmonic/broadband lead.
    pub fn analyse_audibility(&self, e_self: &[f64; ERB_BANDS]) -> AudibilityBands {
        let mut out = AudibilityBands {
            threshold_quiet_db: self.ath_db,
            masking_threshold_db: [-300.0; ERB_BANDS],
            hidden_db: [0.0; ERB_BANDS],
            excess_db: [0.0; ERB_BANDS],
            dominance_db: [0.0; ERB_BANDS],
            masker_contrast_db: [0.0; ERB_BANDS],
            local_bump_db: [0.0; ERB_BANDS],
            resonance: [0.0; ERB_BANDS],
        };

        let mut own_lin = [1e-30_f64; ERB_BANDS];
        let mut own_db = [-300.0_f64; ERB_BANDS];
        for i in 0..ERB_BANDS {
            let e = e_self[i];
            if e.is_finite() && e > 1e-30 {
                own_lin[i] = e;
                own_db[i] = 10.0 * e.log10();
            }
        }

        for i in 0..ERB_BANDS {
            let row = i * ERB_BANDS;
            let mut acc = 0.0;
            for j in 0..ERB_BANDS {
                // The diagonal is precomputed as zero, so this is "other bands only".
                acc += own_lin[j] * self.mask_spread_lin[row + j];
            }
            let thr_lin = acc.max(self.ath_lin[i]).max(1e-30);
            let thr_db = 10.0 * thr_lin.log10();
            out.masking_threshold_db[i] = thr_db;
            out.hidden_db[i] = (thr_db - own_db[i]).max(0.0);
            out.excess_db[i] = (own_db[i] - thr_db).max(0.0);
        }

        // A narrow resonance has no spectral support within its critical-band
        // neighbourhood; a harmonic series or a broadband lead does. Bands 2..=12
        // Bark away cover several harmonics of a low fundamental while excluding
        // the band's own roex skirt. The same neighbourhood gives the masker
        // contrast used to gate hidden-band recovery.
        for i in 0..ERB_BANDS {
            let mut support_db = -300.0_f64;
            let mut near_db = -300.0_f64;
            for j in 0..ERB_BANDS {
                let dz = (self.bark[i] - self.bark[j]).abs();
                if (2.0..=12.0).contains(&dz) {
                    support_db = support_db.max(own_db[j]);
                }
                // Bands 1..=3 Bark away, matching the `local_bump_db` doc and the
                // inclusive `dominance_db` neighbourhood. The pre-2026-12 code used
                // `1.0..3.0`, silently excluding a band exactly 3.0 Bark away;
                // `ABRAS_SABOTAGE_UNMASK_BUMP_EXCLUSIVE_3` restores that bound so
                // the boundary test is shown red.
                let in_bump = if sabotage_flag("ABRAS_SABOTAGE_UNMASK_BUMP_EXCLUSIVE_3") {
                    (1.0..3.0).contains(&dz)
                } else {
                    (1.0..=3.0).contains(&dz)
                };
                if in_bump {
                    near_db = near_db.max(own_db[j]);
                }
            }
            let dominance = (own_db[i] - support_db).clamp(0.0, 60.0);
            out.dominance_db[i] = dominance;
            out.masker_contrast_db[i] = (support_db - own_db[i]).clamp(0.0, 60.0);
            out.local_bump_db[i] = (own_db[i] - near_db).clamp(-60.0, 60.0);
            out.resonance[i] = smoothstep(dominance, 8.0, 20.0);
        }
        out
    }
}

/// Moore et al. (2016) binaural inhibition denominator `INHIB_ipsi in [1.0, 2.0]`.
#[inline]
pub fn binaural_inhib_factor(n_ipsi_sm: f64, n_contra_sm: f64) -> f64 {
    if n_contra_sm <= 1e-18 {
        return 1.0;
    }
    if n_ipsi_sm <= 1e-18 {
        return 2.0;
    }
    let ratio = (n_contra_sm / n_ipsi_sm).min(40.0);
    let sech = 1.0 / ratio.cosh();
    let denom = 1.0 + sech.powf(MOORE_2016_INHIB_P);
    2.0 / denom
}

/// Streaming stereo Moore-2016 perceptual unmasking dynamic EQ using zero-padded
/// linear-convolution overlap-add with strictly causal minimum-phase FIR updates.
pub struct UnmaskEq {
    cfg: UnmaskCfg,
    sample_rate: u32,
    win_len: usize,
    hop: usize,
    n_fft: usize,
    nb: usize,
    plan: FftPlan,
    /// Analysis-only COLA window (`0.5 * periodic_hann` at 75% overlap, sum == 1.0).
    win_a: Vec<f64>,
    /// Precomputed bin frequencies (Hz) and outer+middle ear linear power weights.
    bin_freqs: Vec<f64>,
    bin_om_pow: Vec<f64>,
    /// Power calibration scale converting windowed FFT `|X|^2` to linear SPL power (`10^(L/10)`).
    spl_scale: f64,
    /// Auditory model (75 ERB bands + binaural inhibition).
    model: AuditoryModel,
    /// Per-band short-term (`22 ms / 30 ms`) and long-term (`99 ms / 751 ms`) specific loudness.
    st_loudness: [f64; ERB_BANDS],
    lt_loudness: [f64; ERB_BANDS],
    /// Per-ear short-term specific loudness (the binaural-inhibition input: the
    /// ISO 532-2 / Moore 2016 stage order integrates first, then inhibits).
    st_loudness_l: [f64; ERB_BANDS],
    st_loudness_r: [f64; ERB_BANDS],
    /// Smoothed EQ gain in dB per ERB band.
    smooth_gain_db: [f64; ERB_BANDS],
    /// Temporal smoothing coefficients per hop.
    st_atk: f64,
    st_rel: f64,
    lt_atk: f64,
    lt_rel: f64,
    gain_smooth: f64,
    /// Input sliding frame buffers (length `win_len`).
    in_l: Vec<f64>,
    in_r: Vec<f64>,
    in_fill: usize,
    /// Output overlap-add accumulators (length `n_fft`).
    ola_l: Vec<f64>,
    ola_r: Vec<f64>,
    /// Reusable FFT & spectral scratch buffers.
    frame_buf: Vec<f64>,
    fft_scratch: Vec<Complex>,
    spec_l: Vec<Complex>,
    spec_r: Vec<Complex>,
    bin_pow_l: Vec<f64>,
    bin_pow_r: Vec<f64>,
    mag_target: Vec<f64>,
    fir_ir: Vec<f64>,
    h_min: Vec<Complex>,
    out_frame: Vec<f64>,
    /// Cached peak gain excursion for diagnostics/tests.
    max_abs_gain_db: f64,
    /// Sabotage: `ABRAS_SABOTAGE_UNMASK_BIAS_UNIFORM` restores the pre-fix law that
    /// added one uniform bias offset to both the recovery and the taming branch, so
    /// the loudness-weighted mean removal cancels it and `bias` cannot shift the
    /// recovery/taming balance. Red-proofs the controls test below.
    bias_uniform_sabotage: bool,
    /// Sabotage: `ABRAS_SABOTAGE_UNMASK_NO_BRIGHTEN` drops the brighten reference
    /// tilt and gain shelf. Red-proofs the brighten assertion in the controls test.
    no_brighten_sabotage: bool,
    /// Smoothed narrow-resonance likelihood per ERB band (150 ms), used to gate the
    /// taming branch so a broadband or harmonic loud lead is not crushed.
    resonance_smooth: [f64; ERB_BANDS],
    res_smooth: f64,
    /// Sabotage: `ABRAS_SABOTAGE_GULLFOSS` forces the resonance likelihood to 1 on
    /// every band, i.e. restores the pre-lane law that tames any loud band whether it
    /// is a narrow resonance or an intentional lead. Red-proofs the lead-vs-resonance
    /// fixture below.
    gullfoss_sabotage: bool,
    /// Frames consumed (for exact flush accounting).
    fed: usize,
    emitted: usize,
}

impl UnmaskEq {
    /// Construct the unmasking EQ, panicking on an out-of-range configuration.
    ///
    /// [`UnmaskCfg::validate_ranges`] runs before the `enable` gate is consulted:
    /// this constructor always builds an *active* EQ — `cfg.enable` is a caller-side
    /// switch honoured by the CLI (`main.rs` gates construction) and the pipeline
    /// (`pipeline.rs` gates on `enable`), not by this type. An invalid config is
    /// therefore a hard error even when `enable == false`. Use [`Self::try_new`] to
    /// handle it as an error.
    pub fn new(cfg: UnmaskCfg, sample_rate: u32) -> Self {
        Self::try_new(cfg, sample_rate).unwrap_or_else(|e| panic!("UnmaskEq: {e}"))
    }

    /// Fallible constructor: rejects out-of-range [`UnmaskCfg`] fields instead of
    /// panicking (a negative `max_gain_db` used to reach `f64::clamp(-max_g, max_g)`
    /// and panic on the first audible hop, deep inside the DSP).
    ///
    /// `ABRAS_SABOTAGE_UNMASK_VALIDATE_OFF` (test builds only) skips the check so
    /// the rejection tests can be shown red.
    pub fn try_new(cfg: UnmaskCfg, sample_rate: u32) -> Result<Self, String> {
        if !sabotage_flag("ABRAS_SABOTAGE_UNMASK_VALIDATE_OFF") {
            cfg.validate_ranges()?;
        }
        let scale = sr_scale(sample_rate);
        let win_len = 1024 * scale;
        let hop = win_len / 4;
        let n_fft = 2 * win_len;
        let nb = n_fft / 2 + 1;
        let plan = FftPlan::new(n_fft);

        // Analysis-only 75%-overlap COLA window: `0.25 * (1 - cos(2*pi*i/W))` sums to 1.000000.
        let inv_w = 1.0 / (win_len as f64);
        let win_a: Vec<f64> = (0..win_len)
            .map(|i| 0.25 * (1.0 - (2.0 * PI * (i as f64) * inv_w).cos()))
            .collect();
        // Coherent sum of analysis window: `sum(win_a) = W / 4`.
        // For a unit-amplitude sine `sin(2*pi*f*t)`, single-sided FFT peak has `|X[k]| = 0.5 * sum(win_a)`.
        // So `|X[k]|^2 / (0.25 * (sum(win_a))^2) == 1.0` for 0 dBFS peak sine!
        let w_sum: f64 = win_a.iter().sum();
        let spl_ref_pow = 10.0_f64.powf(NOMINAL_FULL_SCALE_SPL_DB / 10.0);
        let spl_scale = spl_ref_pow / (0.25 * w_sum * w_sum);

        let df = (sample_rate as f64) / (n_fft as f64);
        let bin_freqs: Vec<f64> = (0..nb).map(|k| (k as f64) * df).collect();
        let bin_om_pow: Vec<f64> = bin_freqs
            .iter()
            .map(|&f| 10.0_f64.powf(outer_middle_ear_db(f.max(20.0)) / 10.0))
            .collect();

        let dt = (hop as f64) / (sample_rate.max(8_000) as f64);
        let coef = |tau_ms: f64| 1.0 - (-dt / (tau_ms * 1e-3)).exp();
        // `ABRAS_SABOTAGE_UNMASK_LEGACY_TAU` restores the 2016 original release
        // constants for the ISO 532-3 constants test below; the shipped default
        // is the 2018 revision.
        let (st_rel_ms, lt_rel_ms) = if sabotage_flag("ABRAS_SABOTAGE_UNMASK_LEGACY_TAU") {
            (50.0, 2_000.0)
        } else {
            (ST_RELEASE_MS, LT_RELEASE_MS)
        };
        let bias_uniform_sabotage = sabotage_flag("ABRAS_SABOTAGE_UNMASK_BIAS_UNIFORM");
        let no_brighten_sabotage = sabotage_flag("ABRAS_SABOTAGE_UNMASK_NO_BRIGHTEN");
        let gullfoss_sabotage = sabotage_flag("ABRAS_SABOTAGE_GULLFOSS");

        Ok(Self {
            cfg,
            sample_rate,
            win_len,
            hop,
            n_fft,
            nb,
            plan,
            win_a,
            bin_freqs,
            bin_om_pow,
            spl_scale,
            model: AuditoryModel::new(),
            st_loudness: [0.0; ERB_BANDS],
            lt_loudness: [0.0; ERB_BANDS],
            st_loudness_l: [0.0; ERB_BANDS],
            st_loudness_r: [0.0; ERB_BANDS],
            smooth_gain_db: [0.0; ERB_BANDS],
            st_atk: coef(ST_ATTACK_MS),
            st_rel: coef(st_rel_ms),
            lt_atk: coef(LT_ATTACK_MS),
            lt_rel: coef(lt_rel_ms),
            gain_smooth: coef(45.0),
            in_l: vec![0.0; win_len],
            in_r: vec![0.0; win_len],
            in_fill: 0,
            ola_l: vec![0.0; n_fft],
            ola_r: vec![0.0; n_fft],
            frame_buf: vec![0.0; n_fft],
            fft_scratch: vec![Complex::ZERO; n_fft],
            spec_l: vec![Complex::ZERO; nb],
            spec_r: vec![Complex::ZERO; nb],
            bin_pow_l: vec![0.0; nb],
            bin_pow_r: vec![0.0; nb],
            mag_target: vec![1.0; nb],
            fir_ir: vec![0.0; n_fft],
            h_min: vec![Complex::ONE; nb],
            out_frame: vec![0.0; n_fft],
            max_abs_gain_db: 0.0,
            bias_uniform_sabotage,
            no_brighten_sabotage,
            resonance_smooth: [0.0; ERB_BANDS],
            res_smooth: coef(150.0),
            gullfoss_sabotage,
            fed: 0,
            emitted: 0,
        })
    }

    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Algorithmic streaming latency in samples (`win_len - hop`).
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.win_len - self.hop
    }

    /// Peak absolute per-band EQ gain applied so far (in dB).
    #[inline]
    pub fn max_abs_gain_db(&self) -> f64 {
        self.max_abs_gain_db
    }

    /// Process planar stereo slices `left` and `right`, appending output samples to `out_l`/`out_r`.
    pub fn process(
        &mut self,
        left: &[f64],
        right: &[f64],
        out_l: &mut Vec<f64>,
        out_r: &mut Vec<f64>,
    ) {
        debug_assert_eq!(left.len(), right.len());
        let len = left.len();
        if len == 0 {
            return;
        }
        self.fed += len;
        let mut idx = 0;
        let write_start = self.win_len - self.hop;
        while idx < len {
            let take = (self.hop - self.in_fill).min(len - idx);
            let dst = write_start + self.in_fill;
            self.in_l[dst..dst + take].copy_from_slice(&left[idx..idx + take]);
            self.in_r[dst..dst + take].copy_from_slice(&right[idx..idx + take]);
            self.in_fill += take;
            idx += take;

            if self.in_fill == self.hop {
                self.process_hop(out_l, out_r);
                self.in_l.copy_within(self.hop..self.win_len, 0);
                self.in_r.copy_within(self.hop..self.win_len, 0);
                self.in_fill = 0;
            }
        }
    }

    /// Drain the remaining algorithmic latency so the stage has emitted exactly
    /// `fed + latency_samples()` samples in total: feed `latency + hop` zeros
    /// (the partial hop plus the `win_len - hop` pre-roll), append the first
    /// `fed + latency - emitted` samples of that output, and restore the input
    /// counter. This matches the `StnDecomposer` / `EnhanceProcessor` convention.
    /// The call is idempotent: a second flush emits nothing.
    pub fn flush(&mut self, out_l: &mut Vec<f64>, out_r: &mut Vec<f64>) {
        let target_total = self.fed + self.latency_samples();
        let emitted_before = self.emitted;
        if emitted_before >= target_total {
            return;
        }
        let need_zeros = if sabotage_flag("ABRAS_SABOTAGE_UNMASK_FLUSH_SHORT") {
            self.latency_samples().saturating_sub(self.hop)
        } else {
            self.latency_samples() + self.hop
        };
        let zeros = vec![0.0_f64; need_zeros];
        let mut tmp_l = Vec::new();
        let mut tmp_r = Vec::new();
        let saved_fed = self.fed;
        self.process(&zeros, &zeros, &mut tmp_l, &mut tmp_r);
        self.fed = saved_fed;
        let take = target_total.saturating_sub(emitted_before).min(tmp_l.len());
        out_l.extend_from_slice(&tmp_l[..take]);
        out_r.extend_from_slice(&tmp_r[..take]);
        self.emitted = emitted_before + take;
    }

    /// Advance the ISO 532-2 / Moore 2016 loudness integration for one hop.
    ///
    /// Stage order follows AMT `moore2016.m`: monaural specific loudness -> short-term
    /// integration per ear (`22 ms / 30 ms`) -> binaural inhibition of the short-term
    /// patterns -> binaural short-term specific loudness (sum of the ears) -> long-term
    /// integration (`99 ms / 751 ms`) of that short-term pattern. Returns the binaural
    /// short-term loudness in sones.
    fn advance_loudness(
        &mut self,
        n_mono_l: &[f64; ERB_BANDS],
        n_mono_r: &[f64; ERB_BANDS],
    ) -> f64 {
        for i in 0..ERB_BANDS {
            let a_l = if n_mono_l[i] > self.st_loudness_l[i] {
                self.st_atk
            } else {
                self.st_rel
            };
            self.st_loudness_l[i] += (n_mono_l[i] - self.st_loudness_l[i]) * a_l;

            let a_r = if n_mono_r[i] > self.st_loudness_r[i] {
                self.st_atk
            } else {
                self.st_rel
            };
            self.st_loudness_r[i] += (n_mono_r[i] - self.st_loudness_r[i]) * a_r;
        }

        let mut n_inh_l = [0.0_f64; ERB_BANDS];
        let mut n_inh_r = [0.0_f64; ERB_BANDS];
        let total_sones = self.model.apply_binaural_inhibition(
            &self.st_loudness_l,
            &self.st_loudness_r,
            &mut n_inh_l,
            &mut n_inh_r,
        );

        for i in 0..ERB_BANDS {
            let n_st = n_inh_l[i] + n_inh_r[i];
            self.st_loudness[i] = n_st;
            let a_lt = if n_st > self.lt_loudness[i] {
                self.lt_atk
            } else {
                self.lt_rel
            };
            self.lt_loudness[i] += (n_st - self.lt_loudness[i]) * a_lt;
        }
        total_sones
    }

    /// Compute the bounded perceptual unmasking minimum-phase transfer function `H_min`
    /// for the current frame.
    fn update_min_phase_filter(&mut self) {
        if self.cfg.recover == 0.0 && self.cfg.tame == 0.0 && self.cfg.brighten == 0.0 {
            self.h_min.fill(Complex::ONE);
            return;
        }

        // Convert complex FFT bins into outer+middle-ear-weighted linear SPL power.
        for k in 0..self.nb {
            let s = self.spl_scale * self.bin_om_pow[k];
            self.bin_pow_l[k] = self.spec_l[k].norm_sq() * s;
            self.bin_pow_r[k] = self.spec_r[k].norm_sq() * s;
        }

        let mut e_tot_l = [0.0_f64; ERB_BANDS];
        let mut e_self_l = [0.0_f64; ERB_BANDS];
        let mut e_tot_r = [0.0_f64; ERB_BANDS];
        let mut e_self_r = [0.0_f64; ERB_BANDS];

        self.model.compute_excitation(
            &self.bin_freqs,
            &self.bin_pow_l,
            &mut e_tot_l,
            &mut e_self_l,
        );
        self.model.compute_excitation(
            &self.bin_freqs,
            &self.bin_pow_r,
            &mut e_tot_r,
            &mut e_self_r,
        );

        let mut n_mono_l = [0.0_f64; ERB_BANDS];
        let mut n_mono_r = [0.0_f64; ERB_BANDS];
        for i in 0..ERB_BANDS {
            n_mono_l[i] = self.model.specific_loudness_monaural(i, e_tot_l[i]);
            n_mono_r[i] = self.model.specific_loudness_monaural(i, e_tot_r[i]);
        }

        let total_sones = self.advance_loudness(&n_mono_l, &n_mono_r);

        let mut st_sum = 0.0;
        let mut lt_sum = 0.0;
        for i in 0..ERB_BANDS {
            st_sum += self.st_loudness[i];
            lt_sum += self.lt_loudness[i];
        }

        // Gullfoss local masking analysis (Zwicker/MPEG-1 Model 2). The threshold is
        // composed from the diotic mean narrow-band excitation; the resonance
        // likelihood is then smoothed over 150 ms so only a persistent peak is tamed.
        // This runs even through the silence gate below, so the likelihood decays
        // instead of freezing when the programme goes quiet.
        let mut e_self_mean = [0.0_f64; ERB_BANDS];
        for i in 0..ERB_BANDS {
            e_self_mean[i] = 0.5 * (e_self_l[i] + e_self_r[i]);
        }
        let audibility_bands = self.model.analyse_audibility(&e_self_mean);
        for i in 0..ERB_BANDS {
            self.resonance_smooth[i] +=
                (audibility_bands.resonance[i] - self.resonance_smooth[i]) * self.res_smooth;
        }

        // Gate silently when total loudness is near silence (< 0.02 sone) so noise floor isn't boosted.
        let mut target_db = [0.0_f64; ERB_BANDS];
        if total_sones > 0.02 && st_sum > 1e-6 {
            let ref_scale = 0.65 * st_sum + 0.35 * lt_sum.max(st_sum);
            let max_g = self.cfg.max_gain_db;
            // `bias` shifts the recovery/taming balance per band. The sabotage leg
            // restores the pre-fix law: one uniform offset added to both branches,
            // which the loudness-weighted mean removal then almost cancels.
            let bias_uniform = self.bias_uniform_sabotage;
            let bias_db = if bias_uniform {
                self.cfg.bias * 1.5
            } else {
                0.0
            };
            let (recover, tame) = if bias_uniform {
                (self.cfg.recover, self.cfg.tame)
            } else {
                (
                    self.cfg.recover,
                    self.cfg.tame * (1.0 + 0.75 * self.cfg.bias).clamp(0.0, 2.0),
                )
            };

            let mut weighted_gain_sum = 0.0;
            let mut weight_sum = 0.0;

            for i in 0..ERB_BANDS {
                // Tilt equal-information pink reference by `brighten` (±3 dB across ERB span).
                let norm_pos = (i as f64) / ((ERB_BANDS - 1) as f64) - 0.5;
                let tilt_lin = if self.no_brighten_sabotage {
                    1.0
                } else {
                    10.0_f64.powf((self.cfg.brighten * 3.0 * norm_pos) / 20.0)
                };
                let n_target = (ref_scale * self.model.pink_ref_norm[i] * tilt_lin).max(1e-6);
                let n_cur = self.st_loudness[i];

                // Audibility gate: only boost bands that actually contain signal energy above threshold.
                let e_local = 0.5 * (e_self_l[i] + e_self_r[i]);
                let e_tot = 0.5 * (e_tot_l[i] + e_tot_r[i]);
                let audibility =
                    (e_local / (e_local + 25.0 * self.model.e_thrq[i])).clamp(0.0, 1.0);

                // Perceptual loudness deviation in dB (sone^2 ~ intensity^0.4 -> ~20 dB/decade).
                let ratio = (n_cur + 1e-6) / n_target;
                let dev_db = 20.0 * ratio.log10();

                // Spread-masking excess: when neighboring bands inject excitation `e_tot > e_local`
                // onto an audible band `i`, recovery lifts band `i` out of the masker's skirt.
                let spread_mask_db = if e_local > 1e-12 && e_tot > e_local {
                    (10.0 * (e_tot / e_local).log10()).min(18.0) * audibility
                } else {
                    0.0
                };

                // Local masking imbalance (Gullfoss stage): a band under the local
                // masking floor is lifted, while a local masker is tamed only to the
                // extent that it is a *narrow* peak. A broadband or harmonic loud lead
                // has support 2..12 Bark away (resonance ~ 0) and is not crushed.
                // `ABRAS_SABOTAGE_GULLFOSS` zeroes both local terms and forces
                // resonance = 1, restoring the pre-lane global-reference law exactly.
                let (local_hidden, local_excess, resonance, local_gate) = if self.gullfoss_sabotage
                {
                    (0.0, 0.0, 1.0, 1.0)
                } else {
                    // A hidden band is actionable only when a nearby masker
                    // dominates it (`masker_contrast_db`) and it is a local bump
                    // rather than the masker's own decaying skirt
                    // (`local_bump_db`). Without the gates, a flat noise bed
                    // (every band hidden by the ensemble power sum) would be
                    // lifted uniformly, and the loudness-neutral mean removal
                    // would then attenuate a genuine lead that was not itself
                    // hidden. The same gates apply to the roex spread-recovery
                    // term, for the same reason.
                    let contrast_gate =
                        smoothstep(audibility_bands.masker_contrast_db[i], 3.0, 10.0);
                    let bump_gate = smoothstep(audibility_bands.local_bump_db[i], -6.0, 0.0);
                    let gate = contrast_gate * bump_gate;
                    (
                        audibility_bands.hidden_db[i].min(18.0) * gate,
                        audibility_bands.excess_db[i].min(18.0),
                        self.resonance_smooth[i],
                        gate,
                    )
                };
                let tame_target = (0.45 * dev_db.max(0.0) + 0.35 * local_excess) * resonance;
                let recover_target = 0.40 * (-dev_db).max(0.0) * audibility
                    + 0.35 * spread_mask_db * local_gate
                    + 0.30 * local_hidden * audibility;
                let raw_db = -tame * tame_target + recover * recover_target + bias_db * 0.25;

                // Add pure brighten shelf component smoothly when requested.
                let b_db = if self.no_brighten_sabotage {
                    0.0
                } else {
                    self.cfg.brighten * 3.0 * norm_pos
                };
                let g = (raw_db + b_db).clamp(-max_g, max_g);
                target_db[i] = g;

                let w = n_cur + 1e-4;
                weighted_gain_sum += w * g;
                weight_sum += w;
            }

            // Loudness-neutral mean-zero removal, weighted by current specific
            // loudness. Only the pre-fix sabotage law relaxes it to leave a net tilt.
            let mean_db = if weight_sum > 0.0 {
                let factor = if bias_uniform {
                    1.0 - 0.35 * self.cfg.bias.abs()
                } else {
                    1.0
                };
                (weighted_gain_sum / weight_sum) * factor
            } else {
                0.0
            };
            for g in &mut target_db {
                *g = (*g - mean_db).clamp(-max_g, max_g);
            }
        }

        // Smooth ERB gains across adjacent bands (3-tap `[0.25, 0.5, 0.25]`) and in time.
        let mut spat_db = [0.0_f64; ERB_BANDS];
        for i in 0..ERB_BANDS {
            let prev = target_db[i.saturating_sub(1)];
            let next = target_db[(i + 1).min(ERB_BANDS - 1)];
            spat_db[i] = 0.25 * prev + 0.5 * target_db[i] + 0.25 * next;
        }
        // No-notch guard: after the 3-tap pass no band may sit more than 3 dB below
        // both neighbours. This preserves broad cuts while making a single-band
        // notch impossible. Two passes so a lifted band can propagate leftwards;
        // the temporal smoother below is a convex combination of two curves that
        // both satisfy the bound, so `smooth_gain_db` satisfies it at all times.
        const NOTCH_GUARD_DB: f64 = 3.0;
        for _ in 0..2 {
            for i in 1..ERB_BANDS - 1 {
                let floor = spat_db[i - 1].max(spat_db[i + 1]) - NOTCH_GUARD_DB;
                if spat_db[i] < floor {
                    spat_db[i] = floor;
                }
            }
        }
        for (smooth, &spat) in self.smooth_gain_db.iter_mut().zip(spat_db.iter()) {
            *smooth += (spat - *smooth) * self.gain_smooth;
            let a = smooth.abs();
            if a > self.max_abs_gain_db {
                self.max_abs_gain_db = a;
            }
        }

        // Interpolate smooth ERB dB curve onto linear FFT magnitude grid (DC and Nyquist tapered).
        self.mag_target[0] = 1.0;
        for k in 1..self.nb {
            let f = self.bin_freqs[k];
            let g_db = if f <= self.model.fc_hz[0] {
                let t = (f / self.model.fc_hz[0]).clamp(0.0, 1.0);
                t * self.smooth_gain_db[0]
            } else if f >= self.model.fc_hz[ERB_BANDS - 1] {
                let span =
                    (0.5 * (self.sample_rate as f64) - self.model.fc_hz[ERB_BANDS - 1]).max(100.0);
                let t = (1.0 - (f - self.model.fc_hz[ERB_BANDS - 1]) / span).clamp(0.0, 1.0);
                t * self.smooth_gain_db[ERB_BANDS - 1]
            } else {
                let c = hz_to_cam(f);
                let pos = ((c - ERB_START_CAM) / ERB_STEP_CAM).clamp(0.0, (ERB_BANDS - 1) as f64);
                let i0 = (pos.floor() as usize).min(ERB_BANDS - 2);
                let frac = pos - (i0 as f64);
                self.smooth_gain_db[i0]
                    + frac * (self.smooth_gain_db[i0 + 1] - self.smooth_gain_db[i0])
            };
            self.mag_target[k] = 10.0_f64.powf(g_db / 20.0);
        }

        // Synthesize strictly causal minimum-phase FIR of length <= win_len via Hilbert cepstrum,
        // apply half-Kaiser tail taper, and zero-pad back to n_fft so OLA is exact linear convolution.
        let h_raw = minimum_phase_spectrum(&self.mag_target, &self.plan);
        self.plan
            .irfft(&h_raw, &mut self.fft_scratch, &mut self.fir_ir);
        half_kaiser_tail_apply(&mut self.fir_ir[..self.win_len], self.win_len / 4, 8.0);
        for v in &mut self.fir_ir[self.win_len..] {
            *v = 0.0;
        }
        self.plan
            .rfft(&self.fir_ir, &mut self.fft_scratch, &mut self.h_min);
    }

    fn process_hop(&mut self, out_l: &mut Vec<f64>, out_r: &mut Vec<f64>) {
        // Window + zero-pad left channel into n_fft.
        for i in 0..self.win_len {
            self.frame_buf[i] = self.in_l[i] * self.win_a[i];
        }
        for i in self.win_len..self.n_fft {
            self.frame_buf[i] = 0.0;
        }
        self.plan
            .rfft(&self.frame_buf, &mut self.fft_scratch, &mut self.spec_l);

        // Window + zero-pad right channel into n_fft.
        for i in 0..self.win_len {
            self.frame_buf[i] = self.in_r[i] * self.win_a[i];
        }
        for i in self.win_len..self.n_fft {
            self.frame_buf[i] = 0.0;
        }
        self.plan
            .rfft(&self.frame_buf, &mut self.fft_scratch, &mut self.spec_r);

        // Compute Moore-2016 perceptual unmasking minimum-phase filter H_min.
        self.update_min_phase_filter();

        // Linear convolution in frequency domain + overlap-add for Left.
        for k in 0..self.nb {
            self.spec_l[k] = self.spec_l[k].mul(self.h_min[k]);
        }
        self.plan
            .irfft(&self.spec_l, &mut self.fft_scratch, &mut self.out_frame);
        for i in 0..self.n_fft {
            self.ola_l[i] += self.out_frame[i];
        }

        // Linear convolution in frequency domain + overlap-add for Right.
        for k in 0..self.nb {
            self.spec_r[k] = self.spec_r[k].mul(self.h_min[k]);
        }
        self.plan
            .irfft(&self.spec_r, &mut self.fft_scratch, &mut self.out_frame);
        for i in 0..self.n_fft {
            self.ola_r[i] += self.out_frame[i];
        }

        out_l.extend_from_slice(&self.ola_l[..self.hop]);
        out_r.extend_from_slice(&self.ola_r[..self.hop]);
        self.emitted += self.hop;

        self.ola_l.copy_within(self.hop..self.n_fft, 0);
        self.ola_r.copy_within(self.hop..self.n_fft, 0);
        for i in (self.n_fft - self.hop)..self.n_fft {
            self.ola_l[i] = 0.0;
            self.ola_r[i] = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moore_2016_sone_calibration_and_binaural_inhibition_exact() {
        let model = AuditoryModel::new();
        // Pure 1 kHz tone at 40 dB SPL (free-field -> outer+middle ear = 0.0 dB at 1 kHz).
        let mut e_40 = [0.0_f64; ERB_BANDS];
        let p_1k = p51(1000.0);
        for (i, &f) in model.fc_hz.iter().enumerate() {
            // Same filter convention as `compute_excitation`: the filter is centred on
            // the analysis band f and evaluated at the 1 kHz component (ANSI S3.4
            // Eq. 3.44-3.48, destination slopes p_u = p51(f)).
            let p_u = p51(f);
            let g_rel = (1000.0 - f).abs() / f;
            let p = if 1000.0 < f {
                (p_u - 0.35 * (p_u / p_1k) * (40.0 - 51.0)).max(0.1 * p_u)
            } else {
                p_u
            };
            let pg = p * g_rel;
            let w = if pg < 20.0 {
                (1.0 + pg) * (-pg).exp()
            } else {
                0.0
            };
            e_40[i] = 1e4 * w;
        }
        let mut n_mono = [0.0_f64; ERB_BANDS];
        for i in 0..ERB_BANDS {
            n_mono[i] = model.specific_loudness_monaural(i, e_40[i]);
        }
        let zeros = [0.0_f64; ERB_BANDS];
        let mut out_l = [0.0_f64; ERB_BANDS];
        let mut out_r = [0.0_f64; ERB_BANDS];

        let sones_monaural =
            model.apply_binaural_inhibition(&n_mono, &zeros, &mut out_l, &mut out_r);
        let sones_diotic =
            model.apply_binaural_inhibition(&n_mono, &n_mono, &mut out_l, &mut out_r);

        // ISO 532-2 / Moore 2016: 1 kHz 40 dB SPL diotic == ~1.00 sone.
        assert!(
            (sones_diotic - 1.0).abs() < 0.05,
            "1 kHz 40 dB SPL diotic expected ~1.0 sone, got {sones_diotic:.4}"
        );
        // Binaural inhibition ratio (diotic / monaural) == 1.500x (NOT 2.0x!).
        let bin_ratio = sones_diotic / sones_monaural;
        assert!(
            (bin_ratio - 1.5).abs() < 1e-3,
            "Moore 2016 binaural summation ratio expected 1.500, got {bin_ratio:.6}"
        );

        // +10 dB (50 dB SPL) must approximately double perceived loudness (~2.0x).
        let mut n_50 = [0.0_f64; ERB_BANDS];
        for i in 0..ERB_BANDS {
            n_50[i] = model.specific_loudness_monaural(i, e_40[i] * 10.0);
        }
        let sones_50 = model.apply_binaural_inhibition(&n_50, &n_50, &mut out_l, &mut out_r);
        let dbl = sones_50 / sones_diotic;
        assert!(
            (1.85..=2.15).contains(&dbl),
            "+10 dB loudness doubling ratio expected ~2.0, got {dbl:.3}"
        );
    }

    #[test]
    fn excitation_uses_destination_filter_slopes() {
        let model = AuditoryModel::new();
        let mut e_tot = [0.0_f64; ERB_BANDS];
        let mut e_self = [0.0_f64; ERB_BANDS];
        // One 90 dB SPL component at 200 Hz.
        model.compute_excitation(&[200.0], &[1e9], &mut e_tot, &mut e_self);

        let src = e_self
            .iter()
            .position(|&e| e > 0.0)
            .expect("the 200 Hz component must land in exactly one band");
        assert_eq!(
            e_self.iter().filter(|&&e| e > 0.0).count(),
            1,
            "one component must excite exactly one self band"
        );
        let f_src = model.fc_hz[src];
        let level_db = 90.0;

        // Destination in the 2 kHz region. ANSI S3.4 Eq. 3.44-3.48: the filter is
        // centred on the analysis band, so the level-dependent lower skirt uses
        // p_u = p51(f_dst), while the source only supplies L_ERB = 90 dB.
        let dst = model
            .fc_hz
            .iter()
            .position(|&f| f > 2_000.0)
            .expect("2 kHz lies inside the 75-band range");
        let f_dst = model.fc_hz[dst];
        let g = (f_src - f_dst).abs() / f_dst;
        let p_u = p51(f_dst);
        let p_l = p_u - 0.35 * (p_u / p51(1_000.0)) * (level_db - 51.0);
        let pg = p_l * g;
        let oracle = 1e9 * (1.0 + pg) * (-pg).exp();

        let err = (e_tot[dst] - oracle).abs() / oracle;
        assert!(
            err < 1e-9,
            "excitation at {f_dst:.0} Hz must use the destination slopes: got {:.6e}, \
             ANSI oracle {oracle:.6e} (rel err {err:e})",
            e_tot[dst]
        );

        // Discriminator for the pre-fix bug: taking p51 from the 200 Hz source
        // instead over-predicts this skirt by three orders of magnitude at 90 dB.
        let p_src = p51(f_src);
        let pg_src = (p_src - 0.35 * (p_src / p51(1_000.0)) * (level_db - 51.0)) * g;
        let source_centred = 1e9 * (1.0 + pg_src) * (-pg_src).exp();
        assert!(
            source_centred > 100.0 * oracle,
            "discriminator too weak: source-centred {source_centred:.3e}, oracle {oracle:.3e}"
        );
    }

    #[test]
    fn zero_recover_and_tame_is_exact_bypass() {
        let sr = 48_000;
        let cfg = UnmaskCfg {
            enable: true,
            recover: 0.0,
            tame: 0.0,
            max_gain_db: 4.5,
            bias: 0.0,
            brighten: 0.0,
        };
        let mut eq = UnmaskEq::new(cfg, sr);
        let n = 12_000;
        let left: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                0.5 * (2.0 * PI * 317.0 * t).sin() + 0.3 * (2.0 * PI * 2_411.0 * t).cos()
            })
            .collect();
        let right: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                0.4 * (2.0 * PI * 521.0 * t).sin() - 0.25 * (2.0 * PI * 4_129.0 * t).sin()
            })
            .collect();

        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        eq.process(&left, &right, &mut out_l, &mut out_r);
        eq.flush(&mut out_l, &mut out_r);

        let lat = eq.latency_samples();
        let mut max_err = 0.0_f64;
        for i in 0..n {
            max_err = max_err
                .max((out_l[i + lat] - left[i]).abs())
                .max((out_r[i + lat] - right[i]).abs());
        }
        assert!(
            max_err < 1e-12,
            "zero-gain unmask bypass error too large: {max_err:e}"
        );
    }

    #[test]
    fn unmasking_tames_dominant_masker_and_recovers_masked_probe() {
        let sr = 48_000;
        let cfg = UnmaskCfg {
            enable: true,
            recover: 0.85,
            tame: 0.85,
            max_gain_db: 6.0,
            bias: 0.0,
            brighten: 0.0,
        };
        let mut eq = UnmaskEq::new(cfg, sr);

        // 1.5 s signal: loud 1 kHz masker (-3 dBFS) + quiet 2.5 kHz masked probe (-27 dBFS).
        let n = 72_000;
        let f_mask = 1_000.0;
        let f_probe = 2_500.0;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                0.70 * (2.0 * PI * f_mask * t).sin() + 0.045 * (2.0 * PI * f_probe * t).sin()
            })
            .collect();

        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        eq.process(&sig, &sig, &mut out_l, &mut out_r);
        eq.flush(&mut out_l, &mut out_r);

        // Measure steady-state tone amplitudes via DFT projection on the final 0.5 s.
        let lat = eq.latency_samples();
        let start = n - 24_000;
        let tone_amp = |buf: &[f64], f: f64| -> f64 {
            let mut re = 0.0;
            let mut im = 0.0;
            let m = 24_000;
            for (k, &s) in buf[start..start + m].iter().enumerate() {
                let ang = 2.0 * PI * f * ((start + k) as f64) / (sr as f64);
                re += s * ang.cos();
                im += s * ang.sin();
            }
            2.0 * re.hypot(im) / (m as f64)
        };

        let in_mask = tone_amp(&sig, f_mask);
        let in_probe = tone_amp(&sig, f_probe);
        let out_mask = tone_amp(&out_l[lat..], f_mask);
        let out_probe = tone_amp(&out_l[lat..], f_probe);

        let ratio_in_db = 20.0 * (in_probe / in_mask).log10();
        let ratio_out_db = 20.0 * (out_probe / out_mask).log10();
        let unmask_gain_db = ratio_out_db - ratio_in_db;

        assert!(
            unmask_gain_db > 1.5,
            "expected probe-to-masker clarity improvement > 1.5 dB, got {unmask_gain_db:.2} dB \
             (in={ratio_in_db:.2}, out={ratio_out_db:.2}, mask_delta={:.2} dB, probe_delta={:.2} dB)",
            20.0 * (out_mask / in_mask).log10(),
            20.0 * (out_probe / in_probe).log10(),
        );
        assert!(
            eq.max_abs_gain_db() <= 6.0001,
            "unmask exceeded max_gain_db bound: {:.3} dB",
            eq.max_abs_gain_db()
        );
    }

    #[test]
    fn minimum_phase_fir_is_strictly_causal_and_chunk_invariant() {
        let sr = 48_000;
        let cfg = UnmaskCfg {
            enable: true,
            recover: 0.6,
            tame: 0.6,
            max_gain_db: 4.5,
            bias: 0.1,
            brighten: 0.2,
        };
        let n = 8_192;
        let left: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                0.5 * (2.0 * PI * 440.0 * t).sin() + 0.15 * (2.0 * PI * 3_100.0 * t).sin()
            })
            .collect();
        let right: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                0.45 * (2.0 * PI * 440.0 * t + 0.3).sin() + 0.12 * (2.0 * PI * 5_200.0 * t).cos()
            })
            .collect();

        // Single block
        let mut eq1 = UnmaskEq::new(cfg.clone(), sr);
        let mut l1 = Vec::new();
        let mut r1 = Vec::new();
        eq1.process(&left, &right, &mut l1, &mut r1);
        eq1.flush(&mut l1, &mut r1);

        // Verify FIR causality on eq1's final minimum-phase filter
        let front_e: f64 = eq1.fir_ir[..eq1.win_len].iter().map(|x| x * x).sum();
        let back_e: f64 = eq1.fir_ir[eq1.win_len..].iter().map(|x| x * x).sum();
        assert_eq!(back_e, 0.0, "zero-padded FIR tail must be strictly zero");
        assert!(front_e > 0.2, "FIR energy unexpectedly tiny: {front_e}");
        assert!(
            eq1.fir_ir[0].abs() > 0.3,
            "minimum-phase FIR should concentrate peak at tap 0, got {}",
            eq1.fir_ir[0]
        );

        // Odd chunk sizes
        let mut eq2 = UnmaskEq::new(cfg, sr);
        let mut l2 = Vec::new();
        let mut r2 = Vec::new();
        let mut pos = 0;
        let chunks = [1, 13, 97, 311, 512, 17, 1009];
        let mut ci = 0;
        while pos < n {
            let step = chunks[ci % chunks.len()].min(n - pos);
            eq2.process(
                &left[pos..pos + step],
                &right[pos..pos + step],
                &mut l2,
                &mut r2,
            );
            pos += step;
            ci += 1;
        }
        eq2.flush(&mut l2, &mut r2);

        assert_eq!(l1.len(), l2.len());
        let diff = l1
            .iter()
            .zip(l2.iter())
            .chain(r1.iter().zip(r2.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(diff < 1e-13, "chunk-size invariance drift: {diff:e}");
    }

    #[test]
    fn outer_middle_ear_matches_ansi_s3_4_2007_tables() {
        // Node values of AMT data_glasberg2002.m `tfOuterMiddle2007`
        // (tfOuter free field minus tfMiddle attenuation).
        let cases = [
            (20.0, -39.6),
            (1_000.0, 2.6 - 2.6),
            (8_000.0, 1.8 - 12.2),
            (10_000.0, -1.6 - 10.1),
            (12_500.0, 4.9 - 15.0),
            (16_000.0, 2.5 - 32.3),
            (20_000.0, 2.5 - 50.0),
        ];
        for (f, want) in cases {
            let got = outer_middle_ear_db(f);
            assert!(
                (got - want).abs() < 1e-9,
                "outer+middle ear at {f} Hz: got {got:.4} dB, ANSI S3.4-2007 {want:.4} dB"
            );
        }
        // The pre-fix 31-entry table kept the first 31 values of the 40-entry ANSI
        // grid and so put 12.2 dB at 20 kHz instead of 50 dB (combined -20.2 dB
        // instead of -47.5 dB). Keep the high-frequency end decisive.
        assert!(
            outer_middle_ear_db(20_000.0) < -45.0,
            "20 kHz combined transfer must be the ANSI tail (-47.5 dB), got {:.2}",
            outer_middle_ear_db(20_000.0)
        );
    }

    #[test]
    fn compression_curves_match_moore_2016_tables() {
        let model = AuditoryModel::new();
        // 1 kHz: G = 1, alpha = 0.20000, A = 4.72096, eThrq = 10^(3.63/10).
        let i1k = model
            .fc_hz
            .iter()
            .position(|&f| f > 1_000.0)
            .expect("1 kHz band");
        assert!((model.g_lin[i1k] - 1.0).abs() < 1e-12);
        assert!((model.alpha[i1k] - 0.2).abs() < 1e-12);
        assert!((model.a_const[i1k] - 4.72096).abs() < 1e-12);
        assert!((model.e_thrq[i1k] - 10.0_f64.powf(3.63 / 10.0)).abs() < 1e-12);

        // 47.5 Hz band (first band): tQ = 28.18 dB, G_dB = -24.55,
        // alpha = 0.26692 + 0.09 * (0.25016 - 0.26692) = 0.265412, and G_dB sits
        // below the first A-table node (-24.54531), so A clamps to 8.85200.
        assert!((model.g_lin[0] - 10.0_f64.powf(-24.55 / 10.0)).abs() < 1e-9);
        assert!((model.alpha[0] - 0.265412).abs() < 1e-6);
        assert!((model.a_const[0] - 8.85200).abs() < 1e-9);
        assert!((model.e_thrq[0] - 10.0_f64.powf(28.18 / 10.0)).abs() < 1e-9);
    }

    #[test]
    fn inhibition_kernel_spans_eighteen_cam() {
        let model = AuditoryModel::new();
        // W(g) = exp(-(0.08 g)^2) over g in -18..=18 Cam sampled at 0.5 Cam.
        assert_eq!(model.inhib_half, 36);
        assert_eq!(model.inhib_kernel.len(), 73);
        let centre = model.inhib_kernel[36];
        let sum: f64 = model.inhib_kernel.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-12,
            "kernel must be normalized: {sum:.17}"
        );
        for d_cam in [12.0_f64, 18.0] {
            let want = (-(MOORE_2016_INHIB_KERNEL_RATE * d_cam).powi(2)).exp();
            // The same kernel written as a unit-height Gaussian: sigma = 1/(0.08 sqrt 2).
            let sigma_form = (-0.5 * (d_cam / MOORE_2016_INHIB_SIGMA_CAM).powi(2)).exp();
            assert!(
                (want - sigma_form).abs() < 1e-15,
                "kernel rate and sigma constants disagree at {d_cam} Cam: {want:.17e} vs {sigma_form:.17e}"
            );
            let tap = 36 + (d_cam / ERB_STEP_CAM) as usize;
            assert!(
                (model.inhib_kernel[tap] - want * centre).abs() < 1e-12 * centre,
                "kernel tap at {d_cam} Cam: got {:.6e}, want {:.6e}",
                model.inhib_kernel[tap],
                want * centre
            );
        }
        // The +/-18 Cam edge weight is 12.6% of the centre tap; the old 1.8-Cam
        // sigma kernel truncated at 3.5 sigma = 6.3 Cam (zero out here).
        assert!(model.inhib_kernel[0] > 0.1 * centre);
    }

    #[test]
    fn inhibition_reaches_fifteen_cam_but_not_beyond_the_support() {
        let model = AuditoryModel::new();
        let mut n_l = [0.0_f64; ERB_BANDS];
        let mut n_r = [0.0_f64; ERB_BANDS];
        n_l[20] = 1e-3;
        n_r[50] = 1.0; // 15 Cam above band 20
        let mut out_l = [0.0_f64; ERB_BANDS];
        let mut out_r = [0.0_f64; ERB_BANDS];
        model.apply_binaural_inhibition(&n_l, &n_r, &mut out_l, &mut out_r);
        assert!(
            out_l[20] < 0.6 * n_l[20],
            "a 15 Cam contralateral masker must inhibit the ipsi band: {:.3e} vs {:.3e}",
            out_l[20],
            n_l[20]
        );

        let mut n_r_far = [0.0_f64; ERB_BANDS];
        n_r_far[60] = 1.0; // 20 Cam above band 20: outside the +/-18 Cam kernel
        model.apply_binaural_inhibition(&n_l, &n_r_far, &mut out_l, &mut out_r);
        assert!(
            (out_l[20] - n_l[20]).abs() < 1e-18,
            "beyond 18 Cam the inhibition factor is exactly 1: {:.6e} vs {:.6e}",
            out_l[20],
            n_l[20]
        );
    }

    #[test]
    fn sub_threshold_specific_loudness_uses_the_live_excitation() {
        let model = AuditoryModel::new();
        let band = model
            .fc_hz
            .iter()
            .position(|&f| f > 1_000.0)
            .expect("1 kHz band");
        let t = model.e_thrq[band];
        let e = 0.5 * t;
        let got = model.specific_loudness_monaural(band, e);
        let r = 2.0 * e / (e + t);
        let live = MOORE_2016_C
            * r.powf(1.5)
            * ((model.g_lin[band] * e + model.a_const[band]).powf(model.alpha[band])
                - model.a_pow_alpha[band]);
        assert!(
            (got - live).abs() <= 1e-12 * live,
            "N2 must evaluate (G E + A)^alpha - A^alpha at the live E: got {got:.9e}, live {live:.9e}"
        );
        // The pre-fix frozen-by-threshold form applies the (G T + A) value at every
        // sub-threshold E; at E = T/2 it over-predicts by 1.85x here.
        let frozen = MOORE_2016_C
            * ((model.g_lin[band] * t + model.a_const[band]).powf(model.alpha[band])
                - model.a_pow_alpha[band])
            * r.powf(1.5);
        assert!(
            frozen > 1.5 * got,
            "frozen-threshold discriminator too weak: frozen {frozen:.6e}, live {got:.6e}"
        );
        // Continuity at the threshold from below.
        let at = model.specific_loudness_monaural(band, t);
        let below = model.specific_loudness_monaural(band, t * (1.0 - 1e-9));
        assert!(
            (at - below).abs() < 1e-6 * at,
            "N2/N1 discontinuity at threshold: {at:.9e} vs {below:.9e}"
        );
    }

    #[test]
    fn high_level_n3_regime_and_continuity() {
        let model = AuditoryModel::new();
        let band = model
            .fc_hz
            .iter()
            .position(|&f| f > 1_000.0)
            .expect("1 kHz band");
        let e = 1e10;
        let got = model.specific_loudness_monaural(band, e);
        let want = MOORE_2016_C * (e / 1.0707).powf(0.2);
        assert!(
            (got - want).abs() <= 1e-12 * want,
            "N3 must be C (E/1.0707)^0.2 at E >= 1e10: got {got:.9e}, want {want:.9e}"
        );
        let below = model.specific_loudness_monaural(band, e * (1.0 - 1e-9));
        assert!(
            (below - got).abs() < 1e-4 * got,
            "N1/N3 must be continuous at 1e10: {below:.9e} vs {got:.9e}"
        );
    }

    #[test]
    fn inhibition_follows_short_term_integration() {
        let cfg = UnmaskCfg {
            enable: true,
            recover: 0.5,
            tame: 0.5,
            max_gain_db: 4.5,
            bias: 0.0,
            brighten: 0.0,
        };
        let mut eq = UnmaskEq::new(cfg, 48_000);
        let mut l1 = [0.0_f64; ERB_BANDS];
        let r1 = [0.0_f64; ERB_BANDS];
        l1[20] = 1.0;
        l1[21] = 0.5;
        eq.advance_loudness(&l1, &r1);

        let mut r2 = [0.0_f64; ERB_BANDS];
        r2[50] = 1.0;
        let sones = eq.advance_loudness(&l1, &r2);

        // Spec order: integrate each ear (22/30 ms pair, attack from zero), then inhibit.
        let a = eq.st_atk;
        let mut st_l_ref = [0.0_f64; ERB_BANDS];
        let mut st_r_ref = [0.0_f64; ERB_BANDS];
        st_l_ref[20] = a;
        st_l_ref[21] = 0.5 * a;
        st_l_ref[20] += (1.0 - st_l_ref[20]) * a;
        st_l_ref[21] += (0.5 - st_l_ref[21]) * a;
        st_r_ref[50] = a;

        let mut ref_l = [0.0_f64; ERB_BANDS];
        let mut ref_r = [0.0_f64; ERB_BANDS];
        let ref_sones = eq
            .model
            .apply_binaural_inhibition(&st_l_ref, &st_r_ref, &mut ref_l, &mut ref_r);

        for i in 0..ERB_BANDS {
            assert!(
                (eq.st_loudness_l[i] - st_l_ref[i]).abs() < 1e-15,
                "left short-term band {i}: {:.9e} vs {:.9e}",
                eq.st_loudness_l[i],
                st_l_ref[i]
            );
            assert!(
                (eq.st_loudness_r[i] - st_r_ref[i]).abs() < 1e-15,
                "right short-term band {i}: {:.9e} vs {:.9e}",
                eq.st_loudness_r[i],
                st_r_ref[i]
            );
            assert!(
                (eq.st_loudness[i] - (ref_l[i] + ref_r[i])).abs() < 1e-15,
                "inhibited band {i}: {:.9e} vs {:.9e}",
                eq.st_loudness[i],
                ref_l[i] + ref_r[i]
            );
        }
        assert!((sones - ref_sones).abs() < 1e-15);
    }

    #[test]
    fn input_level_per_erb_makes_excitation_non_additive() {
        let model = AuditoryModel::new();
        let b = model
            .fc_hz
            .iter()
            .position(|&f| f > 1_000.0)
            .expect("1 kHz band");
        let freqs = [model.fc_hz[b], model.fc_hz[b + 1]];
        let p = 1e8;
        let run = |fs: &[f64], ps: &[f64]| -> [f64; ERB_BANDS] {
            let mut e = [0.0_f64; ERB_BANDS];
            let mut s = [0.0_f64; ERB_BANDS];
            model.compute_excitation(fs, ps, &mut e, &mut s);
            e
        };
        let dest = b + 6;
        let separate = run(&freqs[..1], &[p])[dest] + run(&freqs[1..], &[p])[dest];
        let combined = run(&freqs, &[p, p])[dest];
        let excess = combined / separate - 1.0;
        assert!(
            excess > 0.05,
            "InputLevelPerERB must raise the quiet component's upward spread: \
             combined {combined:.6e}, additive {separate:.6e}, excess {:.3}%",
            100.0 * excess
        );
    }

    #[test]
    fn temporal_integration_constants_match_iso_532_3() {
        let cfg = UnmaskCfg {
            enable: true,
            ..UnmaskCfg::default()
        };
        let eq = UnmaskEq::new(cfg, 48_000);
        let dt = eq.hop as f64 / eq.sample_rate as f64;
        let coef = |tau_ms: f64| 1.0 - (-dt / (tau_ms * 1e-3)).exp();
        for (name, got, tau_ms) in [
            ("short-term attack", eq.st_atk, ST_ATTACK_MS),
            ("short-term release", eq.st_rel, ST_RELEASE_MS),
            ("long-term attack", eq.lt_atk, LT_ATTACK_MS),
            ("long-term release", eq.lt_rel, LT_RELEASE_MS),
        ] {
            let want = coef(tau_ms);
            assert!(
                (got - want).abs() <= 1e-15,
                "{name}: coefficient {got:.17e} is not 1 - exp(-hop/({tau_ms} ms)) = {want:.17e}"
            );
            let effective_ms = -dt / (1.0 - got).ln() * 1e3;
            assert!(
                (effective_ms - tau_ms).abs() < 1e-9,
                "{name}: effective time constant {effective_ms:.9} ms, want {tau_ms} ms"
            );
        }
    }

    #[test]
    fn flush_emits_fed_plus_latency_and_is_idempotent() {
        let cfg = UnmaskCfg {
            enable: true,
            ..UnmaskCfg::default()
        };
        let mut eq = UnmaskEq::new(cfg, 48_000);
        let n = 10_000usize;
        let sig: Vec<f64> = (0..n).map(|i| 0.1 * ((i as f64) * 0.01).sin()).collect();
        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        eq.process(&sig, &sig, &mut out_l, &mut out_r);
        eq.flush(&mut out_l, &mut out_r);
        let latency = eq.latency_samples();
        assert_eq!(
            out_l.len(),
            n + latency,
            "flush must complete fed + latency"
        );
        assert_eq!(
            out_r.len(),
            out_l.len(),
            "the two channels must stay aligned"
        );
        let after = out_l.len();
        eq.flush(&mut out_l, &mut out_r);
        assert_eq!(out_l.len(), after, "a second flush must emit nothing");
    }

    /// The two reference-steering controls are user-facing (GUI sliders and the
    /// PipeWire daemon's `--unmask-bias` / `--unmask-brighten`). `bias` must shift
    /// the recovery/taming balance: the loudness-neutral mean removal turns a deeper
    /// taming of dominant bands into a lift of the masked ones, so `+1.0` (toward
    /// recovery) must raise probe-to-masker clarity and `-1.0` (toward taming) must
    /// lower it. `brighten` must tilt the applied per-band gains across the ERB span.
    ///
    /// `ABRAS_SABOTAGE_UNMASK_BIAS_UNIFORM=1` restores the pre-fix law (one uniform
    /// offset added to both branches, which the mean removal cancels: clarity is
    /// identical across bias) and `ABRAS_SABOTAGE_UNMASK_NO_BRIGHTEN=1` drops the
    /// brighten tilt; each turns its assertion red.
    #[test]
    fn bias_balances_recovery_against_taming_and_brighten_tilts_the_target() {
        let sr = 48_000u32;
        let n = 72_000usize;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                0.70 * (2.0 * PI * 1_000.0 * t).sin() + 0.045 * (2.0 * PI * 2_500.0 * t).sin()
            })
            .collect();
        let start = n - 24_000;
        let amp = |buf: &[f64], f: f64| -> f64 {
            let m = 24_000usize;
            let mut re = 0.0;
            let mut im = 0.0;
            for (k, &s) in buf[start..start + m].iter().enumerate() {
                let ang = 2.0 * PI * f * ((start + k) as f64) / (sr as f64);
                re += s * ang.cos();
                im += s * ang.sin();
            }
            2.0 * re.hypot(im) / (m as f64)
        };
        let in_mask = amp(&sig, 1_000.0);
        let in_probe = amp(&sig, 2_500.0);
        let run = |bias: f64, brighten: f64| -> (f64, f64) {
            let cfg = UnmaskCfg {
                enable: true,
                recover: 0.85,
                tame: 0.85,
                max_gain_db: 6.0,
                bias,
                brighten,
            };
            let mut eq = UnmaskEq::new(cfg, sr);
            let mut ol = Vec::new();
            let mut or = Vec::new();
            eq.process(&sig, &sig, &mut ol, &mut or);
            eq.flush(&mut ol, &mut or);
            let lat = eq.latency_samples();
            let om = amp(&ol[lat..], 1_000.0);
            let op = amp(&ol[lat..], 2_500.0);
            let clarity = 20.0 * ((op / om) / (in_probe / in_mask)).log10();
            assert!(
                eq.max_abs_gain_db() <= 6.0001,
                "unmask exceeded max_gain_db: {:.3}",
                eq.max_abs_gain_db()
            );
            let tilt = eq.smooth_gain_db[74] - eq.smooth_gain_db[4];
            (clarity, tilt)
        };

        let (c_down, _) = run(-1.0, 0.0);
        let (c_mid, t_mid) = run(0.0, 0.0);
        let (c_up, _) = run(1.0, 0.0);
        assert!(
            c_up > c_mid && c_mid > c_down && c_up - c_down > 2.0,
            "bias must shift the balance: clarity at -1/0/+1 = {c_down:.3}/{c_mid:.3}/{c_up:.3} dB \
             (want +1 > 0 > -1 and a > 2 dB span)"
        );

        let (_, t_down) = run(0.0, -1.0);
        let (_, t_up) = run(0.0, 1.0);
        assert!(
            t_up > t_mid && t_mid > t_down && t_up - t_down > 2.0,
            "brighten must tilt the applied gain from low to high bands: \
             tilt at -1/0/+1 = {t_down:.3}/{t_mid:.3}/{t_up:.3} dB (want a > 2 dB span)"
        );
    }

    fn band_near(model: &AuditoryModel, f_hz: f64) -> usize {
        let mut best = 0usize;
        let mut best_d = f64::INFINITY;
        for (i, &fc) in model.fc_hz.iter().enumerate() {
            let d = (fc - f_hz).abs();
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        best
    }

    /// Pins the open Zwicker / MPEG-1 Model 2 formulae used by the Gullfoss stage:
    /// the Bark rate, Terhardt's threshold in quiet, the asymmetric spreading curve,
    /// and the composed single-masker threshold at the 1 kHz and 2 kHz ERB bands.
    #[test]
    fn unmask_gullfoss_masking_thresholds_match_mpeg1_zwicker() {
        // Zwicker critical-band rate: 1 kHz is 8.5105 Bark.
        assert!(
            (hz_to_bark(1_000.0) - 8.510_531_511).abs() < 1e-9,
            "1 kHz must be 8.510531511 Bark, got {:.12}",
            hz_to_bark(1_000.0)
        );

        // Terhardt / MPEG-1 threshold in quiet at three pinned frequencies.
        for (f, want) in [
            (100.0, 22.952_896_352),
            (1_000.0, 3.369_066_526),
            (4_000.0, -3.387_544_996),
        ] {
            let got = threshold_in_quiet_db(f);
            assert!(
                (got - want).abs() < 1e-9,
                "threshold in quiet at {f} Hz: got {got:.12}, want {want}"
            );
        }

        // Zwicker/Schroeder spreading curve, pinned at dz = z_eval - z_masker.
        for (dz, want) in [
            (0.0, -0.001_389_054_235),
            (1.0, -4.306_012_576),
            (-1.0, -7.908_265_411),
            (4.0, -30.861_909_606),
            (-4.0, -74.773_576_730),
        ] {
            let got = zwicker_spreading_db(dz);
            assert!(
                (got - want).abs() < 1e-9,
                "spreading at {dz:+} Bark: got {got:.12}, want {want}"
            );
        }
        // Upward spread (positive dz) must be far shallower than downward spread.
        let up = zwicker_spreading_db(4.0);
        let down = zwicker_spreading_db(-4.0);
        assert!(
            up - down > 40.0,
            "upward spread must be shallower than downward: S(+4) = {up:.3}, \
             S(-4) = {down:.3} dB"
        );

        // Composed threshold: one 80 dB masker in the 1 kHz ERB band.
        let model = AuditoryModel::new();
        let m = band_near(&model, 1_000.0);
        let p = band_near(&model, 2_000.0);
        let mut e = [0.0_f64; ERB_BANDS];
        e[m] = 10.0_f64.powf(80.0 / 10.0);
        let aud = model.analyse_audibility(&e);
        let want_up = 80.0 + zwicker_spreading_db(model.bark[p] - model.bark[m]);
        assert!(
            (aud.masking_threshold_db[p] - want_up).abs() < 1e-6,
            "80 dB masker at {:.1} Hz must put a {want_up:.6} dB threshold on \
             the {:.1} Hz band, got {:.6}",
            model.fc_hz[m],
            model.fc_hz[p],
            aud.masking_threshold_db[p]
        );

        // A masker at 2 kHz is a much weaker masker of 1 kHz: the downward
        // (steep) side of the same curve. Use 100 dB so the ATH floor does not
        // hide the difference.
        let mut e_rev = [0.0_f64; ERB_BANDS];
        e_rev[p] = 10.0_f64.powf(100.0 / 10.0);
        let aud_rev = model.analyse_audibility(&e_rev);
        let want_down = 100.0 + zwicker_spreading_db(model.bark[m] - model.bark[p]);
        assert!(
            want_down > model.ath_db[m],
            "the test needs the downward threshold above the ATH floor"
        );
        assert!(
            (aud_rev.masking_threshold_db[m] - want_down).abs() < 1e-6,
            "100 dB masker at {:.1} Hz must put a {want_down:.6} dB threshold on \
             the {:.1} Hz band, got {:.6}",
            model.fc_hz[p],
            model.fc_hz[m],
            aud_rev.masking_threshold_db[m]
        );
        let up100 = 100.0 + zwicker_spreading_db(model.bark[p] - model.bark[m]);
        assert!(
            up100 - want_down > 20.0,
            "upward masking at 2 kHz must exceed downward masking at 1 kHz by >20 dB: \
             {up100:.3} vs {want_down:.3} dB"
        );
    }

    /// The analysis must label the loud band a masker and a quiet neighbour that
    /// sits under its skirt as hidden, with the exact Zwicker threshold in dB.
    #[test]
    fn unmask_gullfoss_classifies_hidden_bands_and_maskers() {
        let model = AuditoryModel::new();
        let m = band_near(&model, 1_000.0);
        let p = band_near(&model, 2_000.0);
        let mut e = [0.0_f64; ERB_BANDS];
        e[m] = 10.0_f64.powf(80.0 / 10.0);
        let aud = model.analyse_audibility(&e);
        assert!(
            aud.excess_db[m] > 40.0 && aud.hidden_db[m] < 1e-12,
            "the 80 dB tone must be a masker: excess {:.3} dB, hidden {:.3} dB",
            aud.excess_db[m],
            aud.hidden_db[m]
        );

        // 35 dB probe: 8.72 dB under the 1 kHz masker's skirt.
        let mut e_hidden = e;
        e_hidden[p] = 10.0_f64.powf(35.0 / 10.0);
        let hidden = model.analyse_audibility(&e_hidden);
        let want_hidden = 80.0 + zwicker_spreading_db(model.bark[p] - model.bark[m]) - 35.0;
        assert!(
            (hidden.hidden_db[p] - want_hidden).abs() < 1e-6,
            "probe must be {want_hidden:.6} dB under the local masking floor, got {:.6}",
            hidden.hidden_db[p]
        );
        assert!(
            hidden.excess_db[p] < 1e-12,
            "a hidden probe must not also count as excess: {:.6} dB",
            hidden.excess_db[p]
        );

        // 60 dB probe: above the same threshold, so it is audible/excess instead.
        let mut e_audible = e;
        e_audible[p] = 10.0_f64.powf(60.0 / 10.0);
        let audible = model.analyse_audibility(&e_audible);
        assert!(
            audible.excess_db[p] > 10.0 && audible.hidden_db[p] < 1e-12,
            "a 60 dB probe must clear the 43.7 dB threshold: excess {:.3} dB, \
             hidden {:.3} dB",
            audible.excess_db[p],
            audible.hidden_db[p]
        );
    }

    /// A narrow 350 Hz peak scores `resonance ~ 1`; a harmonic series with the same
    /// fundamental level has support 3 Bark away and scores ~0. This is the
    /// intentional-lead-vs-boxy-resonance discriminator at the analysis level.
    #[test]
    fn unmask_gullfoss_distinguishes_lead_from_resonance() {
        let model = AuditoryModel::new();
        let f0 = band_near(&model, 350.0);

        let mut resonance = [0.0_f64; ERB_BANDS];
        resonance[f0] = 10.0_f64.powf(90.0 / 10.0);
        let res = model.analyse_audibility(&resonance);
        assert!(
            res.dominance_db[f0] > 30.0 && res.resonance[f0] > 0.999,
            "a solo 350 Hz peak must be a resonance: dominance {:.3} dB, \
             likelihood {:.6}",
            res.dominance_db[f0],
            res.resonance[f0]
        );

        let mut lead = [0.0_f64; ERB_BANDS];
        for (k, db) in [(1u32, 90.0), (2, 84.0), (3, 78.0), (4, 72.0), (5, 66.0)] {
            lead[band_near(&model, 350.0 * f64::from(k))] = 10.0_f64.powf(db / 10.0);
        }
        let harm = model.analyse_audibility(&lead);
        assert!(
            harm.dominance_db[f0] < 8.0 && harm.resonance[f0] < 0.01,
            "a harmonic lead must not look like a resonance: dominance {:.3} dB, \
             likelihood {:.6} (the 700 Hz harmonic is {:.1} dB below the fundamental)",
            harm.dominance_db[f0],
            harm.resonance[f0],
            90.0 - 84.0
        );
        assert!(
            res.dominance_db[f0] - harm.dominance_db[f0] > 20.0,
            "the discriminator must separate the two cases by >20 dB: {:.3} vs {:.3}",
            res.dominance_db[f0],
            harm.dominance_db[f0]
        );
    }

    /// The applied curve stays inside the configured clamp and the 3 dB notch
    /// guard: no band may sit more than 3 dB below both neighbours.
    #[test]
    fn unmask_gullfoss_gain_is_clamped_smooth_and_notch_free() {
        let sr = 48_000u32;
        let cfg = UnmaskCfg {
            enable: true,
            recover: 0.85,
            tame: 0.85,
            max_gain_db: 6.0,
            bias: 0.0,
            brighten: 0.0,
        };
        let mut eq = UnmaskEq::new(cfg, sr);
        let n = 48_000usize;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                0.70 * (2.0 * PI * 1_000.0 * t).sin()
                    + 0.045 * (2.0 * PI * 2_500.0 * t).sin()
                    + 0.20 * (2.0 * PI * 350.0 * t).sin()
            })
            .collect();
        let mut ol = Vec::new();
        let mut or = Vec::new();
        eq.process(&sig, &sig, &mut ol, &mut or);
        eq.flush(&mut ol, &mut or);

        for (i, &g) in eq.smooth_gain_db.iter().enumerate() {
            assert!(g.is_finite(), "band {i} gain is not finite: {g}");
            assert!(
                g.abs() <= 6.0 + 1e-9,
                "band {i} gain {g:.6} dB exceeds the +/-6 dB clamp"
            );
        }
        for i in 1..ERB_BANDS - 1 {
            let depth =
                eq.smooth_gain_db[i - 1].max(eq.smooth_gain_db[i + 1]) - eq.smooth_gain_db[i];
            assert!(
                depth <= 3.0 + 1e-9,
                "band {i} sits {depth:.6} dB below both neighbours: a notch formed \
                 (gains {} / {} / {})",
                eq.smooth_gain_db[i - 1],
                eq.smooth_gain_db[i],
                eq.smooth_gain_db[i + 1]
            );
        }
        assert!(
            eq.max_abs_gain_db() > 0.5,
            "the fixture must actually move the curve, peak was {:.6} dB",
            eq.max_abs_gain_db()
        );
        assert!(
            eq.max_abs_gain_db() <= 6.0001,
            "peak gain {:.6} dB exceeds the clamp",
            eq.max_abs_gain_db()
        );
    }

    /// Silence, a normal mix and an impulse must not produce NaN or denormal
    /// samples in the output or in the per-band gain state.
    #[test]
    fn unmask_gullfoss_outputs_stay_finite_and_non_denormal() {
        let sr = 48_000u32;
        let cfg = UnmaskCfg {
            enable: true,
            recover: 0.85,
            tame: 0.85,
            max_gain_db: 6.0,
            bias: 0.0,
            brighten: 0.0,
        };
        let mut eq = UnmaskEq::new(cfg, sr);
        let mut ol = Vec::new();
        let mut or = Vec::new();

        let zeros = vec![0.0_f64; 8_192];
        eq.process(&zeros, &zeros, &mut ol, &mut or);

        let n = 24_000usize;
        let mut left = vec![0.0_f64; n];
        let mut right = vec![0.0_f64; n];
        left[0] = 1.0;
        right[1] = -0.75;
        for i in 0..n {
            let t = i as f64 / sr as f64;
            left[i] += 0.30 * (2.0 * PI * 997.0 * t).sin() + 0.05;
            right[i] += 0.25 * (2.0 * PI * 1_483.0 * t).cos() - 0.05;
        }
        eq.process(&left, &right, &mut ol, &mut or);
        eq.flush(&mut ol, &mut or);

        for (name, buf) in [("left", &ol), ("right", &or)] {
            for (i, &v) in buf.iter().enumerate() {
                assert!(v.is_finite(), "{name}[{i}] is not finite: {v}");
                assert!(!v.is_subnormal(), "{name}[{i}] is subnormal: {v:e}");
            }
        }
        for (i, &g) in eq.smooth_gain_db.iter().enumerate() {
            assert!(g.is_finite(), "gain {i} is not finite: {g}");
            assert!(!g.is_subnormal(), "gain {i} is subnormal: {g:e}");
        }
        assert!(eq.max_abs_gain_db().is_finite());
    }

    /// A non-finite input sample may contaminate the output for the OLA window in
    /// flight (the module does not scrub programme), but it must not enter the
    /// loudness/gain state: the guard in `specific_loudness_monaural` zeroes
    /// non-finite excitation, every gain/loudness state stays finite, and the stage
    /// recovers to finite output after one clean window.
    ///
    /// `ABRAS_SABOTAGE_UNMASK_NAN_GUARD_OFF=1` removes the guard: the `+Inf` sample
    /// takes the N3 branch, drives `st_loudness` to Inf and `smooth_gain_db` to NaN,
    /// so the state assertions go red.
    #[test]
    fn unmask_gullfoss_non_finite_ingest_keeps_state_finite_and_recovers() {
        let sr = 48_000u32;
        let cfg = UnmaskCfg {
            enable: true,
            recover: 0.85,
            tame: 0.85,
            max_gain_db: 6.0,
            bias: 0.0,
            brighten: 0.0,
        };
        let mut eq = UnmaskEq::new(cfg, sr);
        let mut ol = Vec::new();
        let mut or = Vec::new();

        let zeros = vec![0.0_f64; 8_192];
        eq.process(&zeros, &zeros, &mut ol, &mut or);

        let mut bad_l = vec![0.0_f64; 8_192];
        let mut bad_r = vec![0.0_f64; 8_192];
        bad_l[3_001] = f64::INFINITY;
        bad_r[5_003] = f64::NAN;
        eq.process(&bad_l, &bad_r, &mut ol, &mut or);
        assert!(
            ol.iter().chain(or.iter()).any(|v| !v.is_finite()),
            "non-finite input is expected to pass through the window in flight"
        );
        for (i, &g) in eq.smooth_gain_db.iter().enumerate() {
            assert!(g.is_finite(), "gain {i} poisoned by non-finite input: {g}");
        }
        assert!(eq.max_abs_gain_db().is_finite());
        assert!(eq.st_loudness.iter().all(|v| v.is_finite()));
        assert!(eq.lt_loudness.iter().all(|v| v.is_finite()));
        // The guard is load-bearing at the API boundary: `+Inf` must map to 0 sones.
        // In the streaming path a non-finite frame produces mixed NaN/Inf bins, and
        // NaN is already absorbed by `f64::max(NaN, 0.0) == 0.0`, so the state
        // survives either way there; the guard's necessity is pinned here.
        assert_eq!(eq.model.specific_loudness_monaural(30, f64::INFINITY), 0.0);

        // The contaminated frames have fully left the OLA by now: this block's
        // output must be finite again.
        eq.flush(&mut ol, &mut or);
        let mut clean_l: Vec<f64> = Vec::with_capacity(8_192);
        let mut clean_r: Vec<f64> = Vec::with_capacity(8_192);
        for i in 0..8_192 {
            let t = i as f64 / sr as f64;
            clean_l.push(0.25 * (2.0 * PI * 997.0 * t).sin());
            clean_r.push(0.20 * (2.0 * PI * 1_483.0 * t).cos());
        }
        eq.process(&clean_l, &clean_r, &mut ol, &mut or);
        let tail_l = &ol[ol.len() - clean_l.len()..];
        let tail_r = &or[or.len() - clean_r.len()..];
        for (name, buf) in [("left", tail_l), ("right", tail_r)] {
            for (i, &v) in buf.iter().enumerate() {
                assert!(v.is_finite(), "{name} did not recover at {i}: {v}");
            }
        }
    }

    /// `UnmaskEq::try_new` rejects every out-of-range field, including when the
    /// config is disabled: the constructor builds an active EQ regardless of
    /// `enable`, so a negative `max_gain_db` used to reach
    /// `f64::clamp(-max_g, max_g)` and panic on the first audible hop.
    ///
    /// `ABRAS_SABOTAGE_UNMASK_VALIDATE_OFF=1` skips the rejection so every
    /// `is_err` assertion goes red.
    #[test]
    fn unmask_eq_try_new_rejects_out_of_range_configs() {
        let good = UnmaskCfg {
            enable: true,
            recover: 0.35,
            tame: 0.35,
            max_gain_db: 4.5,
            bias: 0.0,
            brighten: 0.0,
        };
        assert!(UnmaskEq::try_new(good.clone(), 48_000).is_ok());

        let bad = [
            (
                "recover",
                UnmaskCfg {
                    recover: 1.5,
                    ..good.clone()
                },
            ),
            (
                "tame",
                UnmaskCfg {
                    tame: -0.1,
                    ..good.clone()
                },
            ),
            (
                "max_gain_db",
                UnmaskCfg {
                    max_gain_db: 0.0,
                    ..good.clone()
                },
            ),
            (
                "bias",
                UnmaskCfg {
                    bias: f64::NAN,
                    ..good.clone()
                },
            ),
            (
                "brighten",
                UnmaskCfg {
                    brighten: 1.01,
                    ..good.clone()
                },
            ),
        ];
        for (name, cfg) in &bad {
            assert!(
                UnmaskEq::try_new(cfg.clone(), 48_000).is_err(),
                "try_new must reject an out-of-range {name}"
            );
        }

        let disabled_bad = UnmaskCfg {
            enable: false,
            max_gain_db: -3.0,
            ..good
        };
        // `validate()` keeps its documented disabled short-circuit for callers that
        // gate on `enable`; `try_new` must still reject the same config.
        assert!(disabled_bad.validate().is_ok());
        assert!(
            UnmaskEq::try_new(disabled_bad, 48_000).is_err(),
            "ranges are validated before the enable gate"
        );
    }

    /// `local_bump_db` compares against bands `1..=3` Bark away, inclusive at 3.0;
    /// the pre-2026-12 code used `1.0..3.0` and silently dropped a band exactly
    /// 3.0 Bark away. `ABRAS_SABOTAGE_UNMASK_BUMP_EXCLUSIVE_3=1` restores the
    /// exclusive bound so this goes red.
    #[test]
    fn unmask_gullfoss_local_bump_includes_the_three_bark_boundary() {
        let mut model = AuditoryModel::new();
        // 1 Bark per band: index distance 3 is exactly 3.0 Bark (f64-exact).
        for (i, b) in model.bark.iter_mut().enumerate() {
            *b = i as f64;
        }
        let mut e = [0.0_f64; ERB_BANDS];
        e[0] = 1e6; // 60 dB SPL own level
        e[3] = 1e8; // 80 dB, exactly 3.0 Bark away
        let a = model.analyse_audibility(&e);
        assert!(
            (a.local_bump_db[0] + 20.0).abs() < 1e-9,
            "band 3.0 Bark away must enter near_db (60 - 80 = -20 dB), got {}",
            a.local_bump_db[0]
        );
    }

    /// End-to-end fixture: a 350 Hz boxy resonance is tamed, while a harmonic lead
    /// with the same fundamental level and the same noise bed is left alone.
    /// `ABRAS_SABOTAGE_GULLFOSS=1` forces the resonance likelihood to 1 on every
    /// band, so the lead is tamed like a resonance and the lead assertion goes red.
    #[test]
    fn unmask_gullfoss_leads_survive_where_resonances_are_tamed() {
        fn lcg_noise(state: &mut u64) -> f64 {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((*state >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
        }

        let sr = 48_000u32;
        let n = 72_000usize;
        let build = |harmonics: &[(f64, f64)]| -> Vec<f64> {
            // Voss-McCartney pink bed: one random row per octave, row `k` updated
            // every 2^k samples, summed. Close to the 1/f density the global
            // reference assumes, so the fixture isolates the local resonance guard
            // from the loudness-balance tilt that a white bed would provoke.
            let mut state = 0x9e37_79b9_7f4a_7c15u64;
            let mut rows = [0.0_f64; 8];
            let mut counter = 0u32;
            (0..n)
                .map(|i| {
                    counter = counter.wrapping_add(1);
                    for (octave, row) in rows.iter_mut().enumerate() {
                        if counter & ((1u32 << octave) - 1) == 0 {
                            *row = lcg_noise(&mut state);
                        }
                    }
                    let bed = rows.iter().sum::<f64>() / (rows.len() as f64);
                    let t = i as f64 / sr as f64;
                    let mut v = 0.12 * bed;
                    for &(f, a) in harmonics {
                        v += a * (2.0 * PI * f * t).sin();
                    }
                    v
                })
                .collect()
        };
        let resonance = build(&[(350.0, 0.35)]);
        let lead = build(&[
            (350.0, 0.35),
            (700.0, 0.24),
            (1_050.0, 0.16),
            (1_400.0, 0.11),
            (1_750.0, 0.075),
            (2_100.0, 0.05),
        ]);

        let run = |sig: &[f64]| -> (f64, f64) {
            let cfg = UnmaskCfg {
                enable: true,
                recover: 0.85,
                tame: 0.85,
                max_gain_db: 6.0,
                bias: 0.0,
                brighten: 0.0,
            };
            let mut eq = UnmaskEq::new(cfg, sr);
            let mut ol = Vec::new();
            let mut or = Vec::new();
            eq.process(sig, sig, &mut ol, &mut or);
            // Read the steady-state curve before `flush` feeds its zero tail, which
            // would relax the 45 ms gain smoother toward 0.
            let b = band_near(&eq.model, 350.0);
            let gain = eq.smooth_gain_db[b];
            eq.flush(&mut ol, &mut or);
            (gain, eq.max_abs_gain_db())
        };

        let (res_gain, res_peak) = run(&resonance);
        let (lead_gain, lead_peak) = run(&lead);
        println!(
            "gullfoss fixture: resonance 350 Hz gain {res_gain:+.3} dB (peak {res_peak:.3}), \
             harmonic lead {lead_gain:+.3} dB (peak {lead_peak:.3})"
        );

        assert!(
            res_peak <= 6.0001 && lead_peak <= 6.0001,
            "fixture exceeded the clamp: resonance {res_peak:.3}, lead {lead_peak:.3}"
        );
        assert!(
            res_gain < -1.5,
            "a narrow 350 Hz resonance must be tamed, got {res_gain:+.3} dB"
        );
        assert!(
            lead_gain > -1.5,
            "an intentional harmonic lead must not be crushed, got {lead_gain:+.3} dB \
             (ABRAS_SABOTAGE_GULLFOSS would force this toward the resonance)"
        );
        assert!(
            lead_gain - res_gain > 2.0,
            "the lead must sit at least 2 dB above the resonance: {lead_gain:+.3} vs \
             {res_gain:+.3} dB"
        );
    }
}
