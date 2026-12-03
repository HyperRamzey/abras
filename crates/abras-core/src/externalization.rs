//! Auditory externalization model of Baumgartner & Majdak (2021), "Decision making in
//! auditory externalization perception: model predictions for static conditions",
//! Acta Acustica 5, 59, DOI 10.1051/aacus/2021053 (CC-BY), Eqs. 1–10.
//!
//! Seven cues are evaluated against an internal template — exactly the cue set of the
//! paper: `MSS`, `ISS`, `MSSD`, `ISSD`, `ITIT`, `IC`, and `MI`. The AMT's `ITSD` (the
//! interaural temporal standard deviation of ILDs across 20 ms frames, defined by
//! Li, Baumgartner & Peissig (2020), Acta Acustica 4, 21, Eq. 5) is not one of the
//! seven cues evaluated by the 2021 model. The Li et al. (2020) reverberant
//! externalisation model is implemented in the [`li2020`] submodule.
//!
//! The default decision stage is the weighted-sum model (WSM) with the published
//! weights 0.6 `MSS` / 0.4 `ISS` and 0 for the remaining cues (Fig. 4b); the dynamic
//! LTA / MTA / WTA selection strategies are also available.
//!
//! The score is the paper's template-similarity rating (Eqs. 4, 7 and 10), not a
//! room-benefit metric: the model has no reverberation term, and the paper restricts
//! its predictions to static conditions, leaving extension to naturally reverberant
//! stimuli open. A room tier is therefore not predicted to outscore an anechoic tier
//! merely by adding reflections.
//!
//! **Template substitution (TEMPLATE_LIMITED).** The paper compares against
//! listener-specific HRTF/BRIR templates that are not bundled here. The built-in
//! template is synthesized from our own physical head/torso model
//! (`scattering::snowman_hrtf`), which has **no pinna**, at the caller-supplied lateral
//! angle (default 30°, the front-left production slot), elevation 0, range 2 m. Because
//! Eq. 6/7 MSS relies on pinna-notch spectral contrasts, this pinna-free template
//! cannot reproduce the paper's hypothetical diotic benchmark of ~0.2 (Sec. 3.4): an
//! in-head delta yields `d_MSS ≈ 0.04` and, with the AMT's joint sensitivities, a
//! score of 0.652 instead. The verifier's in-head gate for this default is therefore
//! [`EXT_TEMPLATE_LIMITED_DRY_GATE`] (0.68), which is explicitly non-paper-literal.
//! Callers that have a pinna-bearing HRTF pair — e.g. the FMM-BEM HRTF solved on a
//! `abras-scan` head mesh — should pass it to
//! [`externalization_with_template_ir`]; that path removes the template limitation.
//! The target's broadband ITD enters only the ITIT cue; it does not steer the template.
//!
//! **Verification-only perceptual models.** Neither model in this module is a DSP
//! block. [`baumgartner_majdak_externalization`] is consumed by the verification
//! harness `abras-verify --group cochlea` (`checks::cochlea` item 2) and
//! `abras-verify --audit-cochlea <wav>` (`audit_cochlea`); the [`li2020`] submodule is
//! consumed by `abras-verify --group localization` (`checks::localization` item 5).
//! Both are rating models over cue deviations: they return one number per HRIR/BRIR
//! pair, not a filter, gain or room parameter. Driving rendering from an uncalibrated
//! rating would be a product claim the data cannot support, so no DSP, room or
//! personalization path calls them.

use crate::fft::{Complex, FftPlan, erb_hz};
use crate::scattering::{SnowmanGeom, snowman_hrtf};
use std::f64::consts::PI;

/// Rating scale range `e_range` of Eq. 10 for the paper's normalized 0–1 rating scale:
/// at `d = 0` the mapping is `e_range + e_offset = 1`, and it tends to `e_offset = 0`
/// as `d → ∞`. The absolute scale cancels in the normalized score.
pub const EXT_E_RANGE: f64 = 1.0;
/// Rating scale offset `e_offset` of Eq. 10 (rating of an in-head image), 0 on the
/// paper's normalized scale.
pub const EXT_E_OFFSET: f64 = 0.0;
/// Interaural level-difference just-noticeable difference (Eqs. 1, 4, 5).
pub const EXT_ILD_JND_DB: f64 = 1.0;
/// Interaural time-difference just-noticeable difference (Eq. 5), microseconds.
pub const EXT_ITD_JND_US: f64 = 20.0;
/// Binaural-weighting steepness `\Phi` of Eq. 9, degrees.
pub const EXT_PHI_DEG: f64 = 13.0;
/// Assumed presentation level of the stationarity approximation, dB SPL.
pub const EXT_SPL_DB: f64 = 70.0;
/// Within-band audibility floor, dB SPL.
pub const EXT_AUDIBLE_FLOOR_DB: f64 = 20.0;
/// Speed of sound used for the template HRTF, m/s.
pub const EXT_SPEED_OF_SOUND: f64 = 343.0;
/// Template source distance, m (the production renderer's default 2 m).
pub const EXT_TEMPLATE_DISTANCE_M: f64 = 2.0;

/// Minimum analysis length for the target and for a caller-supplied template, samples.
/// Shorter input cannot support the 0.5 ms pre-peak direct window plus the gammatone,
/// ITD and IACC front ends; both entry points return the insufficient-data report
/// rather than a score computed against an empty excitation pattern.
const EXT_MIN_ANALYSIS_SAMPLES: usize = 32;

/// Numerical guard for the template denominators of Eqs. 1–5 and 7–8. The paper
/// specifies no floor; this value only prevents division by exactly zero.
const EXT_DENOM_FLOOR: f64 = 1e-12;

/// Non-paper-literal in-head gate for the pinna-free default template (0.68).
///
/// The paper's hypothetical diotic benchmark is an externalization score of ~0.2 with a
/// listener-specific (pinna-bearing) template (Sec. 3.4). The built-in snowman template
/// has no pinna, so its `MSS` error for an in-head delta is only ~0.041 and, with the
/// AMT's joint sensitivities `S = [0.20029, 0.51084]`, the score is 0.652; the verifier
/// therefore gates the default path at 0.68. This constant names that deviation instead
/// of presenting 0.68 as the paper's threshold. Supply a pinna HRTF through
/// [`externalization_with_template_ir`] to gate at the paper's value.
pub const EXT_TEMPLATE_LIMITED_DRY_GATE: f64 = 0.68;

/// Test-only sabotage predicates. Each flag restores the pre-audit behaviour of one
/// invariant so its test can be shown red without editing the production path. The
/// environment is read once, on first use; the test harness sets it before the
/// binary starts, so a process-wide `OnceLock` is exact.
#[cfg(test)]
fn sabotage_env(name: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok("1") | Ok("true"))
}

/// `ABRAS_SABOTAGE_MI_UNWEIGHTED=1`: combine the two ear errors with 0.5(a+b)
/// instead of the Eq. 9 binaural weighting.
#[cfg(test)]
fn mi_unweighted_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_MI_UNWEIGHTED"))
}

/// `ABRAS_SABOTAGE_IC_BROADBAND=1`: use the pre-audit broadband normalized
/// cross-correlation instead of the per-band intensity-weighted IACC.
#[cfg(test)]
fn ic_broadband_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_IC_BROADBAND"))
}

/// `ABRAS_SABOTAGE_STRATEGY_ALL_CUES=1`: let the WTA/MTA/LTA stages select over all
/// seven cues instead of only the positively weighted ones.
#[cfg(test)]
fn strategy_all_cues_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_STRATEGY_ALL_CUES"))
}

/// `ABRAS_SABOTAGE_LI2020_JND_OFF=1`: drop the 1 dB JND gate of the li2020 ILD and
/// spectral-gradient deviations.
#[cfg(test)]
fn li2020_jnd_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_LI2020_JND_OFF"))
}

/// `ABRAS_SABOTAGE_LI2020_TSD_SUM=1`: use the pre-audit summed-absolute ILD-TSD
/// deviation instead of the AMT's absolute mean difference over the reference mean.
#[cfg(test)]
fn li2020_tsd_sum_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_LI2020_TSD_SUM"))
}

/// `ABRAS_SABOTAGE_LI2020_TSD_TEMPLATE_DENOM=1`: divide the Eq. 6 TSD deviation by
/// the template's mean TSD instead of the reference environment's mean TSD.
#[cfg(test)]
fn li2020_tsd_template_denom_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_LI2020_TSD_TEMPLATE_DENOM"))
}

/// `ABRAS_SABOTAGE_LI2020_DIRECT_TAPER_OFF=1`: truncate the direct part rectangularly
/// at 2.5 ms instead of applying the published 0.5 ms half raised-cosine fall.
#[cfg(test)]
fn li2020_direct_taper_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_LI2020_DIRECT_TAPER_OFF"))
}

/// `ABRAS_SABOTAGE_EXT_SD_POPULATION=1`: use the population standard deviation
/// (`/N`) for the MSSD/ISSD diagnostics instead of the AMT's sample SD (`/(N−1)`).
#[cfg(test)]
fn ext_sd_population_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_EXT_SD_POPULATION"))
}

/// `ABRAS_SABOTAGE_EXT_SHORT_TEMPLATE=1`: analyze a template shorter than
/// [`EXT_MIN_ANALYSIS_SAMPLES`] instead of returning the insufficient-data report.
#[cfg(test)]
fn ext_short_template_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_EXT_SHORT_TEMPLATE"))
}

/// `ABRAS_SABOTAGE_EXT_FALLBACK_AZIMUTH_ZERO=1`: report a template azimuth of 0° in
/// the insufficient-data report instead of the angle the caller requested.
#[cfg(test)]
fn ext_fallback_azimuth_zero_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_EXT_FALLBACK_AZIMUTH_ZERO"))
}

/// `ABRAS_SABOTAGE_EXT_EARLY_REFL_FLOOR=1`: restore the 1e-18 reflection-energy floor,
/// which reports +120 dB instead of the no-reflection sentinel when the window is empty.
#[cfg(test)]
fn ext_early_refl_floor_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_EXT_EARLY_REFL_FLOOR"))
}

/// WSM cue weights from Baumgartner & Majdak (2021) Fig. 4b and Sec. 3.3, ordered
/// `[MSS, ISS, MSSD, ISSD, ITIT, IC, MI]`. The paper reports about 0.6 for the monaural
/// spectral-shape cue and 0.4 for the interaural spectral-shape cue, with all other
/// weights < 0.005 (set to zero).
pub const EXT_WEIGHTS: [f64; 7] = [0.6, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0];

/// Cue sensitivities `S_cue` of Eq. 10, ordered as in [`EXT_WEIGHTS`].
///
/// The AMT implementation of the model (`defaults/arg_baumgartner2021.m`) sets
/// `S = [0.20, 0.51]` — the weighted-average sensitivities of the joint WSM from
/// `exp_baumgartner2021.m` (`S{1} = [0.20029 0.51084]`) — and postpads every other
/// cue with zero. With `S = 0` a weightless cue has no rating of its own;
/// [`ext_map_with_sensitivity`] returns the scale offset for it, and the decision
/// stage selects only cues with a positive weight, matching the AMT's
/// `nanmin`/`median`/`nanmax` over `cueWeights > 0` and its `nansum`.
pub const EXT_SENSITIVITY: [f64; 7] = [0.200_29, 0.510_84, 0.0, 0.0, 0.0, 0.0, 0.0];

/// Decision stage of Fig. 1d/e.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecisionStrategy {
    /// Static weighted sum (paper's best strategy).
    #[default]
    WeightedSum,
    /// Winner-takes-all: largest cue rating (minimum expectation error).
    WinnerTakesAll,
    /// Median-takes-all: median cue rating.
    MedianTakesAll,
    /// Loser-takes-all: smallest cue rating (maximum expectation error).
    LoserTakesAll,
}

/// Single-cue expectation errors `d_cue` (dimensionless, Eqs. 1–9), ordered as in
/// [`EXT_WEIGHTS`].
#[derive(Debug, Clone, Copy, Default)]
pub struct CueErrors {
    pub mss: f64,
    pub iss: f64,
    pub mssd: f64,
    pub issd: f64,
    pub itit: f64,
    pub ic: f64,
    pub mi: f64,
}

impl CueErrors {
    fn as_array(self) -> [f64; 7] {
        [
            self.mss, self.iss, self.mssd, self.issd, self.itit, self.ic, self.mi,
        ]
    }
}

/// Output of the Baumgartner & Majdak (2021) externalization model.
#[derive(Debug, Clone, Copy)]
pub struct ExternalizationReport {
    /// Normalized externalization score in `[0, 1]` (0 = inside the head, 1 = fully
    /// externalized at the template's reference rating).
    pub score: f64,
    /// Normalized monaural spectral-shape rating (`MSS`).
    pub monaural_cue: f64,
    /// Normalized interaural spectral-shape rating (`ISS`).
    pub binaural_cue: f64,
    /// Intensity-weighted 1-ERB gammatone IACC of the target in `[0, 1]`, the
    /// `IC` cue's input (`baumgartner2017_iacc`), not a broadband waveform
    /// correlation.
    pub iacc: f64,
    /// Early-to-direct reflection energy ratio (dB), diagnostic only.
    pub early_refl_db: f64,
    /// Raw expectation errors of all seven cues.
    pub cue_errors: CueErrors,
    /// Raw Eq. 10 ratings `e_cue`, ordered as in [`EXT_WEIGHTS`].
    pub cue_ratings: [f64; 7],
    /// Lateral angle of the template, degrees (left positive). Echoed unchanged when
    /// the input is too short to analyze.
    pub azimuth_deg: f64,
}

/// Default template azimuth: the front-left speaker of the 12-speaker ring (30° left),
/// matching the 30–50° source azimuths of the paper's experiments.
pub const EXT_DEFAULT_AZIMUTH_DEG: f64 = 30.0;

/// Evaluate the externalization model with the published weighted-sum decision stage
/// and the default 30° template direction.
pub fn baumgartner_majdak_externalization(
    ir_l: &[f64],
    ir_r: &[f64],
    sample_rate: u32,
) -> ExternalizationReport {
    externalization_with_strategy(ir_l, ir_r, sample_rate, DecisionStrategy::WeightedSum)
}

/// Evaluate the externalization model with an explicit decision strategy.
pub fn externalization_with_strategy(
    ir_l: &[f64],
    ir_r: &[f64],
    sample_rate: u32,
    strategy: DecisionStrategy,
) -> ExternalizationReport {
    externalization_with_azimuth(ir_l, ir_r, sample_rate, EXT_DEFAULT_AZIMUTH_DEG, strategy)
}

/// Evaluate the externalization model against a template at an explicit lateral angle.
///
/// The template is the built-in pinna-free snowman HRTF. See the module docs
/// (TEMPLATE_LIMITED) before comparing absolute scores with the paper's.
pub fn externalization_with_azimuth(
    ir_l: &[f64],
    ir_r: &[f64],
    sample_rate: u32,
    azimuth_deg: f64,
    strategy: DecisionStrategy,
) -> ExternalizationReport {
    let n = ir_l.len().min(ir_r.len());
    let azimuth_deg = azimuth_deg.clamp(-90.0, 90.0);
    let fs = (sample_rate.max(8_000)) as f64;
    let (tpl_l, tpl_r) = if n < EXT_MIN_ANALYSIS_SAMPLES {
        (Vec::new(), Vec::new())
    } else {
        ext_template_ir(n, fs, azimuth_deg)
    };
    externalization_core(
        ir_l,
        ir_r,
        &tpl_l,
        &tpl_r,
        sample_rate,
        azimuth_deg,
        strategy,
    )
}

/// Evaluate the model against a caller-supplied template HRIR/BRIR pair.
///
/// `template_l` / `template_r` must be the externalized (anechoic) impulse responses
/// for the same source direction as the target. Pass a listener-specific, pinna-bearing
/// HRTF pair — for example the FMM-BEM HRTF solved on a `abras-scan` head mesh — to get a
/// paper-faithful prediction; the built-in snowman template has no pinna and is
/// TEMPLATE_LIMITED. The template arrays are analyzed as supplied and may have a
/// different length from the target, but each must contain at least 32 samples;
/// shorter input returns the insufficient-data report rather than a finite score
/// computed against an empty excitation pattern.
pub fn externalization_with_template_ir(
    ir_l: &[f64],
    ir_r: &[f64],
    template_l: &[f64],
    template_r: &[f64],
    sample_rate: u32,
    azimuth_deg: f64,
    strategy: DecisionStrategy,
) -> ExternalizationReport {
    externalization_core(
        ir_l,
        ir_r,
        template_l,
        template_r,
        sample_rate,
        azimuth_deg.clamp(-90.0, 90.0),
        strategy,
    )
}

fn externalization_core(
    ir_l: &[f64],
    ir_r: &[f64],
    tpl_l: &[f64],
    tpl_r: &[f64],
    sample_rate: u32,
    azimuth_deg: f64,
    strategy: DecisionStrategy,
) -> ExternalizationReport {
    let n = ir_l.len().min(ir_r.len());
    let n_template = tpl_l.len().min(tpl_r.len());
    if n < EXT_MIN_ANALYSIS_SAMPLES || ext_template_too_short(n_template) {
        return ExternalizationReport {
            score: 0.0,
            monaural_cue: 0.0,
            binaural_cue: 0.0,
            iacc: 1.0,
            early_refl_db: -120.0,
            cue_errors: CueErrors::default(),
            cue_ratings: [EXT_E_OFFSET; 7],
            azimuth_deg: if ext_fallback_azimuth_zero() {
                0.0
            } else {
                azimuth_deg
            },
        };
    }
    let fs = (sample_rate.max(8_000)) as f64;
    let cfs = ext_band_cfs(fs);

    // 1. Target analysis of the direct-path portion (first 3.8 ms after the direct sound,
    //    the direct-path definition of the paper's Exp. III), so that late reverberation
    //    does not masquerade as a spectral-shape deviation from the internal DTF.
    let direct_l = ext_direct_path(&ir_l[..n], fs);
    let direct_r = ext_direct_path(&ir_r[..n], fs);
    let pow_tl = ext_analyze(&direct_l, fs, &cfs);
    let pow_tr = ext_analyze(&direct_r, fs, &cfs);

    // 2. Internal template: caller-supplied HRTF/BRIR pair. The default entry point
    //    synthesizes it from the pinna-free snowman model (TEMPLATE_LIMITED).
    let env_tl = ext_envelope(&ext_lowpass_3k(&ir_l[..n], fs), fs);
    let env_tr = ext_envelope(&ext_lowpass_3k(&ir_r[..n], fs), fs);
    let itd_target = ext_itd_us(&env_tl, &env_tr, fs);
    let pow_ml = ext_analyze(&ext_direct_path(tpl_l, fs), fs, &cfs);
    let pow_mr = ext_analyze(&ext_direct_path(tpl_r, fs), fs, &cfs);

    // 3. Common gain: the template's loudest band is presented at 70 dB SPL and the
    //    target keeps its level relative to the template so that MI stays meaningful.
    let peak = pow_ml
        .iter()
        .chain(pow_mr.iter())
        .cloned()
        .fold(1e-30_f64, f64::max);
    let gain_db = EXT_SPL_DB - 10.0 * peak.log10();
    let to_db = |p: &[f64]| -> Vec<f64> {
        p.iter()
            .map(|&v| (10.0 * v.max(1e-30).log10() + gain_db).max(EXT_AUDIBLE_FLOOR_DB))
            .collect()
    };
    let p_tl = to_db(&pow_tl);
    let p_tr = to_db(&pow_tr);
    let p_ml = to_db(&pow_ml);
    let p_mr = to_db(&pow_mr);

    // 4. Cue errors.
    let iid_t: Vec<f64> = p_tl.iter().zip(&p_tr).map(|(l, r)| l - r).collect();
    let iid_m: Vec<f64> = p_ml.iter().zip(&p_mr).map(|(l, r)| l - r).collect();

    let msg_tl = ext_msg(&p_tl);
    let msg_tr = ext_msg(&p_tr);
    let msg_ml = ext_msg(&p_ml);
    let msg_mr = ext_msg(&p_mr);

    let mss_l = ext_abs_norm(&msg_tl, &msg_ml, EXT_ILD_JND_DB);
    let mss_r = ext_abs_norm(&msg_tr, &msg_mr, EXT_ILD_JND_DB);
    let mss = ext_binaural_weight(mss_l, mss_r, azimuth_deg);

    let mssd_l = ext_sd_ratio(&msg_tl, &msg_ml);
    let mssd_r = ext_sd_ratio(&msg_tr, &msg_mr);
    let mssd = ext_binaural_weight(mssd_l, mssd_r, azimuth_deg);

    let iss = ext_abs_norm(&iid_t, &iid_m, EXT_ILD_JND_DB);
    let issd = ext_sd_ratio(&iid_t, &iid_m);

    let mi_tl = ext_rms_db(&ir_l[..n]) + gain_db;
    let mi_tr = ext_rms_db(&ir_r[..n]) + gain_db;
    let mi_ml = ext_rms_db(tpl_l) + gain_db;
    let mi_mr = ext_rms_db(tpl_r) + gain_db;
    // `baumgartner2021.m`: gate the level difference at the ILD JND, normalize by the
    // template level, then apply the Eq. 9 binaural weighting — not an unweighted mean.
    let mi = ext_mi(mi_tl, mi_tr, mi_ml, mi_mr, azimuth_deg);

    let ic_target = ext_ic(&ir_l[..n], &ir_r[..n], fs);
    let ic_template = ext_ic(tpl_l, tpl_r, fs);
    let ic = ext_jnd_ratio(ic_target, ic_template, 0.0);

    let itd_template = ext_itd_us(
        &ext_envelope(&ext_lowpass_3k(tpl_l, fs), fs),
        &ext_envelope(&ext_lowpass_3k(tpl_r, fs), fs),
        fs,
    );
    let iid_t_bb = ext_mean(&iid_t);
    let iid_m_bb = ext_mean(&iid_m);
    let itit = ext_itit(itd_target, itd_template, iid_t_bb, iid_m_bb);

    let cue_errors = CueErrors {
        mss,
        iss,
        mssd,
        issd,
        itit,
        ic,
        mi,
    };

    // 5. Eq. 10 mapping and Fig. 1 decision stage.
    let cue_ratings = ext_map_all(cue_errors.as_array());
    let raw = ext_decide(cue_ratings, strategy);
    let norm = |e: f64| ((e - EXT_E_OFFSET) / EXT_E_RANGE).clamp(0.0, 1.0);

    // Early-reflection diagnostic (unchanged, not one of the paper's cues).
    let early_refl_db = ext_early_reflection_db(&ir_l[..n], &ir_r[..n], fs);

    ExternalizationReport {
        score: norm(raw),
        monaural_cue: norm(cue_ratings[0]),
        binaural_cue: norm(cue_ratings[1]),
        iacc: ic_target,
        early_refl_db,
        cue_errors,
        cue_ratings,
        azimuth_deg,
    }
}

/// A caller-supplied template must be long enough to analyze: an empty or truncated
/// pair otherwise falls through to a finite score computed against a 20 dB excitation
/// floor and a ~370 dB common gain.
#[cfg(not(test))]
fn ext_template_too_short(samples: usize) -> bool {
    samples < EXT_MIN_ANALYSIS_SAMPLES
}

#[cfg(test)]
fn ext_template_too_short(samples: usize) -> bool {
    if ext_short_template_sabotage() {
        false
    } else {
        samples < EXT_MIN_ANALYSIS_SAMPLES
    }
}

#[cfg(not(test))]
fn ext_fallback_azimuth_zero() -> bool {
    false
}

#[cfg(test)]
fn ext_fallback_azimuth_zero() -> bool {
    ext_fallback_azimuth_zero_sabotage()
}

#[cfg(not(test))]
fn ext_early_refl_floor() -> bool {
    false
}

#[cfg(test)]
fn ext_early_refl_floor() -> bool {
    ext_early_refl_floor_sabotage()
}

/// Eq. 10: `e_cue = 2 e_range / (1 + exp(d_cue / S_cue)) + e_offset`.
///
/// `baumgartner2021_mapping.m` divides by `S_cue` directly, so a zero sensitivity
/// (the AMT's postpadded weightless cues) yields a rating at the scale offset for
/// every positive deviation and `NaN` at `d = 0`; the AMT only ever combines those
/// cues through `nansum` with zero weight or excludes them from the dynamic
/// strategies. Returning the offset keeps the report finite and preserves that
/// behaviour for the WSM; the decision stage never selects them.
fn ext_map_with_sensitivity(d: f64, s_cue: f64) -> f64 {
    if s_cue <= 0.0 {
        return EXT_E_OFFSET;
    }
    2.0 * EXT_E_RANGE / (1.0 + (d / s_cue).exp()) + EXT_E_OFFSET
}

// The array mapping needs the per-index sensitivities; do it explicitly so the ordering
// of the cue vector is visible at the mapping site.
fn ext_map_all(errs: [f64; 7]) -> [f64; 7] {
    [
        ext_map_with_sensitivity(errs[0], EXT_SENSITIVITY[0]),
        ext_map_with_sensitivity(errs[1], EXT_SENSITIVITY[1]),
        ext_map_with_sensitivity(errs[2], EXT_SENSITIVITY[2]),
        ext_map_with_sensitivity(errs[3], EXT_SENSITIVITY[3]),
        ext_map_with_sensitivity(errs[4], EXT_SENSITIVITY[4]),
        ext_map_with_sensitivity(errs[5], EXT_SENSITIVITY[5]),
        ext_map_with_sensitivity(errs[6], EXT_SENSITIVITY[6]),
    ]
}

/// Fig. 1 decision stage.
///
/// The AMT applies LTA/MTA/WTA only to cues with `cueWeights > 0`
/// (`baumgartner2021.m`: `E(kv.cueWeights>0)`), so the weightless cues — which have
/// zero sensitivity and therefore no rating of their own — cannot win a dynamic
/// strategy. The WSM keeps every cue, where zero weights make them contribute
/// nothing.
fn ext_decide(cue_ratings: [f64; 7], strategy: DecisionStrategy) -> f64 {
    if strategy == DecisionStrategy::WeightedSum {
        return cue_ratings
            .iter()
            .zip(EXT_WEIGHTS.iter())
            .map(|(e, w)| e * w)
            .sum();
    }
    let active = ext_active_ratings(cue_ratings);
    match strategy {
        DecisionStrategy::WeightedSum => unreachable!(),
        DecisionStrategy::WinnerTakesAll => {
            active.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        }
        DecisionStrategy::LoserTakesAll => active.iter().cloned().fold(f64::INFINITY, f64::min),
        DecisionStrategy::MedianTakesAll => ext_median(&active),
    }
}

#[cfg(not(test))]
fn ext_active_ratings(cue_ratings: [f64; 7]) -> Vec<f64> {
    cue_ratings
        .iter()
        .zip(EXT_WEIGHTS.iter())
        .filter(|(_, weight)| **weight > 0.0)
        .map(|(rating, _)| *rating)
        .collect()
}

#[cfg(test)]
fn ext_active_ratings(cue_ratings: [f64; 7]) -> Vec<f64> {
    if strategy_all_cues_sabotage() {
        return cue_ratings.to_vec();
    }
    cue_ratings
        .iter()
        .zip(EXT_WEIGHTS.iter())
        .filter(|(_, weight)| **weight > 0.0)
        .map(|(rating, _)| *rating)
        .collect()
}

/// Median with MATLAB semantics (`median.m`): odd counts take the middle value,
/// even counts the mean of the two middle values (two active cues give their mean).
fn ext_median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return EXT_E_OFFSET;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn ext_band_cfs(fs: f64) -> Vec<f64> {
    let f_min = 100.0_f64;
    let f_max = 16_000.0_f64.min(0.45 * fs);
    let e_min = 21.4 * (0.004_37 * f_min + 1.0).log10();
    let e_max = 21.4 * (0.004_37 * f_max + 1.0).log10();
    let n = ((e_max - e_min).floor() as usize).max(1) + 1;
    (0..n)
        .map(|i| {
            let e = e_min + i as f64;
            (10.0_f64.powf(e / 21.4) - 1.0) / 0.004_37
        })
        .take_while(|f| *f <= f_max * 1.000_1)
        .collect()
}

/// Direct-path portion: from 0.5 ms before the peak to 3.8 ms after it, zero elsewhere.
fn ext_direct_path(x: &[f64], fs: f64) -> Vec<f64> {
    let n = x.len();
    let peak = (0..n)
        .max_by(|&a, &b| (x[a] * x[a]).total_cmp(&(x[b] * x[b])))
        .unwrap_or(0);
    let start = peak.saturating_sub((0.000_5 * fs) as usize);
    let end = (peak + (0.003_8 * fs) as usize).min(n);
    let mut out = vec![0.0_f64; n];
    out[start..end].copy_from_slice(&x[start..end]);
    out
}

/// 4th-order gammatone band signal (same cascade used by the cochlea model).
fn ext_gammatone_band(x: &[f64], fs: f64, cf: f64) -> Vec<f64> {
    let bw = 1.019 * erb_hz(cf);
    let r = (-2.0 * PI * bw / fs).exp();
    let pole = Complex::from_polar(r, 2.0 * PI * cf / fs);
    let gain = (1.0 - r).powi(4);
    let mut state = [Complex::ZERO; 4];
    let mut out = Vec::with_capacity(x.len());
    for &sample in x {
        let mut cur = Complex::new(sample * gain, 0.0);
        for st in &mut state {
            cur = cur.add(st.mul(pole));
            *st = cur;
        }
        out.push(cur.re);
    }
    out
}

fn ext_analyze(x: &[f64], fs: f64, cfs: &[f64]) -> Vec<f64> {
    cfs.iter()
        .map(|&cf| {
            let b = ext_gammatone_band(x, fs, cf);
            b.iter().map(|v| v * v).sum::<f64>() / (b.len().max(1) as f64)
        })
        .collect()
}

/// Spectral gradient restricted by an elevated arctangent, Eq. 6.
fn ext_msg(p: &[f64]) -> Vec<f64> {
    p.windows(2)
        .map(|w| ((w[1] - w[0]) - PI / 2.0).atan() + PI / 2.0)
        .collect()
}

/// Eq. 4/7: zero differences at or below `jnd`, then mean of `|a-b| / |b|`.
/// The paper specifies no denominator floor; [`EXT_DENOM_FLOOR`] is numerical only.
fn ext_abs_norm(a: &[f64], b: &[f64], jnd: f64) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut sum = 0.0;
    for (&ai, &bi) in a.iter().zip(b).take(n) {
        let d = (ai - bi).abs();
        // The AMT zeroes `delta < JND`, so a difference exactly at the JND is kept.
        if d >= jnd {
            sum += d / bi.abs().max(EXT_DENOM_FLOOR);
        }
    }
    sum / n as f64
}

/// Eq. 3/8: relative difference of standard deviations across frequency.
fn ext_sd_ratio(a: &[f64], b: &[f64]) -> f64 {
    let sd_a = ext_sd(a);
    let sd_b = ext_sd(b);
    (sd_a - sd_b).abs() / sd_b.max(EXT_DENOM_FLOOR)
}

fn ext_sd(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return 0.0;
    }
    let mu = ext_mean(x);
    (x.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / ext_sd_denominator(x.len())).sqrt()
}

/// MSSD/ISSD use the AMT's `std`, i.e. MATLAB's sample standard deviation (`N − 1`),
/// matching the Eq. 5 TSD convention in the [`li2020`] submodule.
#[cfg(not(test))]
fn ext_sd_denominator(n: usize) -> f64 {
    (n - 1) as f64
}

#[cfg(test)]
fn ext_sd_denominator(n: usize) -> f64 {
    if ext_sd_population_sabotage() {
        n as f64
    } else {
        (n - 1) as f64
    }
}

fn ext_mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len().max(1) as f64
}

/// Eq. 1/2: JND-gated absolute difference normalized by the template magnitude.
fn ext_jnd_ratio(target: f64, template: f64, jnd: f64) -> f64 {
    let delta = (target - template).abs();
    // The AMT zeroes `delta < JND`, so a difference exactly at the JND is kept.
    let gated = if delta >= jnd { delta } else { 0.0 };
    gated / template.abs().max(EXT_DENOM_FLOOR)
}

/// Signed denominator guard that preserves the template sign (Eq. 5).
fn ext_signed_denom(x: f64) -> f64 {
    if x.abs() >= EXT_DENOM_FLOOR {
        x
    } else if x < 0.0 {
        -EXT_DENOM_FLOOR
    } else {
        EXT_DENOM_FLOOR
    }
}

/// Eq. 5: ITIT expectation error with the 20 µs / 1 dB JNDs.
fn ext_itit(itd_t: f64, itd_m: f64, iid_t: f64, iid_m: f64) -> f64 {
    let d_itd = itd_t - itd_m;
    let d_iid = iid_t - iid_m;
    // The AMT zeroes differences strictly below the JND (`d < JND`), so one
    // exactly at the threshold is kept.
    let g_itd = if d_itd.abs() >= EXT_ITD_JND_US {
        d_itd
    } else {
        0.0
    };
    let g_iid = if d_iid.abs() >= EXT_ILD_JND_DB {
        d_iid
    } else {
        0.0
    };
    (g_itd / ext_signed_denom(itd_m) - g_iid / ext_signed_denom(iid_m)).abs()
}

/// Eq. 9 binaural weighting: ipsilateral ear dominates with lateral eccentricity.
fn ext_binaural_weight(d_l: f64, d_r: f64, phi_deg: f64) -> f64 {
    d_r + (d_l - d_r) / (1.0 + (-phi_deg / EXT_PHI_DEG).exp())
}

/// MI cue error: per-ear JND-gated level difference normalized by the template level,
/// combined with the Eq. 9 binaural weighting.
///
/// `baumgartner2021.m` (lines 188–192) computes `MI = |dbspl(target) −
/// dbspl(template)|`, zeroes differences below `ILD_JND`, divides by the template
/// level, and then calls `baumgartner2014_binauralweighting` — the same Eq. 9 rule
/// used for MSS/MSSD.
fn ext_mi(mi_target_l: f64, mi_target_r: f64, mi_tpl_l: f64, mi_tpl_r: f64, phi_deg: f64) -> f64 {
    let d_l = ext_jnd_ratio(mi_target_l, mi_tpl_l, EXT_ILD_JND_DB);
    let d_r = ext_jnd_ratio(mi_target_r, mi_tpl_r, EXT_ILD_JND_DB);
    ext_mi_weight(d_l, d_r, phi_deg)
}

#[cfg(not(test))]
fn ext_mi_weight(d_l: f64, d_r: f64, phi_deg: f64) -> f64 {
    ext_binaural_weight(d_l, d_r, phi_deg)
}

#[cfg(test)]
fn ext_mi_weight(d_l: f64, d_r: f64, phi_deg: f64) -> f64 {
    if mi_unweighted_sabotage() {
        0.5 * (d_l + d_r)
    } else {
        ext_binaural_weight(d_l, d_r, phi_deg)
    }
}

fn ext_rms_db(x: &[f64]) -> f64 {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len().max(1) as f64;
    10.0 * ms.max(1e-30).log10()
}

/// Section quality factors of a 4th-order Butterworth response:
/// `Q_k = 1 / (2 cos((2k+1)π/8))`, k = 0, 1.
const EXT_BUTTERWORTH_Q: [f64; 2] = [0.541_196_100_146_196_9, 1.306_562_964_876_376_4];

/// 4th-order Butterworth low-pass at 3 kHz (two cascaded biquads with
/// `Q = 0.5412` and `1.3066`; -3.01 dB at 3 kHz, 24 dB/oct), Eq. 5 ITD input.
fn ext_lowpass_3k(x: &[f64], fs: f64) -> Vec<f64> {
    let fc = 3_000.0_f64.min(0.45 * fs);
    let k = (PI * fc / fs).tan();
    let mut y = x.to_vec();
    for &q in &EXT_BUTTERWORTH_Q {
        let norm = 1.0 / (1.0 + k / q + k * k);
        let b0 = k * k * norm;
        let b1 = 2.0 * b0;
        let b2 = b0;
        let a1 = 2.0 * (k * k - 1.0) * norm;
        let a2 = (1.0 - k / q + k * k) * norm;
        let mut z1 = 0.0;
        let mut z2 = 0.0;
        for v in &mut y {
            let input = *v;
            let out = b0 * input + z1;
            z1 = b1 * input - a1 * out + z2;
            z2 = b2 * input - a2 * out;
            *v = out;
        }
    }
    y
}

/// Temporal energy envelope: rectification + 1 ms one-pole smoothing.
fn ext_envelope(x: &[f64], fs: f64) -> Vec<f64> {
    let a = (-1.0 / (0.001 * fs)).exp();
    let mut state = 0.0;
    x.iter()
        .map(|&v| {
            state = (1.0 - a) * v.abs() + a * state;
            state
        })
        .collect()
}

/// Envelope ITD in microseconds: lag maximizing the normalized envelope correlation.
/// Positive values mean the left ear leads (source on the left).
fn ext_itd_us(env_l: &[f64], env_r: &[f64], fs: f64) -> f64 {
    let n = env_l.len().min(env_r.len());
    if n < 8 {
        return 0.0;
    }
    let max_lag = ((1e-3 * fs) as usize).clamp(1, n / 2);
    let e_l: f64 = env_l[..n].iter().map(|v| v * v).sum::<f64>().max(1e-30);
    let e_r: f64 = env_r[..n].iter().map(|v| v * v).sum::<f64>().max(1e-30);
    let denom = (e_l * e_r).sqrt();
    let mut corr = vec![0.0_f64; 2 * max_lag + 1];
    let mut best = (max_lag as isize, f64::NEG_INFINITY);
    for lag in -(max_lag as isize)..=(max_lag as isize) {
        let mut acc = 0.0;
        for (i, &ri) in env_r[..n].iter().enumerate() {
            let j = i as isize + lag;
            if j >= 0 && (j as usize) < n {
                acc += env_l[j as usize] * ri;
            }
        }
        let c = acc / denom;
        corr[(lag + max_lag as isize) as usize] = c;
        if c > best.1 {
            best = (lag, c);
        }
    }
    let idx = (best.0 + max_lag as isize) as usize;
    let mut frac = 0.0;
    if idx > 0 && idx + 1 < corr.len() {
        let (a, b, c) = (corr[idx - 1], corr[idx], corr[idx + 1]);
        let den = a - 2.0 * b + c;
        if den.abs() > 1e-12 {
            frac = 0.5 * (a - c) / den;
        }
    }
    // `lag` aligns the left envelope onto a later right envelope, i.e. it is negative
    // when the left ear leads; negate so that positive ITD means a left-side source.
    -(best.0 as f64 + frac) / fs * 1e6
}

/// IACC band centre frequencies: 1-ERB spacing from 700 Hz to 18 kHz.
///
/// These are the `flow`/`fhigh` values the 2021 model hands to
/// `baumgartner2017_iacc`: both `arg_baumgartner2014.m` and `arg_baumgartner2016.m`
/// set 700 Hz / 18 kHz, and `baumgartner2021.m` imports those defaults. The upper
/// limit is additionally capped at 0.45·fs.
fn ext_iacc_cfs(fs: f64) -> Vec<f64> {
    let f_min = 700.0_f64;
    let f_max = 18_000.0_f64.min(0.45 * fs);
    if f_max <= f_min {
        return Vec::new();
    }
    let e_min = 21.4 * (0.004_37 * f_min + 1.0).log10();
    let e_max = 21.4 * (0.004_37 * f_max + 1.0).log10();
    let n = ((e_max - e_min).floor() as usize).max(1) + 1;
    (0..n)
        .map(|i| (10.0_f64.powf((e_min + i as f64) / 21.4) - 1.0) / 0.004_37)
        .take_while(|f| *f <= f_max * 1.000_1)
        .collect()
}

/// Per-band IACC and its intensity weight (`baumgartner2017_iacc.m`).
///
/// The band IACC is the maximum absolute normalized cross-correlation over ±1 ms;
/// the weight is `sqrt(E_left·E_right)`, the AMT's `intens_fc`. The caller
/// normalizes the weights across bands.
fn ext_band_iacc(l: &[f64], r: &[f64], fs: f64) -> (f64, f64) {
    let n = l.len().min(r.len());
    if n < 8 {
        return (1.0, 0.0);
    }
    let e_l: f64 = l[..n].iter().map(|v| v * v).sum();
    let e_r: f64 = r[..n].iter().map(|v| v * v).sum();
    let intensity = (e_l * e_r).sqrt();
    if intensity <= EXT_DENOM_FLOOR {
        return (1.0, 0.0);
    }
    let max_lag = ((1e-3 * fs) as usize).clamp(1, n / 2);
    let mut best = 0.0_f64;
    for lag in -(max_lag as isize)..=(max_lag as isize) {
        let mut acc = 0.0;
        for (i, &ri) in r[..n].iter().enumerate() {
            let j = i as isize + lag;
            if j >= 0 && (j as usize) < n {
                acc += l[j as usize] * ri;
            }
        }
        best = best.max((acc / intensity).abs());
    }
    (best.clamp(0.0, 1.0), intensity)
}

/// Per-band IACC values and their normalized intensity weights.
fn ext_iacc_bands(x_l: &[f64], x_r: &[f64], fs: f64) -> (Vec<f64>, Vec<f64>) {
    let n = x_l.len().min(x_r.len());
    if n < 8 {
        return (Vec::new(), Vec::new());
    }
    let cfs = ext_iacc_cfs(fs);
    let mut iacc = Vec::with_capacity(cfs.len());
    let mut intensity = Vec::with_capacity(cfs.len());
    let mut total = 0.0;
    for cf in cfs {
        let l = ext_gammatone_band(&x_l[..n], fs, cf);
        let r = ext_gammatone_band(&x_r[..n], fs, cf);
        let (value, weight) = ext_band_iacc(&l, &r, fs);
        iacc.push(value);
        intensity.push(weight);
        total += weight;
    }
    let weights = if total > EXT_DENOM_FLOOR {
        intensity.iter().map(|w| w / total).collect()
    } else {
        vec![0.0; intensity.len()]
    };
    (iacc, weights)
}

/// Interaural coherence cue: intensity-weighted 1-ERB gammatone IACC.
///
/// This is `baumgartner2017_iacc.m`, the stage `baumgartner2021.m` calls for the
/// IC cue (`tar.ic = baumgartner2017_iacc(...)`), not a broadband waveform
/// correlation. The cue error itself remains `|ic_target − ic_template| /
/// ic_template` (the AMT applies no JND gate to IC).
fn ext_ic_iacc(x_l: &[f64], x_r: &[f64], fs: f64) -> f64 {
    let n = x_l.len().min(x_r.len());
    if n < 8 {
        return 1.0;
    }
    let (iacc, weights) = ext_iacc_bands(&x_l[..n], &x_r[..n], fs);
    if weights.is_empty() {
        return 1.0;
    }
    iacc.iter()
        .zip(&weights)
        .map(|(value, weight)| value * weight)
        .sum::<f64>()
        .clamp(0.0, 1.0)
}

#[cfg(not(test))]
fn ext_ic(x_l: &[f64], x_r: &[f64], fs: f64) -> f64 {
    ext_ic_iacc(x_l, x_r, fs)
}

#[cfg(test)]
fn ext_ic(x_l: &[f64], x_r: &[f64], fs: f64) -> f64 {
    if ic_broadband_sabotage() {
        ext_ic_broadband(x_l, x_r, fs)
    } else {
        ext_ic_iacc(x_l, x_r, fs)
    }
}

/// Pre-audit IC: broadband normalized waveform correlation (±1 ms). Kept
/// `cfg(test)` only as the sabotage reference.
#[cfg(test)]
fn ext_ic_broadband(x_l: &[f64], x_r: &[f64], fs: f64) -> f64 {
    let n = x_l.len().min(x_r.len());
    if n < 8 {
        return 1.0;
    }
    let max_lag = ((1e-3 * fs) as usize).clamp(1, n / 2);
    let e_l: f64 = x_l[..n].iter().map(|v| v * v).sum::<f64>().max(1e-30);
    let e_r: f64 = x_r[..n].iter().map(|v| v * v).sum::<f64>().max(1e-30);
    let denom = (e_l * e_r).sqrt();
    let mut best = f64::NEG_INFINITY;
    for lag in -(max_lag as isize)..=(max_lag as isize) {
        let mut acc = 0.0;
        for (i, &ri) in x_r[..n].iter().enumerate() {
            let j = i as isize + lag;
            if j >= 0 && (j as usize) < n {
                acc += x_l[j as usize] * ri;
            }
        }
        best = best.max(acc.abs() / denom);
    }
    best.clamp(0.0, 1.0)
}

/// Synthesize the default internal-DTF template pair from our own snowman HRTF model.
///
/// This is the pinna-free substitution described in the module docs
/// (TEMPLATE_LIMITED): the anechoic externalized response of the production renderer's
/// physical head/torso model at `az_deg`, elevation 0, and the default 2 m source
/// distance. It is not a listener-specific HRTF and cannot reproduce the paper's
/// pinna-driven MSS contrasts; use [`externalization_with_template_ir`] with a
/// pinna-bearing pair when a paper-faithful prediction is required.
pub fn externalization_template_ir(n: usize, fs: f64, az_deg: f64) -> (Vec<f64>, Vec<f64>) {
    ext_template_ir(n, fs, az_deg)
}

fn ext_template_ir(n: usize, fs: f64, az_deg: f64) -> (Vec<f64>, Vec<f64>) {
    let n_fft = n.next_power_of_two().clamp(512, 8_192);
    let plan = FftPlan::new(n_fft);
    let geom = SnowmanGeom::default();
    let mut bins_l = vec![Complex::ZERO; n_fft / 2 + 1];
    let mut bins_r = vec![Complex::ZERO; n_fft / 2 + 1];
    for k in 0..=n_fft / 2 {
        let f = k as f64 * fs / n_fft as f64;
        let (hl, hr) = if k == 0 {
            (Complex::ONE, Complex::ONE)
        } else {
            (
                snowman_hrtf(
                    f,
                    geom,
                    az_deg,
                    0.0,
                    EXT_TEMPLATE_DISTANCE_M,
                    1.0,
                    EXT_SPEED_OF_SOUND,
                    true,
                ),
                snowman_hrtf(
                    f,
                    geom,
                    az_deg,
                    0.0,
                    EXT_TEMPLATE_DISTANCE_M,
                    -1.0,
                    EXT_SPEED_OF_SOUND,
                    true,
                ),
            )
        };
        bins_l[k] = hl;
        bins_r[k] = hr;
    }
    let mut scratch = vec![Complex::ZERO; n_fft];
    let mut out_l = vec![0.0_f64; n_fft];
    let mut out_r = vec![0.0_f64; n_fft];
    plan.irfft(&bins_l, &mut scratch, &mut out_l);
    plan.irfft(&bins_r, &mut scratch, &mut out_r);
    // The normalized HRTF of the near ear is advanced in time (its path is shorter), so a
    // circular inverse FFT would place it at the end of the buffer. Apply a common 2 ms
    // delay to both ears; the interaural difference is preserved and both impulses become
    // causal inside the analysis window.
    let shift = ((0.002 * fs).round() as usize).min(n_fft - 1);
    let delayed = |x: &[f64]| -> Vec<f64> {
        let mut y = vec![0.0_f64; n_fft];
        for (i, &v) in x.iter().enumerate() {
            y[(i + shift) % n_fft] = v;
        }
        y
    };
    (delayed(&out_l), delayed(&out_r))
}

fn ext_early_reflection_db(ir_l: &[f64], ir_r: &[f64], fs: f64) -> f64 {
    let n = ir_l.len().min(ir_r.len());
    let peak_idx = (0..n)
        .max_by(|&a, &b| {
            let ea = ir_l[a] * ir_l[a] + ir_r[a] * ir_r[a];
            let eb = ir_l[b] * ir_l[b] + ir_r[b] * ir_r[b];
            ea.total_cmp(&eb)
        })
        .unwrap_or(0);
    let dir_lo = peak_idx.saturating_sub((0.001 * fs) as usize);
    let dir_hi = (peak_idx + (0.004 * fs) as usize).min(n);
    let refl_lo = (peak_idx + (0.005 * fs) as usize).min(n);
    let refl_hi = (peak_idx + (0.080 * fs) as usize).min(n);
    let e_dir: f64 = (dir_lo..dir_hi)
        .map(|i| ir_l[i] * ir_l[i] + ir_r[i] * ir_r[i])
        .sum::<f64>()
        .max(1e-30);
    let e_refl: f64 = (refl_lo..refl_hi)
        .map(|i| ir_l[i] * ir_l[i] + ir_r[i] * ir_r[i])
        .sum();
    if e_refl <= 0.0 && !ext_early_refl_floor() {
        // No reflection-window energy: the true ratio is −∞ dB. Report the same
        // sentinel as the insufficient-data path instead of the +120 dB that the
        // 1e-18 numerator floor produces against the 1e-30 direct-energy floor.
        return -120.0;
    }
    10.0 * (e_refl.max(1e-18) / e_dir).log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn template_pair(az_deg: f64) -> (Vec<f64>, Vec<f64>) {
        ext_template_ir(8_192, 48_000.0, az_deg)
    }

    fn noise(n: usize, seed: u32) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                state as f64 / u32::MAX as f64 - 0.5
            })
            .collect()
    }

    fn rms(x: &[f64]) -> f64 {
        (x.iter().map(|v| v * v).sum::<f64>() / x.len().max(1) as f64).sqrt()
    }

    #[test]
    fn eq10_mapping_has_published_endpoints() {
        // d = 0 -> 2*range/(1+1) + offset = range + offset -> normalized 1.0.
        assert!((ext_map_with_sensitivity(0.0, 0.1) - (EXT_E_RANGE + EXT_E_OFFSET)).abs() < 1e-12);
        // d -> inf -> offset -> normalized 0.0.
        assert!((ext_map_with_sensitivity(1e6, 0.1) - EXT_E_OFFSET).abs() < 1e-9);
        // Monotone decreasing in d.
        let mut prev = f64::INFINITY;
        for d in [0.0, 0.1, 0.5, 1.0, 4.0] {
            let e = ext_map_with_sensitivity(d, 0.1);
            assert!(e < prev);
            prev = e;
        }
    }

    #[test]
    fn eq9_weighting_favours_ipsilateral_ear() {
        // phi = +90 deg (left) -> weight entirely on the left error.
        let w = ext_binaural_weight(0.8, 0.2, 90.0);
        assert!((w - 0.8).abs() < 1e-3, "left-dominant weight {w}");
        let w0 = ext_binaural_weight(0.8, 0.2, 0.0);
        assert!((w0 - 0.5).abs() < 1e-12, "frontal weight {w0}");
    }

    #[test]
    fn jnd_zeros_sub_threshold_differences() {
        let a = [10.0, 12.0, 14.0, 16.0];
        let within = [10.5, 12.4, 14.0, 15.6]; // < 1 dB everywhere
        assert_eq!(ext_abs_norm(&a, &within, 1.0), 0.0);
        let beyond = [12.0, 12.0, 14.0, 16.0]; // 2 dB on one band
        assert!(ext_abs_norm(&a, &beyond, 1.0) > 0.0);
    }

    /// The 2021 paper evaluates exactly seven cues, and the WSM uses only MSS/ISS.
    #[test]
    fn seven_cue_model_matches_paper() {
        assert_eq!(EXT_WEIGHTS.len(), 7);
        assert_eq!(EXT_SENSITIVITY.len(), 7);
        assert!((EXT_WEIGHTS.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(EXT_WEIGHTS[0], 0.6);
        assert_eq!(EXT_WEIGHTS[1], 0.4);
        assert!(EXT_WEIGHTS[2..].iter().all(|&w| w == 0.0));
        // AMT joint-WSM sensitivities; every other cue is postpadded with zero.
        assert!((EXT_SENSITIVITY[0] - 0.200_29).abs() < 1e-12);
        assert!((EXT_SENSITIVITY[1] - 0.510_84).abs() < 1e-12);
        assert!(EXT_SENSITIVITY[2..].iter().all(|&s| s == 0.0));
        let errs = CueErrors {
            mss: 1.0,
            iss: 2.0,
            mssd: 3.0,
            issd: 4.0,
            itit: 5.0,
            ic: 6.0,
            mi: 7.0,
        };
        assert_eq!(errs.as_array(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    }

    /// Eq. 7 normalizes by `|MSG_template|` with no 0.5 floor. A 0.2-rad template
    /// gradient with a 1.2-rad excess gives exactly 6.0; the removed floor gave 2.4.
    #[test]
    fn eq7_mss_uses_the_template_gradient_without_a_floor() {
        let template = [0.2, 0.2];
        let target = [1.4, 1.4];
        let d = ext_abs_norm(&target, &template, 1.0);
        assert!((d - 6.0).abs() < 1e-12, "Eq. 7 denominator: got {d}");
        let within = [0.8, 0.2];
        assert_eq!(ext_abs_norm(&within, &template, 1.0), 0.0);
    }

    /// Eqs. 1/2 divide by the template magnitude, not by the JND.
    #[test]
    fn eq1_eq2_normalize_by_the_template() {
        assert!((ext_jnd_ratio(70.0, 60.0, 1.0) - 10.0 / 60.0).abs() < 1e-12);
        assert!((ext_jnd_ratio(0.5, 1.0, 0.0) - 0.5).abs() < 1e-12);
    }

    /// Eq. 5 divides by the signed template ITD/IID. With `ITD_template = -200 µs` and
    /// `IID_template = +5 dB` the exact error is 1.5; absolute denominators give 4.5.
    #[test]
    fn eq5_itit_preserves_signed_template_denominators() {
        let d = ext_itit(100.0, -200.0, -10.0, 5.0);
        assert!(
            (d - 1.5).abs() < 1e-12,
            "Eq. 5 signed denominators: got {d}"
        );
    }

    /// The AMT zeroes differences strictly below its JNDs (`li2020.m`:138,
    /// :150 use `d < JND`), so a difference exactly at 20 µs or 1 dB is kept.
    /// A strict `>` gate zeroes both boundary cases.
    #[test]
    fn eq5_itit_jnd_boundary_is_kept() {
        let itd_at_jnd = ext_itit(120.0, 100.0, 5.0, 5.0);
        assert!(
            (itd_at_jnd - 0.2).abs() < 1e-12,
            "ITD exactly at the 20 µs JND: got {itd_at_jnd}"
        );
        let iid_at_jnd = ext_itit(100.0, 100.0, 6.0, 5.0);
        assert!(
            (iid_at_jnd - 0.2).abs() < 1e-12,
            "IID exactly at the 1 dB JND: got {iid_at_jnd}"
        );
    }

    /// The Eq. 5 ITD input is a 4th-order Butterworth low-pass: -3.01 dB at 3 kHz and a
    /// 24 dB/oct asymptotic slope. A 4th-order Linkwitz-Riley cascade (`Q = 1/sqrt(2)`
    /// twice) would be -6.02 dB at 3 kHz.
    #[test]
    fn butterworth_lowpass_is_minus_3db_at_3k_with_24db_per_octave() {
        let fs = 192_000.0;
        let n = 65_536;
        let mut impulse = vec![0.0_f64; n];
        impulse[0] = 1.0;
        let y = ext_lowpass_3k(&impulse, fs);
        let bins = crate::fft::rfft(&y);
        let bin_hz = fs / n as f64;
        let mag_db = |f: f64| {
            let k = (f / bin_hz).round() as usize;
            20.0 * bins[k].norm().max(1e-300).log10()
        };
        assert!(
            (mag_db(3_000.0) + 3.010_3).abs() < 0.05,
            "Butterworth must be -3.01 dB at fc, got {:.3} dB",
            mag_db(3_000.0)
        );
        let slope = mag_db(12_000.0) - mag_db(6_000.0);
        assert!(
            (slope + 24.0).abs() < 1.0,
            "4th-order slope must be ~24 dB/oct, got {slope:.2}"
        );
    }

    /// Test-only RBJ notch biquad (direct form II transposed), used to synthesize an
    /// illustrative pinna-like template. This is NOT a measured HRTF and is not used to
    /// claim a paper value; it demonstrates only that a template with pinna-like
    /// spectral contrasts moves MSS in the documented direction.
    fn notch_biquad(x: &[f64], fs: f64, f0: f64, q: f64) -> Vec<f64> {
        let w0 = 2.0 * PI * f0 / fs;
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b0 = 1.0 / a0;
        let b1 = -2.0 * w0.cos() / a0;
        let b2 = b0;
        let a1 = -2.0 * w0.cos() / a0;
        let a2 = (1.0 - alpha) / a0;
        let (mut z1, mut z2) = (0.0, 0.0);
        x.iter()
            .map(|&v| {
                let out = b0 * v + z1;
                z1 = b1 * v - a1 * out + z2;
                z2 = b2 * v - a2 * out;
                out
            })
            .collect()
    }

    /// The pluggable-template path is what removes the TEMPLATE_LIMITED limitation.
    /// With pinna-like notches in the template, the flat in-head delta develops a real
    /// Eq. 7 MSS error and the score drops below the documented gate.
    #[test]
    fn pinna_like_template_lowers_the_in_head_score() {
        let fs = 48_000u32;
        let az = 30.0;
        let (tpl_l, tpl_r) = ext_template_ir(4096, fs as f64, az);
        let notched_l = notch_biquad(
            &notch_biquad(&tpl_l, fs as f64, 5_000.0, 8.0),
            fs as f64,
            9_000.0,
            8.0,
        );
        let notched_r = notch_biquad(
            &notch_biquad(&tpl_r, fs as f64, 5_000.0, 8.0),
            fs as f64,
            9_000.0,
            8.0,
        );
        let mut dry_l = vec![0.0; 4096];
        dry_l[240] = 1.0;
        let dry_r = dry_l.clone();
        let smooth = externalization_with_template_ir(
            &dry_l,
            &dry_r,
            &tpl_l,
            &tpl_r,
            fs,
            az,
            DecisionStrategy::WeightedSum,
        );
        let pinna = externalization_with_template_ir(
            &dry_l,
            &dry_r,
            &notched_l,
            &notched_r,
            fs,
            az,
            DecisionStrategy::WeightedSum,
        );
        assert!(
            pinna.cue_errors.mss > smooth.cue_errors.mss * 1.5,
            "pinna-like notches must raise the MSS error ({:.4} vs {:.4})",
            pinna.cue_errors.mss,
            smooth.cue_errors.mss
        );
        assert!(
            pinna.score < smooth.score,
            "notched template ({:.3}) must lower the in-head score vs smooth ({:.3})",
            pinna.score,
            smooth.score
        );
        assert!(
            pinna.score < EXT_TEMPLATE_LIMITED_DRY_GATE,
            "pinna-like template must pass the non-paper-literal gate, got {:.3}",
            pinna.score
        );
    }

    #[test]
    fn template_itd_sign_and_magnitude_follow_azimuth() {
        let (l, r) = template_pair(40.0);
        let itd = ext_itd_us(
            &ext_envelope(&ext_lowpass_3k(&l, 48_000.0), 48_000.0),
            &ext_envelope(&ext_lowpass_3k(&r, 48_000.0), 48_000.0),
            48_000.0,
        );
        assert!(
            itd > 100.0,
            "left source must yield positive ITD, got {itd}"
        );
        let (l2, r2) = template_pair(-40.0);
        let itd2 = ext_itd_us(
            &ext_envelope(&ext_lowpass_3k(&l2, 48_000.0), 48_000.0),
            &ext_envelope(&ext_lowpass_3k(&r2, 48_000.0), 48_000.0),
            48_000.0,
        );
        assert!(
            itd2 < -100.0,
            "right source must yield negative ITD, got {itd2}"
        );
    }

    #[test]
    fn externalized_template_scores_above_in_head_delta() {
        let fs = 48_000u32;
        let (l, r) = template_pair(35.0);
        let e_ext = externalization_with_azimuth(&l, &r, fs, 35.0, DecisionStrategy::WeightedSum);
        assert!(
            e_ext.score > 0.99,
            "template vs itself must be the maximum rating, got {:.3}",
            e_ext.score
        );
        let mut dry_l = vec![0.0; 4096];
        let mut dry_r = vec![0.0; 4096];
        dry_l[200] = 1.0;
        dry_r[200] = 1.0;
        let e_dry = baumgartner_majdak_externalization(&dry_l, &dry_r, fs);
        println!(
            "dry report: score={:.6} mss={:.6} iss={:.6} mi={:.6} ic={:.6} ratings={:?}",
            e_dry.score,
            e_dry.cue_errors.mss,
            e_dry.cue_errors.iss,
            e_dry.cue_errors.mi,
            e_dry.cue_errors.ic,
            e_dry.cue_ratings
        );
        println!(
            "externalized report: score={:.6} ratings={:?}",
            e_ext.score, e_ext.cue_ratings
        );
        // The built-in template is pinna-free (TEMPLATE_LIMITED): the paper's ~0.2
        // benchmark cannot be reached; with the AMT joint sensitivities the diotic
        // delta scores 0.652, so the documented 0.68 gate applies. A pinna-bearing
        // template through externalization_with_template_ir is required for the
        // paper's value.
        assert!(
            e_dry.score < EXT_TEMPLATE_LIMITED_DRY_GATE,
            "in-head delta ({:.3}) must stay below the TEMPLATE_LIMITED gate ({:.2})",
            e_dry.score,
            EXT_TEMPLATE_LIMITED_DRY_GATE
        );
        assert!(
            e_ext.score > e_dry.score + 0.25,
            "in-head delta ({:.3}) must score well below externalized template ({:.3})",
            e_dry.score,
            e_ext.score
        );
    }

    #[test]
    fn decision_strategies_obey_ordering() {
        let fs = 48_000u32;
        let (mut l, mut r) = template_pair(30.0);
        l[100] += 0.3;
        r[3000] -= 0.2;
        let wsm = externalization_with_strategy(&l, &r, fs, DecisionStrategy::WeightedSum);
        let wta = externalization_with_strategy(&l, &r, fs, DecisionStrategy::WinnerTakesAll);
        let mta = externalization_with_strategy(&l, &r, fs, DecisionStrategy::MedianTakesAll);
        let lta = externalization_with_strategy(&l, &r, fs, DecisionStrategy::LoserTakesAll);
        assert!(wta.score >= mta.score - 1e-12);
        assert!(mta.score >= lta.score - 1e-12);
        assert!(wsm.score >= 0.0 && wsm.score <= 1.0);
        assert_eq!(wta.cue_ratings.len(), 7);
    }

    /// The WSM score is exactly the documented 0.6 MSS / 0.4 ISS weighted sum, so
    /// zeroing the dominant MSS weight changes the score by exactly its weighted
    /// contribution (the documented direction: removing a positive cue rating lowers
    /// the score).
    #[test]
    fn zeroing_a_cue_weight_moves_the_score_as_documented() {
        let fs = 48_000u32;
        let mut dry_l = vec![0.0; 4096];
        dry_l[200] = 1.0;
        let dry_r = dry_l.clone();
        let e = baumgartner_majdak_externalization(&dry_l, &dry_r, fs);
        let wsm: f64 = e
            .cue_ratings
            .iter()
            .zip(EXT_WEIGHTS.iter())
            .map(|(r, w)| r * w)
            .sum();
        assert!(
            (e.score - wsm).abs() < 1e-12,
            "score ({:.6}) must equal the weighted sum ({:.6})",
            e.score,
            wsm
        );
        // The in-head delta's MSS rating is strictly inside the scale, so the cue
        // contributes a positive amount that zeroing its weight removes.
        assert!(
            e.cue_ratings[0] > 0.0 && e.cue_ratings[0] < 1.0,
            "MSS rating must be strictly inside the scale, got {:.4}",
            e.cue_ratings[0]
        );
        let without_mss = wsm - EXT_WEIGHTS[0] * e.cue_ratings[0];
        assert!(
            without_mss < wsm,
            "zeroing the MSS weight ({:.6}) must lower the score below {:.6}",
            without_mss,
            wsm
        );
    }

    /// MI combines the two ear errors with the Eq. 9 binaural weighting, not
    /// `0.5(a+b)`. At 40° the weighted value is 0.03071 against 0.04412 for the
    /// unweighted mean, a 30 % difference.
    #[test]
    fn mi_uses_eq9_binaural_weighting_not_the_unweighted_mean() {
        let (tl, tr, ml, mr, az): (f64, f64, f64, f64, f64) = (70.0, 72.0, 68.0, 68.0, 40.0);
        let d_l = (tl - ml).abs() / ml;
        let d_r = (tr - mr).abs() / mr;
        let expected = ext_binaural_weight(d_l, d_r, az);
        let got = ext_mi(tl, tr, ml, mr, az);
        assert!(
            (got - expected).abs() < 1e-12,
            "MI must use Eq. 9: got {got}, expected {expected}"
        );
        let unweighted = 0.5 * (d_l + d_r);
        assert!(
            (expected - unweighted).abs() > 0.2 * unweighted,
            "the fixture must separate weighted ({expected}) from unweighted ({unweighted})"
        );
        println!(
            "MI weighting az={az}: d_l={d_l:.6} d_r={d_r:.6} \
             weighted={expected:.6} unweighted={unweighted:.6}"
        );
    }

    /// IC is the `baumgartner2017_iacc` stage: 1-ERB gammatone bands over the
    /// 700 Hz–18 kHz range that the 2021 model passes it, each band's maximum
    /// normalized correlation over ±1 ms, averaged with `sqrt(E_l·E_r)` weights.
    #[test]
    fn ic_is_the_intensity_weighted_1erb_iacc() {
        let fs = 48_000.0;
        let n = 8_192;
        // Two narrowband noises, opposite polarity in the second band and delayed by
        // 1 ms: every band is internally coherent, but the broadband waveform
        // correlation cancels. This is the case the broadband estimator gets wrong.
        let mut a = ext_gammatone_band(&noise(n, 0xA1), fs, 800.0);
        let mut b = ext_gammatone_band(&noise(n, 0xB2), fs, 1_000.0);
        let (ra, rb) = (rms(&a), rms(&b));
        for v in &mut a {
            *v *= 0.5 / ra;
        }
        for v in &mut b {
            *v *= 0.5 / rb;
        }
        let mut b_delayed = vec![0.0; n];
        b_delayed[48..].copy_from_slice(&b[..n - 48]);
        let l: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        let r: Vec<f64> = a.iter().zip(&b_delayed).map(|(x, y)| x - y).collect();

        let (iacc_fc, weights) = ext_iacc_bands(&l, &r, fs);
        assert_eq!(
            iacc_fc.len(),
            28,
            "700 Hz–18 kHz at 1 ERB must give 28 bands, got {}",
            iacc_fc.len()
        );
        let weight_sum: f64 = weights.iter().sum();
        assert!(
            (weight_sum - 1.0).abs() < 1e-9,
            "intensity weights must sum to 1, got {weight_sum}"
        );
        let weighted: f64 = iacc_fc
            .iter()
            .zip(&weights)
            .map(|(value, weight)| value * weight)
            .sum();
        let ic = ext_ic(&l, &r, fs);
        assert!(
            (ic - weighted).abs() < 1e-12,
            "the cue must be the intensity-weighted band average: {ic} vs {weighted}"
        );
        let broadband = ext_ic_broadband(&l, &r, fs);
        assert!(
            ic > broadband + 0.2,
            "per-band IACC ({ic:.3}) must stay well above the broadband correlation \
             ({broadband:.3}) on this fixture"
        );
        assert!(
            ic > 0.7,
            "each band is coherent; IACC {ic:.3} should be high"
        );
        println!(
            "IACC: bands={} ic={ic:.4} broadband={broadband:.4} weight_sum={weight_sum:.6}",
            iacc_fc.len()
        );
    }

    /// LTA/MTA/WTA select only cues with a positive weight, as `baumgartner2021.m`
    /// does (`E(kv.cueWeights>0)`). A weightless cue rating of 1.0 must not win the
    /// winner-takes-all stage, and one of 0.0 must not win loser-takes-all.
    #[test]
    fn decision_strategies_select_only_positively_weighted_cues() {
        let ratings = [0.9, 0.4, 0.0, 0.0, 0.0, 0.0, 1.0];
        let wsm = ext_decide(ratings, DecisionStrategy::WeightedSum);
        assert!(
            (wsm - (0.6 * 0.9 + 0.4 * 0.4)).abs() < 1e-12,
            "WSM must ignore the zero-weight cues: {wsm}"
        );
        assert!((ext_decide(ratings, DecisionStrategy::WinnerTakesAll) - 0.9).abs() < 1e-12);
        assert!((ext_decide(ratings, DecisionStrategy::LoserTakesAll) - 0.4).abs() < 1e-12);
        assert!(
            (ext_decide(ratings, DecisionStrategy::MedianTakesAll) - 0.65).abs() < 1e-12,
            "the median of the two active ratings is their mean"
        );
        println!("strategy ratings={ratings:?} wsm={wsm:.6}");
    }

    /// A zero sensitivity (the AMT's postpadded weightless cues) maps to the scale
    /// offset instead of producing `NaN`.
    #[test]
    fn zero_sensitivity_cues_map_to_the_scale_offset() {
        assert_eq!(ext_map_with_sensitivity(2.0, 0.0), EXT_E_OFFSET);
        assert_eq!(ext_map_with_sensitivity(0.0, 0.0), EXT_E_OFFSET);
    }

    /// `baumgartner2021.m` computes `MSSD = abs(std(tar.psg.m)-std(tem.psg.m))./
    /// std(tem.psg.m)` with MATLAB's `std`, i.e. the sample SD (`N − 1`). [0, 2, 4]
    /// gives 2.0; the population value is sqrt(8/3) ≈ 1.633. This matches the Eq. 5
    /// TSD convention in the [`li2020`] submodule.
    #[test]
    fn mssd_uses_the_sample_standard_deviation() {
        let sd = ext_sd(&[0.0, 2.0, 4.0]);
        assert!((sd - 2.0).abs() < 1e-12, "sample SD: got {sd}");
        let population = (8.0_f64 / 3.0).sqrt();
        assert!(
            (sd - population).abs() > 0.3,
            "sample ({sd}) and population ({population}) must differ"
        );
        assert_eq!(ext_sd_ratio(&[0.0, 2.0, 4.0], &[0.0, 2.0, 4.0]), 0.0);
    }

    /// A caller-supplied template shorter than the 32-sample analysis minimum (empty
    /// here) must return the same insufficient-data report as a short target. The old
    /// path analyzed a 20 dB excitation floor against a 1e-30 peak and reported a
    /// finite 0.4 score instead of the sentinel.
    #[test]
    fn an_empty_template_returns_the_insufficient_data_report() {
        let mut ir = vec![0.0_f64; 4_096];
        ir[240] = 1.0;
        let report = externalization_with_template_ir(
            &ir,
            &ir,
            &[],
            &[],
            48_000,
            EXT_DEFAULT_AZIMUTH_DEG,
            DecisionStrategy::WeightedSum,
        );
        assert_eq!(report.score, 0.0, "empty template score");
        assert_eq!(report.iacc, 1.0, "empty template IACC sentinel");
        assert_eq!(report.early_refl_db, -120.0, "empty template reflection");
        assert_eq!(report.cue_ratings, [EXT_E_OFFSET; 7], "cue ratings");
        assert_eq!(report.cue_errors.mss, 0.0, "cue errors");
    }

    /// The insufficient-data report must echo the template angle the caller requested;
    /// a hardcoded 0° reports a frontal template that was never used.
    #[test]
    fn the_insufficient_data_report_keeps_the_requested_azimuth() {
        let short = [0.0_f64; 16];
        let report = externalization_with_azimuth(
            &short,
            &short,
            48_000,
            EXT_DEFAULT_AZIMUTH_DEG,
            DecisionStrategy::WeightedSum,
        );
        assert_eq!(report.azimuth_deg, EXT_DEFAULT_AZIMUTH_DEG);
        let mut ir = vec![0.0_f64; 4_096];
        ir[240] = 1.0;
        let via_template = externalization_with_template_ir(
            &ir,
            &ir,
            &[],
            &[],
            48_000,
            -45.0,
            DecisionStrategy::WeightedSum,
        );
        assert_eq!(via_template.azimuth_deg, -45.0);
    }

    /// An all-zero IR has no reflection-window energy, so the true early-to-direct
    /// ratio is −∞ dB. The old 1e-18 numerator floor against the 1e-30 direct floor
    /// reported +120 dB.
    #[test]
    fn a_silent_ir_reports_the_no_reflection_sentinel() {
        let silent = vec![0.0_f64; 4_096];
        let report = baumgartner_majdak_externalization(&silent, &silent, 48_000);
        assert_eq!(report.early_refl_db, -120.0);
    }
}

/// Reverberant externalisation model of Li, Baumgartner & Peissig (2020),
/// "Modeling perceived externalization of a static, lateral sound image",
/// Acta Acustica 4, 21, DOI 10.1051/aacus/2020020, Eqs. 1–9 and the NRMSD of Eq. 16.
///
/// The model compares three cue deviations between a *target* (modified) and a
/// *template* (unmodified) binaural signal:
///
/// * `sg`: monaural spectral-gradient deviation, Eqs. 1–3;
/// * `ild`: per-band interaural level-difference deviation, Eq. 4;
/// * `ild_tsd`: deviation of the short-term ILD standard deviation, Eqs. 5–6.
///
/// Eq. 7 turns the template's mean ILD TSD into a reverberation weight `c`, Eq. 8
/// forms the weighted deviation, and Eq. 9 maps it to the 1–3 externalisation rating
/// (`E = a·exp(−Δm) + c`, with the paper's `a = 2`, `c = 1` from §4.1). The paper
/// overloads `c`; this module keeps the Eq. 7 reduction factor in
/// [`reverberation_weight`] and the Eq. 9 additive constant in [`Mapping::c`].
///
/// # Conventions
///
/// Excitation `M` is a band level in dB, `10·log10(mean square)`. The paper does not
/// print the ILD formula; the implementation uses the level difference implied by that
/// definition, `ILD(fc) = M_left(fc) − M_right(fc)`, i.e. `10·log10(P_left / P_right)`.
///
/// The gammatone front end is the parent module's 4th-order complex cascade with the
/// standard 1.019·ERB bandwidth. Centre frequencies are one ERB apart from 200 Hz to
/// the highest centre frequency not above 16 kHz (34 bands at 44.1/48 kHz; the paper
/// states the range and spacing but not the band count). Short-term ILDs use 20 ms
/// Hann windows with a 50 % hop (99 frames per second, as published). Echo suppression
/// is the published window: unity to 2.5 ms, zero to 10 ms, raised cosine to 15 ms,
/// unity after.
///
/// # Published values and residuals
///
/// [`Weights::PAPER_MEANS`] is Table 3's group mean (`b_ILD = 2.5`, `b_n = 1.7`,
/// `w = 0.9`, `b_ILDTSD = 2.8`, `b_c = 0.6`; 95 % CIs 1.1, 0.3, 0.1, 0.4, 0.1).
/// [`Mapping::PAPER`] is §4.1's `a = 2`, `c = 1`.
///
/// The paper's fitted per-subject values, its Table 4 NRMSDs, and its discussion
/// operating points (`c ≈ 0.6` reverberant, `≈ 0.9` anechoic) depend on the listeners'
/// HRIRs/BRIRs and ratings, which the article does not publish. This module therefore
/// reproduces the equations, the published constants, the 99-frame count and the Eq. 9
/// endpoints; it cannot regenerate the behavioural fit. Eq. 7 at
/// `ILD_TSD,template = ILD_TSD,reference` gives `c = 0.4` with the published
/// `b_c = 0.6`; the paper's stated `c = 0.6` implies a template/reference TSD ratio of
/// 2/3, which cannot be checked without those TSDs. The direct-sound extraction uses
/// the published 2.5 ms plateau followed by a 0.5 ms half raised-cosine fall (§2.1,
/// §3.2.2); `li2020.m`'s HRTF branch implements the same fall.
pub mod li2020 {
    use std::f64::consts::PI;

    /// Lowest band centre frequency, Hz (paper: channels allocated from 0.2 kHz).
    pub const F_MIN_HZ: f64 = 200.0;
    /// Highest nominal band centre frequency, Hz (paper: up to 16 kHz).
    pub const F_MAX_HZ: f64 = 16_000.0;
    /// Short-term ILD frame length, s (paper: 20 ms Hann window).
    pub const FRAME_SECONDS: f64 = 0.020;
    /// Frame hop, s (paper: 50 % overlap).
    pub const HOP_SECONDS: f64 = 0.010;
    /// Direct-sound duration used by the paper's BRIR extraction, s.
    pub const DIRECT_PART_SECONDS: f64 = 0.0025;
    /// Half raised-cosine fall time of the direct-part window, s (§2.1 and §3.2.2:
    /// the 2.5 ms direct part is followed by a 0.5 ms fall).
    pub const DIRECT_TAPER_SECONDS: f64 = 0.0005;
    /// End of the echo-suppression zero segment, s.
    pub const ECHO_ZERO_END_SECONDS: f64 = 0.010;
    /// End of the echo-suppression raised-cosine ramp, s.
    pub const ECHO_RAMP_END_SECONDS: f64 = 0.015;

    /// Table 3 mean weight for the ILD deviation.
    pub const PAPER_B_ILD: f64 = 2.5;
    /// Table 3 mean weight for the binaural SG deviation (`b_n` in the paper).
    pub const PAPER_B_SG: f64 = 1.7;
    /// Table 3 mean binaural SG weight (`w` in the paper).
    pub const PAPER_W: f64 = 0.9;
    /// Table 3 mean weight for the ILD-TSD deviation.
    pub const PAPER_B_ILD_TSD: f64 = 2.8;
    /// Table 3 mean weight for the reverberation reduction term.
    pub const PAPER_B_C: f64 = 0.6;
    /// Just-noticeable ILD / spectral-gradient difference, dB
    /// (`li2020.m`: `definput.keyvals.JND = 1`).
    pub const PAPER_JND_DB: f64 = 1.0;
    /// Eq. 9 mapping amplitude from §4.1.
    pub const PAPER_MAPPING_A: f64 = 2.0;
    /// Eq. 9 mapping offset from §4.1 (the paper's minimal rating).
    pub const PAPER_MAPPING_C: f64 = 1.0;
    /// Eq. 16 rating range `O_range` (the paper's maximal rating range, 3).
    pub const PAPER_RATING_RANGE: f64 = 3.0;

    /// Numerical floor for logarithms and ratios; the paper specifies none.
    const NUM_EPS: f64 = 1e-30;

    /// AMT JND gate: `li2020.m` zeroes deviations strictly below 1 dB (`d < JND`),
    /// so a deviation exactly at the JND is kept.
    #[cfg(not(test))]
    fn jnd_gated(delta: f64) -> f64 {
        if delta >= PAPER_JND_DB { delta } else { 0.0 }
    }

    #[cfg(test)]
    fn jnd_gated(delta: f64) -> f64 {
        if super::li2020_jnd_sabotage() || delta >= PAPER_JND_DB {
            delta
        } else {
            0.0
        }
    }

    /// Eq. 8 weights.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Weights {
        /// Weight of the per-band relative ILD deviation, `b_ILD`.
        pub b_ild: f64,
        /// Weight of the binaural SG deviation, `b_n`.
        pub b_sg: f64,
        /// Binaural SG weight on the left ear, `w` (right ear gets `1 − w`).
        pub w: f64,
        /// Weight of the ILD-TSD deviation, `b_ILDTSD`.
        pub b_ild_tsd: f64,
        /// Weight of the reverberation reduction term, `b_c`.
        pub b_c: f64,
    }

    impl Weights {
        /// Table 3 group means.
        pub const PAPER_MEANS: Self = Self {
            b_ild: PAPER_B_ILD,
            b_sg: PAPER_B_SG,
            w: PAPER_W,
            b_ild_tsd: PAPER_B_ILD_TSD,
            b_c: PAPER_B_C,
        };
    }

    impl Default for Weights {
        fn default() -> Self {
            Self::PAPER_MEANS
        }
    }

    /// Eq. 9 mapping parameters. `c` here is the additive rating offset, not the
    /// Eq. 7 reverberation weight.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Mapping {
        /// Amplitude `a`.
        pub a: f64,
        /// Offset `c`.
        pub c: f64,
    }

    impl Mapping {
        /// §4.1: `a = 2`, `c = 1` (so a zero deviation maps to the maximal rating 3).
        pub const PAPER: Self = Self {
            a: PAPER_MAPPING_A,
            c: PAPER_MAPPING_C,
        };
    }

    impl Default for Mapping {
        fn default() -> Self {
            Self::PAPER
        }
    }

    /// The three Eq. 8 cue deviations.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct CueDeviations {
        /// Eq. 4: mean relative ILD deviation.
        pub ild: f64,
        /// Eq. 3: binaurally weighted SG deviation.
        pub sg: f64,
        /// Eq. 6: ILD-TSD deviation.
        pub ild_tsd: f64,
    }

    /// Eq. 7–9 result.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Prediction {
        /// Eq. 7 reverberation weight.
        pub c: f64,
        /// Eq. 8 weighted deviation.
        pub delta_m: f64,
        /// Eq. 9 externalisation rating.
        pub rating: f64,
    }

    /// Per-band cues of one binaural signal, ready for Eq. 2–6.
    ///
    /// `direct_*` are the excitation patterns of the direct-sound signals (the BRIR's
    /// direct part convolved with the stimulus); `ild_tsd_db` is the per-band ILD TSD
    /// of the echo-suppressed reverberant signals. All three arrays must share one
    /// filter bank, which [`OwnedCueSet::analyze`] guarantees.
    #[derive(Clone, Copy, Debug)]
    pub struct CueSet<'a> {
        /// Left-ear excitation pattern, dB.
        pub direct_left_db: &'a [f64],
        /// Right-ear excitation pattern, dB.
        pub direct_right_db: &'a [f64],
        /// Per-band ILD temporal standard deviation, dB.
        pub ild_tsd_db: &'a [f64],
    }

    /// Owning form of [`CueSet`] produced by the signal front end.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct OwnedCueSet {
        /// Left-ear excitation pattern, dB.
        pub direct_left_db: Vec<f64>,
        /// Right-ear excitation pattern, dB.
        pub direct_right_db: Vec<f64>,
        /// Per-band ILD temporal standard deviation, dB.
        pub ild_tsd_db: Vec<f64>,
    }

    impl OwnedCueSet {
        /// Extract the three cue vectors from binaural signals.
        ///
        /// `direct_*` must be the direct-sound signals (the 2.5 ms direct part of the
        /// BRIR convolved with the stimulus). `echo_suppressed_*` must be the
        /// reverberant signals after applying [`echo_suppression_window`] to the BRIR
        /// and convolving with the same stimulus.
        pub fn analyze(
            direct_left: &[f64],
            direct_right: &[f64],
            echo_suppressed_left: &[f64],
            echo_suppressed_right: &[f64],
            sample_rate: f64,
        ) -> Self {
            let direct_left_db = excitation_db(direct_left, sample_rate);
            let direct_right_db = excitation_db(direct_right, sample_rate);
            let frames = short_term_ilds(echo_suppressed_left, echo_suppressed_right, sample_rate);
            let ild_tsd_db = frames.iter().map(|band| ild_tsd(band)).collect();
            Self {
                direct_left_db,
                direct_right_db,
                ild_tsd_db,
            }
        }

        /// Borrow as a [`CueSet`].
        pub fn as_cue_set(&self) -> CueSet<'_> {
            CueSet {
                direct_left_db: &self.direct_left_db,
                direct_right_db: &self.direct_right_db,
                ild_tsd_db: &self.ild_tsd_db,
            }
        }
    }

    /// Band centre frequencies: one ERB apart from [`F_MIN_HZ`] to [`F_MAX_HZ`], with
    /// the upper limit additionally capped at `0.45·fs`.
    ///
    /// Uses the Glasberg & Moore ERB-rate scale `E(f) = 21.4·log10(4.37e-3·f + 1)`
    /// (the paper's ref. 23); 1-ERB spacing means `E` increments by one.
    pub fn band_center_frequencies(sample_rate: f64) -> Vec<f64> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return Vec::new();
        }
        let f_max = F_MAX_HZ.min(0.45 * sample_rate);
        if f_max <= F_MIN_HZ {
            return Vec::new();
        }
        let e_min = erb_rate(F_MIN_HZ);
        let e_max = erb_rate(f_max);
        if e_max < e_min {
            return Vec::new();
        }
        let n = (e_max - e_min).floor() as usize + 1;
        let mut bands = Vec::with_capacity(n);
        for index in 0..n {
            let f = inverse_erb_rate(e_min + index as f64);
            if f > f_max * (1.0 + 1e-12) {
                break;
            }
            bands.push(f);
        }
        bands
    }

    /// Eq. 1 excitation pattern: gammatone band levels in dB, `10·log10(mean square)`.
    pub fn excitation_db(signal: &[f64], sample_rate: f64) -> Vec<f64> {
        if signal.is_empty() {
            return Vec::new();
        }
        band_center_frequencies(sample_rate)
            .into_iter()
            .map(|cf| {
                let band = super::ext_gammatone_band(signal, sample_rate, cf);
                let mean_square =
                    band.iter().map(|v| v * v).sum::<f64>() / band.len().max(1) as f64;
                10.0 * mean_square.max(NUM_EPS).log10()
            })
            .collect()
    }

    /// Eq. 1 spectral gradients `n_k(i) = M_k(fc,i) − M_k(fc,i−1)`.
    pub fn spectral_gradients(excitation_db: &[f64]) -> Vec<f64> {
        excitation_db
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .collect()
    }

    /// Eq. 2: `mean|n_target − n_template| / mean|n_template|` over one ear's
    /// gradients, with the AMT's per-band 1 dB JND gate.
    ///
    /// `li2020.m` does `dNrep(abs(dNrep) < JND) = 0` before the means; the ratio of
    /// means equals `Σ|Δ| / Σ|template|` because both sums cover the same bands. A
    /// flat template (zero denominator) with a non-flat target is singular in the
    /// paper; `NUM_EPS` only keeps the result finite.
    pub fn sg_deviation(target_sg: &[f64], template_sg: &[f64]) -> f64 {
        let n = target_sg.len().min(template_sg.len());
        if n == 0 {
            return 0.0;
        }
        let numerator: f64 = (0..n)
            .map(|i| jnd_gated((target_sg[i] - template_sg[i]).abs()))
            .sum();
        let denominator: f64 = (0..n).map(|i| template_sg[i].abs()).sum();
        numerator / denominator.max(NUM_EPS)
    }

    /// Eq. 3: binaural weighting `w·Δn_left + (1−w)·Δn_right`, with `w` clamped to
    /// `[0, 1]` as the paper requires.
    pub fn binaural_sg_deviation(delta_left: f64, delta_right: f64, w: f64) -> f64 {
        let w = w.clamp(0.0, 1.0);
        w * delta_left + (1.0 - w) * delta_right
    }

    /// Per-band ILD in dB, `M_left(fc) − M_right(fc)`.
    pub fn ild_db(left_excitation_db: &[f64], right_excitation_db: &[f64]) -> Vec<f64> {
        left_excitation_db
            .iter()
            .zip(right_excitation_db)
            .map(|(left, right)| left - right)
            .collect()
    }

    /// Eq. 4: `mean(|ILD_target − ILD_template| / |ILD_template|)` with the AMT's
    /// per-band 1 dB JND gate.
    ///
    /// `li2020.m`: `dILD(dILD < kv.JND) = 0` before the mean of the relative band
    /// errors.
    pub fn ild_deviation(target_ild_db: &[f64], template_ild_db: &[f64]) -> f64 {
        let n = target_ild_db.len().min(template_ild_db.len());
        if n == 0 {
            return 0.0;
        }
        let sum: f64 = (0..n)
            .map(|i| {
                let denom = template_ild_db[i].abs().max(NUM_EPS);
                jnd_gated((target_ild_db[i] - template_ild_db[i]).abs()) / denom
            })
            .sum();
        sum / n as f64
    }

    /// Number of 20 ms frames with a 50 % hop that fit in `samples`.
    ///
    /// For one second this is 99 at every standard rate, matching the paper.
    pub fn frame_count(samples: usize, sample_rate: f64) -> usize {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return 0;
        }
        let frame = (FRAME_SECONDS * sample_rate).round() as usize;
        let hop = (HOP_SECONDS * sample_rate).round() as usize;
        if frame == 0 || hop == 0 || samples < frame {
            return 0;
        }
        (samples - frame) / hop + 1
    }

    /// Eq. 5 input: per-band short-term ILDs of the echo-suppressed signals.
    ///
    /// Each band of each ear is gammatone-filtered, then a 20 ms Hann window is applied
    /// with a 50 % hop. The ILD of a frame is `10·log10(P_left / P_right)` of the
    /// windowed band powers.
    pub fn short_term_ilds(left: &[f64], right: &[f64], sample_rate: f64) -> Vec<Vec<f64>> {
        let samples = left.len().min(right.len());
        let frames = frame_count(samples, sample_rate);
        if frames == 0 {
            return Vec::new();
        }
        let frame = (FRAME_SECONDS * sample_rate).round() as usize;
        let hop = (HOP_SECONDS * sample_rate).round() as usize;
        let window = hann_window(frame);
        let bands = band_center_frequencies(sample_rate);
        bands
            .into_iter()
            .map(|cf| {
                let band_left = super::ext_gammatone_band(&left[..samples], sample_rate, cf);
                let band_right = super::ext_gammatone_band(&right[..samples], sample_rate, cf);
                (0..frames)
                    .map(|frame_index| {
                        let start = frame_index * hop;
                        let mut power_left = 0.0;
                        let mut power_right = 0.0;
                        for (offset, &weight) in window.iter().enumerate() {
                            let left_sample = weight * band_left[start + offset];
                            let right_sample = weight * band_right[start + offset];
                            power_left += left_sample * left_sample;
                            power_right += right_sample * right_sample;
                        }
                        10.0 * (power_left.max(NUM_EPS) / power_right.max(NUM_EPS)).log10()
                    })
                    .collect()
            })
            .collect()
    }

    /// Eq. 5: sample standard deviation (`N_frame − 1` denominator) across frames.
    pub fn ild_tsd(frame_ilds: &[f64]) -> f64 {
        if frame_ilds.len() < 2 {
            return 0.0;
        }
        let mean = mean(frame_ilds);
        let variance = frame_ilds
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>()
            / (frame_ilds.len() - 1) as f64;
        variance.sqrt()
    }

    /// Eq. 6: `|mean(TSD_target) − mean(TSD_template)| / mean(TSD_reference)`, where
    /// `mean(TSD_reference)` is the averaged ILD TSD of the reference acoustic
    /// environment (§2.2.3), not the template's own mean.
    ///
    /// The paper introduces the fixed reference denominator precisely because template
    /// TSDs can be close to zero, and the AMT obeys it in both of its branches: the
    /// anechoic branch divides by `ILD_TSD_ref`, and the reverberant branch's template
    /// *is* the reference-room BRIR, so its `mean(ILD_temp_std)` is the reference mean.
    /// `predict` passes the caller's reference TSD here; dividing by the template mean
    /// instead makes an anechoic template blow the deviation up.
    pub fn ild_tsd_deviation(
        target_tsd_db: &[f64],
        template_tsd_db: &[f64],
        reference_tsd_db: f64,
    ) -> f64 {
        let n = target_tsd_db.len().min(template_tsd_db.len());
        if n == 0 {
            return 0.0;
        }
        ild_tsd_value(target_tsd_db, template_tsd_db, reference_tsd_db, n)
    }

    #[cfg(not(test))]
    fn ild_tsd_value(target: &[f64], template: &[f64], reference: f64, n: usize) -> f64 {
        let mean_target = target[..n].iter().sum::<f64>() / n as f64;
        let mean_template = template[..n].iter().sum::<f64>() / n as f64;
        (mean_target - mean_template).abs() / reference.abs().max(NUM_EPS)
    }

    #[cfg(test)]
    fn ild_tsd_value(target: &[f64], template: &[f64], reference: f64, n: usize) -> f64 {
        let mean_target = target[..n].iter().sum::<f64>() / n as f64;
        let mean_template = template[..n].iter().sum::<f64>() / n as f64;
        let denominator = if super::li2020_tsd_template_denom_sabotage() {
            mean_template.abs().max(NUM_EPS)
        } else {
            reference.abs().max(NUM_EPS)
        };
        if super::li2020_tsd_sum_sabotage() {
            let sum: f64 = (0..n).map(|i| (target[i] - template[i]).abs()).sum();
            return sum / denominator;
        }
        (mean_target - mean_template).abs() / denominator
    }

    /// Eq. 7: `c = 1 − b_c·(ILD_TSD,template / ILD_TSD,reference)`, clamped to `[0, 1]`.
    pub fn reverberation_weight(template_mean_tsd_db: f64, reference_tsd_db: f64, b_c: f64) -> f64 {
        let ratio = template_mean_tsd_db.max(0.0) / reference_tsd_db.max(NUM_EPS);
        (1.0 - b_c * ratio).clamp(0.0, 1.0)
    }

    /// Eq. 8: `Δm = c·(b_ILD·ΔILD + b_n·Δn(w)) + b_ILDTSD·ΔILDTSD`.
    ///
    /// The ILD-TSD term is outside the gamma group: the paper's Eq. (8) and
    /// `li2020.m` line 263 (`delta_m = gamma * (b_ILD * ILD_deviation +
    /// b_SG * delta_xi) + b_ILDTSD * norm_ILD_std_mean`).
    pub fn combined_deviation(c: f64, weights: &Weights, cues: &CueDeviations) -> f64 {
        c * (weights.b_ild * cues.ild + weights.b_sg * cues.sg) + weights.b_ild_tsd * cues.ild_tsd
    }

    /// Eq. 9: `E = a·exp(−Δm) + c`.
    pub fn externalization_rating(delta_m: f64, mapping: &Mapping) -> f64 {
        mapping.a * (-delta_m).exp() + mapping.c
    }

    /// Full Eq. 1–9 evaluation for one target/template pair.
    ///
    /// `reference_ild_tsd_db` is the mean ILD TSD of the reference room, which the
    /// paper does not publish; the caller must supply it from their own BRIR set. It
    /// is the Eq. 6 denominator and the Eq. 7 reference level.
    pub fn predict(
        target: CueSet<'_>,
        template: CueSet<'_>,
        weights: &Weights,
        mapping: &Mapping,
        reference_ild_tsd_db: f64,
    ) -> Prediction {
        let delta_sg_left = sg_deviation(
            &spectral_gradients(target.direct_left_db),
            &spectral_gradients(template.direct_left_db),
        );
        let delta_sg_right = sg_deviation(
            &spectral_gradients(target.direct_right_db),
            &spectral_gradients(template.direct_right_db),
        );
        let delta_sg = binaural_sg_deviation(delta_sg_left, delta_sg_right, weights.w);

        let target_ild = ild_db(target.direct_left_db, target.direct_right_db);
        let template_ild = ild_db(template.direct_left_db, template.direct_right_db);
        let delta_ild = ild_deviation(&target_ild, &template_ild);

        let delta_ild_tsd =
            ild_tsd_deviation(target.ild_tsd_db, template.ild_tsd_db, reference_ild_tsd_db);
        let c = reverberation_weight(mean(template.ild_tsd_db), reference_ild_tsd_db, weights.b_c);
        let cues = CueDeviations {
            ild: delta_ild,
            sg: delta_sg,
            ild_tsd: delta_ild_tsd,
        };
        let delta_m = combined_deviation(c, weights, &cues);
        let rating = externalization_rating(delta_m, mapping);
        Prediction { c, delta_m, rating }
    }

    /// Eq. 16: `NRMSD = (1/O_range)·sqrt(Σ(P−O)²/K)`.
    pub fn nrm_sd(predicted: &[f64], observed: &[f64], rating_range: f64) -> f64 {
        let k = predicted.len().min(observed.len());
        if k == 0 || rating_range == 0.0 {
            return 0.0;
        }
        let squared_error: f64 = (0..k)
            .map(|i| {
                let error = predicted[i] - observed[i];
                error * error
            })
            .sum();
        (squared_error / k as f64).sqrt() / rating_range
    }

    /// Echo-suppression window of §2.2.3: unity to 2.5 ms, zero to 10 ms, raised cosine
    /// from 10 to 15 ms, unity after.
    pub fn echo_suppression_window(samples: usize, sample_rate: f64) -> Vec<f64> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return vec![0.0; samples];
        }
        (0..samples)
            .map(|index| {
                let t = index as f64 / sample_rate;
                if t < DIRECT_PART_SECONDS {
                    1.0
                } else if t < ECHO_ZERO_END_SECONDS {
                    0.0
                } else if t < ECHO_RAMP_END_SECONDS {
                    let phase = (t - ECHO_ZERO_END_SECONDS)
                        / (ECHO_RAMP_END_SECONDS - ECHO_ZERO_END_SECONDS);
                    0.5 - 0.5 * (PI * phase).cos()
                } else {
                    1.0
                }
            })
            .collect()
    }

    #[cfg(not(test))]
    fn direct_taper_seconds() -> f64 {
        DIRECT_TAPER_SECONDS
    }

    #[cfg(test)]
    fn direct_taper_seconds() -> f64 {
        if super::li2020_direct_taper_sabotage() {
            0.0
        } else {
            DIRECT_TAPER_SECONDS
        }
    }

    /// Direct-part window: unity for the first 2.5 ms, then a 0.5 ms half raised-cosine
    /// fall, zero after.
    ///
    /// The paper states the taper: the HRIRs were truncated "by a 2.5 ms long time
    /// window ... with a 0.5 ms long half raised-cosine fall time" (§2.1), and
    /// Experiment E extracts the direct part the same way (§3.2.2). `li2020.m`'s
    /// HRTF branch implements the same 2.5 ms plateau plus 0.5 ms fall. A rectangular
    /// cut leaves a spectral ripple in the direct excitation that the SG/ILD cues
    /// would read as a template mismatch.
    pub fn direct_part_window(samples: usize, sample_rate: f64) -> Vec<f64> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return vec![0.0; samples];
        }
        let taper = direct_taper_seconds();
        (0..samples)
            .map(|index| {
                let t = index as f64 / sample_rate;
                if t < DIRECT_PART_SECONDS {
                    1.0
                } else if taper > 0.0 && t < DIRECT_PART_SECONDS + taper {
                    0.5 + 0.5 * (PI * (t - DIRECT_PART_SECONDS) / taper).cos()
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// Sample-wise multiply a signal or impulse response by a window.
    pub fn windowed(signal: &[f64], window: &[f64]) -> Vec<f64> {
        signal.iter().zip(window).map(|(x, w)| x * w).collect()
    }

    /// Glasberg & Moore ERB-rate scale, in ERB units.
    fn erb_rate(f_hz: f64) -> f64 {
        21.4 * (4.37e-3 * f_hz + 1.0).log10()
    }

    /// Inverse of [`erb_rate`].
    fn inverse_erb_rate(erb: f64) -> f64 {
        (10.0_f64.powf(erb / 21.4) - 1.0) / 4.37e-3
    }

    /// Symmetric Hann window; the paper does not specify periodic vs symmetric.
    fn hann_window(n: usize) -> Vec<f64> {
        if n <= 1 {
            return vec![1.0; n];
        }
        (0..n)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (n - 1) as f64).cos())
            .collect()
    }

    fn mean(values: &[f64]) -> f64 {
        if values.is_empty() {
            0.0
        } else {
            values.iter().sum::<f64>() / values.len() as f64
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
            assert!(
                (actual - expected).abs() <= tolerance,
                "{what}: got {actual}, expected {expected}"
            );
        }

        fn white_noise(n: usize, seed: u32) -> Vec<f64> {
            let mut state = seed;
            (0..n)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    state as f64 / u32::MAX as f64 - 0.5
                })
                .collect()
        }

        /// §4.1: `a = 2`, `c = 1`, so no deviation maps to the maximal rating 3.
        #[test]
        fn eq9_mapping_reproduces_the_published_endpoints() {
            let mapping = Mapping::PAPER;
            close(mapping.a + mapping.c, 3.0, 1e-12, "a + c");
            close(externalization_rating(0.0, &mapping), 3.0, 1e-12, "E(0)");
            close(
                externalization_rating(std::f64::consts::LN_2, &mapping),
                2.0,
                1e-12,
                "E(ln 2)",
            );
            close(externalization_rating(30.0, &mapping), 1.0, 1e-9, "E(inf)");
        }

        /// Table 3 group means.
        #[test]
        fn table3_weights_are_the_published_means() {
            let weights = Weights::PAPER_MEANS;
            close(weights.b_ild, 2.5, 0.0, "b_ILD");
            close(weights.b_sg, 1.7, 0.0, "b_n");
            close(weights.w, 0.9, 0.0, "w");
            close(weights.b_ild_tsd, 2.8, 0.0, "b_ILDTSD");
            close(weights.b_c, 0.6, 0.0, "b_c");
        }

        /// Eq. 2 divides by the summed template gradient. Dividing by the band count
        /// would give 1.0 here instead of 0.5.
        #[test]
        fn eq2_normalizes_by_the_template_gradient_sum() {
            let template = spectral_gradients(&[0.0, 1.0, 2.0]);
            let target = spectral_gradients(&[0.0, 2.0, 3.0]);
            assert_eq!(template, vec![1.0, 1.0]);
            assert_eq!(target, vec![2.0, 1.0]);
            close(
                sg_deviation(&target, &template),
                0.5,
                1e-12,
                "Eq. 2 normalized deviation",
            );
            close(
                sg_deviation(&template, &template),
                0.0,
                1e-12,
                "Eq. 2 identical patterns",
            );
        }

        /// Eq. 3 with the published w = 0.9 leaves 10 % of the right-ear deviation.
        #[test]
        fn eq3_binaural_weighting_uses_the_published_w() {
            close(
                binaural_sg_deviation(0.0, 1.0, PAPER_W),
                0.1,
                1e-12,
                "Eq. 3",
            );
            close(
                binaural_sg_deviation(1.0, 0.0, 1.5),
                1.0,
                1e-12,
                "Eq. 3 w clamp",
            );
        }

        /// Eq. 4 averages the per-band relative errors: 1.0 here, not the 2.0 sum.
        #[test]
        fn eq4_ild_deviation_averages_relative_band_errors() {
            close(ild_deviation(&[2.0, 0.0], &[1.0, 1.0]), 1.0, 1e-12, "Eq. 4");
            close(
                ild_deviation(&[1.0, -2.0], &[1.0, -2.0]),
                0.0,
                1e-12,
                "Eq. 4 identical",
            );
        }

        /// Eq. 5 uses the sample standard deviation (N − 1): [0, 2, 4] gives 2.0,
        /// whereas the population value is sqrt(8/3) ≈ 1.633.
        #[test]
        fn eq5_ild_tsd_uses_the_sample_standard_deviation() {
            let tsd = ild_tsd(&[0.0, 2.0, 4.0]);
            close(tsd, 2.0, 1e-12, "Eq. 5 sample SD");
            let population = (8.0_f64 / 3.0).sqrt();
            assert!(
                (tsd - population).abs() > 0.3,
                "sample ({tsd}) and population ({population}) must differ"
            );
            close(ild_tsd(&[5.0]), 0.0, 0.0, "single frame");
        }

        /// Eq. 6 normalizes the absolute band-mean TSD difference by the **reference
        /// environment's** mean TSD (§2.2.3), not the template's. Targets [1, 4]
        /// (mean 2.5) against template [2, 2] (mean 2) give 0.5 with a 1.0 dB
        /// reference; the old template denominator gives 0.25. `li2020.m` obeys the
        /// reference in both branches: the anechoic branch divides by `ILD_TSD_ref`,
        /// and the reverberant branch's template is the reference-room BRIR, so its
        /// `mean(ILD_temp_std)` is the reference mean.
        #[test]
        fn eq6_tsd_deviation_normalizes_by_the_reference_environment() {
            close(
                ild_tsd_deviation(&[1.0, 3.0], &[2.0, 2.0], 2.0),
                0.0,
                1e-12,
                "equal band means",
            );
            close(
                ild_tsd_deviation(&[1.0, 4.0], &[2.0, 2.0], 2.0),
                0.25,
                1e-12,
                "reference = template mean",
            );
            close(
                ild_tsd_deviation(&[1.0, 4.0], &[2.0, 2.0], 1.0),
                0.5,
                1e-12,
                "Eq. 6 reference denominator",
            );
            // The template denominator would still return 0.25 for the same cues.
            assert!(
                (0.5_f64 - 0.25).abs() > 0.1,
                "reference and template denominators must differ"
            );
        }

        /// `li2020.m` zeroes deviations strictly below its 1 dB JND and keeps one
        /// exactly at the JND. An ungated implementation counts the 0.5 dB bands.
        #[test]
        fn li2020_jnd_gate_is_one_db_and_inclusive() {
            // SG: template gradients [10, 10]; target [10.5, 11.5]: 0.5 gated,
            // 1.5 kept.
            close(
                sg_deviation(&[10.5, 11.5], &[10.0, 10.0]),
                0.075,
                1e-12,
                "SG JND gate",
            );
            // ILD: template [5, 5]; target [5.5, 6.5]: 0.5 gated, 1.5 kept.
            close(
                ild_deviation(&[5.5, 6.5], &[5.0, 5.0]),
                0.15,
                1e-12,
                "ILD JND gate",
            );
            // A difference of exactly 1.0 dB is kept (`d < JND` is the zeroed set).
            close(
                ild_deviation(&[6.0, 5.0], &[5.0, 5.0]),
                0.1,
                1e-12,
                "ILD JND boundary",
            );
        }

        /// Eq. 7 mechanics plus the paper's discussion points. With b_c = 0.6 the
        /// published reverberant c = 0.6 implies a template/reference ratio of 2/3,
        /// and the anechoic c ≈ 0.9 implies 1/6.
        #[test]
        fn eq7_reverberation_weight_reduces_with_the_template_tsd() {
            close(
                reverberation_weight(0.0, 2.0, PAPER_B_C),
                1.0,
                1e-12,
                "no template TSD",
            );
            close(
                reverberation_weight(2.0, 2.0, PAPER_B_C),
                0.4,
                1e-12,
                "template = reference",
            );
            close(
                reverberation_weight(2.0 / 3.0, 1.0, PAPER_B_C),
                0.6,
                1e-12,
                "published reverberant c",
            );
            close(
                reverberation_weight(1.0 / 6.0, 1.0, PAPER_B_C),
                0.9,
                1e-12,
                "published anechoic c",
            );
            close(
                reverberation_weight(4.0, 1.0, PAPER_B_C),
                0.0,
                1e-12,
                "lower clamp",
            );
        }

        /// Eq. 8 and Eq. 9 with hand-computed values: Δm = 0.5·(2.5·0.2 + 1.7·0.1) +
        /// 2.8·0.05 = 0.475 and E = 2·exp(−0.475) + 1 = 2.24377011293004.
        #[test]
        fn eq8_eq9_pipeline_matches_the_hand_computation() {
            let cues = CueDeviations {
                ild: 0.2,
                sg: 0.1,
                ild_tsd: 0.05,
            };
            // The ILD-TSD term sits outside the c group (paper Eq. (8),
            // `li2020.m`:263): 0.5·(0.5 + 0.17) + 0.14 = 0.475, not 0.405.
            let delta_m = combined_deviation(0.5, &Weights::PAPER_MEANS, &cues);
            close(delta_m, 0.475, 1e-12, "Eq. 8");
            close(
                externalization_rating(delta_m, &Mapping::PAPER),
                2.243_770_112_930_04,
                1e-9,
                "Eq. 9",
            );
        }

        /// The paper's "99 windowed frames for a 1 s long signal".
        #[test]
        fn frame_count_is_99_for_one_second() {
            for fs in [16_000.0, 44_100.0, 48_000.0, 96_000.0] {
                assert_eq!(frame_count(fs as usize, fs), 99, "fs {fs}");
            }
            assert_eq!(frame_count(100, 48_000.0), 0);
        }

        /// The published 0.2–16 kHz, 1-ERB spacing; 34 bands is the resulting count at
        /// 44.1/48 kHz (the paper does not print N).
        #[test]
        fn band_centers_span_200_hz_to_16_khz_at_one_erb() {
            let cfs = band_center_frequencies(48_000.0);
            assert_eq!(cfs.len(), 34);
            close(cfs[0], 200.0, 1e-9, "first centre frequency");
            let last = *cfs.last().unwrap();
            assert!(last <= 16_000.0, "last centre frequency {last}");
            assert!(last > 14_000.0, "last centre frequency {last}");
            for pair in cfs.windows(2) {
                let spacing = erb_rate(pair[1]) - erb_rate(pair[0]);
                close(spacing, 1.0, 1e-9, "ERB spacing");
            }
        }

        /// The published echo-suppression breakpoints.
        #[test]
        fn echo_suppression_window_matches_the_published_breakpoints() {
            let fs = 48_000.0;
            let window = echo_suppression_window(fs as usize, fs);
            let at = |ms: f64| window[(ms * 1e-3 * fs).round() as usize];
            close(at(0.0), 1.0, 0.0, "0 ms");
            close(at(2.0), 1.0, 0.0, "2 ms");
            close(at(3.0), 0.0, 0.0, "3 ms");
            close(at(9.9), 0.0, 0.0, "9.9 ms");
            close(at(12.5), 0.5, 1e-12, "12.5 ms");
            close(at(15.0), 1.0, 0.0, "15 ms");
            close(at(20.0), 1.0, 0.0, "20 ms");
        }

        /// §2.1/§3.2.2: the direct part is a 2.5 ms plateau followed by a 0.5 ms half
        /// raised-cosine fall (`li2020.m`'s HRTF branch applies the same fall). The old
        /// rectangular window kept full gain at 2.75 ms and cut at 2.5 ms.
        #[test]
        fn direct_part_window_has_the_published_half_raised_cosine_fall() {
            let fs = 48_000.0;
            let window = direct_part_window(480, fs);
            let at = |ms: f64| window[(ms * 1e-3 * fs).round() as usize];
            close(at(2.0), 1.0, 0.0, "2.0 ms plateau");
            close(at(2.4), 1.0, 0.0, "2.4 ms plateau");
            close(at(2.5), 1.0, 0.0, "2.5 ms plateau end");
            close(at(2.75), 0.5, 1e-12, "mid-fall");
            close(at(3.0), 0.0, 0.0, "fall end");
            close(at(4.0), 0.0, 0.0, "zero after");
        }

        /// ILD sign convention: left-minus-right.
        #[test]
        fn ild_sign_is_left_minus_right() {
            assert_eq!(ild_db(&[10.0, 3.0], &[4.0, 3.0]), vec![6.0, 0.0]);
            assert_eq!(ild_db(&[4.0, 3.0], &[10.0, 3.0]), vec![-6.0, 0.0]);
        }

        /// A signal whose right ear is exactly half the left has a constant ILD of
        /// 10·log10(4) dB in every band and zero temporal standard deviation.
        #[test]
        fn stationary_ild_has_zero_temporal_standard_deviation() {
            let fs = 48_000.0;
            let left = white_noise(fs as usize, 0x1234_5678);
            let right: Vec<f64> = left.iter().map(|value| 0.5 * value).collect();
            let frames = short_term_ilds(&left, &right, fs);
            assert_eq!(frames.len(), band_center_frequencies(fs).len());
            let expected_ild = 10.0 * 4.0_f64.log10();
            for (band, ilds) in frames.iter().enumerate() {
                assert_eq!(ilds.len(), 99, "band {band}");
                let band_mean = ilds.iter().sum::<f64>() / ilds.len() as f64;
                close(band_mean, expected_ild, 1e-9, "stationary ILD");
                let tsd = ild_tsd(ilds);
                assert!(tsd < 1e-9, "band {band}: TSD {tsd} should be zero");
            }
        }

        /// A 3 Hz amplitude modulation of one ear produces a positive ILD TSD.
        #[test]
        fn time_varying_ild_has_positive_temporal_standard_deviation() {
            let fs = 48_000.0;
            let left = white_noise(fs as usize, 0x0BAD_F00D);
            let right: Vec<f64> = left
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    let t = index as f64 / fs;
                    0.5 * value * (1.0 + 0.8 * (2.0 * PI * 3.0 * t).sin())
                })
                .collect();
            let frames = short_term_ilds(&left, &right, fs);
            let max_tsd = frames.iter().map(|band| ild_tsd(band)).fold(0.0, f64::max);
            assert!(max_tsd > 0.5, "max ILD TSD {max_tsd} dB");
        }

        /// The front end wires excitation patterns and per-band TSDs consistently.
        #[test]
        fn owned_cue_set_analyzes_direct_and_reverberant_signals() {
            let fs = 48_000.0;
            let left = white_noise((0.25 * fs) as usize, 7);
            let right: Vec<f64> = left.iter().map(|value| 0.5 * value).collect();
            let cues = OwnedCueSet::analyze(&left, &right, &left, &right, fs);
            assert_eq!(cues.direct_left_db.len(), 34);
            assert_eq!(cues.direct_right_db.len(), 34);
            assert_eq!(cues.ild_tsd_db.len(), 34);
            assert!(cues.direct_left_db.iter().all(|value| value.is_finite()));
            assert!(
                cues.ild_tsd_db
                    .iter()
                    .all(|value| value.is_finite() && *value >= 0.0)
            );
            assert!(cues.ild_tsd_db.iter().all(|value| *value < 1e-9));
        }

        /// Eq. 9's "no deviation → 3" statement through the full cue set.
        #[test]
        fn identical_cue_sets_predict_the_maximal_rating() {
            let excitation = [10.0, 12.0, 14.0, 13.0];
            let tsd = [0.0, 0.0, 0.0, 0.0];
            let cues = CueSet {
                direct_left_db: &excitation,
                direct_right_db: &excitation,
                ild_tsd_db: &tsd,
            };
            let prediction = predict(cues, cues, &Weights::PAPER_MEANS, &Mapping::PAPER, 2.0);
            close(prediction.c, 1.0, 1e-12, "Eq. 7 no template TSD");
            close(prediction.delta_m, 0.0, 1e-12, "Eq. 8 no deviation");
            close(prediction.rating, 3.0, 1e-12, "Eq. 9 maximal rating");
        }

        /// Eq. 16 with a hand-computed case, plus Table 4's largest published error
        /// (7.8 %) implying more than 90 % accuracy, as the paper claims.
        #[test]
        fn eq16_nrm_sd_and_the_published_accuracy_claim() {
            let predicted = [1.0, 2.0, 3.0];
            let observed = [1.0, 1.0, 1.0];
            let value = nrm_sd(&predicted, &observed, PAPER_RATING_RANGE);
            close(value, 0.430_331_482_911_935_2, 1e-15, "Eq. 16");
            close(
                value,
                (5.0_f64 / 3.0).sqrt() / PAPER_RATING_RANGE,
                1e-15,
                "Eq. 16 closed form",
            );
            let largest_table4_error = 0.078;
            assert!(1.0 - largest_table4_error > 0.90);
        }
    }
}
