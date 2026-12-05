//! ITU-R BS.1770-5 / EBU R128 loudness, EBU Tech 3342 Loudness Range (LRA),
//! AES TD1008 Peak-to-Loudness Ratio (PLR), and EBU Tech 3205-E stereo phase
//! correlation metering.
//!
//! ## Literature & Standards
//!
//! * **ITU-R BS.1770-5 (2023)**: K-weighting pre-filter (Tables 1 & 2), 400 ms
//!   gating blocks with 75 % overlap (100 ms hop), `-70 LKFS` absolute gate and
//!   `-10 LU` relative gate.
//! * **Brecht De Man (AES 145th Convention, 2018)**, *"Evaluation of
//!   Implementations of the EBU R128 Loudness Measurement"*: exact continuous-time
//!   prototype parameters for bilinear-transformed K-weighting at arbitrary sample
//!   rates (reproduces ITU-R BS.1770-5 Tables 1 & 2 at 48 kHz to `< 1e-15` and
//!   keeps 44.1 / 88.2 / 96 / 192 kHz well within EBU Tech 3341's `±0.1 LU` tolerance).
//! * **EBU Tech 3342**: Loudness Range (`LRA`) from 3 s sliding short-term blocks
//!   (100 ms hop), `-70 LUFS` absolute gate, `-20 LU` relative gate, `P95 - P10`.
//! * **AES TD1008**: Peak-to-Loudness Ratio (`PLR = true_peak_dbtp - integrated_lufs`).
//! * **EBU Tech 3205-E**: Normalized L/R cross-correlation `rho in [-1, +1]`.
//!
//! Pure deterministic `f64` with zero external crates and zero FMA, matching
//! the workspace's strict IEEE-754 arithmetic contract.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

/// `true` only for an explicit `1`/`true`. `0`, empty or any other value keeps the
/// shipped path, so an all-zero sabotage matrix cannot perturb a measurement.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// One `ABRAS_SABOTAGE_*` leg: a cached read under `cfg(test)` and a stub that
/// returns `false` in every production build, so a stray environment variable can
/// never change a delivered meter reading.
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
    /// `ABRAS_SABOTAGE_LOUDNESS_COEFFS=1`: zero the stage-1 shelf gain, so
    /// `k_weighting_at_48k_matches_bs1770_tables_to_machine_precision` and
    /// `k_weighting_shape_is_rate_invariant` red.
    loudness_coeffs_sabotage,
    "ABRAS_SABOTAGE_LOUDNESS_COEFFS"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_LOUDNESS_ABS_GATE=1`: make the 400 ms absolute gate
    /// inclusive, so `short_term_gate_is_inclusive_at_minus_70_lufs` reds.
    loudness_abs_gate_sabotage,
    "ABRAS_SABOTAGE_LOUDNESS_ABS_GATE"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_LOUDNESS_NO_REL_GATE=1`: drop the integrated -10 LU
    /// relative gate, so `relative_gate_excludes_quiet_passages` reds.
    loudness_no_rel_gate_sabotage,
    "ABRAS_SABOTAGE_LOUDNESS_NO_REL_GATE"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_LOUDNESS_LRA_GATE=1`: drop the LRA -20 LU relative gate,
    /// so `lra_gate_excludes_blocks_20_lu_below_the_mean` reds.
    loudness_lra_gate_sabotage,
    "ABRAS_SABOTAGE_LOUDNESS_LRA_GATE"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_LOUDNESS_LRA_RANK_FLOOR=1`: truncate the EBU 3342
    /// percentile ranks instead of rounding, so
    /// `lra_percentiles_use_rounded_ranks_like_ebu_3342` reds.
    loudness_lra_rank_floor_sabotage,
    "ABRAS_SABOTAGE_LOUDNESS_LRA_RANK_FLOOR"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_LOUDNESS_NONFINITE=1`: feed non-finite samples into the
    /// K-weighting state, so
    /// `non_finite_samples_do_not_blind_the_loudness_or_correlation_meter` reds.
    loudness_nonfinite_sabotage,
    "ABRAS_SABOTAGE_LOUDNESS_NONFINITE"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_LOUDNESS_CORR_SIGN=1`: flip the phase-correlation sign,
    /// so `chunk_size_invariance_and_phase_correlation` reds.
    loudness_corr_sign_sabotage,
    "ABRAS_SABOTAGE_LOUDNESS_CORR_SIGN"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_LOUDNESS_IGNORE_CEILING=1`: skip the true-peak check in
    /// `DeliveryTarget::evaluate`, so
    /// `delivery_target_compliance_grades_ceiling_and_loudness` reds.
    loudness_ignore_ceiling_sabotage,
    "ABRAS_SABOTAGE_LOUDNESS_IGNORE_CEILING"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_BED_GATE=1`: drop the BS.1770-5 Annex 3 surround weight
    /// (`1.41 -> 1.00`) in [`BedLoudnessMeter`], so
    /// `bed_surround_weight_is_1_41_and_rear_is_unity` reds.
    bed_surround_weight_sabotage,
    "ABRAS_SABOTAGE_BED_GATE"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_BED_INCLUDE_LFE=1`: give LFE channels weight `1.00`
    /// instead of excluding them, so `bed_lfe_is_excluded_from_loudness` reds
    /// (a hot LFE changes the report and an LFE-only bed forms gated blocks).
    bed_include_lfe_sabotage,
    "ABRAS_SABOTAGE_BED_INCLUDE_LFE"
);
sabotage_leg!(
    /// `ABRAS_SABOTAGE_LOUDNESS_HOP_REF=1`: drop the right-channel term in
    /// [`k_weighted_hop_powers`], so `exported_hop_powers_match_the_meter` reds.
    loudness_hop_ref_sabotage,
    "ABRAS_SABOTAGE_LOUDNESS_HOP_REF"
);

/// `ABRAS_SABOTAGE_MASTERING_LOUDNESS=1`: detune the GPU plan's stage-1 shelf
/// gain by 0.1 %, so the dispatched meter's hop powers (and every gated figure
/// built from them) leave the CPU reference. Gated on `cuda` because nothing
/// else compiles the plan.
#[cfg(all(feature = "cuda", test))]
fn mastering_loudness_gpu_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_MASTERING_LOUDNESS")
                .ok()
                .as_deref(),
        )
    })
}
/// Absolute gating threshold per ITU-R BS.1770-5 and EBU Tech 3342 (LUFS / LKFS).
const ABS_GATE_LUFS: f64 = -70.0;
/// Relative gating offset for Integrated Loudness (ITU-R BS.1770-5).
const REL_GATE_INTEGRATED_LU: f64 = -10.0;
/// Relative gating offset for Loudness Range (EBU Tech 3342).
const REL_GATE_LRA_LU: f64 = -20.0;
/// ITU-R BS.1770-5 calibration offset in dB.
const BS1770_OFFSET_DB: f64 = -0.691;

/// Direct Form II Transposed biquad filter in strict `f64` arithmetic.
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
    const fn new(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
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
}

/// Design the two-stage ITU-R BS.1770-5 K-weighting biquad cascade for any
/// sample rate `rate` using Brecht De Man's (AES 2018) bilinear prototype.
fn design_k_weighting(rate: u32) -> (Biquad, Biquad) {
    let fs = (rate.max(8_000)) as f64;

    // Stage 1: Acoustic head-effect high-shelf (+4.0 dB above ~1682 Hz).
    let db = if loudness_coeffs_sabotage() {
        0.0
    } else {
        3.999_843_853_973_347
    };
    let f0_hs = 1_681.974_450_955_533_f64.min(0.45 * fs);
    let q_hs = 0.707_175_236_955_419_6;
    let k1 = (PI * f0_hs / fs).tan();
    let k1_sq = k1 * k1;
    let vh = 10.0_f64.powf(db / 20.0);
    let vb = vh.powf(0.499_666_774_154_541_6);
    let a0_1 = 1.0 + k1 / q_hs + k1_sq;
    let stage1 = Biquad::new(
        (vh + vb * k1 / q_hs + k1_sq) / a0_1,
        2.0 * (k1_sq - vh) / a0_1,
        (vh - vb * k1 / q_hs + k1_sq) / a0_1,
        2.0 * (k1_sq - 1.0) / a0_1,
        (1.0 - k1 / q_hs + k1_sq) / a0_1,
    );

    // Stage 2: RLB (Revised Low-frequency B-curve) 2nd-order high-pass (~38.1 Hz).
    // Numerator stays unnormalized (1, -2, 1) to match ITU-R BS.1770-5 Table 2
    // exactly at 48 kHz (to < 1e-15), paired with the -0.691 dB offset.
    let f0_hp = 38.135_470_876_024_44_f64.min(0.45 * fs);
    let q_hp = 0.500_327_037_323_877_3;
    let k2 = (PI * f0_hp / fs).tan();
    let k2_sq = k2 * k2;
    let a0_2 = 1.0 + k2 / q_hp + k2_sq;
    let stage2 = Biquad::new(
        1.0,
        -2.0,
        1.0,
        2.0 * (k2_sq - 1.0) / a0_2,
        (1.0 - k2 / q_hp + k2_sq) / a0_2,
    );

    (stage1, stage2)
}

#[inline]
fn power_to_lufs(mean_sq: f64) -> f64 {
    if mean_sq <= 0.0 || !mean_sq.is_finite() {
        f64::NEG_INFINITY
    } else {
        BS1770_OFFSET_DB + 10.0 * mean_sq.log10()
    }
}

/// ITU-R BS.1770-5 K-weighting biquad coefficients for `rate`, stage 1 then
/// stage 2, each `[b0, b1, b2, a1, a2]`.
///
/// This is the exact coefficient set `LoudnessMeter` runs. It is exported (rather
/// than re-derived) for the CUDA backend, which takes primitives across the crate
/// boundary and must not grow a second coefficient path that can drift.
#[must_use]
pub fn k_weighting_coefficients(rate: u32) -> [[f64; 5]; 2] {
    let (s1, s2) = design_k_weighting(rate);
    [
        [s1.b0, s1.b1, s1.b2, s1.a1, s1.a2],
        [s2.b0, s2.b1, s2.b2, s2.a1, s2.a2],
    ]
}

/// Per-hop mean-square powers (100 ms hops, in stream order) of the
/// BS.1770-5 K-weighted stereo signal. A trailing partial hop is not emitted.
///
/// This is the exact accumulation `LoudnessMeter::push` performs before
/// `commit_hop`: one multiply and one add per product, `sum += (kl*kl +
/// kr*kr)`, in sample order. It exists so the CUDA K-weighting kernel can be
/// checked against the same arithmetic; the gating histogram and report
/// formatting are not duplicated here.
#[must_use]
pub fn k_weighted_hop_powers(sample_rate: u32, left: &[f64], right: &[f64]) -> Vec<f64> {
    let (mut s1_l, mut s2_l) = design_k_weighting(sample_rate);
    let (mut s1_r, mut s2_r) = design_k_weighting(sample_rate);
    let hop = ((sample_rate.max(8_000) as f64) * 0.1).round().max(1.0) as usize;
    let n = left.len().min(right.len());
    let mut out = Vec::with_capacity(n / hop);
    let mut energy = 0.0f64;
    let mut count = 0usize;
    for i in 0..n {
        let l = if left[i].is_finite() { left[i] } else { 0.0 };
        let r = if right[i].is_finite() { right[i] } else { 0.0 };
        let kl = s2_l.tick(s1_l.tick(l));
        let kr = s2_r.tick(s1_r.tick(r));
        if loudness_hop_ref_sabotage() {
            // Sabotage leg: the meter's energy is the sum of both channels;
            // dropping one must red the cross-check against `momentary_max`.
            energy += kl * kl;
        } else {
            energy += kl * kl + kr * kr;
        }
        count += 1;
        if count == hop {
            out.push(energy / hop as f64);
            energy = 0.0;
            count = 0;
        }
    }
    out
}

/// Fixed-bin gated-loudness histogram: 0.1 LU resolution over `[-70, +10)` LUFS.
///
/// Each bin keeps the exact power (`z`) sum and block count, so the integrated
/// loudness is exact apart from blocks that land in the single bin straddling
/// the relative gate; LRA percentiles inherit the 0.1 LU bin resolution. This
/// is the bounded model the EBU reference implementations use, and it keeps the
/// meter's memory constant for any program length.
const HIST_MIN_LUFS: f64 = ABS_GATE_LUFS;
const HIST_BIN_LU: f64 = 0.1;
const HIST_BINS: usize = 800; // [-70, +10) LUFS

struct GatedHist {
    counts: Vec<u32>,
    sums: Vec<f64>,
    total_count: u64,
    total_sum: f64,
    /// Inclusive absolute gate: EBU Tech 3342 gates the 3 s short-term population
    /// with `abs_gate_vec = (ShortTermLoudness >= ABS_THRES)`, while BS.1770-5
    /// Eq. (6)/(7) gates the 400 ms integrated population strictly (`lj > Gamma_a`).
    gate_inclusive: bool,
}

impl GatedHist {
    fn new(gate_inclusive: bool) -> Self {
        Self {
            counts: vec![0; HIST_BINS],
            sums: vec![0.0; HIST_BINS],
            total_count: 0,
            total_sum: 0.0,
            gate_inclusive,
        }
    }

    /// Record one gating block, applying the `-70 LUFS` absolute gate.
    fn push(&mut self, z: f64, lu: f64) {
        // The sabotage leg makes the integrated gate inclusive, the way the
        // short-term population already is; production is inclusive only when the
        // population says so.
        let inclusive = loudness_abs_gate_sabotage() || self.gate_inclusive;
        let passes = if inclusive {
            lu >= ABS_GATE_LUFS
        } else {
            lu > ABS_GATE_LUFS
        };
        if passes {
            let bin = (((lu - HIST_MIN_LUFS) / HIST_BIN_LU) as usize).min(HIST_BINS - 1);
            self.counts[bin] += 1;
            self.sums[bin] += z;
            self.total_count += 1;
            self.total_sum += z;
            // SABOTAGE (env-gated): regrow the state one bin per block, so
            // `gated_state_stays_bounded_under_a_long_stream` reds. The call is
            // unconditional; the production stub is `false`.
            if loudness_unbounded_sabotage() {
                self.counts.push(0);
                self.sums.push(0.0);
            }
        }
    }

    fn bin_center_lufs(bin: usize) -> f64 {
        HIST_MIN_LUFS + (bin as f64 + 0.5) * HIST_BIN_LU
    }
}

sabotage_leg!(
    /// `ABRAS_SABOTAGE_LOUDNESS_UNBOUNDED=1`: regrow the gating state per block,
    /// so `gated_state_stays_bounded_under_a_long_stream` reds.
    loudness_unbounded_sabotage,
    "ABRAS_SABOTAGE_LOUDNESS_UNBOUNDED"
);

/// Summary of ITU-R BS.1770-5 / EBU R128 loudness, EBU Tech 3342 LRA,
/// AES TD1008 PLR, and EBU Tech 3205-E phase correlation for one stereo render
/// or one multichannel bed measurement.
///
/// Fields that are undefined on silence or clips shorter than their gating window
/// (`< 400 ms` for Integrated/Momentary, `< 3 s` for Short-Term/LRA) are `None` so
/// JSON serialization stays strictly RFC 8259 compliant and round-trips cleanly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LoudnessReport {
    /// Integrated program loudness (ITU-R BS.1770-5, gated), LUFS.
    pub integrated_lufs: Option<f64>,
    /// Maximum 400 ms momentary loudness (EBU Tech 3341), LUFS.
    pub momentary_max_lufs: Option<f64>,
    /// Maximum 3 s short-term loudness (EBU Tech 3341), LUFS.
    pub short_term_max_lufs: Option<f64>,
    /// Loudness Range (`P95 - P10` over gated 3 s blocks, EBU Tech 3342), LU.
    pub lra_lu: Option<f64>,
    /// Peak-to-Loudness Ratio (`true_peak_dbtp - integrated_lufs`, AES TD1008), dB.
    pub plr_db: Option<f64>,
    /// Overall unweighted stereo phase correlation `rho in [-1.0, +1.0]`.
    /// `+1.0` = identical mono, `0.0` = decorrelated stereo, `-1.0` = inverted polarity.
    pub correlation: f64,
}

impl LoudnessReport {
    /// Compact one-line summary suitable for CLI headlines and GUI history rows.
    #[must_use]
    pub fn short_line(&self) -> Option<String> {
        let i = self.integrated_lufs?;
        let mut s = format!("I {i:+.1} LUFS");
        if let Some(lra) = self.lra_lu {
            s.push_str(&format!(" · LRA {lra:.1} LU"));
        }
        if let Some(plr) = self.plr_db {
            s.push_str(&format!(" · PLR {plr:.1} dB"));
        }
        Some(s)
    }

    /// Detailed loudness & correlation line for full copyable reports.
    #[must_use]
    pub fn detail_line(&self) -> String {
        let fmt_opt = |v: Option<f64>, unit: &str, signed: bool| match v {
            Some(x) if x.is_finite() => {
                if signed {
                    format!("{x:+.2} {unit}")
                } else {
                    format!("{x:.2} {unit}")
                }
            }
            _ => "n/a".to_string(),
        };
        format!(
            "loudness (BS.1770-5): I {}, M max {}, S max {}, LRA {}, PLR {}, corr {:+.2}",
            fmt_opt(self.integrated_lufs, "LUFS", true),
            fmt_opt(self.momentary_max_lufs, "LUFS", true),
            fmt_opt(self.short_term_max_lufs, "LUFS", true),
            fmt_opt(self.lra_lu, "LU", false),
            fmt_opt(self.plr_db, "dB", false),
            self.correlation,
        )
    }
}

/// Standard delivery targets used to grade rendered loudness & true peak.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeliveryTarget {
    /// Streaming platforms (Spotify / YouTube / Apple Music): `-14 LUFS`, `-1.0 dBTP`.
    #[default]
    Streaming,
    /// EBU R128 broadcast delivery: `-23.0 LUFS ± 0.5 LU`, `-1.0 dBTP`.
    BroadcastEbu,
    /// ATSC A/85 broadcast delivery: `-24.0 LUFS ± 2.0 LU`, `-2.0 dBTP`.
    BroadcastAtsc,
    /// Cinema / theatrical nearfield reference: `-24.0 LUFS`, `-1.0 dBTP`.
    Cinema,
}

impl DeliveryTarget {
    pub const ALL: [Self; 4] = [
        Self::Streaming,
        Self::BroadcastEbu,
        Self::BroadcastAtsc,
        Self::Cinema,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Streaming => "Streaming (-14 LUFS / -1 dBTP)",
            Self::BroadcastEbu => "EBU R128 (-23 LUFS / -1 dBTP)",
            Self::BroadcastAtsc => "ATSC A/85 (-24 LUFS / -2 dBTP)",
            Self::Cinema => "Cinema (-24 LUFS / -1 dBTP)",
        }
    }

    pub fn target_lufs(self) -> f64 {
        match self {
            Self::Streaming => -14.0,
            Self::BroadcastEbu => -23.0,
            Self::BroadcastAtsc | Self::Cinema => -24.0,
        }
    }

    pub fn tolerance_lu(self) -> f64 {
        match self {
            Self::Streaming => 2.0,
            Self::BroadcastEbu => 0.5,
            Self::BroadcastAtsc => 2.0,
            Self::Cinema => 3.0,
        }
    }

    pub fn max_true_peak_dbtp(self) -> f64 {
        match self {
            Self::BroadcastAtsc => -2.0,
            Self::Streaming | Self::BroadcastEbu | Self::Cinema => -1.0,
        }
    }

    /// Grade a rendered file against this target.
    ///
    /// `true_peak_dbtp` is a maximum in every target standard (EBU R 128 -1,
    /// ATSC A/85 -2, streaming and cinema -1), so it is graded with no grace
    /// band: a +0.05 dB allowance graded a file at -0.96 dBTP against a -1 dBTP
    /// maximum as `Pass`, which the standard calls over the ceiling. The
    /// meter's own over-read (0.25 dB at X4, 0.10 dB at X8) is larger than any
    /// grace worth adding, so a grace cannot repair measurement uncertainty;
    /// measure with a meter whose documented bound you accept.
    pub fn evaluate(self, true_peak_dbtp: f64, loudness: Option<LoudnessReport>) -> Compliance {
        if !loudness_ignore_ceiling_sabotage() && true_peak_dbtp > self.max_true_peak_dbtp() {
            return Compliance::OverCeiling;
        }
        let Some(l) = loudness.and_then(|r| r.integrated_lufs) else {
            return Compliance::Unmeasured;
        };
        let delta = l - self.target_lufs();
        if delta.abs() <= self.tolerance_lu() {
            Compliance::Pass
        } else if delta > 0.0 {
            Compliance::TooLoud(delta)
        } else {
            Compliance::Quiet(delta)
        }
    }
}

/// Compliance outcome for a [`DeliveryTarget`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Compliance {
    Pass,
    TooLoud(f64),
    Quiet(f64),
    OverCeiling,
    Unmeasured,
}

impl Compliance {
    pub fn badge(self) -> String {
        match self {
            Self::Pass => "PASS".to_string(),
            Self::TooLoud(d) => format!("+{d:.1} LU"),
            Self::Quiet(d) => format!("{d:+.1} LU"),
            Self::OverCeiling => "OVER TP".to_string(),
            Self::Unmeasured => "—".to_string(),
        }
    }
}

/// Bounded gated-block accumulator shared by every BS.1770-5 meter in this
/// module: 100 ms hop integration, the 400 ms momentary and 3 s short-term
/// rings, and the two gating histograms.
///
/// [`LoudnessMeter`] and [`BedLoudnessMeter`] both feed this one type, so the
/// hop, gate and percentile arithmetic is literally the same code for a stereo
/// render and an N-channel bed. Memory stays constant (~19 KB) regardless of
/// program length: gated block loudness lands in a fixed 0.1 LU histogram over
/// `[-70, +10)` LUFS with per-bin exact power sums, the model the EBU reference
/// implementations use. Integrated loudness is exact apart from blocks in the
/// single bin straddling the relative gate, and LRA percentiles carry the
/// standard's 0.1 LU resolution.
struct GatedCore {
    hop_samples: usize,
    sub_energy: f64,
    sub_count: usize,
    ring4: [f64; 4],
    ring4_idx: usize,
    ring30: [f64; 30],
    ring30_idx: usize,
    hops_done: u64,
    gated_400: GatedHist,
    gated_3000: GatedHist,
    momentary_max: f64,
    short_term_max: f64,
}

impl GatedCore {
    fn new(sample_rate: u32) -> Self {
        let hop_samples = ((sample_rate.max(8_000) as f64) * 0.1).round().max(1.0) as usize;
        Self {
            hop_samples,
            sub_energy: 0.0,
            sub_count: 0,
            ring4: [0.0; 4],
            ring4_idx: 0,
            ring30: [0.0; 30],
            ring30_idx: 0,
            hops_done: 0,
            gated_400: GatedHist::new(false),
            gated_3000: GatedHist::new(true),
            momentary_max: f64::NEG_INFINITY,
            short_term_max: f64::NEG_INFINITY,
        }
    }

    /// Add one sample's weighted K-weighted power (`sum_i G_i * k_i^2`) to the
    /// current 100 ms hop, committing the hop when it fills.
    fn push_power(&mut self, power: f64) {
        self.sub_energy += power;
        self.sub_count += 1;
        if self.sub_count == self.hop_samples {
            let mean_sq = self.sub_energy / (self.hop_samples as f64);
            self.sub_energy = 0.0;
            self.sub_count = 0;
            self.commit_hop(mean_sq);
        }
    }

    fn commit_hop(&mut self, mean_sq: f64) {
        self.ring4[self.ring4_idx] = mean_sq;
        self.ring4_idx = (self.ring4_idx + 1) % 4;
        self.ring30[self.ring30_idx] = mean_sq;
        self.ring30_idx = (self.ring30_idx + 1) % 30;
        self.hops_done += 1;

        if self.hops_done >= 4 {
            let mut sum = 0.0;
            for &v in &self.ring4 {
                sum += v;
            }
            let z400 = sum * 0.25;
            let lu = power_to_lufs(z400);
            if lu > self.momentary_max {
                self.momentary_max = lu;
            }
            self.gated_400.push(z400, lu);
        }

        if self.hops_done >= 30 {
            let mut sum = 0.0;
            for &v in &self.ring30 {
                sum += v;
            }
            let z3000 = sum / 30.0;
            let lu = power_to_lufs(z3000);
            if lu > self.short_term_max {
                self.short_term_max = lu;
            }
            self.gated_3000.push(z3000, lu);
        }
    }

    fn integrated(&self) -> Option<f64> {
        if self.gated_400.total_count == 0 {
            return None;
        }
        let mean_abs = self.gated_400.total_sum / (self.gated_400.total_count as f64);
        let rel_thr_lufs = if loudness_no_rel_gate_sabotage() {
            f64::NEG_INFINITY
        } else {
            power_to_lufs(mean_abs) + REL_GATE_INTEGRATED_LU
        };

        let mut sum = 0.0;
        let mut cnt = 0u64;
        for (bin, &c) in self.gated_400.counts.iter().enumerate() {
            if c > 0 && GatedHist::bin_center_lufs(bin) > rel_thr_lufs {
                sum += self.gated_400.sums[bin];
                cnt += u64::from(c);
            }
        }
        if cnt == 0 {
            return None;
        }
        let val = power_to_lufs(sum / (cnt as f64));
        val.is_finite().then_some(val)
    }

    fn lra(&self) -> Option<f64> {
        if self.gated_3000.total_count < 2 {
            return None;
        }
        let mean_abs = self.gated_3000.total_sum / (self.gated_3000.total_count as f64);
        let rel_thr_lufs = if loudness_lra_gate_sabotage() {
            f64::NEG_INFINITY
        } else {
            power_to_lufs(mean_abs) + REL_GATE_LRA_LU
        };

        let mut above = 0u64;
        for (bin, &c) in self.gated_3000.counts.iter().enumerate() {
            // EBU Tech 3342: rel_gate_vec = (stl_absgated_vec >= stl_integrated + REL_THRES).
            if c > 0 && GatedHist::bin_center_lufs(bin) >= rel_thr_lufs {
                above += u64::from(c);
            }
        }
        if above < 2 {
            return Some(0.0);
        }
        // EBU Tech 3342 section 5: stl_perc_low = stl_sorted_vec(round((n-1)*PRC_LOW/100 + 1)),
        // i.e. 0-based rank round((n-1)*p). libebur128 uses `(stl_size-1)*p + 0.5`; truncating
        // to floor() shifts the percentile by one order statistic (LRA 0 instead of 10 LU for
        // six gated blocks [0,0,0,0,0,10]).
        let rank_bias = if loudness_lra_rank_floor_sabotage() {
            0.0
        } else {
            0.5
        };
        let lo_rank = (((above - 1) as f64) * 0.10 + rank_bias) as u64;
        let hi_rank = (((above - 1) as f64) * 0.95 + rank_bias) as u64;

        let mut cum = 0u64;
        let mut lo = None;
        let mut hi = None;
        for (bin, &c) in self.gated_3000.counts.iter().enumerate() {
            if c == 0 {
                continue;
            }
            if GatedHist::bin_center_lufs(bin) >= rel_thr_lufs {
                cum += u64::from(c);
                if lo.is_none() && cum > lo_rank {
                    lo = Some(GatedHist::bin_center_lufs(bin));
                }
                if hi.is_none() && cum > hi_rank {
                    hi = Some(GatedHist::bin_center_lufs(bin));
                }
                if lo.is_some() && hi.is_some() {
                    break;
                }
            }
        }
        match (lo, hi) {
            (Some(lo), Some(hi)) => Some((hi - lo).max(0.0)),
            _ => Some(0.0),
        }
    }
}

/// Render the shared [`LoudnessReport`] from a gated core. Both meters build
/// their report here so the field derivations cannot drift apart.
fn report_from_core(core: &GatedCore, true_peak_dbtp: f64, correlation: f64) -> LoudnessReport {
    let integrated_lufs = core.integrated();
    let momentary_max_lufs = core.momentary_max.is_finite().then_some(core.momentary_max);
    let short_term_max_lufs = core
        .short_term_max
        .is_finite()
        .then_some(core.short_term_max);
    let lra_lu = core.lra();
    let plr_db = match (integrated_lufs, true_peak_dbtp.is_finite()) {
        (Some(i), true) => Some(true_peak_dbtp - i),
        _ => None,
    };
    LoudnessReport {
        integrated_lufs,
        momentary_max_lufs,
        short_term_max_lufs,
        lra_lu,
        plr_db,
        correlation,
    }
}

/// Build the GPU loudness plan: the meter's own hop length and the exact
/// coefficient set it runs ([`k_weighting_coefficients`] is exported for this).
///
/// Test-only: the production dispatch is CPU (the release bench measures 0.02x
/// — the K-weighting kernel is one thread per channel walking the biquad
/// recursion, ~0.33 us/frame against the CPU's 5.7 ns), so only the bit-exact
/// parity test builds this plan.
#[cfg(all(feature = "cuda", test))]
fn loudness_gpu_plan(rate: u32) -> abras_cuda::mastering::LoudnessPlan {
    let mut plan = abras_cuda::mastering::LoudnessPlan {
        hop: ((rate.max(8_000) as f64) * 0.1).round().max(1.0) as usize,
        coeffs: k_weighting_coefficients(rate),
    };
    if mastering_loudness_gpu_sabotage() {
        // Sabotage leg: the same 0.1 % shelf detune the in-crate kernel lever
        // applies, but applied to the plan the dispatch uploads.
        plan.coeffs[0][0] *= 1.0 + 1e-3;
    }
    plan
}

/// Device twin of the K-weighting cascade and the 100 ms hop accumulator.
///
/// Wave-2 (2026-12-05) measured the two formulations that could replace the
/// two-launch dispatch; neither wins on the dispatch path, so the gate stays
/// CPU. (Transcripts and probe sources under
/// `target/agent-logs/mastering-gpu/wave2/`.)
///
/// * A single-launch fusion (K-weighting and hop powers in one kernel) still
///   runs the per-sample recursion on one thread per channel, and the cost is
///   the dependent f64 chain, not the state placement: 240.5 ns/frame with the
///   biquad state in global memory versus 248.6 ns/frame in registers (RTX
///   5070, 480k frames), against 5.7 ns/frame for the CPU meter. The per-push
///   floor alone — launch 1.9 us, input H2D 4.85 us (512 frames) / 9.78 us
///   (4096), powers D2H 6.26 us — exceeds the CPU's whole per-push cost
///   (2.9 us / 23.4 us), so even a zero-cost kernel loses at 512 frames.
/// * A time-parallel scan (4x4 affine block maps, 5 recursions per block) is
///   latency-bound at dispatch granularity: 154 us of block transforms per
///   4096-frame push at K=256 (610 us at K=1024), 48 us for the apply pass, and
///   1.5-1.6 us per block map in the serial composition tail, before the 9.8 us
///   H2D — against 23.4 us of CPU time for the same push. It fits under the CPU
///   only when an entire 4.8M-frame program is one push (1.87 ms transforms +
///   0.46 ms apply + 6.8 ms H2D, about 3x), which is not how the dispatch path
///   calls it.
#[cfg(feature = "cuda")]
struct GpuLoudness {
    rt: std::sync::Arc<abras_cuda::AbrasCudaRuntime>,
    meter: abras_cuda::mastering::CudaLoudness,
}

/// Streaming stereo ITU-R BS.1770-5 / EBU R128 loudness & correlation meter.
///
/// Bounded state: gated block loudness is accumulated into a fixed 0.1 LU
/// histogram over `[-70, +10)` LUFS (800 bins with per-bin exact power
/// sums), so memory is constant (~19 KB) regardless of program length
/// and [`Self::summarize`] allocates nothing. The histogram is the same model
/// the EBU reference implementations use; integrated loudness stays exact
/// except for blocks within one bin of the relative gate, and LRA percentiles
/// carry the standard's 0.1 LU resolution.
pub struct LoudnessMeter {
    s1_l: Biquad,
    s2_l: Biquad,
    s1_r: Biquad,
    s2_r: Biquad,
    core: GatedCore,
    sum_ll: f64,
    sum_rr: f64,
    sum_lr: f64,
    /// Test-only device twin of the K-weighting cascade, forced by the parity
    /// test. The production dispatch always leaves this `None`: the release
    /// bench measures 0.02x (480k/512: 2.7 ms CPU vs 170 ms GPU; 4.8M/4096:
    /// 27 ms vs 1.54 s), because the kernel is one thread per channel walking
    /// the biquad recursion sample by sample. The gating histogram and the
    /// correlation sums stay on the host either way, and a mid-stream device
    /// failure panics rather than continuing on biquads that never saw the
    /// stream.
    #[cfg(feature = "cuda")]
    gpu: Option<GpuLoudness>,
}

impl LoudnessMeter {
    pub fn new(sample_rate: u32) -> Self {
        let (s1, s2) = design_k_weighting(sample_rate);
        Self {
            s1_l: s1,
            s2_l: s2,
            s1_r: s1,
            s2_r: s2,
            core: GatedCore::new(sample_rate),
            sum_ll: 0.0,
            sum_rr: 0.0,
            sum_lr: 0.0,
            // Held out of the live path on measured evidence: the release bench
            // is 0.02x at both shapes (see `bench_loudness_cpu_vs_gpu`). The
            // kernel and its bit-exact parity test remain; the parity test
            // injects the twin directly.
            #[cfg(feature = "cuda")]
            gpu: None,
        }
    }

    /// Feed a stereo block `(left, right)` of identical length.
    ///
    /// If the two channels differ in length, the block is bounded by the shorter one:
    /// only frames both channels carry are metered, and the longer channel's tail is
    /// ignored rather than indexed (a sample is never paired with a fabricated one).
    pub fn push(&mut self, left: &[f64], right: &[f64]) {
        let n = left.len().min(right.len());
        #[cfg(feature = "cuda")]
        if let Some(GpuLoudness { rt, meter }) = self.gpu.as_mut() {
            // The phase-correlation sums are not part of the K-weighting kernel:
            // three multiplies per frame over exactly the samples the CPU meter
            // would sum, with the same non-finite hole.
            for i in 0..n {
                let l = if loudness_nonfinite_sabotage() || left[i].is_finite() {
                    left[i]
                } else {
                    0.0
                };
                let r = if loudness_nonfinite_sabotage() || right[i].is_finite() {
                    right[i]
                } else {
                    0.0
                };
                self.sum_ll += l * l;
                self.sum_rr += r * r;
                self.sum_lr += l * r;
            }
            let powers = match meter.push(rt, &left[..n], &right[..n]) {
                Ok(powers) => powers,
                Err(e) => {
                    crate::cuda_report::record_cpu_fallback("mastering-loudness", e.clone());
                    panic!(
                        "mastering-loudness: GPU K-weighting failed mid-stream ({e}); \
                         refusing to continue on biquads that missed the stream"
                    );
                }
            };
            // Complete-hop mean squares, exactly the value `push_power` would
            // commit when its sub-hop counter reaches the hop length.
            for power in powers {
                self.core.commit_hop(power);
            }
            return;
        }
        for i in 0..n {
            // A NaN or infinity is not audio. Fed to the K-weighting biquads it
            // poisons z1/z2 for the rest of the stream (every later block reads
            // -inf), and added to the correlation sums it blinds the phase
            // meter for good. Silence in the hole is the smallest available
            // loss, exactly as `tp::Detector::push` treats a non-finite sample.
            let l = if loudness_nonfinite_sabotage() || left[i].is_finite() {
                left[i]
            } else {
                0.0
            };
            let r = if loudness_nonfinite_sabotage() || right[i].is_finite() {
                right[i]
            } else {
                0.0
            };
            self.sum_ll += l * l;
            self.sum_rr += r * r;
            self.sum_lr += l * r;

            let kl = self.s2_l.tick(self.s1_l.tick(l));
            let kr = self.s2_r.tick(self.s1_r.tick(r));
            // Stereo BS.1770-5 channel weights: G_L = G_R = 1.0.
            self.core.push_power(kl * kl + kr * kr);
        }
    }

    /// Whether the device twin is installed. Test-only introspection for the
    /// `ABRAS_MASTERING_GPU` switch check: this stage must stay `false` there,
    /// because the production dispatch is gated to CPU.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gpu_active(&self) -> bool {
        self.gpu.is_some()
    }

    /// Finalize all gated metrics and pair PLR with the measured true peak.
    #[must_use]
    pub fn summarize(&self, true_peak_dbtp: f64) -> LoudnessReport {
        let denom = (self.sum_ll * self.sum_rr).sqrt();
        let correlation = if denom > 0.0 && denom.is_finite() {
            (self.sum_lr / denom).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let correlation = if loudness_corr_sign_sabotage() {
            -correlation
        } else {
            correlation
        };
        report_from_core(&self.core, true_peak_dbtp, correlation)
    }
}

/// BS.1770-5 Table 3 / Annex 3 Table 4 surround energy weight (1.41, ~+1.5 dB).
pub const BED_SURROUND_WEIGHT: f64 = 1.41;

/// One loudspeaker position in a bed layout, in degrees.
///
/// Azimuth is positive toward the left (the internal convention of
/// `abras_pan::Layout` and `abras_core::plus::SLOT_AZ_DEG`); elevation is
/// positive above the listener plane. Only the magnitudes enter the BS.1770-5
/// weight, so the sign convention cancels out of every reading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BedChannel {
    /// Short label (`"FL"`, `"SL"`, ...). `"FL"`/`"FR"` also select the pair
    /// [`BedLoudnessMeter::summarize`] reports a phase correlation for.
    pub label: &'static str,
    /// Azimuth in degrees, positive toward the left.
    pub azimuth_deg: f64,
    /// Elevation in degrees, 0 = listener plane.
    pub elevation_deg: f64,
    /// LFE channels carry no weight and are excluded from the loudness sum.
    pub lfe: bool,
}

impl BedChannel {
    /// A non-LFE loudspeaker at `(azimuth_deg, elevation_deg)`.
    #[must_use]
    pub const fn speaker(label: &'static str, azimuth_deg: f64, elevation_deg: f64) -> Self {
        Self {
            label,
            azimuth_deg,
            elevation_deg,
            lfe: false,
        }
    }

    /// The LFE channel, excluded from the sum (BS.1770-5 Table 3 / Annex 3).
    #[must_use]
    pub const fn lfe() -> Self {
        Self {
            label: "LFE",
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            lfe: true,
        }
    }

    /// BS.1770-5 Annex 3 Table 4 position weighting for this channel.
    ///
    /// A loudspeaker below 30 deg elevation whose `|azimuth|` lies in
    /// `60..=120 deg` is the only case weighted above unity (`1.41`,
    /// ~+1.5 dB); every other position — the front three, rear channels beyond
    /// 120 deg, and all height channels — is `1.00`. LFE has no weight
    /// (`None`): it is excluded from the loudness sum.
    #[must_use]
    pub fn weight(&self) -> Option<f64> {
        if self.lfe {
            return None;
        }
        let azimuth = self.azimuth_deg.abs();
        let elevation = self.elevation_deg.abs();
        if elevation < 30.0 && (60.0..=120.0).contains(&azimuth) {
            Some(BED_SURROUND_WEIGHT)
        } else {
            Some(1.0)
        }
    }
}

/// 7.1.4 bed order used by the renderer, with the LFE slot inserted at index 3:
/// `[FL, FR, FC, LFE, BL, BR, SL, SR, TFL, TFR, TBL, TBR]`.
///
/// Positions match `abras_pan::LAYOUT_714` / BS.2051's 7.1.4 array (internal
/// azimuth, `+` = left). Under BS.1770-5 Annex 3 Table 4 the side surrounds
/// (`SL`/`SR`, 100 deg) carry `1.41`, while the rear pair (`BL`/`BR`,
/// 142.5 deg) sits beyond 120 deg and stays at `1.00`, exactly as Table 5
/// weights `M+135`/`M-135`.
pub const BED_714_WITH_LFE: [BedChannel; 12] = [
    BedChannel::speaker("FL", 30.0, 0.0),
    BedChannel::speaker("FR", -30.0, 0.0),
    BedChannel::speaker("FC", 0.0, 0.0),
    BedChannel::lfe(),
    BedChannel::speaker("BL", 142.5, 0.0),
    BedChannel::speaker("BR", -142.5, 0.0),
    BedChannel::speaker("SL", 100.0, 0.0),
    BedChannel::speaker("SR", -100.0, 0.0),
    BedChannel::speaker("TFL", 45.0, 45.0),
    BedChannel::speaker("TFR", -45.0, 45.0),
    BedChannel::speaker("TBL", 135.0, 45.0),
    BedChannel::speaker("TBR", -135.0, 45.0),
];

/// 9.1.6 bed order the planar renderer emits, with the LFE slot at index 3:
/// `[FL, FR, FC, LFE, BL, BR, FLC, FRC, SL, SR, TFL, TFR, TBL, TBR, TFC, TBC]`.
///
/// The order is `upmix_route`'s `Surround916` slot sequence (pipeline test
/// `upmix_bed_refs_put_each_channel_on_its_own_slot` pins FLC/FRC at 6/7,
/// SL/SR at 8/9, TFL/TFR at 10/11, TBL/TBR at 12/13, TFC/TBC at 14/15), not the
/// pan crate's ascending-slot order, so a pipeline interleave block decodes
/// straight into this meter.
///
/// Positions are BS.1770-5 Annex 3 Table 4's nominal placement (`+` = left),
/// not the renderer's WFX slot table: the meter is asked what the standard
/// says a 9.1.6 bed is, so its gains stay defined even where a renderer places
/// a channel elsewhere (that table puts BL at 142.5 deg and SL at 100 deg).
/// Under Table 4 the side surrounds (`SL`/`SR`, 100 deg) carry `1.41`; the
/// front pair, the wide front pair, the rear pair (142.5 deg), and every
/// height channel (45 deg elevation, `|phi| >= 30 deg`) stay at `1.00`.
pub const BED_916_WITH_LFE: [BedChannel; 16] = [
    BedChannel::speaker("FL", 30.0, 0.0),
    BedChannel::speaker("FR", -30.0, 0.0),
    BedChannel::speaker("FC", 0.0, 0.0),
    BedChannel::lfe(),
    BedChannel::speaker("BL", 142.5, 0.0),
    BedChannel::speaker("BR", -142.5, 0.0),
    BedChannel::speaker("FLC", 15.0, 0.0),
    BedChannel::speaker("FRC", -15.0, 0.0),
    BedChannel::speaker("SL", 100.0, 0.0),
    BedChannel::speaker("SR", -100.0, 0.0),
    BedChannel::speaker("TFL", 45.0, 45.0),
    BedChannel::speaker("TFR", -45.0, 45.0),
    BedChannel::speaker("TBL", 135.0, 45.0),
    BedChannel::speaker("TBR", -135.0, 45.0),
    BedChannel::speaker("TFC", 0.0, 45.0),
    BedChannel::speaker("TBC", 180.0, 45.0),
];

/// The two speaker beds the renderer emits, named so a caller can declare the
/// layout of an interleaved block and have a [`BedLoudnessMeter`] verify it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BedLayout {
    /// 7.1.4: the 12 channels of [`BED_714_WITH_LFE`].
    Surround714,
    /// 9.1.6: the 16 channels of [`BED_916_WITH_LFE`].
    Surround916,
}

impl BedLayout {
    /// Interleaved channel count of the layout.
    #[must_use]
    pub const fn channels(self) -> usize {
        match self {
            Self::Surround714 => 12,
            Self::Surround916 => 16,
        }
    }

    /// The layout's channel table, in the renderer's interleave order.
    #[must_use]
    pub const fn channels_table(self) -> &'static [BedChannel] {
        match self {
            Self::Surround714 => &BED_714_WITH_LFE,
            Self::Surround916 => &BED_916_WITH_LFE,
        }
    }
}

/// Typed refusal from [`BedLoudnessMeter`] when an interleaved block does not
/// belong to the meter's layout. The meter consumes nothing when it returns
/// one of these; the block can be re-routed to the right meter untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BedLayoutError {
    /// The block was declared with a different channel count than the meter's
    /// layout (`expected` is the meter's, `declared` the caller's). This is a
    /// feed for a different bed, and it is reported even when the sample count
    /// happens to be divisible by the meter's channel count.
    ChannelCountMismatch { expected: usize, declared: usize },
    /// The block length is not a whole number of `channels`-channel frames; the
    /// trailing `samples % channels` samples would otherwise be silently
    /// dropped.
    PartialFrame { channels: usize, samples: usize },
}

impl std::fmt::Display for BedLayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ChannelCountMismatch { expected, declared } => write!(
                f,
                "bed layout mismatch: meter has {expected} channels, block declared {declared}"
            ),
            Self::PartialFrame { channels, samples } => write!(
                f,
                "bed block of {samples} samples is not a whole number of {channels}-channel frames"
            ),
        }
    }
}

impl std::error::Error for BedLayoutError {}

/// Streaming multichannel ITU-R BS.1770-5 loudness meter for bed QC.
///
/// Input is an interleaved block of `layout.len()`-channel frames. Every
/// non-LFE channel is K-weighted and its mean square scaled by the Annex 3
/// position weight of [`BedChannel::weight`]; LFE channels are excluded. The
/// 100 ms hop, 400 ms momentary and 3 s short-term gating, the `-70 LUFS`
/// absolute gate and the `-10 LU` / `-20 LU` relative gates all run through the
/// same [`GatedCore`] as [`LoudnessMeter`], so a signal carried on one front
/// channel reads bit-identically to the stereo meter fed the same signal.
pub struct BedLoudnessMeter {
    core: GatedCore,
    channels: usize,
    filters: Vec<(Biquad, Biquad)>,
    weights: Vec<f64>,
    fl: Option<usize>,
    fr: Option<usize>,
    sum_ll: f64,
    sum_rr: f64,
    sum_lr: f64,
}

impl BedLoudnessMeter {
    /// Build a meter for `layout` (one entry per interleaved channel).
    ///
    /// # Panics
    ///
    /// Panics if `layout` is empty: a meter with no channels can never consume
    /// a frame.
    #[must_use]
    pub fn new(sample_rate: u32, layout: &[BedChannel]) -> Self {
        assert!(
            !layout.is_empty(),
            "a bed loudness meter needs at least one channel"
        );
        let (s1, s2) = design_k_weighting(sample_rate);
        let weights: Vec<f64> = layout
            .iter()
            .map(|c| match c.weight() {
                // SABOTAGE (env-gated, test builds only): include the LFE in
                // the weighted sum, so the LFE-exclusion test reds.
                None if bed_include_lfe_sabotage() => 1.0,
                None => 0.0,
                // SABOTAGE (env-gated, test builds only): drop the Annex 3
                // surround weight, so the surround-vs-left test reds.
                Some(w) if bed_surround_weight_sabotage() => w.min(1.0),
                Some(w) => w,
            })
            .collect();
        Self {
            core: GatedCore::new(sample_rate),
            channels: layout.len(),
            filters: vec![(s1, s2); layout.len()],
            weights,
            fl: layout.iter().position(|c| !c.lfe && c.label == "FL"),
            fr: layout.iter().position(|c| !c.lfe && c.label == "FR"),
            sum_ll: 0.0,
            sum_rr: 0.0,
            sum_lr: 0.0,
        }
    }

    /// Build a meter for a named [`BedLayout`] (the renderer's channel order).
    #[must_use]
    pub fn for_layout(sample_rate: u32, layout: BedLayout) -> Self {
        Self::new(sample_rate, layout.channels_table())
    }

    /// Number of interleaved channels this meter consumes per frame.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Feed one interleaved block declared as `layout`, refusing — before any
    /// sample reaches the filters — a block that is not a whole number of
    /// frames of a layout matching this meter.
    ///
    /// A 9.1.6 hop fed to a 7.1.4 meter is a [`BedLayoutError::ChannelCountMismatch`]
    /// even when the sample count is divisible by 12, so a block from the wrong
    /// bed can never be silently re-framed. A block whose length is a whole
    /// number of frames but not a multiple of the meter's channel count is a
    /// [`BedLayoutError::PartialFrame`].
    pub fn push_interleaved_for_layout(
        &mut self,
        block: &[f64],
        layout: BedLayout,
    ) -> Result<(), BedLayoutError> {
        if layout.channels() != self.channels {
            return Err(BedLayoutError::ChannelCountMismatch {
                expected: self.channels,
                declared: layout.channels(),
            });
        }
        self.push_interleaved_checked(block)
    }

    /// Feed one interleaved block, refusing a trailing partial frame instead of
    /// dropping it silently. Same arithmetic as [`Self::push_interleaved`] on
    /// every whole frame; on `Err` no sample has been consumed.
    pub fn push_interleaved_checked(&mut self, block: &[f64]) -> Result<(), BedLayoutError> {
        if !block.len().is_multiple_of(self.channels) {
            return Err(BedLayoutError::PartialFrame {
                channels: self.channels,
                samples: block.len(),
            });
        }
        self.push_interleaved(block);
        Ok(())
    }

    /// Feed one interleaved block of `channels()`-channel frames.
    ///
    /// A trailing partial frame is ignored rather than paired with a fabricated
    /// sample, and a non-finite sample is replaced with silence, exactly as
    /// [`LoudnessMeter::push`] treats it per channel.
    pub fn push_interleaved(&mut self, block: &[f64]) {
        let channels = self.channels;
        for frame in block.chunks_exact(channels) {
            let mut power = 0.0;
            let mut fl_sample = 0.0;
            let mut fr_sample = 0.0;
            for (ch, &raw) in frame.iter().enumerate() {
                let x = if loudness_nonfinite_sabotage() || raw.is_finite() {
                    raw
                } else {
                    0.0
                };
                if Some(ch) == self.fl {
                    fl_sample = x;
                } else if Some(ch) == self.fr {
                    fr_sample = x;
                }
                let weight = self.weights[ch];
                if weight == 0.0 {
                    continue;
                }
                let (s1, s2) = &mut self.filters[ch];
                let k = s2.tick(s1.tick(x));
                power += weight * (k * k);
            }
            if self.fl.is_some() && self.fr.is_some() {
                self.sum_ll += fl_sample * fl_sample;
                self.sum_rr += fr_sample * fr_sample;
                self.sum_lr += fl_sample * fr_sample;
            }
            self.core.push_power(power);
        }
    }

    /// Finalize all gated metrics and pair PLR with the measured true peak.
    ///
    /// `correlation` is the unweighted FL/FR phase correlation when the layout
    /// labels both channels `"FL"` and `"FR"` (identical to what
    /// [`LoudnessMeter`] reports for that pair); a layout without both labels
    /// has no stereo pair to correlate and reports `0.0`.
    #[must_use]
    pub fn summarize(&self, true_peak_dbtp: f64) -> LoudnessReport {
        let denom = (self.sum_ll * self.sum_rr).sqrt();
        let correlation = if denom > 0.0 && denom.is_finite() {
            (self.sum_lr / denom).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let correlation = if loudness_corr_sign_sabotage() {
            -correlation
        } else {
            correlation
        };
        report_from_core(&self.core, true_peak_dbtp, correlation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k_weighting_at_48k_matches_bs1770_tables_to_machine_precision() {
        let (s1, s2) = design_k_weighting(48_000);
        // ITU-R BS.1770-5 Table 1 (48 kHz high-shelf)
        let t1 = [
            (s1.b0, 1.535_124_859_586_97),
            (s1.b1, -2.691_696_189_406_38),
            (s1.b2, 1.198_392_810_852_85),
            (s1.a1, -1.690_659_293_182_41),
            (s1.a2, 0.732_480_774_215_85),
        ];
        for (got, want) in t1 {
            assert!((got - want).abs() < 1e-15, "stage1 {got} != {want}");
        }
        // ITU-R BS.1770-5 Table 2 (48 kHz RLB high-pass)
        let t2 = [
            (s2.b0, 1.0),
            (s2.b1, -2.0),
            (s2.b2, 1.0),
            (s2.a1, -1.990_047_454_833_98),
            (s2.a2, 0.990_072_250_366_21),
        ];
        for (got, want) in t2 {
            assert!((got - want).abs() < 1e-15, "stage2 {got} != {want}");
        }
    }

    #[test]
    fn stereo_997hz_calibration_across_sample_rates() {
        // EBU Tech 3341 reference: stereo 997 Hz sine at amplitude 0.1 (-20 dBFS peak)
        // sums two equal channels (mean square = 2 * (0.1^2 / 2) = 0.01 = -20.0 dB),
        // giving -20.00 LUFS across sample rates within ±0.05 LU.
        for &rate in &[44_100u32, 48_000, 88_200, 96_000, 192_000] {
            let n = rate as usize * 4;
            let tone: Vec<f64> = (0..n)
                .map(|i| 0.1 * (2.0 * PI * 997.0 * (i as f64) / (rate as f64)).sin())
                .collect();
            let mut m = LoudnessMeter::new(rate);
            m.push(&tone, &tone);
            let r = m.summarize(-20.0);
            let i = r.integrated_lufs.expect("integrated loudness");
            assert!(
                (i - (-20.0)).abs() < 0.05,
                "rate {rate}: expected -20.00 LUFS, got {i:.4}"
            );
            assert!((r.correlation - 1.0).abs() < 1e-12);
            assert!(r.lra_lu.unwrap() < 0.05);
            assert!((r.plr_db.unwrap() - 0.0).abs() < 0.05);
        }
    }

    #[test]
    fn k_weighting_shape_is_rate_invariant() {
        // BS.1770-5 Tables 1 & 2 fix the filter at 48 kHz; every other rate is
        // a bilinear re-derivation that must keep the analog prototype's shape:
        // +3.34 dB at 10 kHz and -1.83 dB at 100 Hz relative to 997 Hz. The
        // verifier measures the 48 kHz shape at application level; this test
        // holds every rate the module claims (loudness.rs:14) to the same
        // numbers, so a shelf or RLB corner that warps only away from 48 kHz
        // cannot ship green.
        for &rate in &[44_100u32, 48_000, 88_200, 96_000, 192_000] {
            let n = rate as usize * 4;
            let measure = |f: f64| {
                let x: Vec<f64> = (0..n)
                    .map(|i| 0.1 * (2.0 * PI * f * (i as f64) / (rate as f64)).sin())
                    .collect();
                let mut m = LoudnessMeter::new(rate);
                m.push(&x, &x);
                m.summarize(-20.0).integrated_lufs.expect("integrated")
            };
            let cal = measure(997.0);
            let hi_rel = measure(10_000.0) - cal;
            let lo_rel = measure(100.0) - cal;
            eprintln!(
                "rate {rate}: cal {cal:+.3} LUFS, 10 kHz rel {hi_rel:+.3} dB, \
                 100 Hz rel {lo_rel:+.3} dB"
            );
            assert!(
                (hi_rel - 3.34).abs() <= 0.05,
                "rate {rate}: 10 kHz relative response {hi_rel:+.3} dB, want +3.34"
            );
            assert!(
                (lo_rel - (-1.83)).abs() <= 0.05,
                "rate {rate}: 100 Hz relative response {lo_rel:+.3} dB, want -1.83"
            );
        }
    }

    #[test]
    fn relative_gate_excludes_quiet_passages() {
        // 4 s at -35 dBFS (well below -10 LU relative gate) + 4 s at -14 dBFS.
        // Without relative gating, mean power would be ~0.5 * 10^(-1.4) => -17.0 LUFS.
        // With the BS.1770-5 -10 LU relative gate, the quiet half is excluded and
        // integrated loudness sits near -14.0 LUFS.
        let rate = 48_000u32;
        let a_lo = 10.0_f64.powf(-35.0 / 20.0);
        let a_hi = 10.0_f64.powf(-14.0 / 20.0);
        let n = rate as usize * 8;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let amp = if i < n / 2 { a_lo } else { a_hi };
                amp * (2.0 * PI * 997.0 * (i as f64) / (rate as f64)).sin()
            })
            .collect();
        let mut m = LoudnessMeter::new(rate);
        m.push(&sig, &sig);
        let r = m.summarize(-14.0);
        let i = r.integrated_lufs.unwrap();
        assert!(
            (i - (-14.0)).abs() < 0.35,
            "relative gate failed to exclude -35 dBFS section: got {i:.3} LUFS"
        );
    }

    #[test]
    fn dynamic_two_level_signal_matches_ebur128_integrated_and_lra() {
        // 4 s at 0.05 (-26.02 dBFS) + 4 s at 0.20 (-13.98 dBFS):
        // Cross-checked against ffmpeg ebur128: I ≈ -16.73 LUFS, LRA ≈ 12.04 LU.
        let rate = 48_000u32;
        let n = rate as usize * 8;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let amp = if i < n / 2 { 0.05 } else { 0.20 };
                amp * (2.0 * PI * 997.0 * (i as f64) / (rate as f64)).sin()
            })
            .collect();
        let mut m = LoudnessMeter::new(rate);
        m.push(&sig, &sig);
        let r = m.summarize(-13.98);
        let i = r.integrated_lufs.unwrap();
        let lra = r.lra_lu.unwrap();
        assert!((i - (-16.73)).abs() < 0.15, "I = {i:.3}");
        assert!((lra - 12.04).abs() < 0.25, "LRA = {lra:.3}");
        assert!((r.momentary_max_lufs.unwrap() - (-13.98)).abs() < 0.10);
        assert!((r.short_term_max_lufs.unwrap() - (-13.98)).abs() < 0.10);
    }

    #[test]
    fn lra_percentiles_use_rounded_ranks_like_ebu_3342() {
        // EBU Tech 3342 (2023) section 5:
        // stl_perc_high = stl_sorted_vec(round((n-1)*PRC_HIGH/100 + 1));
        // with PRC_HIGH = 95 and n = 6 the 0-based rank is round(4.75) = 5. The +10 LUFS
        // block sits in the top histogram bin (center 9.95, the half-open range ends at
        // +10), so the closest constructible vector gives P10 = 0.05, P95 = 9.95,
        // LRA = 9.9 LU. Truncation picks floor(4.75) = 4, drops P95 back to 0.05 and
        // reports LRA 0, which this test rejects.
        let mut m = LoudnessMeter::new(48_000);
        for lu in [0.0_f64, 0.0, 0.0, 0.0, 0.0, 10.0] {
            m.core
                .gated_3000
                .push(10.0_f64.powf((lu + 0.691) / 10.0), lu);
        }
        assert_eq!(m.core.gated_3000.total_count, 6);
        let lra = m.core.lra().expect("LRA over six gated blocks");
        assert!(
            (lra - 9.9).abs() < 1e-6,
            "P95 must land on the +10 LUFS block (bin centers 0.05/9.95 -> LRA 9.9 LU), got {lra:.3} LU"
        );
    }

    #[test]
    fn short_term_gate_is_inclusive_at_minus_70_lufs() {
        // EBU Tech 3342 section 5: abs_gate_vec = (ShortTermLoudness >= ABS_THRES);
        // BS.1770-5 Eq. (6)/(7): Jg = { j : lj > Gamma_a } for the 400 ms integrated path.
        let z = 10.0_f64.powf((-70.0 + 0.691) / 10.0);
        let mut short_term = GatedHist::new(true);
        short_term.push(z, -70.0);
        assert_eq!(
            short_term.total_count, 1,
            "a short-term block at exactly -70 LUFS must be counted"
        );
        let mut integrated = GatedHist::new(false);
        integrated.push(z, -70.0);
        assert_eq!(
            integrated.total_count, 0,
            "a 400 ms block at exactly -70 LUFS must stay excluded"
        );
    }

    #[test]
    fn chunk_size_invariance_and_phase_correlation() {
        let rate = 48_000u32;
        let n = rate as usize * 2;
        let l: Vec<f64> = (0..n)
            .map(|i| 0.2 * (2.0 * PI * 440.0 * (i as f64) / (rate as f64)).sin())
            .collect();
        let r_inv: Vec<f64> = l.iter().map(|&x| -x).collect();
        let r_orth: Vec<f64> = (0..n)
            .map(|i| 0.2 * (2.0 * PI * 440.0 * (i as f64) / (rate as f64)).cos())
            .collect();

        let mut whole = LoudnessMeter::new(rate);
        whole.push(&l, &r_orth);
        let rep_whole = whole.summarize(-14.0);

        let mut chunked = LoudnessMeter::new(rate);
        let mut off = 0;
        for &sz in &[1usize, 7, 13, 1024, 4096] {
            if off < n {
                let end = (off + sz).min(n);
                chunked.push(&l[off..end], &r_orth[off..end]);
                off = end;
            }
        }
        while off < n {
            let end = (off + 517).min(n);
            chunked.push(&l[off..end], &r_orth[off..end]);
            off = end;
        }
        let rep_chunked = chunked.summarize(-14.0);
        assert_eq!(rep_whole, rep_chunked);
        assert!(rep_whole.correlation.abs() < 1e-3);

        let mut inv = LoudnessMeter::new(rate);
        inv.push(&l, &r_inv);
        assert!((inv.summarize(-14.0).correlation - (-1.0)).abs() < 1e-12);
    }

    #[test]
    fn gated_state_stays_bounded_under_a_long_stream() {
        // 200 s of program audio at the lowest supported rate: 2,000 hops, well
        // past the point where the old per-block Vecs had grown without bound.
        // The histogram stays at HIST_BINS bins per gating level under the
        // ABRAS_SABOTAGE_LOUDNESS_UNBOUNDED perturbation growth leg.
        let rate = 8_000u32;
        let hop = 800usize; // 0.1 s at 8 kHz
        let block: Vec<f64> = (0..hop)
            .map(|i| 0.1 * (2.0 * PI * 997.0 * (i as f64) / (rate as f64)).sin())
            .collect();
        let mut m = LoudnessMeter::new(rate);
        for _ in 0..2_000 {
            m.push(&block, &block);
        }
        assert!(m.core.gated_400.total_count >= 1_900);
        assert!(m.core.gated_3000.total_count >= 1_900);
        assert_eq!(
            m.core.gated_400.counts.len(),
            HIST_BINS,
            "400 ms gating state must stay bounded"
        );
        assert_eq!(m.core.gated_400.sums.len(), HIST_BINS);
        assert_eq!(
            m.core.gated_3000.counts.len(),
            HIST_BINS,
            "LRA gating state must stay bounded"
        );
        assert_eq!(m.core.gated_3000.sums.len(), HIST_BINS);
        let r = m.summarize(-14.0);
        assert!(r.integrated_lufs.is_some());
        assert!(r.lra_lu.is_some());
    }

    #[test]
    fn delivery_target_compliance_grades_ceiling_and_loudness() {
        let ok = LoudnessReport {
            integrated_lufs: Some(-14.2),
            ..Default::default()
        };
        assert_eq!(
            DeliveryTarget::Streaming.evaluate(-1.1, Some(ok)),
            Compliance::Pass
        );
        // 0.04 dB over the standard's hard maximum is over it: the old
        // +0.05 dB grace graded this file Pass.
        assert_eq!(
            DeliveryTarget::Streaming.evaluate(-0.96, Some(ok)),
            Compliance::OverCeiling
        );
        assert_eq!(
            DeliveryTarget::Streaming.evaluate(-0.5, Some(ok)),
            Compliance::OverCeiling
        );
        assert!(matches!(
            DeliveryTarget::BroadcastEbu.evaluate(-1.2, Some(ok)),
            Compliance::TooLoud(_)
        ));
    }

    /// One non-finite sample must not blind the loudness or correlation meter.
    ///
    /// The fixture plants the poisons on zero crossings of a 1 kHz tone
    /// (period 48 frames) and pins those three samples to exactly `0.0` in the
    /// clean run, which is what makes the sanitized stream bit-identical to it.
    /// A `sin()` zero crossing is only zero to within the phase rounding:
    /// `0.25*sin(2*pi*50)` evaluates to `+4.9e-16` and `0.25*sin(2*pi*150)` to
    /// `-1.3e-14`, and replacing either with the sanitizer's `0.0` moved the
    /// integrated reading by 1 ULP. Without the fix the NaN enters the
    /// K-weighting biquads and their state stays NaN forever: every later block
    /// reads `-inf` and the integrated reading becomes `None`.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_LOUDNESS_NONFINITE=1` restores the pass-through
    /// and the two reports differ.
    #[test]
    fn non_finite_samples_do_not_blind_the_loudness_or_correlation_meter() {
        let rate = 48_000u32;
        let n = rate as usize * 4;
        let mut clean: Vec<f64> = (0..n)
            .map(|i| 0.25 * (2.0 * PI * 1_000.0 * (i as f64) / (rate as f64)).sin())
            .collect();
        for i in [0usize, 2_400, 7_200] {
            clean[i] = 0.0;
        }
        let mut dirty = clean.clone();
        dirty[0] = f64::NAN;
        dirty[2_400] = f64::INFINITY;
        dirty[7_200] = f64::NEG_INFINITY;
        let mut a = LoudnessMeter::new(rate);
        a.push(&clean, &clean);
        let mut b = LoudnessMeter::new(rate);
        b.push(&dirty, &dirty);
        let clean_report = a.summarize(-20.0);
        let dirty_report = b.summarize(-20.0);
        assert!(
            clean_report.integrated_lufs.is_some(),
            "fixture: the clean run must measure"
        );
        assert_eq!(
            dirty_report, clean_report,
            "a non-finite sample changed the loudness or correlation reading; the \
             filter state was poisoned and the meter is blind for the rest of the file"
        );
    }

    /// EBU Tech 3342's `-20 LU` relative gate: blocks more than 20 LU below the
    /// mean must not stretch the Loudness Range.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_LOUDNESS_LRA_GATE=1` drops the gate and this
    /// reads about 30 LU instead of 0.
    #[test]
    fn lra_gate_excludes_blocks_20_lu_below_the_mean() {
        let mut m = LoudnessMeter::new(48_000);
        for lu in [0.0_f64; 30].into_iter().chain([-30.0_f64; 30]) {
            m.core
                .gated_3000
                .push(10.0_f64.powf((lu + 0.691) / 10.0), lu);
        }
        assert_eq!(m.core.gated_3000.total_count, 60);
        let lra = m.core.lra().expect("LRA");
        assert!(
            lra < 0.1,
            "blocks 30 LU below the mean entered the LRA population: LRA {lra:.2} LU"
        );
    }

    /// Every leg must be off unless the value is an explicit `1`/`true`, so an
    /// all-zero sabotage matrix measures the shipped path.
    #[test]
    fn loudness_sabotage_requires_an_explicit_affirmative() {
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
    //   stereo_997hz_calibration_across_sample_rates            -> LOUDNESS_COEFFS
    //   k_weighting_shape_is_rate_invariant                     -> LOUDNESS_COEFFS
    //   relative_gate_excludes_quiet_passages                   -> LOUDNESS_NO_REL_GATE
    //   lra_percentiles_use_rounded_ranks_like_ebu_3342         -> LOUDNESS_LRA_RANK_FLOOR
    //   short_term_gate_is_inclusive_at_minus_70_lufs           -> LOUDNESS_ABS_GATE
    //   chunk_size_invariance_and_phase_correlation             -> LOUDNESS_CORR_SIGN
    //   gated_state_stays_bounded_under_a_long_stream           -> LOUDNESS_UNBOUNDED
    //   delivery_target_compliance_grades_ceiling_and_loudness  -> LOUDNESS_IGNORE_CEILING
    //   non_finite_samples_do_not_blind_the_loudness_or_correlation_meter
    //                                                           -> LOUDNESS_NONFINITE
    //   lra_gate_excludes_blocks_20_lu_below_the_mean           -> LOUDNESS_LRA_GATE
    //   bed_surround_weight_is_1_41_and_rear_is_unity           -> BED_GATE
    //   bed_multichannel_integrated_matches_hand_computed_value -> BED_GATE (surround term)
    //   bed_lfe_is_excluded_from_loudness                       -> BED_INCLUDE_LFE
    //   bed_916_lfe_is_excluded_from_loudness                   -> BED_INCLUDE_LFE

    /// `seconds` of a `hz` sine at `amplitude` peak.
    fn tone(rate: u32, seconds: usize, amplitude: f64, hz: f64) -> Vec<f64> {
        let n = rate as usize * seconds;
        (0..n)
            .map(|i| amplitude * (2.0 * PI * hz * (i as f64) / (rate as f64)).sin())
            .collect()
    }

    /// Interleave equal-length per-channel signals into one block.
    fn interleave(signals: &[Vec<f64>]) -> Vec<f64> {
        let channels = signals.len();
        let frames = signals[0].len();
        for sig in signals {
            assert_eq!(sig.len(), frames, "all channels must be the same length");
        }
        let mut block = vec![0.0; frames * channels];
        for (ch, sig) in signals.iter().enumerate() {
            for (frame, &x) in sig.iter().enumerate() {
                block[frame * channels + ch] = x;
            }
        }
        block
    }

    /// BS.1770-5 Annex 3 Table 4/Table 5: only the `60..120 deg` azimuth band
    /// below 30 deg elevation carries the 1.41 energy weight. The 7.1.4 side
    /// surrounds (100 deg) do; the rear pair (142.5 deg, like Table 5's
    /// `M+135`/`M-135`) and every height channel stay at 1.00; LFE is excluded.
    #[test]
    fn bed_714_layout_weights_follow_bs1770_annex3_table4() {
        let weights: Vec<Option<f64>> = BED_714_WITH_LFE.iter().map(BedChannel::weight).collect();
        println!("7.1.4 weights (FL FR FC LFE BL BR SL SR TFL TFR TBL TBR): {weights:?}");
        let want = [
            Some(1.0),
            Some(1.0),
            Some(1.0),
            None,
            Some(1.0),
            Some(1.0),
            Some(BED_SURROUND_WEIGHT),
            Some(BED_SURROUND_WEIGHT),
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(1.0),
        ];
        assert_eq!(weights, want, "7.1.4 weights: {weights:?}");
        // Table 4 boundaries: 60 and 120 deg are inclusive; elevation 30 deg
        // leaves the surround band; past 120 deg reverts to unity.
        assert_eq!(BedChannel::speaker("x", 60.0, 0.0).weight(), Some(1.41));
        assert_eq!(BedChannel::speaker("x", -120.0, 0.0).weight(), Some(1.41));
        assert_eq!(BedChannel::speaker("x", 120.1, 0.0).weight(), Some(1.0));
        assert_eq!(BedChannel::speaker("x", 180.0, 0.0).weight(), Some(1.0));
        assert_eq!(BedChannel::speaker("x", 90.0, 30.0).weight(), Some(1.0));
        assert_eq!(BedChannel::lfe().weight(), None);
    }

    /// The bed meter reproduces the stereo meter on a left-only bed: the same
    /// K-weighting, hop and gating model, with every other channel an exact
    /// zero, so the integrated reading must agree to machine precision.
    #[test]
    fn bed_left_only_matches_the_stereo_meter() {
        let rate = 48_000u32;
        let left = tone(rate, 2, 0.1, 997.0);
        let silence = vec![0.0; left.len()];

        let mut stereo = LoudnessMeter::new(rate);
        stereo.push(&left, &silence);

        let mut signals = vec![silence.clone(); BED_714_WITH_LFE.len()];
        signals[0] = left.clone(); // FL
        let mut bed = BedLoudnessMeter::new(rate, &BED_714_WITH_LFE);
        bed.push_interleaved(&interleave(&signals));

        let s = stereo.summarize(-3.0);
        let b = bed.summarize(-3.0);
        let (si, bi) = (s.integrated_lufs.unwrap(), b.integrated_lufs.unwrap());
        println!(
            "bed left-only: stereo I {si:.6} LUFS, bed I {bi:.6} LUFS, delta {:.3e} LU",
            (si - bi).abs()
        );
        assert!(
            (si - bi).abs() < 1e-9,
            "bed reads {bi:.6} LUFS, stereo {si:.6} LUFS on the same left-only signal"
        );
        assert_eq!(s.momentary_max_lufs, b.momentary_max_lufs);
        assert_eq!(s.short_term_max_lufs, b.short_term_max_lufs);
        assert_eq!(s.lra_lu, b.lra_lu);
        assert!((s.correlation - b.correlation).abs() < 1e-12);
        // One channel of a 0.1-amplitude 997 Hz tone reads -23.01 LUFS.
        assert!((bi - (-23.01)).abs() < 0.05, "I = {bi:.3} LUFS");
    }

    /// BS.1770-5 Annex 3 Table 4: the same tone in a side surround reads
    /// `10*log10(1.41) = +1.492 dB` over the left channel under the same gate;
    /// a rear channel (142.5 deg) and a height channel read 0.00 dB, because
    /// only the `60..120 deg` band below 30 deg elevation is weighted at 1.41.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_BED_GATE=1` drops the surround weight to 1.0,
    /// so the +1.492 dB assertion reds with a measured 0.00 dB.
    #[test]
    fn bed_surround_weight_is_1_41_and_rear_is_unity() {
        let rate = 48_000u32;
        let program = tone(rate, 2, 0.1, 997.0);
        let silence = vec![0.0; program.len()];
        let run = |slot: usize| -> f64 {
            let mut signals = vec![silence.clone(); BED_714_WITH_LFE.len()];
            signals[slot] = program.clone();
            let mut meter = BedLoudnessMeter::new(rate, &BED_714_WITH_LFE);
            meter.push_interleaved(&interleave(&signals));
            meter
                .summarize(-3.0)
                .integrated_lufs
                .expect("gated loudness")
        };

        let left = run(0); // FL, 30 deg
        let side = run(6); // SL, 100 deg
        let rear = run(4); // BL, 142.5 deg
        let top = run(8); // TFL, 45 deg elevation

        let want_db = 10.0 * BED_SURROUND_WEIGHT.log10(); // +1.492 dB
        let side_db = side - left;
        let ratio = 10.0_f64.powf(side_db / 10.0);
        println!(
            "bed weights: L {left:+.4} LUFS, SL {side:+.4} ({side_db:+.4} dB, ratio {ratio:.5}), \
             BL {rear:+.4} ({:+.4} dB), TFL {top:+.4} ({:+.4} dB)",
            rear - left,
            top - left
        );
        assert!(
            (side_db - want_db).abs() < 0.01,
            "side surround read {side_db:+.3} dB over L, want {want_db:+.3} dB (G = 1.41)"
        );
        assert!(
            (ratio - BED_SURROUND_WEIGHT).abs() < 1.0e-3,
            "side surround energy ratio {ratio:.5}, want 1.41"
        );
        assert!(
            (rear - left).abs() < 1.0e-9,
            "rear channel at 142.5 deg must weigh 1.00, read {:+.6} dB",
            rear - left
        );
        assert!(
            (top - left).abs() < 1.0e-9,
            "height channel must weigh 1.00, read {:+.6} dB",
            top - left
        );
        assert!((left - (-23.01)).abs() < 0.05, "L reference {left:.3} LUFS");
    }

    /// BS.1770-5 Table 3 / Annex 3 exclude the LFE channel: a hot LFE changes
    /// no field of the report, and an LFE-only bed forms no gated block at all.
    #[test]
    fn bed_lfe_is_excluded_from_loudness() {
        let rate = 48_000u32;
        let program = tone(rate, 2, 0.1, 997.0);
        let hot_lfe = tone(rate, 2, 0.8, 40.0);
        let silence = vec![0.0; program.len()];

        let run = |lfe: &[f64]| -> LoudnessReport {
            let mut signals = vec![silence.clone(); BED_714_WITH_LFE.len()];
            signals[0] = program.clone(); // FL
            signals[3] = lfe.to_vec(); // LFE
            let mut meter = BedLoudnessMeter::new(rate, &BED_714_WITH_LFE);
            meter.push_interleaved(&interleave(&signals));
            meter.summarize(-3.0)
        };

        let silent = run(&silence);
        let hot = run(&hot_lfe);
        println!(
            "bed LFE: silent I {:?}, hot LFE I {:?}, reports equal = {}",
            silent.integrated_lufs,
            hot.integrated_lufs,
            silent == hot
        );
        assert!(silent.integrated_lufs.is_some(), "fixture must measure");
        assert_eq!(
            silent, hot,
            "LFE energy changed the bed loudness report; BS.1770-5 excludes LFE from the sum"
        );

        // LFE alone contributes no weighted energy, so no block passes -70 LUFS.
        let mut signals = vec![silence.clone(); BED_714_WITH_LFE.len()];
        signals[3] = hot_lfe.clone();
        let mut lfe_only = BedLoudnessMeter::new(rate, &BED_714_WITH_LFE);
        lfe_only.push_interleaved(&interleave(&signals));
        let report = lfe_only.summarize(-3.0);
        println!("bed LFE-only: integrated {:?}", report.integrated_lufs);
        assert_eq!(report.integrated_lufs, None);
        assert_eq!(report.momentary_max_lufs, None);
        assert_eq!(report.short_term_max_lufs, None);
        assert_eq!(report.lra_lu, None);
    }

    /// BS.1770-5 Annex 3 Table 4 applied to the 16-channel 9.1.6 bed: only the
    /// side surrounds (`SL`/`SR`, 100 deg, below 30 deg elevation) carry
    /// `1.41`; the wide front pair (15 deg) and every 45 deg height channel
    /// stay at `1.00`; LFE is excluded.
    #[test]
    fn bed_916_layout_weights_follow_bs1770_annex3_table4() {
        let weights: Vec<Option<f64>> = BED_916_WITH_LFE.iter().map(BedChannel::weight).collect();
        println!(
            "9.1.6 weights (FL FR FC LFE BL BR FLC FRC SL SR TFL TFR TBL TBR TFC TBC): {weights:?}"
        );
        let want = [
            Some(1.0),
            Some(1.0),
            Some(1.0),
            None,
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(BED_SURROUND_WEIGHT),
            Some(BED_SURROUND_WEIGHT),
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(1.0),
        ];
        assert_eq!(weights, want, "9.1.6 weights: {weights:?}");
        // The order is the renderer's `upmix_route` emission order, not the pan
        // crate's ascending WFX-slot order: FLC/FRC 6/7, SL/SR 8/9, TFL/TFR
        // 10/11, TBL/TBR 12/13, TFC/TBC 14/15.
        let labels: Vec<&str> = BED_916_WITH_LFE.iter().map(|c| c.label).collect();
        assert_eq!(
            labels,
            [
                "FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC", "SL", "SR", "TFL", "TFR", "TBL",
                "TBR", "TFC", "TBC"
            ]
        );
        assert_eq!(BED_714_WITH_LFE.len(), BedLayout::Surround714.channels());
        assert_eq!(BED_916_WITH_LFE.len(), BedLayout::Surround916.channels());
    }

    /// A known multichannel fixture against a hand-computed integrated value.
    ///
    /// At 997 Hz the K-weighting gain is exactly the `+0.691 dB` the BS.1770
    /// calibration offset cancels (the stereo calibration test pins the
    /// residual below `1e-4 LU`), so the integrated loudness of steady tones is
    /// `10*log10(sum_i G_i A_i^2 / 2)` — no filter response enters the hand
    /// value:
    ///   7.1.4  FL 0.10, SL 0.05 (G = 1.41), TFL 0.02
    ///          -> 10*log10(0.005 + 1.41*0.00125 + 0.0002) = -21.5723 LUFS
    ///   9.1.6  FL 0.10, FLC 0.08, SL 0.05 (G = 1.41), TFC 0.03, TBC 0.02
    ///          -> 10*log10(0.0106125) = -19.7418 LUFS
    #[test]
    fn bed_multichannel_integrated_matches_hand_computed_value() {
        let rate = 48_000u32;
        let silence = tone(rate, 2, 0.0, 997.0);

        let mut signals = vec![silence.clone(); BED_714_WITH_LFE.len()];
        signals[0] = tone(rate, 2, 0.10, 997.0); // FL
        signals[6] = tone(rate, 2, 0.05, 997.0); // SL, G = 1.41
        signals[8] = tone(rate, 2, 0.02, 997.0); // TFL
        let mut meter = BedLoudnessMeter::for_layout(rate, BedLayout::Surround714);
        meter.push_interleaved(&interleave(&signals));
        let i714 = meter
            .summarize(-3.0)
            .integrated_lufs
            .expect("7.1.4 fixture must gate");
        let z714 = 0.10f64.powi(2) / 2.0
            + BED_SURROUND_WEIGHT * 0.05f64.powi(2) / 2.0
            + 0.02f64.powi(2) / 2.0;
        let want714 = 10.0 * z714.log10();
        println!(
            "bed 7.1.4 fixture: measured {i714:+.4} LUFS, hand-computed {want714:+.4} LUFS, \
             delta {:.4} LU",
            (i714 - want714).abs()
        );
        assert!(
            (i714 - want714).abs() < 0.1,
            "7.1.4 fixture reads {i714:+.4} LUFS, hand-computed {want714:+.4} LUFS"
        );

        let mut signals = vec![silence; BED_916_WITH_LFE.len()];
        signals[0] = tone(rate, 2, 0.10, 997.0); // FL
        signals[6] = tone(rate, 2, 0.08, 997.0); // FLC, G = 1.00
        signals[8] = tone(rate, 2, 0.05, 997.0); // SL, G = 1.41
        signals[14] = tone(rate, 2, 0.03, 997.0); // TFC, G = 1.00
        signals[15] = tone(rate, 2, 0.02, 997.0); // TBC, G = 1.00
        let mut meter = BedLoudnessMeter::for_layout(rate, BedLayout::Surround916);
        meter.push_interleaved(&interleave(&signals));
        let i916 = meter
            .summarize(-3.0)
            .integrated_lufs
            .expect("9.1.6 fixture must gate");
        let z916 = 0.10f64.powi(2) / 2.0
            + 0.08f64.powi(2) / 2.0
            + BED_SURROUND_WEIGHT * 0.05f64.powi(2) / 2.0
            + 0.03f64.powi(2) / 2.0
            + 0.02f64.powi(2) / 2.0;
        let want916 = 10.0 * z916.log10();
        println!(
            "bed 9.1.6 fixture: measured {i916:+.4} LUFS, hand-computed {want916:+.4} LUFS, \
             delta {:.4} LU",
            (i916 - want916).abs()
        );
        assert!(
            (i916 - want916).abs() < 0.1,
            "9.1.6 fixture reads {i916:+.4} LUFS, hand-computed {want916:+.4} LUFS"
        );
    }

    /// BS.1770-5 Table 3 / Annex 3 exclude the LFE for the 16-channel bed too:
    /// a hot 40 Hz LFE changes no field of the report, and an LFE-only 9.1.6
    /// bed forms no gated block.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_BED_INCLUDE_LFE=1` weights the LFE at 1.00
    /// instead of excluding it, so both comparisons red.
    #[test]
    fn bed_916_lfe_is_excluded_from_loudness() {
        let rate = 48_000u32;
        let program = tone(rate, 2, 0.1, 997.0);
        let hot_lfe = tone(rate, 2, 0.8, 40.0);
        let silence = vec![0.0; program.len()];

        let run = |lfe: &[f64]| -> LoudnessReport {
            let mut signals = vec![silence.clone(); BED_916_WITH_LFE.len()];
            signals[0] = program.clone(); // FL
            signals[3] = lfe.to_vec(); // LFE
            let mut meter = BedLoudnessMeter::for_layout(rate, BedLayout::Surround916);
            meter.push_interleaved(&interleave(&signals));
            meter.summarize(-3.0)
        };

        let silent = run(&silence);
        let hot = run(&hot_lfe);
        println!(
            "bed 9.1.6 LFE: silent I {:?}, hot LFE I {:?}, reports equal = {}",
            silent.integrated_lufs,
            hot.integrated_lufs,
            silent == hot
        );
        assert!(silent.integrated_lufs.is_some(), "fixture must measure");
        assert_eq!(
            silent, hot,
            "LFE energy changed the 9.1.6 bed loudness report; BS.1770-5 excludes LFE"
        );

        let mut signals = vec![silence; BED_916_WITH_LFE.len()];
        signals[3] = hot_lfe.clone();
        let mut lfe_only = BedLoudnessMeter::for_layout(rate, BedLayout::Surround916);
        lfe_only.push_interleaved(&interleave(&signals));
        let report = lfe_only.summarize(-3.0);
        println!(
            "bed 9.1.6 LFE-only: integrated {:?}",
            report.integrated_lufs
        );
        assert_eq!(report.integrated_lufs, None);
        assert_eq!(report.momentary_max_lufs, None);
        assert_eq!(report.short_term_max_lufs, None);
        assert_eq!(report.lra_lu, None);
    }

    /// A feed from the wrong bed is a typed error, not a silent re-frame: a
    /// 9.1.6 hop has 16 channels and must be refused by a 7.1.4 meter even
    /// when its sample count is divisible by 12 (`16 * 480 = 7680 = 12 * 640`).
    #[test]
    fn bed_layout_mismatch_is_a_typed_error() {
        let mut meter = BedLoudnessMeter::for_layout(48_000, BedLayout::Surround714);
        let hop916 = vec![0.0f64; 16 * 480];
        assert_eq!(
            hop916.len() % 12,
            0,
            "fixture: a 16-channel hop is frame-aligned at 12 channels"
        );
        let err = meter
            .push_interleaved_for_layout(&hop916, BedLayout::Surround916)
            .expect_err("a 9.1.6 feed into a 7.1.4 meter must be refused");
        assert_eq!(
            err,
            BedLayoutError::ChannelCountMismatch {
                expected: 12,
                declared: 16
            }
        );
        let msg = err.to_string();
        assert!(msg.contains("12") && msg.contains("16"), "{msg}");
        // The refusal consumed nothing: no gated block exists yet.
        assert_eq!(meter.summarize(-3.0).integrated_lufs, None);

        // A trailing partial frame is its own typed refusal, and also consumes
        // nothing.
        let partial = vec![0.0f64; 12 * 10 + 5];
        let err = meter
            .push_interleaved_checked(&partial)
            .expect_err("a trailing partial frame must be refused");
        assert_eq!(
            err,
            BedLayoutError::PartialFrame {
                channels: 12,
                samples: 125
            }
        );
        assert_eq!(meter.summarize(-3.0).integrated_lufs, None);

        // Whole frames pass both checked entry points.
        assert!(
            meter
                .push_interleaved_checked(&vec![0.0f64; 12 * 10])
                .is_ok()
        );
        assert!(
            meter
                .push_interleaved_for_layout(&vec![0.0f64; 12 * 10], BedLayout::Surround714)
                .is_ok()
        );
    }

    /// The exported hop-power reference must be the meter's own arithmetic, not
    /// a lookalike: at 1 kHz a hop is exactly 100 whole cycles, so the meter's
    /// 400 ms blocks are means of four of these powers, and its own
    /// `momentary_max_lufs` must equal the loudness of the largest such mean.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_LOUDNESS_HOP_REF=1` drops the right-channel
    /// term from the helper's energy sum, and this test reds by ~3 dB.
    #[test]
    fn exported_hop_powers_match_the_meter() {
        let rate = 48_000u32;
        let n = rate as usize * 2;
        let l: Vec<f64> = (0..n)
            .map(|i| 0.25 * (2.0 * PI * 1_000.0 * i as f64 / rate as f64).sin())
            .collect();
        let r: Vec<f64> = (0..n)
            .map(|i| 0.125 * (2.0 * PI * 1_000.0 * i as f64 / rate as f64 + 0.4).sin())
            .collect();
        let powers = k_weighted_hop_powers(rate, &l, &r);
        assert_eq!(powers.len(), 20, "2 s at a 100 ms hop");
        let block_max = powers
            .windows(4)
            .map(|w| w.iter().sum::<f64>() / 4.0)
            .fold(0.0f64, f64::max);
        let from_hops = BS1770_OFFSET_DB + 10.0 * block_max.log10();

        let mut meter = LoudnessMeter::new(rate);
        meter.push(&l, &r);
        let report = meter.summarize(f64::NEG_INFINITY);
        let measured = report
            .momentary_max_lufs
            .expect("2 s of tone contains 400 ms blocks");
        assert!(
            (measured - from_hops).abs() < 1e-9,
            "meter {measured} LUFS vs exported hop reference {from_hops} LUFS"
        );
    }
}

/// Live GPU-vs-CPU parity for the dispatched loudness meter. The GPU state is
/// forced through the same plan builder the production dispatch uses, so the
/// test does not depend on a process-global switch.
#[cfg(all(test, feature = "cuda"))]
mod gpu_mastering_parity {
    use super::*;
    use std::sync::Arc;

    fn assert_opt_bits(cpu: Option<f64>, gpu: Option<f64>, what: &str) {
        match (cpu, gpu) {
            (Some(cpu), Some(gpu)) => assert_eq!(
                cpu.to_bits(),
                gpu.to_bits(),
                "{what}: cpu {cpu:?} (bits {}) vs gpu {gpu:?} (bits {})",
                cpu.to_bits(),
                gpu.to_bits()
            ),
            (None, None) => {}
            _ => panic!("{what}: cpu {cpu:?} vs gpu {gpu:?}"),
        }
    }

    fn gpu_meter(rt: &Arc<abras_cuda::AbrasCudaRuntime>, rate: u32) -> LoudnessMeter {
        let meter = abras_cuda::mastering::CudaLoudness::new(rt, loudness_gpu_plan(rate))
            .expect("build the GPU loudness meter");
        let (s1, s2) = design_k_weighting(rate);
        LoudnessMeter {
            s1_l: s1,
            s2_l: s2,
            s1_r: s1,
            s2_r: s2,
            core: GatedCore::new(rate),
            sum_ll: 0.0,
            sum_rr: 0.0,
            sum_lr: 0.0,
            gpu: Some(GpuLoudness {
                rt: Arc::clone(rt),
                meter,
            }),
        }
    }

    /// 33 full hops with a loud and a quiet section (so the relative gates and
    /// LRA have something to gate), cut by block boundaries that never align
    /// with the 4800-sample hop, with one NaN and one infinity in the holes.
    fn program(rate: u32, n: usize) -> (Vec<f64>, Vec<f64>) {
        let rate_f = f64::from(rate);
        let mut left = Vec::with_capacity(n);
        let mut right = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / rate_f;
            let amp = if i < n / 2 { 0.6 } else { 0.06 };
            let l = 0.7 * amp * (std::f64::consts::TAU * 997.0 * t).sin()
                + 0.2 * amp * (std::f64::consts::TAU * 3_111.0 * t + 0.7).sin();
            let r = 0.5 * amp * (std::f64::consts::TAU * 997.0 * t + 0.4).sin()
                + 0.3 * amp * (std::f64::consts::TAU * 5_013.0 * t).sin();
            left.push(l);
            right.push(r);
        }
        left[50_003] = f64::NAN;
        right[90_007] = f64::INFINITY;
        (left, right)
    }

    #[test]
    fn the_gpu_loudness_meter_matches_the_cpu_reference_to_bits() {
        let Some(rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "the_gpu_loudness_meter_matches_the_cpu_reference_to_bits",
        ) else {
            return;
        };
        let rate = 48_000u32;
        let n = 160_000usize;
        let (left, right) = program(rate, n);
        let mut cpu = LoudnessMeter::new(rate);
        // Keep the reference side CPU even if ABRAS_MASTERING_GPU is exported.
        cpu.gpu = None;
        let mut gpu = gpu_meter(&rt, rate);
        let mut blocks = 0usize;
        for (l, r) in left.chunks(3_333).zip(right.chunks(3_333)) {
            cpu.push(l, r);
            gpu.push(l, r);
            blocks += 1;
        }
        let cpu_report = cpu.summarize(-1.0);
        let gpu_report = gpu.summarize(-1.0);
        // The fixture must actually populate every reported figure; comparing
        // `None` with `None` would prove nothing.
        assert!(cpu_report.integrated_lufs.is_some());
        assert!(cpu_report.momentary_max_lufs.is_some());
        assert!(cpu_report.short_term_max_lufs.is_some());
        assert!(cpu_report.lra_lu.is_some());
        assert!(cpu_report.plr_db.is_some());
        assert_opt_bits(
            cpu_report.integrated_lufs,
            gpu_report.integrated_lufs,
            "integrated",
        );
        assert_opt_bits(
            cpu_report.momentary_max_lufs,
            gpu_report.momentary_max_lufs,
            "momentary max",
        );
        assert_opt_bits(
            cpu_report.short_term_max_lufs,
            gpu_report.short_term_max_lufs,
            "short-term max",
        );
        assert_opt_bits(cpu_report.lra_lu, gpu_report.lra_lu, "LRA");
        assert_opt_bits(cpu_report.plr_db, gpu_report.plr_db, "PLR");
        assert_eq!(
            cpu_report.correlation.to_bits(),
            gpu_report.correlation.to_bits(),
            "correlation: cpu {:?} vs gpu {:?}",
            cpu_report.correlation,
            gpu_report.correlation
        );
        eprintln!(
            "MASTERING_LOUDNESS_PARITY: green ({blocks} blocks of 3333 frames, 33 complete \
             hops + partial carry, NaN/inf holes; integrated/momentary/short-term/LRA/PLR/\
             correlation bit-identical)"
        );
    }

    fn timed_us(mut pass: impl FnMut()) -> f64 {
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let start = std::time::Instant::now();
            pass();
            let us = start.elapsed().as_secs_f64() * 1e6;
            if us < best {
                best = us;
            }
        }
        best
    }

    #[test]
    #[ignore = "release benchmark; run with --ignored --nocapture"]
    fn bench_loudness_cpu_vs_gpu() {
        let Some(rt) =
            crate::cuda_test_policy::shared_cuda_runtime_or_skip("bench_loudness_cpu_vs_gpu")
        else {
            return;
        };
        println!(
            "mastering-loudness bench (stereo, per pass, end-to-end incl. H2D/D2H, best of 5)"
        );
        for &(frames, block) in &[(480_000usize, 512usize), (4_800_000, 4_096)] {
            let (left, right) = program(48_000, frames);
            let cpu_us = timed_us(|| {
                let mut meter = LoudnessMeter::new(48_000);
                for (l, r) in left.chunks(block).zip(right.chunks(block)) {
                    meter.push(l, r);
                }
            });
            let mut gpu = gpu_meter(&rt, 48_000);
            let gpu_us = timed_us(|| {
                for (l, r) in left.chunks(block).zip(right.chunks(block)) {
                    gpu.push(l, r);
                }
            });
            println!(
                "mastering-loudness stereo x {frames} block {block}: cpu {cpu_us:.1} us, gpu \
                 {gpu_us:.1} us, {:.2}x",
                cpu_us / gpu_us
            );
        }
    }
}
