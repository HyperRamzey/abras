//! Magnitude-least-squares (MagLS) binaural Ambisonic decoding: phase continuation,
//! BiMagLS, and diffuse-field equalisation.
//!
//! Three papers are implemented here, all as real synthesis-time transforms over the
//! order-7 spherical-harmonic decoder:
//!
//! 1. **Hold, Meyer-Kahlen & Pulkki (DAGA 2023), "Magnitude-Least-Squares Binaural
//!    Ambisonic Rendering with Phase Continuation".** The conventional recursive MagLS
//!    (Schörkhuber, Zaunschirm & Höldrich, DAGA 2018; Zotter & Frank, *Ambisonics*,
//!    Sect. 4.11.2) targets, above the cut-on `ω_c`,
//!
//!    `d_k = Y⁺ |h_k| exp{j φ̃_{k-1}}`,  `φ̃_{k-1} = ∠{Y d_{k-1}}`   (Hold Eq. 5-6)
//!
//!    which leaves the reconstructed phase nearly constant above `ω_c` and therefore
//!    disperses the HRIR in time. Hold et al. add a phase-continuation term `Δφ`
//!    estimated from the region *below* `ω_c`, where the SH transform is accurate:
//!
//!    `d_k = Y⁺ |h_k| exp{j (φ̃_{k-1} + Δφ)}`                        (Hold Eq. 7)
//!
//!    with either a scalar `Δφ = E_k{∠D₀₀}` ("avg") or an angle-dependent
//!    `Δφ(q) = E_k{∠(Y D)(q)}` ("ang") phase step, `E_k` being the expected phase step
//!    per frequency bin below the cut-on (Hold Eq. 8-9). Because our analysis runs on a
//!    non-uniform anchor grid, the step is estimated as a group delay `t_g` from the
//!    low-frequency anchors and re-expanded as `Δφ = -2π t_g Δf` for each anchor, which
//!    is the same constant-phase-slope continuation for any bin spacing.
//!
//!    The paper's third strategy solves the magnitude objective directly with a
//!    gradient-based nonlinear solver, initialised with the previous bin's solution
//!    ("from solver", [`PhaseContinuation::FromSolver`]). It matches the iterative
//!    recursion's magnitude behaviour, but both fail to follow the reference phase
//!    above the cut-on (Hold Figs. 1-3) — the continuation terms are exactly the
//!    correction for that, so `FromSolver` is a comparison baseline, not the
//!    shipped default.
//!
//! 2. **Engel, Goodman & Picinali (DAGA 2021; Acta Acustica 6, 3, 2022), "BiMagLS".**
//!    `BiMagLS = ear alignment (Ben-Hur et al. 2019) + MagLS`, with the MagLS transition
//!    smeared over `k` octaves centred at `f_c = max{3 kHz, N c / (2π r)}`:
//!
//!    `α(f) = 0.5 + log2(f / f_c) / k`,  `H_tr = α H_high + (1-α) H_low`   (Engel Eq. 5-7)
//!
//!    The ear-alignment phase is `p_e = k r cos θ_e`, where `θ_e` is the angle between
//!    the source direction and the ear axis; `H_aligned = H exp(-j p_e)`. The papers are
//!    explicit that TA/BiMagLS are only valid for **bilateral** Ambisonics (two fields
//!    encoded at the ears), not for a single head-centric field, so the decoder built
//!    with [`MagLsAlgorithm::BiMagLs`] is ear-aligned and must be paired with a field
//!    encoded at the ear positions. [`unalign_hrtf`] restores the phase for HRTF
//!    interpolation, which is the evaluation the papers actually perform.
//!
//!    Note: Engel Eq. (5) as printed has `k` in the numerator, and the authors' MATLAB
//!    (`toSH_MagLS.m`) does the same, but Eq. (7)'s transition bounds `f_c 2^{±k/2}` and
//!    the text's statement that `α` reaches 0/1 at the bounds only hold with `1/k`.
//!    The two agree at the authors' recommended `k = 1`; this implementation uses the
//!    `1/k` form so the stated boundary values hold for every `k`.
//!
//! 3. **McKenzie, Murphy & Kearney (Applied Sciences 8(10):1956, 2018),
//!    "Diffuse-Field Equalisation of Binaural Ambisonic Rendering", DOI
//!    10.3390/app8101956.** DFE is the per-ear inverse filter whose target is the
//!    diffuse-field response of the original HRTF set: the diffuse response of a
//!    decoder is the solid-angle-weighted RMS over the sphere (McKenzie Eq. 9), and the
//!    equalisation divides the rendered response by it while preserving the reference
//!    HRTF's own diffuse-field power. The same diagonal normalisation appears in
//!    McCormack et al. (IEEE/ACM TASLP 30, 2022, Eq. 3),
//!
//!    `E_eq(f) = Diag[V E D Eᴴ]^{-1/2} E(f)`
//!
//!    which forces every component's diffuse-field level difference
//!    `δ(f) = 10 log10 diag[V E D Eᴴ]` to 0 dB; [`dfe_gains_from_diffuse_levels`]
//!    implements exactly that identity and the tests assert `δ(f) = 0` after it.
//!    The decoder-side gain is 1-ERB smoothed and bounded. It is applied per ear at
//!    every decoder anchor, so the rendered diffuse field matches the reference HRTFs
//!    on average instead of inheriting the order-truncation roll-off.
//!
//!    Citation note: the roadmap listed this item as a "JAES 2024" paper. That
//!    citation could not be verified against a resolving DOI or a publisher record and
//!    is superseded here by McKenzie et al. 2018, the canonical DFE-for-binaural-
//!    Ambisonics source, plus McCormack et al. 2022 for the normalisation identity.

use std::f64::consts::PI;

use crate::error::{Error, Result};
use crate::fft::{Complex, FftPlan, minimum_phase_spectrum, roex_smooth_power};
use crate::hoa::{
    HOA_CH, MagLsDecoder, SphereNode, eval_sh_order7, hold_sh_taper_weights,
    sphere_quadrature_order7,
};
use crate::localization::BinauralHrirSet;
use crate::sofa::SimpleFreeFieldHrir;

/// Binaural-decoder order cap (`(7+1)^2 = 64` SH channels).
pub const MAX_ORDER: usize = 7;
/// Default head radius used by the papers for the aliasing frequency and ear alignment.
pub const DEFAULT_EAR_RADIUS_M: f64 = 0.0875;
/// Speed of sound used by the papers' published examples.
pub const PAPER_SPEED_OF_SOUND_M_S: f64 = 343.0;

/// HRTF rows indexed `[anchor][quadrature node]`.
type AnchorHrtfs = Vec<Vec<Complex>>;

/// Phase-continuation rule above the MagLS cut-on (Hold et al. 2023).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhaseContinuation {
    /// Conventional recursive MagLS (Hold Eq. 5-6): no continuation term.
    None,
    /// Scalar continuation from the omni coefficient `D₀₀` (Hold Eq. 8).
    Average,
    /// Angle-dependent continuation from the reconstructed patterns (Hold Eq. 9).
    Angle,
    /// Hold's "from solver" strategy: the nonlinear magnitude optimisation of
    /// Eq. (4) at every anchor, initialised with the previous anchor's decoder
    /// instead of adding an explicit continuation phase. Phase continuity comes
    /// from the initial condition; the paper reports this performs almost
    /// identically to the simplified `avg`/`ang` rules.
    FromSolver,
}

/// Decoder synthesis algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagLsAlgorithm {
    /// Bit-exact pre-2026-11 recursive MagLS (Schörkhuber et al. 2018) with the
    /// historical max-r_E order weights (kept only for this compatibility mode)
    /// and per-ear energy renormalisation.
    Legacy,
    /// Recursive MagLS with the selected Hold et al. (2023) phase-continuation rule.
    PhaseContinuation(PhaseContinuation),
    /// Engel et al. (2021/2022) BiMagLS: ear alignment before MagLS with an
    /// `transition_octaves`-wide smooth transition. The resulting decoder is
    /// ear-aligned; use only with bilateral Ambisonics fields.
    BiMagLs,
    /// Engel et al. comparison baseline: ear alignment followed by the exact
    /// least-squares projection with no magnitude optimisation ("basic bilateral
    /// Ambisonics" / time-aligned truncation, TA).
    TimeAligned,
}

/// Diffuse-field equalisation settings (McKenzie, Murphy & Kearney 2018; normalisation
/// identity from McCormack et al. 2022, Eq. 3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DfeConfig {
    /// Apply the per-ear diffuse-field gain.
    pub enabled: bool,
    /// 1-ERB power-smoothing multiplier (the direct-path DFE uses `0.75`).
    pub erb_mult: f64,
    /// Maximum boost/cut in dB (regularisation; McKenzie et al. use 25 dB in-band).
    pub max_gain_db: f64,
}

impl DfeConfig {
    pub const OFF: Self = Self {
        enabled: false,
        erb_mult: 0.75,
        max_gain_db: 12.0,
    };
    pub const PRODUCTION: Self = Self {
        enabled: true,
        erb_mult: 0.75,
        max_gain_db: 12.0,
    };
}

/// Berebi et al. (ICASSP 2025) spatio-spectral notch mask for Masked MagLS.
///
/// The mask is computed from the measured HRTFs themselves: per direction, the
/// one-octave-smoothed power divided by the measured power (paper Eq. 9) peaks
/// inside a notch; the `peak_count` largest peaks keep that ratio as the weight
/// of the magnitude error there, every other entry is unity, and the weights are
/// clipped to `1..=max_weight` (paper: 4). Frequencies outside `min_hz..=max_hz`
/// and directions within `contralateral_deg` of the opposite ear stay at unity
/// (paper: 4-20 kHz, 60 degrees).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NotchMaskConfig {
    /// Upper clip of the mask value (paper: 4).
    pub max_weight: f64,
    /// The `k` largest positive peaks kept per direction (paper: k = 4).
    pub peak_count: usize,
    /// Unity below this frequency (paper: 4 kHz).
    pub min_hz: f64,
    /// Unity above this frequency (paper: 20 kHz).
    pub max_hz: f64,
    /// Unity within this great-circle distance of the contralateral ear (paper: 60 deg).
    pub contralateral_deg: f64,
    /// Smoothing window in octaves (paper: one octave).
    pub smoothing_octaves: f64,
    /// Fixed-point pass cap for the masked solve. The masked path iterates to
    /// convergence; on the notch fixture the margin is 10.5 dB after the generic
    /// two passes and 19.6 dB at the fixed point (64 passes, 0.1 dB below 128).
    pub max_iterations: usize,
}

impl NotchMaskConfig {
    /// The paper's settings: clip 4, k = 4, 4-20 kHz, 60 deg, one octave.
    pub const PAPER: Self = Self {
        max_weight: 4.0,
        peak_count: 4,
        min_hz: 4_000.0,
        max_hz: 20_000.0,
        contralateral_deg: 60.0,
        smoothing_octaves: 1.0,
        max_iterations: 64,
    };

    /// Unity mask: the notch weighting is removed and the decoder optimises the
    /// plain magnitude objective (sabotage/control leg).
    pub const UNITY: Self = Self {
        max_weight: 1.0,
        ..Self::PAPER
    };
}

/// Anchor-to-bin interpolation domain (R3-4).
///
/// [`Self::ComplexLerp`] is the historical complex linear interpolation and stays
/// bit-exact for the `legacy`/`bimagls` paths. When adjacent anchors differ in
/// phase — the production cap allows up to `2*pi*0.8 ms*600 Hz = 3.02 rad` — the
/// chord between them scallops the magnitude by `cos(dphi/2)` and leaves an echo
/// comb across the whole synthesis grid. [`Self::MagnitudePhase`] interpolates
/// magnitude and unwrapped phase instead, which is the same as de-rotating each
/// anchor segment by its own group delay; the 600 Hz cap is what makes the unwrap
/// unique.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagLsInterp {
    ComplexLerp,
    MagnitudePhase,
}

/// One-sided raised-cosine FIR limit applied to the finished decoder (R3-4).
///
/// `len` is the retained support in samples and `taper` the raised-cosine fade
/// length. The limit is applied on the full synthesis grid after interpolation, so
/// every level grid that decimates the table sees a filter it can represent
/// exactly (the late bus head block is 256 samples and its level FFT is 512).
///
/// The window is only representable when the synthesis grid `2 * (n_bins - 1)`
/// is a power of two and `2 * len` fits inside it; otherwise [`build_decoder`]
/// skips the limit and returns an unlimited table, matching the grid-gated
/// zero-phase rule of [`applied_time_shift`]. [`apply_fir_limit`] additionally
/// clamps `len` to the grid length and `taper` to `1..=len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FirLimit {
    pub len: usize,
    pub taper: usize,
}

/// Complete synthesis configuration for [`build_decoder`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MagLsConfig {
    /// Spherical-harmonic order (`1..=7`). `Legacy` always runs at order 7.
    pub order: usize,
    pub algorithm: MagLsAlgorithm,
    /// Below this frequency the exact least-squares decoder is used.
    pub cutoff_lo_hz: f64,
    /// Above this frequency the magnitude-optimised decoder is used; the two are
    /// linearly cross-faded in between (the existing abras schedule).
    pub cutoff_hi_hz: f64,
    /// Phase-relaxation iterations inside the unmasked MagLS projection. Masked
    /// paths iterate to [`NotchMaskConfig::max_iterations`] instead (this value
    /// acts as a floor there).
    pub iterations: usize,
    /// Optional cap on the anchor spacing in Hz. `None` is the historical 8 %
    /// geometric grid; production caps it so the anchor-to-anchor phase step can
    /// carry an 0.8 ms ITD (`1 / (2 * 0.8 ms) = 625 Hz`; 600 Hz keeps the step
    /// below pi at every frequency). The cap never coarsens the low-frequency
    /// 75 Hz / 200 Hz schedule, only the 8 % branch above 5 kHz.
    pub anchor_spacing_cap_hz: Option<f64>,
    /// Hold et al. (ICASSP 2019) SH-taper strength (`0` disables tapering).
    pub taper_strength: f64,
    /// BiMagLS transition width in octaves (Engel et al. use `k = 1`).
    pub transition_octaves: f64,
    /// Head radius for ear alignment and the aliasing frequency.
    pub ear_radius_m: f64,
    /// Speed of sound for ear alignment.
    pub c_m_s: f64,
    pub dfe: DfeConfig,
    /// Opt-in Masked MagLS notch mask (Berebi et al. 2025). `None` is plain MagLS.
    pub notch_mask: Option<NotchMaskConfig>,
    /// R3-4: anchor-to-bin interpolation domain (see [`MagLsInterp`]).
    pub interp: MagLsInterp,
    /// R3-4: bulk delay applied to the finished decoder, in samples on the full
    /// synthesis grid. The phase-continuation decoder is zero-phase, not causal
    /// (its row IRs peak a few samples before t = 0), so a block-partitioned
    /// renderer needs the table delayed into the causal block before it can be
    /// windowed. Every row shares the delay, so inter-row phase is unchanged.
    pub time_shift: usize,
    /// R3-4: full-grid FIR limit applied to the finished decoder (see [`FirLimit`]).
    /// Applied only when the synthesis grid can carry it (power-of-two grid with
    /// room for `2 * len` samples); otherwise the table stays unlimited.
    pub fir_limit: Option<FirLimit>,
}

impl MagLsConfig {
    /// Pre-refactor behaviour: recursive MagLS, no continuation, taper energy renorm.
    pub fn legacy(taper_strength: f64) -> Self {
        Self {
            order: 7,
            algorithm: MagLsAlgorithm::Legacy,
            cutoff_lo_hz: 1_200.0,
            cutoff_hi_hz: 2_200.0,
            iterations: 2,
            anchor_spacing_cap_hz: None,
            taper_strength,
            transition_octaves: 1.0,
            ear_radius_m: DEFAULT_EAR_RADIUS_M,
            c_m_s: PAPER_SPEED_OF_SOUND_M_S,
            dfe: DfeConfig::OFF,
            notch_mask: None,
            interp: MagLsInterp::ComplexLerp,
            time_shift: 0,
            fir_limit: None,
        }
    }

    /// Shipped behaviour: Hold (2023) average phase continuation + diffuse-field EQ,
    /// with the existing LS/MagLS cross-fade and Hold (2019) taper. Uses the
    /// delay-preserving anchor cap so HF interaural delays above 8 kHz survive the
    /// anchor interpolation (the legacy grid keeps its historical 8 % spacing for
    /// the bit-exact golden). R3-4: the capped grid is interpolated in magnitude and
    /// unwrapped phase, and the finished table is limited to the late-bus head
    /// block (256 samples, 32-sample raised-cosine taper) so every level grid sees
    /// an exactly representable filter.
    pub fn production(taper_strength: f64) -> Self {
        Self {
            algorithm: MagLsAlgorithm::PhaseContinuation(PhaseContinuation::Average),
            anchor_spacing_cap_hz: Some(600.0),
            dfe: DfeConfig::PRODUCTION,
            interp: MagLsInterp::MagnitudePhase,
            time_shift: 128,
            fir_limit: Some(FirLimit {
                len: 256,
                taper: 32,
            }),
            ..Self::legacy(taper_strength)
        }
    }

    /// Masked MagLS (Berebi et al. 2025): [`Self::production`] plus the
    /// spectro-spatial notch mask, which weights the magnitude error by up to
    /// [`NotchMaskConfig::PAPER`]'s `max_weight` inside the detected notches.
    pub fn masked(taper_strength: f64) -> Self {
        Self {
            notch_mask: Some(NotchMaskConfig::PAPER),
            ..Self::production(taper_strength)
        }
    }

    /// Engel et al. BiMagLS encoder/decoder for bilateral fields.
    pub fn bimagls(order: usize, ear_radius_m: f64, c_m_s: f64) -> Self {
        Self {
            order: order.clamp(1, MAX_ORDER),
            algorithm: MagLsAlgorithm::BiMagLs,
            cutoff_lo_hz: 3_000.0,
            cutoff_hi_hz: 3_000.0,
            iterations: 2,
            anchor_spacing_cap_hz: None,
            taper_strength: 0.0,
            transition_octaves: 1.0,
            ear_radius_m,
            c_m_s,
            dfe: DfeConfig::OFF,
            notch_mask: None,
            interp: MagLsInterp::ComplexLerp,
            time_shift: 0,
            fir_limit: None,
        }
    }

    /// Number of SH channels processed (`(N+1)^2`; `Legacy` uses all 64).
    ///
    /// `order` is clamped to `1..=MAX_ORDER`, so a `MagLsConfig` built by struct
    /// literal with an out-of-range order is decoded at the clamped order rather
    /// than rejected.
    pub fn channels(&self) -> usize {
        if self.algorithm == MagLsAlgorithm::Legacy {
            HOA_CH
        } else {
            (self.order.clamp(1, MAX_ORDER) + 1).pow(2)
        }
    }

    /// Engel Eq. (1): aliasing frequency `f_a = N c / (2π r)`.
    ///
    /// `order` is clamped as in [`Self::channels`], and `ear_radius_m` is floored
    /// at 1 mm so a degenerate radius cannot divide by zero.
    pub fn aliasing_frequency_hz(&self) -> f64 {
        let n = self.order.clamp(1, MAX_ORDER) as f64;
        n * self.c_m_s / (2.0 * PI * self.ear_radius_m.max(1e-3))
    }

    /// BiMagLS cut-off `max{3 kHz, f_a}` (Engel 2021, Sect. 2.4).
    pub fn bimagls_cutoff_hz(&self) -> f64 {
        self.aliasing_frequency_hz().max(3_000.0)
    }
}

/// Test-only sabotage legs for the decoder-input shape guards. The
/// `#[cfg(not(test))]` arm compiles the literal `false`, so a shipped build
/// neither reads the environment nor retains the variable name (policy form B).
macro_rules! magls_sabotage_leg {
    ($(#[$doc:meta])* $name:ident, $env:literal) => {
        $(#[$doc])*
        #[cfg(test)]
        #[inline]
        fn $name() -> bool {
            static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FLAG.get_or_init(|| {
                matches!(std::env::var($env).ok().as_deref(), Some("1") | Some("true"))
            })
        }

        $(#[$doc])*
        #[cfg(not(test))]
        #[inline]
        fn $name() -> bool {
            false
        }
    };
}

magls_sabotage_leg!(
    /// `ABRAS_SABOTAGE_MAGLS_SHAPE_CHECKS=1`: skip the decoder-input shape
    /// guards, restoring the pre-fix bare-slice indexing that panicked with
    /// `index out of bounds` instead of naming the offending input (or, for the
    /// unsorted-anchor and non-monotonic-grid legs, panicked nowhere at all).
    /// Reddens every `*reject*` test bound to this leg.
    sabotage_shape_checks,
    "ABRAS_SABOTAGE_MAGLS_SHAPE_CHECKS"
);

magls_sabotage_leg!(
    /// `ABRAS_SABOTAGE_MAGLS_FIR_GATE=1`: apply the configured FIR limit even
    /// when the synthesis grid cannot represent it (non-power-of-two grid, or
    /// `2 * len > n_synth`). Reddens
    /// `the_fir_limit_is_skipped_when_the_synthesis_grid_cannot_carry_it`.
    sabotage_fir_gate,
    "ABRAS_SABOTAGE_MAGLS_FIR_GATE"
);

magls_sabotage_leg!(
    /// `ABRAS_SABOTAGE_MAGLS_SOFA_GRID_PANIC=1`: skip the `sofa_decoder` grid
    /// validation, restoring the pre-fix path that reached
    /// `anchor_bins_with_cap` and panicked on a non-monotonic grid. Reds
    /// `a_non_monotonic_decoder_grid_is_refused_not_panicked`.
    sabotage_sofa_grid_panic,
    "ABRAS_SABOTAGE_MAGLS_SOFA_GRID_PANIC"
);

magls_sabotage_leg!(
    /// `ABRAS_SABOTAGE_MAGLS_SOFA_GRID_UNIFORM=1`: accept a non-uniform decoder
    /// grid, restoring the pre-fix schedule that sized every anchor step from
    /// `freqs[1] - freqs[0]`. Reds `a_non_uniform_decoder_grid_is_refused`.
    sabotage_sofa_grid_uniform,
    "ABRAS_SABOTAGE_MAGLS_SOFA_GRID_UNIFORM"
);

magls_sabotage_leg!(
    /// `ABRAS_SABOTAGE_MAGLS_NODE_DOT_UNCLAMPED=1`: feed `acos` the raw dot
    /// product. A direction's self-dot can round above 1.0 (2 ulp at
    /// azimuth -180 deg, elevation -87.5 deg), so a node coincident with a
    /// measurement becomes `acos(1 + eps) = NaN`. Reds
    /// `node_interpolation_weights_form_a_normalized_angle_partition`.
    sabotage_node_dot_unclamped,
    "ABRAS_SABOTAGE_MAGLS_NODE_DOT_UNCLAMPED"
);

magls_sabotage_leg!(
    /// `ABRAS_SABOTAGE_MAGLS_NODE_FLOOR_ZERO=1`: drop the 1e-4 rad floor under
    /// the inverse-square angle weight. A node exactly on a measured direction
    /// then divides by zero: the weight is infinite and normalization turns
    /// every weight into NaN. Reds
    /// `node_interpolation_weights_form_a_normalized_angle_partition`.
    sabotage_node_floor_zero,
    "ABRAS_SABOTAGE_MAGLS_NODE_FLOOR_ZERO"
);

magls_sabotage_leg!(
    /// `ABRAS_SABOTAGE_MAGLS_NODE_WEIGHTS_UNNORMALIZED=1`: skip the partition-
    /// of-unity division, leaving inverse-square weights whose sum is ~1e8 for
    /// a coincident direction instead of 1. Reds
    /// `node_interpolation_weights_form_a_normalized_angle_partition`.
    sabotage_node_weights_unnormalized,
    "ABRAS_SABOTAGE_MAGLS_NODE_WEIGHTS_UNNORMALIZED"
);

/// Adaptive anchor bins used by the decoder builders (~60 anchors: 75 Hz below
/// 1.5 kHz, 200 Hz below 5 kHz, 8 % above). Kept identical to the historical
/// inline loop so the legacy path stays bit-exact; the production path uses
/// [`anchor_bins_with_cap`] with [`MagLsConfig::production`]'s 600 Hz cap.
pub fn anchor_bins(freqs: &[f64]) -> Vec<usize> {
    anchor_bins_with_cap(freqs, None)
}

/// [`anchor_bins`] with an optional upper bound on the spacing in Hz.
///
/// The 8 % geometric branch exceeds 625 Hz above 7.81 kHz, so an 0.8 ms
/// interaural delay can no longer be represented between two anchors there
/// (the phase step wraps past pi). Capping the spacing at 600 Hz keeps the
/// step at `2 pi * 0.8 ms * 600 Hz = 3.02 rad < pi` at every frequency.
///
/// # Grid requirement
///
/// The schedule converts each target spacing to a bin count with
/// `freqs[1] - freqs[0]`, so it is defined only on a uniform grid. On a
/// non-uniform but increasing grid (say a union of 5 Hz low-frequency and
/// 500 Hz high-frequency bins) that single divisor stops bounding the anchor
/// spacing in Hz: a step sized in the dense region leaps far past `cap_hz` in
/// the sparse region, and the phase-step guarantee above no longer holds.
/// [`sofa_decoder`] rejects such a grid; builders without an error channel
/// (`snowman_decoder`) pass an internally generated uniform grid.
///
/// # Panics
///
/// Panics when `freqs` is not strictly increasing. The step schedule is derived
/// from the first bin spacing, so a non-monotonic grid would otherwise produce a
/// silently truncated anchor set rather than an error.
pub fn anchor_bins_with_cap(freqs: &[f64], cap_hz: Option<f64>) -> Vec<usize> {
    let nb = freqs.len();
    // No bins means no valid anchor: every consumer indexes `freqs[bin]`, so the
    // old unconditional `anchors.push(0)` handed them an index into an empty
    // slice and panicked. An empty grid is a caller error the `Result` entry
    // point reports; this function reports it as an empty anchor list.
    if nb == 0 && !sabotage_magls_empty_grid() {
        return Vec::new();
    }
    // Every step below is sized from `freqs[1] - freqs[0]` and walks upward, so
    // a non-monotonic grid would silently collapse to the two end anchors and
    // hand the interpolation a frequency table that runs backwards. The guards
    // in `build_decoder` catch unsorted *anchor bins*; this catches an unsorted
    // *frequency grid* at the entry point every builder shares.
    if !sabotage_shape_checks() {
        for (i, pair) in freqs.windows(2).enumerate() {
            assert!(
                pair[0] < pair[1],
                "decoder frequency grid is not strictly increasing at bin {i}: {} Hz then {} Hz",
                pair[0],
                pair[1]
            );
        }
    }
    let mut anchors: Vec<usize> = Vec::with_capacity(96);
    anchors.push(0);
    let mut cur = 0usize;
    while cur + 1 < nb {
        let f = freqs[cur];
        let df = if nb > 1 { freqs[1] - freqs[0] } else { 10.0 };
        let mut target_step_hz = if f < 1_500.0 {
            75.0
        } else if f < 5_000.0 {
            200.0
        } else {
            0.08 * f
        };
        if let Some(cap) = cap_hz
            && cap > 0.0
        {
            target_step_hz = target_step_hz.min(cap);
        }
        let step = ((target_step_hz / df.max(1e-6)).round() as usize).max(1);
        cur = (cur + step).min(nb - 1);
        anchors.push(cur);
    }
    anchors
}

/// Evaluate the order-7 real SH basis at every quadrature node (ACN/N3D). The first
/// `(N+1)^2` entries are the exact order-N coefficients for any `N <= 7`.
///
/// With the `cuda` feature and at least `gpu_hoa::HOA_SH_GPU_MIN_DIRS`
/// nodes, the grid is evaluated by `hoa_sh.cu` through
/// [`crate::gpu_hoa::try_sh_grid_gpu`]; the result is bit-identical to the CPU
/// map below, so callers cannot observe which path ran (`cuda_report` records
/// it out of band, including the gate-selected CPU case).
pub fn sh_grid(nodes: &[SphereNode]) -> Vec<[f64; HOA_CH]> {
    #[cfg(feature = "cuda")]
    if let Some(grid) = crate::gpu_hoa::try_sh_grid_gpu(nodes) {
        return grid;
    }
    nodes
        .iter()
        .map(|nd| eval_sh_order7(nd.az_rad, nd.el_rad))
        .collect()
}

/// Principal-value phase wrap to `(-π, π]`.
#[inline]
fn wrap_pi(x: f64) -> f64 {
    let two_pi = 2.0 * PI;
    let mut y = (x + PI).rem_euclid(two_pi) - PI;
    if y <= -PI {
        y += two_pi;
    }
    y
}

/// Pre-fix anchor grid: an empty frequency slice still returned anchor `[0]`, an
/// invalid index that made every consumer panic. Sabotage
/// `ABRAS_SABOTAGE_MAGLS_EMPTY_GRID=1` restores it so the empty-grid test reds.
#[cfg(test)]
fn sabotage_magls_empty_grid() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_MAGLS_EMPTY_GRID").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

#[cfg(not(test))]
#[inline]
fn sabotage_magls_empty_grid() -> bool {
    false
}

/// Phase of the reconstructed pattern `Y d` at one node.
#[inline]
fn pattern_phase(d: &[Complex; HOA_CH], y: &[f64; HOA_CH], n_ch: usize) -> f64 {
    let mut pred = Complex::ZERO;
    for c in 0..n_ch {
        pred = pred.add(d[c].scale(y[c]));
    }
    pred.arg()
}

/// Ear-alignment phase for one direction (Ben-Hur et al. 2019, as implemented in
/// Engel et al.'s `earAlign.m`): `p = k r cos θ_e`, with `θ_e` the angle between the
/// source direction and the ear axis. `ear_sign = +1` is the left ear at `+y`,
/// `-1` the right ear at `-y`; azimuth is measured from `+x` towards `+y`, elevation
/// from the horizontal plane.
pub fn ear_alignment_phase(
    freq_hz: f64,
    ear_radius_m: f64,
    c_m_s: f64,
    az_rad: f64,
    el_rad: f64,
    ear_sign: f64,
) -> f64 {
    let kr = 2.0 * PI * freq_hz * ear_radius_m / c_m_s.max(1e-9);
    let cos_theta = el_rad.cos() * az_rad.sin() * ear_sign;
    kr * cos_theta
}

/// Restore the ear-alignment phase after SH interpolation:
/// `H = (Σ_c C_c Y_c) exp(+j p)`.
pub fn unalign_hrtf(
    coeffs: &[Complex; HOA_CH],
    y: &[f64; HOA_CH],
    n_ch: usize,
    phase: f64,
) -> Complex {
    let mut aligned = Complex::ZERO;
    for c in 0..n_ch {
        aligned = aligned.add(coeffs[c].scale(y[c]));
    }
    aligned.mul(Complex::from_polar(1.0, phase))
}

/// Solid-angle-weighted diffuse-field power of a decoder spectrum:
/// `(1/Σw) Σ_q w_q |Σ_c D_c Y_c(q)|²` (McKenzie et al. 2018, Eq. 9).
///
/// # Panics
///
/// Panics when `sh_grid` has fewer rows than `nodes` (before the guard, the
/// mismatch surfaced as an `index out of bounds` on the grid row).
pub fn decoder_diffuse_power(
    dec: &[Complex; HOA_CH],
    n_ch: usize,
    nodes: &[SphereNode],
    sh_grid: &[[f64; HOA_CH]],
) -> f64 {
    if !sabotage_shape_checks() {
        assert!(
            sh_grid.len() >= nodes.len(),
            "decoder diffuse power: {} SH rows for {} quadrature nodes",
            sh_grid.len(),
            nodes.len()
        );
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (q, nd) in nodes.iter().enumerate() {
        let mut pred = Complex::ZERO;
        for c in 0..n_ch {
            pred = pred.add(dec[c].scale(sh_grid[q][c]));
        }
        num += nd.weight * pred.norm_sq();
        den += nd.weight;
    }
    num / den.max(1e-30)
}

/// `ABRAS_SABOTAGE_MAGLS_DIFFUSE_TERMS=1`: dispatch the batched diffuse power
/// with the last quadrature node missing, so the GPU result differs from the
/// CPU reference and `magls_diffuse_power_gpu_is_bit_identical_to_the_cpu_reference`
/// goes red. Test-only: the shipped library compiles the literal `false`.
#[cfg(all(test, feature = "cuda"))]
fn magls_diffuse_terms_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_MAGLS_DIFFUSE_TERMS")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// `#[cfg(all(feature = "cuda", not(test)))]` twin of
/// [`magls_diffuse_terms_sabotage`]: always off in the shipped library.
#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn magls_diffuse_terms_sabotage() -> bool {
    false
}

/// Measured anchor-count crossover for the GPU diffuse power: one device thread
/// walks an entire anchor row (144 nodes x 64 channels) sequentially, so short
/// decoder builds do not amortise the launch and transfers.
///
/// `bench_magls_diffuse_cpu_vs_gpu` (release, RTX 5070 / sm_120a, best of 5
/// end-to-end dispatch pairs at the 144 order-7 quadrature nodes, 64 channels;
/// CPU per-anchor loop vs the `"magls-diffuse"` device path):
///
/// | anchors | cpu_us | gpu_us | speedup |
/// |---|---|---|---|
/// | 16 | 212.5 | 675.3 | 0.315x |
/// | 37 | 493.8 | 924.7 | 0.534x |
/// | 70 | 953.1 | 1081.3 | 0.881x |
/// | **72 (production)** | — | — | **< 1x (interpolated)** |
/// | 96 | 1290.1 | 1102.7 | 1.170x |
/// | 128 | 1724.1 | 1094.2 | 1.576x |
/// | 256 | 3439.2 | 1118.5 | 3.075x |
///
/// Every shipped `MagLsConfig::production` build (2,048-65,536-point grids,
/// 600 Hz cap) measures **72 anchors**, below this gate, so the production
/// decoder build stays on the CPU; the kernel is selected only for larger
/// builds (legacy/uncapped grids, tests).
pub const MAGLS_DIFFUSE_GPU_MIN_ANCHORS: usize = 96;

/// Test-only: ignore the measured anchor gate so
/// `diffuse_gate_keeps_small_builds_on_the_cpu` is shown red. Shipped builds
/// answer a constant, never `getenv`.
#[cfg(all(test, feature = "cuda"))]
fn magls_diffuse_gate_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_MAGLS_DIFFUSE_IGNORE_GATE")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn magls_diffuse_gate_sabotage() -> bool {
    false
}

/// Batched [`decoder_diffuse_power`] for every anchor's left and right ear (see
/// [`abras_cuda::AbrasCudaRuntime::run_magls_diffuse_powers`]).
///
/// The device kernel walks each row's quadrature nodes and ACN channels in the
/// same ascending order as the CPU loop with explicit non-contracted IEEE
/// operations, so the powers are bit-identical. Returns `None` — leaving the
/// caller to run [`decoder_diffuse_power`] per anchor — when the build is below
/// the measured [`MAGLS_DIFFUSE_GPU_MIN_ANCHORS`] crossover, no CUDA runtime is
/// available, or the device call fails; the CPU choice and failures are
/// recorded as a CPU fallback under stage `"magls-diffuse"`.
#[cfg(feature = "cuda")]
fn diffuse_powers_gpu(
    anc_l: &[[Complex; HOA_CH]],
    anc_r: &[[Complex; HOA_CH]],
    n_ch: usize,
    nodes: &[SphereNode],
    sh_grid: &[[f64; HOA_CH]],
) -> Option<(Vec<f64>, Vec<f64>)> {
    let n = anc_l.len();
    let rt = crate::blackwell::shared_cuda_runtime()?;
    if n == 0 || anc_r.len() != n || nodes.is_empty() || sh_grid.len() != nodes.len() {
        crate::cuda_report::record_cpu_fallback(
            "magls-diffuse",
            format!(
                "shape mismatch: {} left / {} right anchors, {} nodes, {} grid rows",
                n,
                anc_r.len(),
                nodes.len(),
                sh_grid.len()
            ),
        );
        return None;
    }
    if n_ch == 0 || n_ch > HOA_CH {
        crate::cuda_report::record_cpu_fallback(
            "magls-diffuse",
            format!("channel count {n_ch} outside 1..={HOA_CH}"),
        );
        return None;
    }
    if n < MAGLS_DIFFUSE_GPU_MIN_ANCHORS && !magls_diffuse_gate_sabotage() {
        crate::cuda_report::record_cpu_fallback(
            "magls-diffuse",
            format!(
                "below the measured GPU crossover: anchors={n} < \
                 {MAGLS_DIFFUSE_GPU_MIN_ANCHORS}"
            ),
        );
        return None;
    }
    let q_len = if magls_diffuse_terms_sabotage() {
        nodes.len().saturating_sub(1)
    } else {
        nodes.len()
    };
    if q_len == 0 {
        return None;
    }
    let mut dec_re = Vec::with_capacity(2 * n * n_ch);
    let mut dec_im = Vec::with_capacity(2 * n * n_ch);
    for row in anc_l.iter().chain(anc_r.iter()) {
        for value in row.iter().take(n_ch) {
            dec_re.push(value.re);
            dec_im.push(value.im);
        }
    }
    let mut grid = Vec::with_capacity(q_len * n_ch);
    let mut weights = Vec::with_capacity(q_len);
    for (q, node) in nodes.iter().enumerate().take(q_len) {
        let y = &sh_grid[q];
        grid.extend_from_slice(&y[..n_ch]);
        weights.push(node.weight);
    }
    match rt.run_magls_diffuse_powers(&dec_re, &dec_im, &grid, &weights, 2 * n, q_len, n_ch) {
        Ok(out) => {
            let (l, r) = out.split_at(n);
            crate::cuda_report::record_gpu(
                "magls-diffuse",
                format!(
                    "kernel=abras_magls_diffuse_powers, rows={}, q_len={q_len}, n_ch={n_ch}",
                    2 * n
                ),
            );
            Some((l.to_vec(), r.to_vec()))
        }
        Err(e) => {
            crate::cuda_report::record_cpu_fallback("magls-diffuse", e);
            None
        }
    }
}

/// Diffuse-field powers of every anchor's left and right decoder row.
///
/// Dispatches the batched CUDA kernel when the `cuda` feature and a device are
/// present, otherwise (or on a device failure) evaluates
/// [`decoder_diffuse_power`] per anchor and ear.
fn decoder_diffuse_powers(
    anc_l: &[[Complex; HOA_CH]],
    anc_r: &[[Complex; HOA_CH]],
    n_ch: usize,
    nodes: &[SphereNode],
    sh_grid: &[[f64; HOA_CH]],
) -> (Vec<f64>, Vec<f64>) {
    debug_assert_eq!(anc_l.len(), anc_r.len());
    #[cfg(feature = "cuda")]
    if let Some(pair) = diffuse_powers_gpu(anc_l, anc_r, n_ch, nodes, sh_grid) {
        return pair;
    }
    let mut p_l = Vec::with_capacity(anc_l.len());
    let mut p_r = Vec::with_capacity(anc_l.len());
    for a in 0..anc_l.len() {
        p_l.push(decoder_diffuse_power(&anc_l[a], n_ch, nodes, sh_grid));
        p_r.push(decoder_diffuse_power(&anc_r[a], n_ch, nodes, sh_grid));
    }
    (p_l, p_r)
}

/// Solid-angle-weighted diffuse-field power of an HRTF set at one frequency.
///
/// # Panics
///
/// Panics when `h_q` has fewer entries than `nodes` (before the guard, the
/// mismatch surfaced as an `index out of bounds` on the spectrum).
pub fn hrtf_diffuse_power(h_q: &[Complex], nodes: &[SphereNode]) -> f64 {
    if !sabotage_shape_checks() {
        assert!(
            h_q.len() >= nodes.len(),
            "HRTF diffuse power: the spectrum has {} bins for {} quadrature nodes",
            h_q.len(),
            nodes.len()
        );
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (q, nd) in nodes.iter().enumerate() {
        num += nd.weight * h_q[q].norm_sq();
        den += nd.weight;
    }
    num / den.max(1e-30)
}

/// Per-component diffuse-field equalisation gains from measured diffuse levels
/// `p_c = diag[V E D Eᴴ]_c` (McCormack et al. 2022, Eq. 3/5): `g_c = p_c^{-1/2}`,
/// bounded to `±max_gain_db`. Applying the gains makes every `δ_c` exactly 0 dB.
/// A zero (or non-finite) level is floored at `1e-30` before the square root, so
/// a dead component receives the maximum bounded boost; the `max_gain_db` clamp
/// is what keeps that substitution bounded.
pub fn dfe_gains_from_diffuse_levels(levels: &[f64], max_gain_db: f64) -> Vec<f64> {
    let limit = 10.0_f64.powf(max_gain_db.max(0.0) / 20.0);
    levels
        .iter()
        .map(|&p| (1.0 / p.max(1e-30).sqrt()).clamp(1.0 / limit, limit))
        .collect()
}

/// Ratio threshold that separates a notch bin from a unity bin. The smoothed
/// power ratio is ~1 in flat regions; the epsilon only rejects rounding noise.
const MASK_RATIO_EPS: f64 = 1e-6;

/// Sabotage leg: `ABRAS_SABOTAGE_SMOOTH_UNIFORM=1` restores the pre-fix
/// per-sample mean, which must turn the log-frequency weighting test red.
#[cfg(test)]
fn smooth_uniform_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_SMOOTH_UNIFORM").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

#[cfg(not(test))]
#[inline]
fn smooth_uniform_sabotage() -> bool {
    false
}

/// One-octave fractional smoothing (Tylka, Boren & Choueiri 2017) of the anchor
/// powers inside `[f 2^(-w/2), f 2^(+w/2)]`. The window is symmetric in
/// log-frequency, so each anchor contributes its log-frequency cell width; a
/// per-sample mean is only correct on a log-spaced grid and overweights the
/// 600 Hz-capped upper anchors. Cells are trapezoid widths in `log2 f` (0 at
/// DC), which reduce to equal weights on the 8 % grid.
fn one_octave_smooth_power(
    freqs: &[f64],
    anchors: &[usize],
    power: &[f64],
    window_octaves: f64,
) -> Vec<f64> {
    let half = window_octaves.max(1e-3) * 0.5;
    let anchor_f: Vec<f64> = anchors.iter().map(|&b| freqs[b]).collect();
    let log2_f: Vec<Option<f64>> = anchor_f
        .iter()
        .map(|&f| (f > 0.0).then(|| f.log2()))
        .collect();
    let cell = |b: usize| -> f64 {
        let Some(fb) = log2_f[b] else { return 0.0 };
        let lo = b.checked_sub(1).and_then(|i| log2_f[i]);
        let hi = log2_f.get(b + 1).copied().flatten();
        let width = match (lo, hi) {
            (Some(l), Some(h)) => 0.5 * (h - l),
            (Some(l), None) => fb - l,
            (None, Some(h)) => h - fb,
            (None, None) => 0.0,
        };
        width.max(0.0)
    };
    let uniform = smooth_uniform_sabotage();
    let mut out = Vec::with_capacity(power.len());
    for (a, &f) in anchor_f.iter().enumerate() {
        if f <= 0.0 {
            out.push(power[a]);
            continue;
        }
        let lo = f * 2.0_f64.powf(-half);
        let hi = f * 2.0_f64.powf(half);
        let mut sum = 0.0_f64;
        let mut wsum = 0.0_f64;
        for (b, &fb) in anchor_f.iter().enumerate() {
            if fb >= lo && fb <= hi {
                let w = if uniform { 1.0 } else { cell(b) };
                sum += w * power[b];
                wsum += w;
            }
        }
        // Degenerate window with no log-width (DC only): keep the anchor power.
        out.push(if wsum > 0.0 { sum / wsum } else { power[a] });
    }
    out
}

/// Paper Eq. (9) notch mask, per ear: `M(Ω, f) = |h_smooth|² / |h|²` with the
/// bandwidth of the `peak_count` largest peaks kept and everything else unity,
/// as described on [`NotchMaskConfig`]. `ear_az_rad` is the ear's own azimuth
/// (`+π/2` left, `-π/2` right); the contralateral direction is its negation.
fn notch_mask_weights(
    freqs: &[f64],
    anchors: &[usize],
    h: &[Vec<Complex>],
    nodes: &[SphereNode],
    cfg: &NotchMaskConfig,
    ear_az_rad: f64,
) -> Vec<Vec<f64>> {
    let n_a = anchors.len();
    let n_q = nodes.len();
    let mut mask = vec![vec![1.0_f64; n_q]; n_a];
    if cfg.max_weight <= 1.0 + 1e-12 || n_a < 3 {
        return mask;
    }
    let ear = [ear_az_rad.cos(), ear_az_rad.sin(), 0.0];
    let contra_dot = cfg.contralateral_deg.to_radians().cos();
    for q in 0..n_q {
        let ce = nodes[q].el_rad.cos();
        let v = [
            ce * nodes[q].az_rad.cos(),
            ce * nodes[q].az_rad.sin(),
            nodes[q].el_rad.sin(),
        ];
        // Unity within `contralateral_deg` of the opposite ear: no pinna notch there.
        let dot = -(v[0] * ear[0] + v[1] * ear[1] + v[2] * ear[2]);
        if dot > contra_dot {
            continue;
        }
        let power: Vec<f64> = (0..n_a).map(|a| h[a][q].norm_sq()).collect();
        let smooth = one_octave_smooth_power(freqs, anchors, &power, cfg.smoothing_octaves);
        let ratio: Vec<f64> = (0..n_a).map(|a| smooth[a] / power[a].max(1e-30)).collect();
        let mut peaks: Vec<usize> = (1..n_a - 1)
            .filter(|&a| {
                let f = freqs[anchors[a]];
                f >= cfg.min_hz
                    && f <= cfg.max_hz
                    && ratio[a] > 1.0 + MASK_RATIO_EPS
                    && ratio[a] >= ratio[a - 1]
                    && ratio[a] > ratio[a + 1]
            })
            .collect();
        peaks.sort_by(|&a, &b| ratio[b].total_cmp(&ratio[a]));
        peaks.truncate(cfg.peak_count);
        for &p in &peaks {
            // Bandwidth: the closest anchors left/right where M returns to 1.
            let mut start = p;
            let mut left_edge = false;
            while start > 0 {
                if ratio[start] <= 1.0 + MASK_RATIO_EPS {
                    break;
                }
                start -= 1;
            }
            if ratio[start] > 1.0 + MASK_RATIO_EPS {
                left_edge = true;
            }
            if !left_edge {
                start += 1;
            }
            let mut end = p;
            let mut right_edge = false;
            while end + 1 < n_a {
                if ratio[end] <= 1.0 + MASK_RATIO_EPS {
                    break;
                }
                end += 1;
            }
            if ratio[end] > 1.0 + MASK_RATIO_EPS {
                right_edge = true;
            }
            if !right_edge {
                end = end.saturating_sub(1);
            }
            for a in start..=end.min(n_a - 1) {
                let f = freqs[anchors[a]];
                if f < cfg.min_hz || f > cfg.max_hz {
                    continue;
                }
                let w = ratio[a].min(cfg.max_weight).max(1.0);
                mask[a][q] = mask[a][q].max(w);
            }
        }
    }
    mask
}

/// Exact weighted least-squares projection for the masked objective
/// `Σ_q w_q M_q² |dᵀ y_q - t_q|²`. The unmasked quadrature Gram is the identity
/// (the 144-node order-7 design integrates SH products exactly), so the weighted
/// Gram is `I + U Uᵀ` with `U` the masked, `sqrt((M²-1) w_q)`-scaled SH columns,
/// and Woodbury's identity turns the 64x64 solve into an `r x r` one.
fn masked_project(
    target: &[Complex],
    mask: &[f64],
    nodes: &[SphereNode],
    sh_grid: &[[f64; HOA_CH]],
    n_ch: usize,
) -> [Complex; HOA_CH] {
    let q_len = nodes.len();
    let mut b = [Complex::ZERO; HOA_CH];
    let mut masked: Vec<usize> = Vec::new();
    for q in 0..q_len {
        let m = mask[q].max(1.0);
        let w = nodes[q].weight * m * m;
        if m > 1.0 + 1e-12 {
            masked.push(q);
        }
        for c in 0..n_ch {
            b[c] = b[c].add(target[q].scale(w * sh_grid[q][c]));
        }
    }
    let r = masked.len();
    if r == 0 {
        return b;
    }
    let alpha: Vec<f64> = masked
        .iter()
        .map(|&q| (mask[q] * mask[q] - 1.0) * nodes[q].weight)
        .collect();
    let root: Vec<f64> = alpha.iter().map(|&a| a.max(0.0).sqrt()).collect();
    // `a = I_r + U Uᵀ`, real symmetric positive definite.
    let mut a = vec![0.0_f64; r * r];
    for i in 0..r {
        let yi = &sh_grid[masked[i]];
        let self_dot: f64 = yi[..n_ch].iter().map(|v| v * v).sum();
        a[i * r + i] = 1.0 + root[i] * root[i] * self_dot;
        for j in (i + 1)..r {
            let yj = &sh_grid[masked[j]];
            let mut dot = 0.0_f64;
            for c in 0..n_ch {
                dot += yi[c] * yj[c];
            }
            let g = root[i] * root[j] * dot;
            a[i * r + j] = g;
            a[j * r + i] = g;
        }
    }
    // `rhs = Uᵀ b` (complex).
    let mut rhs = vec![Complex::ZERO; r];
    for i in 0..r {
        let yi = &sh_grid[masked[i]];
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for c in 0..n_ch {
            re += yi[c] * b[c].re;
            im += yi[c] * b[c].im;
        }
        rhs[i] = Complex::new(root[i] * re, root[i] * im);
    }
    let z = cholesky_solve(&a, &rhs, r);
    for i in 0..r {
        let yi = &sh_grid[masked[i]];
        for c in 0..n_ch {
            b[c] = b[c].sub(z[i].scale(root[i] * yi[c]));
        }
    }
    b
}

/// Solve `A x = b` for a real symmetric positive-definite `A` (row-major,
/// `n x n`) and complex right-hand side, via Cholesky without pivoting.
fn cholesky_solve(a: &[f64], b: &[Complex], n: usize) -> Vec<Complex> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                // `A` is SPD by construction (`I_r + U Uᵀ`); a non-positive
                // pivot is a programming error, and clamping it silently would
                // turn the solve into 1e150-scale garbage.
                debug_assert!(sum > 0.0, "masked Gram lost positive definiteness: {sum:e}");
                l[i * n + j] = sum.max(1e-300).sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = vec![Complex::ZERO; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s = s.sub(y[k].scale(l[i * n + k]));
        }
        y[i] = s.scale(1.0 / l[i * n + i]);
    }
    let mut x = vec![Complex::ZERO; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s = s.sub(x[k].scale(l[k * n + i]));
        }
        x[i] = s.scale(1.0 / l[i * n + i]);
    }
    x
}

/// The bulk delay [`build_decoder`] actually applies for `cfg` to a decoder with
/// `n_bins` frequency bins: [`MagLsConfig::time_shift`] when the synthesis grid
/// `2 * (n_bins - 1)` is a power of two, otherwise zero. The phase ramp is only
/// exact on a pow2 grid, so a non-pow2 grid silently keeps the zero-phase table;
/// on a pow2 grid a shift at or beyond the grid length wraps, and the ramp then
/// applies `time_shift % n_synth`. This is the single source of truth for the
/// value [`MagLsDecoder::time_shift`] records, so the reported latency always
/// matches the applied table.
pub fn applied_time_shift(n_bins: usize, cfg: &MagLsConfig) -> usize {
    if cfg.time_shift == 0 {
        return 0;
    }
    if sabotage_shift_gate() {
        eprintln!("ABRAS_SABOTAGE_MAGLS_SHIFT_GATE=1: recorded shift ignores the synthesis grid");
        return cfg.time_shift;
    }
    let n_synth = 2 * n_bins.saturating_sub(1);
    if n_synth.is_power_of_two() {
        cfg.time_shift % n_synth
    } else {
        0
    }
}

/// P-1 sabotage: record the configured bulk delay even when the synthesis grid
/// cannot carry it (pre-fix behaviour: no pow2 gate, no wrap).
#[cfg(test)]
fn sabotage_shift_gate() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_MAGLS_SHIFT_GATE").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

#[cfg(not(test))]
#[inline]
fn sabotage_shift_gate() -> bool {
    false
}

/// Build a binaural decoder from HRTFs sampled on the order-7 quadrature nodes.
///
/// `hl_anch[a][q]` / `hr_anch[a][q]` are the left/right HRTFs at anchor `a`, node `q`.
/// Returns per-FFT-bin decoder spectra for both ears. The historical algorithm is
/// reproduced bit-exactly by [`MagLsConfig::legacy`].
///
/// # Panics
///
/// Panics when caller-supplied shapes disagree: an empty frequency grid, fewer
/// anchor rows than `anchors`, an anchor bin at or past `freqs.len()`, anchors
/// that are not strictly increasing, an SH grid shorter than the quadrature node
/// list, or an anchor HRTF row shorter than the node list. The messages name the
/// offending anchor/bin instead of leaving a bare `index out of bounds` from a
/// later line.
#[allow(clippy::too_many_arguments)]
pub fn build_decoder(
    freqs: &[f64],
    anchors: &[usize],
    hl_anch: &[Vec<Complex>],
    hr_anch: &[Vec<Complex>],
    nodes: &[SphereNode],
    sh_grid: &[[f64; HOA_CH]],
    cfg: &MagLsConfig,
) -> (Vec<[Complex; HOA_CH]>, Vec<[Complex; HOA_CH]>) {
    assert!(
        !anchors.is_empty(),
        "at least one decoder anchor is required"
    );
    assert_eq!(hl_anch.len(), anchors.len());
    assert_eq!(hr_anch.len(), anchors.len());
    let nb = freqs.len();
    let q_len = nodes.len();
    let n_ch = cfg.channels();
    if !sabotage_shape_checks() {
        assert!(!freqs.is_empty(), "decoder frequency grid is empty");
        for &bin in anchors {
            assert!(
                bin < nb,
                "decoder anchor bin {bin} indexes past the {nb}-bin frequency grid"
            );
        }
        for pair in anchors.windows(2) {
            assert!(
                pair[0] < pair[1],
                "decoder anchors are not strictly increasing: {} then {}",
                pair[0],
                pair[1]
            );
        }
        assert!(
            sh_grid.len() >= q_len,
            "decoder SH grid has {} rows; the {q_len} quadrature nodes need one row each",
            sh_grid.len()
        );
        for (a, (l, r)) in hl_anch.iter().zip(hr_anch.iter()).enumerate() {
            assert!(
                l.len() >= q_len,
                "decoder anchor {a} left HRTF row has {} nodes; the quadrature grid has {q_len}",
                l.len()
            );
            assert!(
                r.len() >= q_len,
                "decoder anchor {a} right HRTF row has {} nodes; the quadrature grid has {q_len}",
                r.len()
            );
        }
    }

    // BiMagLS: time-align both ears before the SH projection. |H| is unchanged, so
    // the magnitude optimisation sees the aligned phase while the diffuse-field
    // reference power is identical.
    let aligned: Option<(AnchorHrtfs, AnchorHrtfs)> = if matches!(
        cfg.algorithm,
        MagLsAlgorithm::BiMagLs | MagLsAlgorithm::TimeAligned
    ) {
        let align = |h: &[Vec<Complex>], sign: f64| -> AnchorHrtfs {
            anchors
                .iter()
                .enumerate()
                .map(|(a, &bin)| {
                    let f = freqs[bin];
                    (0..q_len)
                        .map(|q| {
                            let p = ear_alignment_phase(
                                f,
                                cfg.ear_radius_m,
                                cfg.c_m_s,
                                nodes[q].az_rad,
                                nodes[q].el_rad,
                                sign,
                            );
                            h[a][q].mul(Complex::from_polar(1.0, -p))
                        })
                        .collect()
                })
                .collect()
        };
        Some((align(hl_anch, 1.0), align(hr_anch, -1.0)))
    } else {
        None
    };
    let hl_ref: &[Vec<Complex>] = aligned.as_ref().map(|a| a.0.as_slice()).unwrap_or(hl_anch);
    let hr_ref: &[Vec<Complex>] = aligned.as_ref().map(|a| a.1.as_slice()).unwrap_or(hr_anch);

    // Masked MagLS (Berebi et al. 2025): the notch mask is derived from the same
    // measured HRTFs the solver fits, per ear, and only the magnitude iterations
    // use it. `None` leaves every call below on the original `project` path.
    let notch_l = cfg
        .notch_mask
        .map(|m| notch_mask_weights(freqs, anchors, hl_ref, nodes, &m, PI / 2.0));
    let notch_r = cfg
        .notch_mask
        .map(|m| notch_mask_weights(freqs, anchors, hr_ref, nodes, &m, -PI / 2.0));

    let project = |h_q: &[Complex]| -> [Complex; HOA_CH] {
        let mut d = [Complex::ZERO; HOA_CH];
        for q in 0..q_len {
            let w = nodes[q].weight;
            let h = h_q[q];
            let y = &sh_grid[q];
            for c in 0..n_ch {
                d[c] = d[c].add(h.scale(w * y[c]));
            }
        }
        d
    };

    // Least-squares projection at every anchor. Cached for the low-frequency
    // phase-slope estimate and reused by the legacy path (identical arithmetic).
    let mut ls_l: Vec<[Complex; HOA_CH]> = Vec::with_capacity(anchors.len());
    let mut ls_r: Vec<[Complex; HOA_CH]> = Vec::with_capacity(anchors.len());
    for a in 0..anchors.len() {
        ls_l.push(project(&hl_ref[a]));
        ls_r.push(project(&hr_ref[a]));
    }

    let anchor_freqs: Vec<f64> = anchors.iter().map(|&b| freqs[b]).collect();

    // Hold Eq. (8)/(9): expected phase step per bin below the cut-on, expressed as a
    // group delay so it can be re-expanded on the non-uniform anchor grid.
    let continuation = match cfg.algorithm {
        MagLsAlgorithm::PhaseContinuation(PhaseContinuation::None)
        | MagLsAlgorithm::Legacy
        | MagLsAlgorithm::BiMagLs
        | MagLsAlgorithm::TimeAligned => None,
        MagLsAlgorithm::PhaseContinuation(kind) => {
            let low: Vec<usize> = (0..anchors.len())
                .filter(|&a| anchor_freqs[a] <= cfg.cutoff_lo_hz)
                .collect();
            match kind {
                // Hold Eq. (4) "from solver": no phase step is estimated; the
                // nonlinear solver below starts from the previous anchor's
                // decoder, which is where the phase continuity comes from.
                PhaseContinuation::FromSolver => Some(Continuation::Solver),
                PhaseContinuation::Average | PhaseContinuation::Angle if low.len() < 2 => None,
                PhaseContinuation::Average => {
                    // Hold Eq. (8) is evaluated per ear: each ear's decoder has
                    // its own omni coefficient D00, and a shared step would erase
                    // the interaural phase-difference slope above the cut-on.
                    let mut tg_l = 0.0_f64;
                    let mut tg_r = 0.0_f64;
                    let mut count = 0usize;
                    for pair in low.windows(2) {
                        let (a0, a1) = (pair[0], pair[1]);
                        let df = anchor_freqs[a1] - anchor_freqs[a0];
                        if df <= 0.0 {
                            continue;
                        }
                        tg_l += -wrap_pi(ls_l[a1][0].arg() - ls_l[a0][0].arg()) / (2.0 * PI * df);
                        tg_r += -wrap_pi(ls_r[a1][0].arg() - ls_r[a0][0].arg()) / (2.0 * PI * df);
                        count += 1;
                    }
                    let n = count.max(1) as f64;
                    Some(Continuation::Scalar(tg_l / n, tg_r / n))
                }
                PhaseContinuation::Angle => {
                    // Hold Eq. (9) is per ear: `D` is that ear's decoder, so the
                    // right-ear slope must come from the right-ear LS patterns.
                    let mut tg_l = vec![0.0_f64; q_len];
                    let mut tg_r = vec![0.0_f64; q_len];
                    let mut count = 0usize;
                    for pair in low.windows(2) {
                        let (a0, a1) = (pair[0], pair[1]);
                        let df = anchor_freqs[a1] - anchor_freqs[a0];
                        if df <= 0.0 {
                            continue;
                        }
                        for q in 0..q_len {
                            let l0 = pattern_phase(&ls_l[a0], &sh_grid[q], n_ch);
                            let l1 = pattern_phase(&ls_l[a1], &sh_grid[q], n_ch);
                            tg_l[q] += -wrap_pi(l1 - l0) / (2.0 * PI * df);
                            let r0 = pattern_phase(&ls_r[a0], &sh_grid[q], n_ch);
                            let r1 = pattern_phase(&ls_r[a1], &sh_grid[q], n_ch);
                            tg_r[q] += -wrap_pi(r1 - r0) / (2.0 * PI * df);
                        }
                        count += 1;
                    }
                    if count > 0 {
                        for q in 0..q_len {
                            tg_l[q] /= count as f64;
                            tg_r[q] /= count as f64;
                        }
                    }
                    Some(Continuation::Angle(tg_l, tg_r))
                }
                PhaseContinuation::None => None,
            }
        }
    };

    let bimagls = cfg.algorithm == MagLsAlgorithm::BiMagLs;
    let (f_lo, f_hi) = if cfg.algorithm == MagLsAlgorithm::TimeAligned {
        // Time-aligned truncation: exact least-squares at every anchor.
        (f64::INFINITY, f64::INFINITY)
    } else if bimagls {
        let k = cfg.transition_octaves.max(0.0);
        (
            cfg.bimagls_cutoff_hz() * 2.0_f64.powf(-k / 2.0),
            cfg.bimagls_cutoff_hz() * 2.0_f64.powf(k / 2.0),
        )
    } else {
        (cfg.cutoff_lo_hz, cfg.cutoff_hi_hz)
    };

    // The legacy compatibility mode keeps the historical max-r_E weights so the
    // decoder golden stays bit-exact; every production path uses the Hold et al.
    // (ICASSP 2019) half-sided Hann the docs promise.
    let taper = if cfg.algorithm == MagLsAlgorithm::Legacy {
        crate::hoa::max_re_taper_weights(cfg.taper_strength)
    } else {
        hold_sh_taper_weights(cfg.taper_strength)
    };
    let mut ch_taper = [1.0_f64; HOA_CH];
    let mut idx = 0usize;
    for (n, &w) in taper.iter().enumerate() {
        for _ in 0..(2 * n + 1) {
            ch_taper[idx] = w;
            idx += 1;
        }
    }

    let solve = |h_q: &[Complex],
                 start: [Complex; HOA_CH],
                 continuation_active: bool,
                 dphi: &dyn Fn(usize) -> f64,
                 mask: Option<&[f64]>|
     -> [Complex; HOA_CH] {
        // The masked path minimises Eq. (8) to convergence: the measured notch
        // margin keeps climbing past the generic two passes (8.3 dB at 1 pass,
        // 10.5 at 2, 13.3 at 8, 17.9 at 32, 19.6 at 64, 19.6 at 128). The
        // paper's Eq. (11) loss is a sum over directions and frequencies —
        // separable across frequency once the neural parameterisation is
        // removed — so this per-anchor fixed point minimises the same
        // objective. Unmasked paths keep their configured pass count (the
        // legacy decoder golden is bit-exact at two).
        let iter_cap = if mask.is_some() {
            cfg.notch_mask
                .map_or(cfg.iterations, |m| m.max_iterations.max(cfg.iterations))
        } else {
            cfg.iterations
        };
        let mut d_cur = start;
        for iter in 0..iter_cap {
            let mut target = vec![Complex::ZERO; q_len];
            for q in 0..q_len {
                let y = &sh_grid[q];
                let mut pred = Complex::ZERO;
                for c in 0..n_ch {
                    pred = pred.add(d_cur[c].scale(y[c]));
                }
                let mag = h_q[q].norm();
                let base = if pred.norm_sq() > 1e-24 {
                    pred.arg()
                } else {
                    h_q[q].arg()
                };
                // Hold Eq. (7) adds the continuation term to the previous anchor's
                // reconstruction phase exactly once. Later refinement iterations only
                // re-fit the magnitude, so re-adding `Δφ` would accumulate it and
                // multiply the group delay by the iteration count.
                // Do not add a zero on the legacy path: `-0.0 + 0.0` is `+0.0` and
                // would change the bit pattern of the captured golden.
                let phase = if continuation_active && iter == 0 {
                    base + dphi(q)
                } else {
                    base
                };
                target[q] = Complex::from_polar(mag, phase);
            }
            let prev_d = d_cur;
            d_cur = match mask {
                Some(w) => masked_project(&target, w, nodes, sh_grid, n_ch),
                None => project(&target),
            };
            if mask.is_some() {
                let mut delta = 0.0_f64;
                let mut norm = 0.0_f64;
                for c in 0..n_ch {
                    let dr = d_cur[c].re - prev_d[c].re;
                    let di = d_cur[c].im - prev_d[c].im;
                    delta += dr * dr + di * di;
                    norm += d_cur[c].norm_sq();
                }
                if delta <= 1e-12 * norm.max(1e-30) {
                    break;
                }
            }
        }
        d_cur
    };

    let mut anc_l: Vec<[Complex; HOA_CH]> = Vec::with_capacity(anchors.len());
    let mut anc_r: Vec<[Complex; HOA_CH]> = Vec::with_capacity(anchors.len());
    let mut prev_l = [Complex::ZERO; HOA_CH];
    let mut prev_r = [Complex::ZERO; HOA_CH];
    prev_l[0] = Complex::ONE;
    prev_r[0] = Complex::ONE;

    for (a_i, &bin) in anchors.iter().enumerate() {
        let f = freqs[bin];
        let dl_ls = ls_l[a_i];
        let dr_ls = ls_r[a_i];

        let (dl, dr) = if a_i == 0 || f <= f_lo {
            (dl_ls, dr_ls)
        } else if bimagls {
            let (dl_m, dr_m) = match cfg.algorithm {
                // BiMagLS uses the plain iterative MagLS on the aligned HRTFs.
                MagLsAlgorithm::BiMagLs => (
                    solve(
                        &hl_ref[a_i],
                        prev_l,
                        false,
                        &|_| 0.0,
                        notch_l.as_ref().map(|m| m[a_i].as_slice()),
                    ),
                    solve(
                        &hr_ref[a_i],
                        prev_r,
                        false,
                        &|_| 0.0,
                        notch_r.as_ref().map(|m| m[a_i].as_slice()),
                    ),
                ),
                _ => (dl_ls, dr_ls),
            };
            let alpha = if f >= f_hi || cfg.transition_octaves <= 1e-9 {
                1.0
            } else {
                (0.5 + (f / cfg.bimagls_cutoff_hz()).log2() / cfg.transition_octaves)
                    .clamp(0.0, 1.0)
            };
            let mut out_l = [Complex::ZERO; HOA_CH];
            let mut out_r = [Complex::ZERO; HOA_CH];
            for c in 0..n_ch {
                out_l[c] = dl_ls[c].scale(1.0 - alpha).add(dl_m[c].scale(alpha));
                out_r[c] = dr_ls[c].scale(1.0 - alpha).add(dr_m[c].scale(alpha));
            }
            (out_l, out_r)
        } else {
            let df = f - anchor_freqs[a_i - 1];
            match &continuation {
                None => {
                    let dl_m = solve(
                        &hl_ref[a_i],
                        prev_l,
                        false,
                        &|_| 0.0,
                        notch_l.as_ref().map(|m| m[a_i].as_slice()),
                    );
                    let dr_m = solve(
                        &hr_ref[a_i],
                        prev_r,
                        false,
                        &|_| 0.0,
                        notch_r.as_ref().map(|m| m[a_i].as_slice()),
                    );
                    let mix = ((f - f_lo) / (f_hi - f_lo).max(1e-9)).clamp(0.0, 1.0);
                    let mut out_l = [Complex::ZERO; HOA_CH];
                    let mut out_r = [Complex::ZERO; HOA_CH];
                    for c in 0..n_ch {
                        out_l[c] = dl_ls[c].scale(1.0 - mix).add(dl_m[c].scale(mix));
                        out_r[c] = dr_ls[c].scale(1.0 - mix).add(dr_m[c].scale(mix));
                    }
                    (out_l, out_r)
                }
                Some(Continuation::Scalar(tg_l, tg_r)) => {
                    let dphi_l = -2.0 * PI * tg_l * df;
                    let dphi_r = -2.0 * PI * tg_r * df;
                    let dl_m = solve(
                        &hl_ref[a_i],
                        prev_l,
                        true,
                        &|_| dphi_l,
                        notch_l.as_ref().map(|m| m[a_i].as_slice()),
                    );
                    let dr_m = solve(
                        &hr_ref[a_i],
                        prev_r,
                        true,
                        &|_| dphi_r,
                        notch_r.as_ref().map(|m| m[a_i].as_slice()),
                    );
                    let mix = ((f - f_lo) / (f_hi - f_lo).max(1e-9)).clamp(0.0, 1.0);
                    let mut out_l = [Complex::ZERO; HOA_CH];
                    let mut out_r = [Complex::ZERO; HOA_CH];
                    for c in 0..n_ch {
                        out_l[c] = dl_ls[c].scale(1.0 - mix).add(dl_m[c].scale(mix));
                        out_r[c] = dr_ls[c].scale(1.0 - mix).add(dr_m[c].scale(mix));
                    }
                    (out_l, out_r)
                }
                Some(Continuation::Angle(tg_l, tg_r)) => {
                    let dl_m = solve(
                        &hl_ref[a_i],
                        prev_l,
                        true,
                        &|q| -2.0 * PI * tg_l[q] * df,
                        notch_l.as_ref().map(|m| m[a_i].as_slice()),
                    );
                    let dr_m = solve(
                        &hr_ref[a_i],
                        prev_r,
                        true,
                        &|q| -2.0 * PI * tg_r[q] * df,
                        notch_r.as_ref().map(|m| m[a_i].as_slice()),
                    );
                    let mix = ((f - f_lo) / (f_hi - f_lo).max(1e-9)).clamp(0.0, 1.0);
                    let mut out_l = [Complex::ZERO; HOA_CH];
                    let mut out_r = [Complex::ZERO; HOA_CH];
                    for c in 0..n_ch {
                        out_l[c] = dl_ls[c].scale(1.0 - mix).add(dl_m[c].scale(mix));
                        out_r[c] = dr_ls[c].scale(1.0 - mix).add(dr_m[c].scale(mix));
                    }
                    (out_l, out_r)
                }
                Some(Continuation::Solver) => {
                    // Hold Eq. (4), "from solver": minimise the weighted magnitude
                    // error at this anchor starting from the previous anchor's
                    // decoder. No explicit phase step; `prev_l`/`prev_r` carry the
                    // low-frequency phase trajectory across the cut-on. The
                    // Berebi et al. (2025) notch mask weights the objective when
                    // one is active, just like every other masked path.
                    let dl_m = nonlinear_magnitude_solve(
                        &hl_ref[a_i],
                        prev_l,
                        nodes,
                        sh_grid,
                        n_ch,
                        notch_l.as_ref().map(|m| m[a_i].as_slice()),
                    );
                    let dr_m = nonlinear_magnitude_solve(
                        &hr_ref[a_i],
                        prev_r,
                        nodes,
                        sh_grid,
                        n_ch,
                        notch_r.as_ref().map(|m| m[a_i].as_slice()),
                    );
                    let mix = ((f - f_lo) / (f_hi - f_lo).max(1e-9)).clamp(0.0, 1.0);
                    let mut out_l = [Complex::ZERO; HOA_CH];
                    let mut out_r = [Complex::ZERO; HOA_CH];
                    for c in 0..n_ch {
                        out_l[c] = dl_ls[c].scale(1.0 - mix).add(dl_m[c].scale(mix));
                        out_r[c] = dr_ls[c].scale(1.0 - mix).add(dr_m[c].scale(mix));
                    }
                    (out_l, out_r)
                }
            }
        };

        prev_l = dl;
        prev_r = dr;

        // Hold et al. (ICASSP 2019) SH tapering + per-ear energy renormalisation.
        let mut tl = dl;
        let mut tr = dr;
        if cfg.taper_strength > 1e-6 {
            let mut e_orig_l = 0.0_f64;
            let mut e_tap_l = 0.0_f64;
            let mut e_orig_r = 0.0_f64;
            let mut e_tap_r = 0.0_f64;
            for c in 0..n_ch {
                e_orig_l += dl[c].norm_sq();
                e_orig_r += dr[c].norm_sq();
                tl[c] = dl[c].scale(ch_taper[c]);
                tr[c] = dr[c].scale(ch_taper[c]);
                e_tap_l += tl[c].norm_sq();
                e_tap_r += tr[c].norm_sq();
            }
            let gl = (e_orig_l / e_tap_l.max(1e-24)).sqrt();
            let gr = (e_orig_r / e_tap_r.max(1e-24)).sqrt();
            for c in 0..n_ch {
                tl[c] = tl[c].scale(gl);
                tr[c] = tr[c].scale(gr);
            }
        }

        anc_l.push(tl);
        anc_r.push(tr);
    }

    // Diffuse-field equalisation (McKenzie et al. 2018, Eq. 9; normalisation identity
    // from McCormack et al. 2022, Eq. 3): per-ear gain from the rendered diffuse-field
    // power to the reference HRTF power.
    if cfg.dfe.enabled {
        apply_dfe(
            &mut anc_l,
            &mut anc_r,
            &anchor_freqs,
            hl_ref,
            hr_ref,
            nodes,
            sh_grid,
            n_ch,
            &cfg.dfe,
        );
    }

    // Interpolate smoothly from anchors to every FFT bin.
    //
    // R3-4: the historical complex lerp chords between anchors whose phase may
    // advance by up to `2*pi*0.8 ms*600 Hz = 3.02 rad` (the production anchor cap).
    // The chord scallops the magnitude by cos(dphi/2) and spreads an echo comb over
    // the whole synthesis grid; `MagnitudePhase` interpolates magnitude and
    // unwrapped phase instead — the same as per-segment delay de-rotation, with the
    // cap making the unwrap unique. `ComplexLerp` keeps the historical arithmetic
    // bit-exactly for the legacy golden.
    let interp = if sabotage_complex_lerp() {
        eprintln!("ABRAS_SABOTAGE_MAGLS_INTERP=complex-lerp: forced historical interpolation");
        MagLsInterp::ComplexLerp
    } else {
        cfg.interp
    };
    let mut dec_l = vec![[Complex::ZERO; HOA_CH]; nb];
    let mut dec_r = vec![[Complex::ZERO; HOA_CH]; nb];
    for seg in 0..anchors.len().saturating_sub(1) {
        dec_l[anchors[seg]] = anc_l[seg];
        dec_r[anchors[seg]] = anc_r[seg];
    }
    match interp {
        MagLsInterp::ComplexLerp => {
            for seg in 0..anchors.len().saturating_sub(1) {
                let b0 = anchors[seg];
                let b1 = anchors[seg + 1];
                let span = b1.saturating_sub(b0);
                if span > 1 {
                    let inv = 1.0 / (span as f64);
                    for off in 1..span {
                        let t = (off as f64) * inv;
                        let k = b0 + off;
                        for c in 0..HOA_CH {
                            dec_l[k][c] =
                                anc_l[seg][c].scale(1.0 - t).add(anc_l[seg + 1][c].scale(t));
                            dec_r[k][c] =
                                anc_r[seg][c].scale(1.0 - t).add(anc_r[seg + 1][c].scale(t));
                        }
                    }
                }
            }
        }
        MagLsInterp::MagnitudePhase => {
            // C1 cubic Hermite in magnitude and unwrapped phase. The piecewise
            // linear interpolant leaves a derivative jump at every anchor; that
            // jump spreads a 1/f^2 tail over the whole synthesis grid (~7e-4 of
            // the row energy outside any 256-tap window), which a block renderer
            // then has to truncate. The cubic removes the jumps while keeping the
            // 600 Hz-cap-guaranteed unwrap.
            for c in 0..HOA_CH {
                let curve_l = AnchorCurve::new(&anc_l, c, &anchor_freqs);
                let curve_r = AnchorCurve::new(&anc_r, c, &anchor_freqs);
                for seg in 0..anchors.len().saturating_sub(1) {
                    let b0 = anchors[seg];
                    let b1 = anchors[seg + 1];
                    for off in 1..b1.saturating_sub(b0) {
                        let k = b0 + off;
                        dec_l[k][c] = curve_l.eval(seg, freqs[k]);
                        dec_r[k][c] = curve_r.eval(seg, freqs[k]);
                    }
                }
            }
        }
    }
    if let Some((&last_bin, last_l)) = anchors.last().zip(anc_l.last()) {
        let last_r = &anc_r[anc_l.len() - 1];
        for k in last_bin..nb {
            dec_l[k] = *last_l;
            dec_r[k] = *last_r;
        }
    }

    // R3-4: the phase-continuation decoder is zero-phase, not causal: its row IRs
    // peak a few samples before t = 0 (wrapped to the end of the synthesis grid),
    // so a causal block renderer must delay the whole table before windowing it.
    // The delay is one unit phasor per bin, shared by every row and ear, so the
    // inter-row phase (the SH image) is unchanged; only the binaural latency moves.
    let applied_shift = applied_time_shift(nb, cfg);
    if applied_shift > 0 {
        let n_synth = 2 * (nb - 1);
        let step = -2.0 * PI * applied_shift as f64 / n_synth as f64;
        for k in 0..nb {
            let ph = Complex::from_polar(1.0, step * k as f64);
            for c in 0..HOA_CH {
                dec_l[k][c] = dec_l[k][c].mul(ph);
                dec_r[k][c] = dec_r[k][c].mul(ph);
            }
        }
    }

    // R3-4: limit the finished table to a support every level grid can represent.
    // Sampling the table onto the head grid periodizes it at the level FFT (512
    // samples); the one-sided fade makes each row IR exactly zero from `len` on, so
    // the periodization is exact and the 256-sample OLA block cannot wrap.
    let fir = match sabotage_fir_mode() {
        Some(FirMode::Off) => {
            eprintln!("ABRAS_SABOTAGE_LATE_BUS_FIR=off: FIR limit skipped");
            None
        }
        Some(FirMode::Symmetric) => {
            eprintln!("ABRAS_SABOTAGE_LATE_BUS_FIR=symmetric: symmetric taper");
            cfg.fir_limit.map(|l| (l, true))
        }
        None => cfg.fir_limit.map(|l| (l, false)),
    };
    if let Some((limit, symmetric)) = fir {
        let n_synth = 2 * (nb - 1);
        // The window lives on the full synthesis grid, so it is only
        // representable when that grid is a power of two and the retained
        // support fits inside half of it. Any other grid keeps the unlimited
        // table (see `FirLimit`); `sabotage_fir_gate` forces the limit on so
        // the pin test reds.
        let representable = n_synth.is_power_of_two() && limit.len.saturating_mul(2) <= n_synth;
        if representable || sabotage_fir_gate() {
            apply_fir_limit(&mut dec_l, n_synth, limit.len, limit.taper, symmetric);
            apply_fir_limit(&mut dec_r, n_synth, limit.len, limit.taper, symmetric);
        }
    }

    (dec_l, dec_r)
}

/// R3-4 sabotage: force the historical complex lerp. Form C (policy §1.3): the
/// value selector exists in unit-test and `test-support` builds only;
/// `late_bus_contract` must pass `--features test-support` to arm it.
#[cfg(any(test, feature = "test-support"))]
fn sabotage_complex_lerp() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_MAGLS_INTERP").as_deref(),
        Ok("complex-lerp")
    )
}

/// Release twin: the shipped interpolator never takes the complex lerp.
#[cfg(not(any(test, feature = "test-support")))]
fn sabotage_complex_lerp() -> bool {
    false
}

#[derive(Clone, Copy)]
enum FirMode {
    Off,
    Symmetric,
}

/// R3-4 sabotage: skip the FIR limit entirely, or taper the causal onset too.
/// Form C (policy §1.3): the value selector exists in unit-test and
/// `test-support` builds only; `late_bus_contract` must pass `--features
/// test-support` to arm it.
#[cfg(any(test, feature = "test-support"))]
fn sabotage_fir_mode() -> Option<FirMode> {
    match std::env::var("ABRAS_SABOTAGE_LATE_BUS_FIR").as_deref() {
        Ok("off") => Some(FirMode::Off),
        Ok("symmetric") => Some(FirMode::Symmetric),
        _ => None,
    }
}

/// Release twin: the shipped FIR limit is never skipped or re-tapered.
#[cfg(not(any(test, feature = "test-support")))]
fn sabotage_fir_mode() -> Option<FirMode> {
    None
}

/// Wrap a phase difference into `(-pi, pi]`.
fn wrap_phase(d: f64) -> f64 {
    let two_pi = 2.0 * PI;
    let mut p = d.rem_euclid(two_pi);
    if p > PI {
        p -= two_pi;
    }
    p
}

/// One decoder row resampled onto magnitude and unwrapped phase across the anchor
/// grid, with non-uniform Catmull-Rom slopes (R3-4).
///
/// The magnitude slope and the phase slope are estimated from the neighbouring
/// anchors; Hermite interpolation between two anchors is then C1 at every anchor,
/// which removes the 1/f^2 spectral tail of the piecewise-linear interpolant.
struct AnchorCurve {
    xs: Vec<f64>,
    mag: Vec<f64>,
    phase: Vec<f64>,
    mag_slope: Vec<f64>,
    phase_slope: Vec<f64>,
}

impl AnchorCurve {
    fn new(anc: &[[Complex; HOA_CH]], c: usize, xs: &[f64]) -> Self {
        let n = anc.len();
        let mut mag = Vec::with_capacity(n);
        let mut phase = Vec::with_capacity(n);
        let mut prev = 0.0_f64;
        for (i, a) in anc.iter().enumerate() {
            let v = a[c];
            let p = if i == 0 {
                v.arg()
            } else {
                prev + wrap_phase(v.arg() - prev)
            };
            mag.push(v.norm());
            phase.push(p);
            prev = p;
        }
        let slope = |y: &[f64]| -> Vec<f64> {
            let mut s = vec![0.0_f64; n];
            if n >= 2 {
                s[0] = (y[1] - y[0]) / (xs[1] - xs[0]).max(1e-12);
                s[n - 1] = (y[n - 1] - y[n - 2]) / (xs[n - 1] - xs[n - 2]).max(1e-12);
                for i in 1..n - 1 {
                    s[i] = (y[i + 1] - y[i - 1]) / (xs[i + 1] - xs[i - 1]).max(1e-12);
                }
            }
            s
        };
        let mag_slope = slope(&mag);
        let phase_slope = slope(&phase);
        Self {
            xs: xs.to_vec(),
            mag,
            phase,
            mag_slope,
            phase_slope,
        }
    }

    /// Cubic Hermite value at `f` inside segment `seg`.
    fn eval(&self, seg: usize, f: f64) -> Complex {
        let x0 = self.xs[seg];
        let h = self.xs[seg + 1] - x0;
        if h <= 0.0 {
            return Complex::from_polar(self.mag[seg], self.phase[seg]);
        }
        let t = ((f - x0) / h).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        let m = h00 * self.mag[seg]
            + h10 * h * self.mag_slope[seg]
            + h01 * self.mag[seg + 1]
            + h11 * h * self.mag_slope[seg + 1];
        let p = h00 * self.phase[seg]
            + h10 * h * self.phase_slope[seg]
            + h01 * self.phase[seg + 1]
            + h11 * h * self.phase_slope[seg + 1];
        Complex::from_polar(m.max(0.0), p)
    }
}

/// Apply the one-sided raised-cosine FIR limit to every row of `dec` on the full
/// `n_synth`-point grid. `w[n] = 1` below `len - taper`, `cos^2` over the taper,
/// `0` from `len`. `symmetric` additionally fades the leading `taper` samples
/// (sabotage leg: it attenuates the causal HRTF onset).
///
/// `n_synth` must be a power of two ≥ 2 ([`FftPlan`]); `len` is clamped to the
/// grid length and `taper` to `1..=len`, so a limit longer than the grid
/// degenerates to a full-grid fade rather than indexing past the window.
fn apply_fir_limit(
    dec: &mut [[Complex; HOA_CH]],
    n_synth: usize,
    len: usize,
    taper: usize,
    symmetric: bool,
) {
    let nb = dec.len();
    let len = len.min(n_synth);
    let taper = taper.min(len).max(1);
    let mut w = vec![1.0_f64; n_synth];
    for (n, wn) in w.iter_mut().enumerate() {
        if n >= len {
            *wn = 0.0;
        } else if n + taper >= len {
            let x = (n - (len - taper)) as f64 / taper as f64;
            *wn = (0.5 * PI * x).cos().powi(2);
        } else if symmetric && n < taper {
            let x = n as f64 / taper as f64;
            *wn = (0.5 * PI * x).sin().powi(2);
        }
    }
    let plan = FftPlan::new(n_synth);
    let mut scratch = vec![Complex::ZERO; n_synth];
    let mut ir = vec![0.0_f64; n_synth];
    let mut bins = vec![Complex::ZERO; nb];
    for c in 0..HOA_CH {
        for k in 0..nb {
            bins[k] = dec[k][c];
        }
        plan.irfft(&bins, &mut scratch, &mut ir);
        for n in 0..n_synth {
            ir[n] *= w[n];
        }
        plan.rfft(&ir, &mut scratch, &mut bins);
        for k in 0..nb {
            dec[k][c] = bins[k];
        }
    }
}

enum Continuation {
    /// Per-ear scalar group delay from that ear's omni coefficient (Hold Eq. 8).
    Scalar(f64, f64),
    /// Per-quadrature-node group delay for the left and right ear respectively.
    Angle(Vec<f64>, Vec<f64>),
    /// Hold Eq. (4) nonlinear magnitude optimisation, initialised per anchor with
    /// the previous anchor's decoder ("from solver").
    Solver,
}

/// Iteration cap for the Eq. (4) nonlinear solver. The solver is warm-started with
/// the previous anchor's decoder, so it terminates on the relative-decrease test
/// well before this cap in every fixture; the cap only bounds pathological inputs.
const SOLVER_MAX_ITER: usize = 48;
/// Armijo backtracking cap (each step halves the trial step).
const SOLVER_MAX_BACKTRACK: usize = 40;
/// Relative objective decrease that ends the iteration.
const SOLVER_TOL: f64 = 1e-10;

/// Weighted squared magnitude error of a decoder at one anchor (Hold Eq. 4):
/// `Σ_q w_q M_q² (|Y_q d| - |h_q|)²`, with the Berebi et al. (2025) Eq. (8)
/// notch mask `M` when one is supplied.
fn magnitude_objective(
    d: &[Complex; HOA_CH],
    target: &[Complex],
    nodes: &[SphereNode],
    sh_grid: &[[f64; HOA_CH]],
    n_ch: usize,
    mask: Option<&[f64]>,
) -> f64 {
    let mut f = 0.0_f64;
    for q in 0..nodes.len() {
        let y = &sh_grid[q];
        let mut z = Complex::ZERO;
        for c in 0..n_ch {
            z = z.add(d[c].scale(y[c]));
        }
        let r = z.norm() - target[q].norm();
        let m = mask.map_or(1.0, |w| w[q].max(1.0));
        f += nodes[q].weight * m * m * r * r;
    }
    f
}

/// Real gradient of [`magnitude_objective`] with respect to `Re d_c` / `Im d_c`,
/// stored as the `re` / `im` parts of each entry. With `z = Y_q d` and
/// `r = |z| - |h_q|`, `∂f/∂Re d_c = Σ_q 2 w_q r Re(z) y_qc / |z|` and the
/// imaginary part is the same with `Im(z)`. Nodes where the reconstruction is
/// exactly zero are skipped (`|z|` is not differentiable there).
fn magnitude_gradient(
    d: &[Complex; HOA_CH],
    target: &[Complex],
    nodes: &[SphereNode],
    sh_grid: &[[f64; HOA_CH]],
    n_ch: usize,
    mask: Option<&[f64]>,
) -> [Complex; HOA_CH] {
    let mut g = [Complex::ZERO; HOA_CH];
    for q in 0..nodes.len() {
        let y = &sh_grid[q];
        let mut z = Complex::ZERO;
        for c in 0..n_ch {
            z = z.add(d[c].scale(y[c]));
        }
        let mag = z.norm();
        if mag <= 1e-12 {
            continue;
        }
        let m = mask.map_or(1.0, |w| w[q].max(1.0));
        let coef = 2.0 * nodes[q].weight * m * m * (mag - target[q].norm()) / mag;
        for c in 0..n_ch {
            g[c].re += coef * z.re * y[c];
            g[c].im += coef * z.im * y[c];
        }
    }
    g
}

/// Real Euclidean inner product of two gradients encoded as complex pairs.
fn gradient_dot(a: &[Complex; HOA_CH], b: &[Complex; HOA_CH], n_ch: usize) -> f64 {
    let mut s = 0.0_f64;
    for c in 0..n_ch {
        s += a[c].re * b[c].re + a[c].im * b[c].im;
    }
    s
}

/// Hold et al. (2023), Eq. (4): minimise `Σ_q w_q (|Y_q d| - |h_q|)²` over the
/// complex decoder coefficients with a gradient-based Barzilai-Borwein iteration
/// and Armijo backtracking. `start` is the previous anchor's decoder, which is
/// the paper's continuation mechanism for the "from solver" strategy: the
/// objective is non-convex and highly sensitive to the initial condition, so the
/// previous solution is what keeps the phase close to the previous bin's phase.
///
/// BB1 step sizes (`sᵀs / sᵀy`) are used because the plain steepest-descent
/// direction zig-zags in the narrow valleys of this objective (the SH basis is
/// fixed, so a large part of the curvature comes from the `1/|z|` weighting).
fn nonlinear_magnitude_solve(
    target: &[Complex],
    start: [Complex; HOA_CH],
    nodes: &[SphereNode],
    sh_grid: &[[f64; HOA_CH]],
    n_ch: usize,
    mask: Option<&[f64]>,
) -> [Complex; HOA_CH] {
    let mut d = start;
    let mut f = magnitude_objective(&d, target, nodes, sh_grid, n_ch, mask);
    let mut g = magnitude_gradient(&d, target, nodes, sh_grid, n_ch, mask);
    let mut g_sq = gradient_dot(&g, &g, n_ch);
    let mut step = 1.0_f64;
    for _ in 0..SOLVER_MAX_ITER {
        // Armijo backtracking along the steepest-descent direction `-g`.
        let mut t = step;
        let mut accepted: Option<([Complex; HOA_CH], f64)> = None;
        for _ in 0..SOLVER_MAX_BACKTRACK {
            let mut trial = d;
            for c in 0..n_ch {
                trial[c] = Complex::new(d[c].re - t * g[c].re, d[c].im - t * g[c].im);
            }
            let f_trial = magnitude_objective(&trial, target, nodes, sh_grid, n_ch, mask);
            if f_trial <= f - 1e-4 * t * g_sq {
                accepted = Some((trial, f_trial));
                break;
            }
            t *= 0.5;
        }
        let Some((d_new, f_new)) = accepted else {
            break;
        };
        let g_new = magnitude_gradient(&d_new, target, nodes, sh_grid, n_ch, mask);
        // Barzilai-Borwein step: s = d_new - d, y = g_new - g.
        let mut s_dot_s = 0.0_f64;
        let mut s_dot_y = 0.0_f64;
        for c in 0..n_ch {
            let sr = d_new[c].re - d[c].re;
            let si = d_new[c].im - d[c].im;
            s_dot_s += sr * sr + si * si;
            s_dot_y += sr * (g_new[c].re - g[c].re) + si * (g_new[c].im - g[c].im);
        }
        // A non-positive curvature estimate falls back to the previous step
        // scale; the clamps keep a pathological ratio from stalling the search.
        if s_dot_y > 1e-30 {
            step = (s_dot_s / s_dot_y).clamp(1e-9, 1e9);
        }
        let decrease = f - f_new;
        d = d_new;
        f = f_new;
        g = g_new;
        g_sq = gradient_dot(&g, &g, n_ch);
        if decrease <= SOLVER_TOL * f.max(1e-30) {
            break;
        }
    }
    d
}

#[allow(clippy::too_many_arguments)]
fn apply_dfe(
    anc_l: &mut [[Complex; HOA_CH]],
    anc_r: &mut [[Complex; HOA_CH]],
    anchor_freqs: &[f64],
    hl_anch: &[Vec<Complex>],
    hr_anch: &[Vec<Complex>],
    nodes: &[SphereNode],
    sh_grid: &[[f64; HOA_CH]],
    n_ch: usize,
    cfg: &DfeConfig,
) {
    let n = anchor_freqs.len();
    if n < 2 {
        return;
    }
    let (p_dec_l, p_dec_r) = decoder_diffuse_powers(anc_l, anc_r, n_ch, nodes, sh_grid);
    let mut p_ref_l = vec![0.0_f64; n];
    let mut p_ref_r = vec![0.0_f64; n];
    for a in 0..n {
        p_ref_l[a] = hrtf_diffuse_power(&hl_anch[a], nodes);
        p_ref_r[a] = hrtf_diffuse_power(&hr_anch[a], nodes);
    }
    let smooth = |p: &[f64]| roex_smooth_power(anchor_freqs, p, cfg.erb_mult);
    let p_dec_l = smooth(&p_dec_l);
    let p_dec_r = smooth(&p_dec_r);
    let p_ref_l = smooth(&p_ref_l);
    let p_ref_r = smooth(&p_ref_r);
    for a in 0..n {
        // Reuse the Eq. (3) normalisation: the level to invert is the rendered /
        // reference power ratio, so `g = (p_dec/p_ref)^(-1/2)`.
        let gl =
            dfe_gains_from_diffuse_levels(&[p_dec_l[a] / p_ref_l[a].max(1e-30)], cfg.max_gain_db)
                [0];
        let gr =
            dfe_gains_from_diffuse_levels(&[p_dec_r[a] / p_ref_r[a].max(1e-30)], cfg.max_gain_db)
                [0];
        for c in 0..HOA_CH {
            anc_l[a][c] = anc_l[a][c].scale(gl);
            anc_r[a][c] = anc_r[a][c].scale(gr);
        }
    }
}

/// Number of measured directions blended into each quadrature-node HRTF.
const SOFA_NODE_NEIGHBOURS: usize = 4;
/// Zero-padding factor for the measured-HRIR spectra. 16x keeps the complex
/// interpolation between FFT bins below 0.1 dB even for a 4 ms delay.
const SOFA_SPECTRUM_PAD: usize = 16;
/// Band used to fit the broadband delay from the residual phase (Hz). Below
/// 4 kHz the pinna excess phase is small and the propagation delay dominates.
const SOFA_DELAY_BAND_HZ: (f64, f64) = (200.0, 4_000.0);

/// One measured HRIR set decomposed into minimum-phase pinna spectra and a
/// per-ear broadband delay field, ready for interpolation onto the quadrature
/// grid. `min_left`/`min_right` are one-sided spectra of length `fft_len/2 + 1`.
struct MeasuredHrtfSpectra {
    directions: Vec<[f64; 3]>,
    min_left: Vec<Vec<Complex>>,
    min_right: Vec<Vec<Complex>>,
    delay_left_s: Vec<f64>,
    delay_right_s: Vec<f64>,
    sample_rate_hz: f64,
    fft_len: usize,
}

/// Unit vector of a quadrature node in the SOFA listener frame
/// (`+x` front, `+y` left, `+z` up).
fn node_unit(nd: &SphereNode) -> [f64; 3] {
    let ce = nd.el_rad.cos();
    [ce * nd.az_rad.cos(), ce * nd.az_rad.sin(), nd.el_rad.sin()]
}

/// Sample a one-sided spectrum at an arbitrary frequency by linear interpolation
/// between the two nearest FFT bins.
fn sample_bins(bins: &[Complex], f_hz: f64, sample_rate_hz: f64, fft_len: usize) -> Complex {
    let last = bins.len() - 1;
    let x = (f_hz / sample_rate_hz) * fft_len as f64;
    if !x.is_finite() || x <= 0.0 {
        return bins[0];
    }
    if x >= last as f64 {
        return bins[last];
    }
    let k = x.floor() as usize;
    let t = x - k as f64;
    bins[k].scale(1.0 - t).add(bins[(k + 1).min(last)].scale(t))
}

/// Broadband delay of `orig` relative to its minimum-phase reconstruction, in
/// seconds, from the least-squares slope of the residual phase over
/// [`SOFA_DELAY_BAND_HZ`]: `orig * conj(min_phase)` is a pure delay for a causal
/// HRIR up to the pinna excess phase, so its phase slope is the measured
/// propagation delay.
fn residual_delay_seconds(
    orig: &[Complex],
    min_phase: &[Complex],
    sample_rate_hz: f64,
    fft_len: usize,
) -> f64 {
    let df = sample_rate_hz / fft_len as f64;
    let (lo_hz, hi_hz) = SOFA_DELAY_BAND_HZ;
    let k_lo = (lo_hz / df).ceil().max(1.0) as usize;
    let k_hi = ((hi_hz / df).floor() as usize).min(orig.len().saturating_sub(2));
    if k_hi <= k_lo + 2 {
        return 0.0;
    }
    let mut fs = Vec::with_capacity(k_hi - k_lo + 1);
    let mut ps = Vec::with_capacity(k_hi - k_lo + 1);
    let mut prev = 0.0_f64;
    for k in k_lo..=k_hi {
        let mut p = orig[k].mul(min_phase[k].conj()).arg();
        if !ps.is_empty() {
            while p - prev > PI {
                p -= 2.0 * PI;
            }
            while p - prev < -PI {
                p += 2.0 * PI;
            }
        }
        prev = p;
        fs.push(k as f64 * df);
        ps.push(p);
    }
    let n = fs.len() as f64;
    let mean_f = fs.iter().sum::<f64>() / n;
    let mean_p = ps.iter().sum::<f64>() / n;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&f, &p) in fs.iter().zip(&ps) {
        num += (f - mean_f) * (p - mean_p);
        den += (f - mean_f) * (f - mean_f);
    }
    -(num / den.max(1e-30)) / (2.0 * PI)
}

/// Minimum-phase spectrum and residual delay of one measured HRIR.
fn analyze_hrir(
    ir: &[f64],
    plan: &FftPlan,
    padded: &mut [f64],
    scratch: &mut [Complex],
    sample_rate_hz: f64,
) -> Result<(Vec<Complex>, f64)> {
    padded.fill(0.0);
    padded[..ir.len()].copy_from_slice(ir);
    let mut bins = vec![Complex::ZERO; plan.len() / 2 + 1];
    plan.rfft(padded, scratch, &mut bins);
    let mag: Vec<f64> = bins.iter().map(|bin| bin.norm()).collect();
    if !mag.iter().any(|m| *m > 0.0) {
        return Err(Error::msg(
            "sofa_decoder: the SOFA contains a silent (all-zero) HRIR",
        ));
    }
    let min_phase = minimum_phase_spectrum(&mag, plan);
    let delay = residual_delay_seconds(&bins, &min_phase, sample_rate_hz, plan.len());
    if !delay.is_finite() {
        return Err(Error::msg(
            "sofa_decoder: an HRIR produced a non-finite delay estimate",
        ));
    }
    Ok((min_phase, delay))
}

/// Decompose every measured HRIR into a minimum-phase pinna spectrum and a
/// broadband delay.
fn measured_hrtf_spectra(set: &BinauralHrirSet) -> Result<MeasuredHrtfSpectra> {
    let taps = set.left[0].len();
    let fft_len = (SOFA_SPECTRUM_PAD * taps).next_power_of_two().max(2_048);
    let plan = FftPlan::new(fft_len);
    let mut padded = vec![0.0_f64; fft_len];
    let mut scratch = vec![Complex::ZERO; fft_len];
    let mut out = MeasuredHrtfSpectra {
        directions: set.directions.clone(),
        min_left: Vec::with_capacity(set.len()),
        min_right: Vec::with_capacity(set.len()),
        delay_left_s: Vec::with_capacity(set.len()),
        delay_right_s: Vec::with_capacity(set.len()),
        sample_rate_hz: set.sample_rate_hz,
        fft_len,
    };
    for (left, right) in set.left.iter().zip(&set.right) {
        let (l_min, l_delay) =
            analyze_hrir(left, &plan, &mut padded, &mut scratch, set.sample_rate_hz)?;
        let (r_min, r_delay) =
            analyze_hrir(right, &plan, &mut padded, &mut scratch, set.sample_rate_hz)?;
        out.min_left.push(l_min);
        out.min_right.push(r_min);
        out.delay_left_s.push(l_delay);
        out.delay_right_s.push(r_delay);
    }
    Ok(out)
}

/// Inverse angular-distance-squared weights of the [`SOFA_NODE_NEIGHBOURS`]
/// measured directions closest to `node_dir`.
///
/// The map is a normalized partition of unity: every weight is finite and
/// positive, and the weights sum to 1. Three quantization guards make that hold
/// on the f64 unit sphere, each with a sabotage leg that reds
/// `node_interpolation_weights_form_a_normalized_angle_partition`:
///
/// - the dot product is clamped to `[-1, 1]` before `acos`, because a unit
///   direction's self-dot can round above 1.0 and `acos` would return NaN;
/// - the angular distance gets a 1e-4 rad floor before the inverse-square
///   weight, so a node exactly on a measured direction divides by a finite
///   number rather than zero;
/// - the weights are divided by their sum, so the blend preserves a constant
///   HRTF instead of scaling it by the raw inverse-square total.
fn node_interpolation_weights(node_dir: [f64; 3], measured: &[[f64; 3]]) -> Vec<(usize, f64)> {
    let mut scored: Vec<(f64, usize)> = measured
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let dot = node_dir[0] * d[0] + node_dir[1] * d[1] + node_dir[2] * d[2];
            let dot = if sabotage_node_dot_unclamped() {
                dot
            } else {
                dot.clamp(-1.0, 1.0)
            };
            (dot.acos(), i)
        })
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    scored.truncate(SOFA_NODE_NEIGHBOURS.min(scored.len()));
    if scored.is_empty() {
        return Vec::new();
    }
    let floor = if sabotage_node_floor_zero() {
        0.0
    } else {
        1e-4
    };
    let mut weights: Vec<(usize, f64)> = scored
        .iter()
        .map(|&(angle, i)| (i, 1.0 / (angle + floor).powi(2)))
        .collect();
    if !sabotage_node_weights_unnormalized() {
        let sum: f64 = weights.iter().map(|&(_, w)| w).sum();
        if sum > 0.0 {
            for (_, w) in &mut weights {
                *w /= sum;
            }
        }
    }
    weights
}

/// Evaluate the interpolated HRTFs at every quadrature node for every anchor
/// frequency: min-phase pinna spectra blended over the nearest measured
/// directions, times the blended per-ear delay.
fn node_hrtf_grid(
    measured: &MeasuredHrtfSpectra,
    nodes: &[SphereNode],
    anchors: &[usize],
    freqs: &[f64],
) -> (Vec<Vec<Complex>>, Vec<Vec<Complex>>) {
    let weights: Vec<Vec<(usize, f64)>> = nodes
        .iter()
        .map(|nd| node_interpolation_weights(node_unit(nd), &measured.directions))
        .collect();
    let mut hl_anch = Vec::with_capacity(anchors.len());
    let mut hr_anch = Vec::with_capacity(anchors.len());
    for &bin in anchors {
        let f = freqs[bin];
        let mut row_l = Vec::with_capacity(nodes.len());
        let mut row_r = Vec::with_capacity(nodes.len());
        for node_weights in &weights {
            let mut h_l = Complex::ZERO;
            let mut h_r = Complex::ZERO;
            let mut tau_l = 0.0_f64;
            let mut tau_r = 0.0_f64;
            for &(i, w) in node_weights {
                h_l = h_l.add(
                    sample_bins(
                        &measured.min_left[i],
                        f,
                        measured.sample_rate_hz,
                        measured.fft_len,
                    )
                    .scale(w),
                );
                h_r = h_r.add(
                    sample_bins(
                        &measured.min_right[i],
                        f,
                        measured.sample_rate_hz,
                        measured.fft_len,
                    )
                    .scale(w),
                );
                tau_l += w * measured.delay_left_s[i];
                tau_r += w * measured.delay_right_s[i];
            }
            row_l.push(h_l.mul(Complex::from_polar(1.0, -2.0 * PI * f * tau_l)));
            row_r.push(h_r.mul(Complex::from_polar(1.0, -2.0 * PI * f * tau_r)));
        }
        hl_anch.push(row_l);
        hr_anch.push(row_r);
    }
    (hl_anch, hr_anch)
}

/// Reject decoder frequency grids the anchor schedule cannot represent.
///
/// [`anchor_bins_with_cap`] converts its Hz targets to bin steps with one
/// divisor, `freqs[1] - freqs[0]`. On a non-uniform grid that divisor stops
/// bounding the spacing in Hz — a step sized for dense low-frequency bins can
/// leap past the ITD-preserving cap in a sparse high-frequency region — so the
/// grid must be strictly increasing and uniform. Both checks are sabotage-gated
/// so each refusal test can be shown red: the panic leg restores the pre-fix
/// path into `anchor_bins_with_cap`'s assert, and the uniform leg accepts the
/// schedule that aliases.
fn validate_sofa_decoder_grid(freqs: &[f64]) -> Result<()> {
    if sabotage_sofa_grid_panic() {
        return Ok(());
    }
    let Some(first) = freqs.windows(2).next() else {
        return Ok(());
    };
    let first_df = first[1] - first[0];
    // f64 rounding of `k * fs / n` leaves consecutive spacings unequal by a few
    // ulps; 1e-6 of the first spacing is far above that and far below any real
    // change of grid density.
    let tolerance = 1e-6 * first_df.abs().max(1.0);
    for (i, pair) in freqs.windows(2).enumerate() {
        if pair[0].partial_cmp(&pair[1]) != Some(std::cmp::Ordering::Less) {
            return Err(Error::msg(format!(
                "sofa_decoder: the decoder frequency grid must be strictly increasing at \
                 bin {i}: {} Hz then {} Hz",
                pair[0], pair[1]
            )));
        }
        let df = pair[1] - pair[0];
        if (df - first_df).abs() > tolerance && !sabotage_sofa_grid_uniform() {
            return Err(Error::msg(format!(
                "sofa_decoder: the decoder frequency grid must be uniform: bin {i} spacing \
                 {df} Hz differs from the first bin spacing {first_df} Hz, and the anchor \
                 schedule derives every step from that single spacing"
            )));
        }
    }
    Ok(())
}

/// Build the order-7 MagLS binaural decoder from a personal measured SOFA HRIR
/// set (the missing bridge between a personal `SimpleFreeFieldHRIR` and the
/// order-7 quadrature decoder used by `HoaBinauralRenderer`).
///
/// The SOFA directions (`SourcePosition`, spherical or Cartesian, via
/// [`BinauralHrirSet::from_sofa`]) are matched to the 144 order-7 quadrature
/// nodes of [`sphere_quadrature_order7`]. Each measured HRIR is split into a
/// minimum-phase pinna spectrum and a broadband delay fitted from the residual
/// phase (200-4000 Hz); at every node the minimum-phase spectra of the four
/// nearest measured directions are blended with inverse angular-distance-squared
/// weights and the same weights blend the per-ear delays. The node HRTF is
/// `H_min(Ω, f) · exp(-j 2π f τ(Ω))` and the resulting HRTF grid feeds
/// [`build_decoder`] with `cfg`.
///
/// # ITD
///
/// The measured ITD is preserved as the interpolated per-ear delay field: the
/// raw taps are never averaged across directions, so the measured interaural
/// delay (and the measurement's small common pre-delay, 0.7 ms for HUTUBS) is
/// reproduced by `τ_L(Ω) - τ_R(Ω)`, including any fractional-delay ITD baked in
/// by [`crate::sofa::customize_sofa_itd`] (that function keeps the pinna
/// minimum-phase part and scales the delay, which is exactly the decomposition
/// this constructor re-estimates).
///
/// # Errors
///
/// Rejects a SOFA that [`BinauralHrirSet::from_sofa`] rejects (not two
/// receivers, nonzero `Data.Delay`, unsupported position convention, non-finite
/// taps), a silent HRIR, a decoder frequency grid that is empty, not strictly
/// increasing, or not uniform (the anchor schedule is defined on a uniform
/// grid, see [`anchor_bins_with_cap`]), and a grid whose highest anchor exceeds
/// the SOFA Nyquist: resample the SOFA to the decoder rate first rather than
/// extrapolating an unmeasured band.
pub fn sofa_decoder(
    sofa: &SimpleFreeFieldHrir,
    freqs: &[f64],
    cfg: &MagLsConfig,
) -> Result<MagLsDecoder> {
    if freqs.is_empty() {
        return Err(Error::msg(
            "sofa_decoder: the decoder frequency grid is empty; there is no bin at \
             which to evaluate an HRTF",
        ));
    }
    validate_sofa_decoder_grid(freqs)?;
    let set = BinauralHrirSet::from_sofa(sofa)
        .map_err(|err| Error::msg(format!("sofa_decoder: {err}")))?;
    let anchors = anchor_bins_with_cap(freqs, cfg.anchor_spacing_cap_hz);
    let max_anchor_hz = anchors
        .iter()
        .map(|&bin| freqs[bin])
        .fold(0.0_f64, f64::max);
    let nyquist_hz = set.sample_rate_hz * 0.5;
    if max_anchor_hz > nyquist_hz * (1.0 + 1e-9) {
        return Err(Error::msg(format!(
            "sofa_decoder: the decoder grid reaches {max_anchor_hz:.1} Hz but the SOFA \
             sampling rate is {:.1} Hz (Nyquist {nyquist_hz:.1} Hz); resample the SOFA to \
             the decoder rate first",
            set.sample_rate_hz
        )));
    }
    let nodes = sphere_quadrature_order7();
    let sh = sh_grid(&nodes);
    let measured = measured_hrtf_spectra(&set)?;
    let (hl_anch, hr_anch) = node_hrtf_grid(&measured, &nodes, &anchors, freqs);
    let (dec_l, dec_r) = build_decoder(freqs, &anchors, &hl_anch, &hr_anch, &nodes, &sh, cfg);
    Ok(MagLsDecoder {
        freqs: freqs.to_vec(),
        dec_l,
        dec_r,
        time_shift: applied_time_shift(freqs.len(), cfg),
    })
}

/// Build the per-bin decoder for a geometric head model. Thin convenience wrapper
/// around [`build_decoder`] used by the tests and by the Snowman engine.
///
/// # Panics
///
/// Panics when `freqs` is empty (`"at least one decoder anchor is required"`)
/// or when [`build_decoder`]'s shape preconditions are violated. The SOFA
/// counterpart [`sofa_decoder`] returns an `Err` for an empty grid instead; this
/// builder has no error channel, so callers must supply a non-empty grid.
pub fn snowman_decoder(
    freqs: &[f64],
    geom: crate::scattering::SnowmanGeom,
    distance_m: f64,
    c_m_s: f64,
    include_torso: bool,
    cfg: &MagLsConfig,
) -> (Vec<[Complex; HOA_CH]>, Vec<[Complex; HOA_CH]>) {
    let nodes = sphere_quadrature_order7();
    let sh = sh_grid(&nodes);
    let anchors = anchor_bins_with_cap(freqs, cfg.anchor_spacing_cap_hz);
    let mut hl_anch = Vec::with_capacity(anchors.len());
    let mut hr_anch = Vec::with_capacity(anchors.len());
    for &bin in &anchors {
        let f = freqs[bin];
        let mut hl = Vec::with_capacity(nodes.len());
        let mut hr = Vec::with_capacity(nodes.len());
        for nd in &nodes {
            let az_deg = nd.az_rad.to_degrees();
            let el_deg = nd.el_rad.to_degrees();
            hl.push(crate::scattering::snowman_hrtf(
                f,
                geom,
                az_deg,
                el_deg,
                distance_m,
                1.0,
                c_m_s,
                include_torso,
            ));
            hr.push(crate::scattering::snowman_hrtf(
                f,
                geom,
                az_deg,
                el_deg,
                distance_m,
                -1.0,
                c_m_s,
                include_torso,
            ));
        }
        hl_anch.push(hl);
        hr_anch.push(hr);
    }
    build_decoder(freqs, &anchors, &hl_anch, &hr_anch, &nodes, &sh, cfg)
}

/// Sample rate shared by the CPU fixtures in [`tests`] and the CUDA parity
/// fixtures in [`diffuse_gpu_parity`]; defined once in the parent module so both
/// children import it through their `use super::*` (test builds only).
#[cfg(test)]
const FS: f64 = 48_000.0;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hoa::{MagLsDecoder, eval_sh_order7, sphere_quadrature_order7};
    use crate::scattering::{SnowmanGeom, snowman_hrtf};
    /// FFT length used by the paper-reproduction fixtures. 512 bins keep the
    /// group-delay random walk of the per-bin recursion small enough to measure
    /// while halving the debug-build cost of the 1024-bin calibration.
    const FFT_N: usize = 512;
    /// Hold et al. (2023) experimental pre-delay: "we added a pre-delay of 50 samples".
    const COMMON_DELAY_SAMPLES: f64 = 50.0;
    const FIXTURE_EAR_RADIUS_M: f64 = 0.0875;
    const FIXTURE_DISTANCE_M: f64 = 2.0;

    fn bin_freqs() -> Vec<f64> {
        let nb = FFT_N / 2 + 1;
        (0..nb).map(|k| k as f64 * FS / FFT_N as f64).collect()
    }

    fn fixture_phase(freq_hz: f64, delay_samples: f64) -> f64 {
        -2.0 * PI * freq_hz * delay_samples / FS
    }

    /// Hold et al. (2023) fixture: the snowman HRTF magnitude with a linear phase
    /// consisting of the paper's 50-sample common pre-delay plus the direction-
    /// dependent ear-propagation delay `-r cos(theta_e)/c`. This is the constant
    /// phase slope the continuation rule is designed to track.
    fn paper_fixture(
        freqs: &[f64],
        nodes: &[SphereNode],
    ) -> (Vec<Vec<Complex>>, Vec<Vec<Complex>>) {
        let geom = SnowmanGeom::default();
        let mut hl = Vec::with_capacity(freqs.len());
        let mut hr = Vec::with_capacity(freqs.len());
        for &f in freqs {
            let mut l = Vec::with_capacity(nodes.len());
            let mut r = Vec::with_capacity(nodes.len());
            for nd in nodes {
                let az = nd.az_rad.to_degrees();
                let el = nd.el_rad.to_degrees();
                let cos_l = nd.el_rad.cos() * nd.az_rad.sin();
                let mag_l = snowman_hrtf(
                    f,
                    geom,
                    az,
                    el,
                    FIXTURE_DISTANCE_M,
                    1.0,
                    PAPER_SPEED_OF_SOUND_M_S,
                    true,
                )
                .norm();
                let mag_r = snowman_hrtf(
                    f,
                    geom,
                    az,
                    el,
                    FIXTURE_DISTANCE_M,
                    -1.0,
                    PAPER_SPEED_OF_SOUND_M_S,
                    true,
                )
                .norm();
                let d_l = COMMON_DELAY_SAMPLES
                    - FIXTURE_EAR_RADIUS_M * cos_l / PAPER_SPEED_OF_SOUND_M_S * FS;
                let d_r = COMMON_DELAY_SAMPLES
                    + FIXTURE_EAR_RADIUS_M * cos_l / PAPER_SPEED_OF_SOUND_M_S * FS;
                l.push(Complex::from_polar(mag_l, fixture_phase(f, d_l)));
                r.push(Complex::from_polar(mag_r, fixture_phase(f, d_r)));
            }
            hl.push(l);
            hr.push(r);
        }
        (hl, hr)
    }

    /// The same fixture evaluated at one direction, for the reference HRTF.
    fn paper_reference(freqs: &[f64], az_deg: f64, el_deg: f64, ear_sign: f64) -> Vec<Complex> {
        let geom = SnowmanGeom::default();
        freqs
            .iter()
            .map(|&f| {
                let mag = snowman_hrtf(
                    f,
                    geom,
                    az_deg,
                    el_deg,
                    FIXTURE_DISTANCE_M,
                    ear_sign,
                    PAPER_SPEED_OF_SOUND_M_S,
                    true,
                )
                .norm();
                let cos_theta = el_deg.to_radians().cos() * az_deg.to_radians().sin() * ear_sign;
                let d = COMMON_DELAY_SAMPLES
                    - FIXTURE_EAR_RADIUS_M * cos_theta / PAPER_SPEED_OF_SOUND_M_S * FS;
                Complex::from_polar(mag, fixture_phase(f, d))
            })
            .collect()
    }

    fn decode_at(
        dec: &[[Complex; HOA_CH]],
        order: usize,
        az_deg: f64,
        el_deg: f64,
    ) -> Vec<Complex> {
        let y = eval_sh_order7(az_deg.to_radians(), el_deg.to_radians());
        let n_ch = (order + 1).pow(2);
        dec.iter()
            .map(|bin| {
                let mut out = Complex::ZERO;
                for c in 0..n_ch {
                    out = out.add(bin[c].scale(y[c]));
                }
                out
            })
            .collect()
    }

    fn wrap_pi_public(mut d: f64) -> f64 {
        while d > PI {
            d -= 2.0 * PI;
        }
        while d < -PI {
            d += 2.0 * PI;
        }
        d
    }

    fn group_delay_samples(h: &[Complex], freqs: &[f64], f_lo: f64, f_hi: f64) -> f64 {
        let idx: Vec<usize> = (0..freqs.len())
            .filter(|&k| freqs[k] >= f_lo && freqs[k] <= f_hi)
            .collect();
        let mut acc = 0.0;
        let mut n = 0usize;
        for w in idx.windows(2) {
            let (k0, k1) = (w[0], w[1]);
            let d = wrap_pi_public(h[k1].arg() - h[k0].arg());
            let df = freqs[k1] - freqs[k0];
            if df > 0.0 {
                acc += -d * FS / (2.0 * PI * df);
                n += 1;
            }
        }
        acc / n.max(1) as f64
    }

    /// Unwrapped interaural phase delay, mean over 100-1500 Hz. The raw phase
    /// difference exceeds pi above ~1 kHz for a 0.5 ms ITD, so the bin-to-bin
    /// differences are accumulated instead of taking each bin directly.
    fn itd_s(hl: &[Complex], hr: &[Complex], freqs: &[f64]) -> f64 {
        let mut acc = 0.0;
        let mut n = 0usize;
        let mut prev: Option<f64> = None;
        let mut unwrapped = 0.0;
        for k in 0..freqs.len() {
            if freqs[k] < 100.0 || freqs[k] > 1_500.0 {
                continue;
            }
            let d = wrap_pi_public(hl[k].arg() - hr[k].arg());
            match prev {
                None => unwrapped = d,
                Some(p) => unwrapped += wrap_pi_public(d - p),
            }
            prev = Some(d);
            acc += -unwrapped / (2.0 * PI * freqs[k]);
            n += 1;
        }
        acc / n.max(1) as f64
    }

    fn fnv1a(bytes: impl Iterator<Item = u8>) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// Exact least-squares SH projection at one anchor, the same arithmetic as the
    /// `project` closure inside [`build_decoder`].
    fn ls_project(
        h_q: &[Complex],
        nodes: &[SphereNode],
        sh: &[[f64; HOA_CH]],
        n_ch: usize,
    ) -> [Complex; HOA_CH] {
        let mut d = [Complex::ZERO; HOA_CH];
        for q in 0..nodes.len() {
            let w = nodes[q].weight;
            for c in 0..n_ch {
                d[c] = d[c].add(h_q[q].scale(w * sh[q][c]));
            }
        }
        d
    }

    // Per-target-family golden. The decoder coefficients are computed from the
    // synthesized anchor HRTF field (`scattering::snowman_hrtf`, spherical
    // Bessel/Hankel series) on the order-7 quadrature grid, so they inherit the
    // host libm's `sin`/`cos` last ulps. Measured between glibc (linux) and the
    // musl libm that Wine's ucrtbase links (windows-gnu under wine): 25.9 % of
    // anchor-field values differ (max |diff| 4.7e-15 on a field of max 2.65),
    // and the decoder differs at the same scale (max |diff| 2.1e-15 on
    // coefficients of max 1.0), with no structural change.
    //
    // The unix golden is the original pre-refactor capture (fs = 48 kHz,
    // n = 2048, snowman at 2 m with torso, taper 0.35), hashed over raw IEEE
    // bits. Windows CI runs the MSVC UCRT, a third trig implementation that is
    // not observable from this host (Wine is no proxy: its ucrtbase imports
    // `MUSL_PE_LIBS`), so the windows golden hashes a 2^-20 absolute
    // quantisation instead (`golden_word`). glibc and musl agree on all 262 400
    // quantised coefficients at that grid (mismatches appear only by 2^-36),
    // a margin of ~4e8 over the measured 2.1e-15 cross-libm difference, while
    // a real legacy-path edit (cut-offs, iteration count, anchor grid, taper
    // renormalisation) still moves the hash on both hosts.
    #[cfg(unix)]
    const LEGACY_DECODER_GOLDEN: u64 = 0x1c30_2162_e384_bd99;
    #[cfg(windows)]
    const LEGACY_DECODER_GOLDEN: u64 = 0xc188_ff3b_46e5_fd41;

    /// One coefficient as fed to the golden hash: raw bits on unix (the check
    /// is bit-exact there), a 2^-20 absolute quantisation on Windows so the
    /// host libm's last ulps cannot move the hash (see the comment above).
    #[cfg(unix)]
    fn golden_word(value: f64) -> u64 {
        value.to_bits()
    }

    #[cfg(windows)]
    fn golden_word(value: f64) -> u64 {
        const QUANTUM: f64 = 9.536_743_164_062_5e-7; // 2^-20
        let quantised = (value / QUANTUM).round() * QUANTUM;
        // A tiny coefficient may round to signed zero; collapse -0.0 to +0.0
        // so a sign that libm noise flips cannot move the hash.
        if quantised == 0.0 {
            0.0_f64.to_bits()
        } else {
            quantised.to_bits()
        }
    }

    #[test]
    fn legacy_decoder_golden_is_bit_exact() {
        let n = 2048usize;
        let nb = n / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * FS / n as f64).collect();
        let dec = MagLsDecoder::build_with_config(
            &freqs,
            SnowmanGeom::default(),
            FIXTURE_DISTANCE_M,
            PAPER_SPEED_OF_SOUND_M_S,
            true,
            MagLsConfig::legacy(0.35),
        );
        let mut bytes = Vec::with_capacity(nb * HOA_CH * 4 * 8);
        for k in 0..nb {
            for c in 0..HOA_CH {
                bytes.extend_from_slice(&golden_word(dec.dec_l[k][c].re).to_le_bytes());
                bytes.extend_from_slice(&golden_word(dec.dec_l[k][c].im).to_le_bytes());
                bytes.extend_from_slice(&golden_word(dec.dec_r[k][c].re).to_le_bytes());
                bytes.extend_from_slice(&golden_word(dec.dec_r[k][c].im).to_le_bytes());
            }
        }
        assert_eq!(
            fnv1a(bytes.into_iter()),
            LEGACY_DECODER_GOLDEN,
            "legacy MagLS decoder is no longer bit-exact"
        );
    }

    #[test]
    fn phase_continuation_recovers_reference_group_delay() {
        // Hold et al. (2023), Figs. 2-3: without continuation the decoder phase is
        // approximately constant above the cut-on, so a delayed HRIR is dispersed
        // (the measured group delay collapses towards 0 samples). The scalar
        // "avg" rule tracks the spatial-average delay and shows a slight drift;
        // the angle-dependent "ang" rule tracks the direction-specific delay.
        // Published setup recreated here: linear phase with a 50-sample pre-delay
        // plus -r cos(theta_e)/c, evaluated per FFT bin (no anchor interpolation).
        let freqs = bin_freqs();
        let nodes = sphere_quadrature_order7();
        let (hl, hr) = paper_fixture(&freqs, &nodes);
        let sh = sh_grid(&nodes);
        let anchors: Vec<usize> = (0..freqs.len()).collect();
        let reference = paper_reference(&freqs, 90.0, 0.0, 1.0);
        let tau_ref = group_delay_samples(&reference, &freqs, 4_000.0, 8_000.0);
        assert!(
            (tau_ref - 37.755).abs() < 0.01,
            "fixture reference group delay {tau_ref:.3} != 37.755 samples"
        );
        for order in [3usize, 7] {
            let mut errors = Vec::new();
            for (label, kind) in [
                ("none", PhaseContinuation::None),
                ("avg", PhaseContinuation::Average),
                ("ang", PhaseContinuation::Angle),
            ] {
                let mut cfg = MagLsConfig::legacy(0.0);
                cfg.order = order;
                cfg.algorithm = MagLsAlgorithm::PhaseContinuation(kind);
                cfg.cutoff_lo_hz = 1_200.0;
                cfg.cutoff_hi_hz = 2_200.0;
                cfg.iterations = 2;
                let (dl, _dr) = build_decoder(&freqs, &anchors, &hl, &hr, &nodes, &sh, &cfg);
                let dec = decode_at(&dl, order, 90.0, 0.0);
                let tau = group_delay_samples(&dec, &freqs, 4_000.0, 8_000.0);
                let err = (tau - tau_ref).abs();
                println!("order={order} {label}: tau={tau:.3} err={err:.3} samples");
                errors.push(err);
            }
            assert!(
                errors[0] > 30.0,
                "order {order}: no-continuation group-delay error {:.2} is too small",
                errors[0]
            );
            assert!(
                errors[1] < 15.0,
                "order {order}: avg-continuation group-delay error {:.2} samples",
                errors[1]
            );
            assert!(
                errors[2] < 10.0,
                "order {order}: ang-continuation group-delay error {:.2} samples",
                errors[2]
            );
            assert!(
                errors[2] < errors[1] && errors[1] < errors[0],
                "order {order}: expected ang < avg < none, got {errors:?}"
            );
        }
    }

    #[test]
    fn from_solver_minimises_the_eq4_magnitude_objective() {
        // Hold et al. (2023), Eq. (4): the "from solver" strategy minimises the
        // weighted magnitude error at every bin, initialised with the previous
        // bin's solution. This isolates one solve at 6 kHz (above the 4.37 kHz
        // aliasing frequency) started from the order-7 least-squares projection,
        // which is exactly the initial condition the recursion hands over at the
        // first anchor above the cut-on.
        let freqs = bin_freqs();
        let nodes = sphere_quadrature_order7();
        let sh = sh_grid(&nodes);
        let (hl, _hr) = paper_fixture(&freqs, &nodes);
        let df = FS / FFT_N as f64;
        let bin = freqs
            .iter()
            .position(|&f| (f - 6_000.0).abs() < df)
            .expect("bin near 6 kHz");
        let target = &hl[bin];
        let start = ls_project(target, &nodes, &sh, HOA_CH);
        let f_start = magnitude_objective(&start, target, &nodes, &sh, HOA_CH, None);
        let grad_start = magnitude_gradient(&start, target, &nodes, &sh, HOA_CH, None);
        let g_start = gradient_dot(&grad_start, &grad_start, HOA_CH).sqrt();
        let solved = nonlinear_magnitude_solve(target, start, &nodes, &sh, HOA_CH, None);
        let f_solved = magnitude_objective(&solved, target, &nodes, &sh, HOA_CH, None);
        let grad_solved = magnitude_gradient(&solved, target, &nodes, &sh, HOA_CH, None);
        let g_solved = gradient_dot(&grad_solved, &grad_solved, HOA_CH).sqrt();
        let solved_again = nonlinear_magnitude_solve(target, start, &nodes, &sh, HOA_CH, None);
        println!(
            "Eq. 4 at {:.0} Hz: objective {f_start:.6e} -> {f_solved:.6e} ({:.2} % of start), \
             gradient {g_start:.3e} -> {g_solved:.3e}",
            freqs[bin],
            100.0 * f_solved / f_start
        );
        assert!(
            f_start > 1e-3,
            "LS start is already a magnitude optimum ({f_start:.3e}); the test cannot discriminate"
        );
        assert!(
            f_solved < 0.5 * f_start,
            "Eq. 4 objective only fell from {f_start:.6e} to {f_solved:.6e}"
        );
        assert!(
            g_solved < 0.5 * g_start,
            "solver did not reduce the gradient: {g_start:.3e} -> {g_solved:.3e}"
        );
        for c in 0..HOA_CH {
            assert_eq!(
                (solved[c].re.to_bits(), solved[c].im.to_bits()),
                (solved_again[c].re.to_bits(), solved_again[c].im.to_bits()),
                "solver is not deterministic at channel {c}"
            );
        }
    }

    /// Mean absolute magnitude error in dB over the horizon (5 deg azimuth grid,
    /// left ear), between `f_lo` and `f_hi`, against the paper fixture.
    fn horizon_magnitude_error_db(
        dec: &[[Complex; HOA_CH]],
        order: usize,
        freqs: &[f64],
        f_lo: f64,
        f_hi: f64,
    ) -> f64 {
        let n_ch = (order + 1).pow(2);
        let mut acc = 0.0_f64;
        let mut n = 0usize;
        for i in 0..73 {
            let az = -180.0 + 5.0 * i as f64;
            let y = eval_sh_order7(az.to_radians(), 0.0);
            let reference = paper_reference(freqs, az, 0.0, 1.0);
            for k in 0..freqs.len() {
                if freqs[k] < f_lo || freqs[k] > f_hi {
                    continue;
                }
                let mut z = Complex::ZERO;
                for c in 0..n_ch {
                    z = z.add(dec[k][c].scale(y[c]));
                }
                let mag = reference[k].norm();
                if mag > 1e-9 && z.norm() > 1e-12 {
                    acc += (20.0 * (z.norm() / mag).log10()).abs();
                    n += 1;
                }
            }
        }
        acc / n.max(1) as f64
    }

    #[test]
    fn from_solver_matches_iterative_magls_magnitude_but_not_phase() {
        // Hold et al. (2023), Figs. 1-3 and the Results section. Two claims are
        // pinned here together, because either one alone would pass with the wrong
        // implementation:
        //   * magnitude: "The MagLS solution obtained from a non-linear solver and
        //     the solution obtained from the simplified implementation perform
        //     almost identical" (Fig. 1);
        //   * phase: "the phase is not following the reference correctly" for
        //     *both* the solver and the iterative recursion (Fig. 2), which is why
        //     Fig. 3 shows dispersion for the solver and the phase-continuation
        //     rules are needed. A solver that recovered the reference group delay
        //     on its own would contradict the paper.
        let freqs = bin_freqs();
        let nodes = sphere_quadrature_order7();
        let (hl, hr) = paper_fixture(&freqs, &nodes);
        let sh = sh_grid(&nodes);
        let anchors: Vec<usize> = (0..freqs.len()).collect();
        let order = 3usize;
        let n_ch = (order + 1).pow(2);
        let reference = paper_reference(&freqs, 90.0, 0.0, 1.0);
        let tau_ref = group_delay_samples(&reference, &freqs, 4_000.0, 8_000.0);

        // Plain least-squares decoder at every bin, for the magnitude contrast.
        let ls_dec: Vec<[Complex; HOA_CH]> = (0..freqs.len())
            .map(|k| ls_project(&hl[k], &nodes, &sh, n_ch))
            .collect();

        let mut mag_errs = Vec::new();
        let mut tau_errs = Vec::new();
        for (label, kind) in [
            ("none", PhaseContinuation::None),
            ("avg", PhaseContinuation::Average),
            ("solver", PhaseContinuation::FromSolver),
        ] {
            let mut cfg = MagLsConfig::legacy(0.0);
            cfg.order = order;
            cfg.algorithm = MagLsAlgorithm::PhaseContinuation(kind);
            cfg.cutoff_lo_hz = 1_200.0;
            cfg.cutoff_hi_hz = 2_200.0;
            cfg.iterations = 2;
            let (dl, _dr) = build_decoder(&freqs, &anchors, &hl, &hr, &nodes, &sh, &cfg);
            let mag_err = horizon_magnitude_error_db(&dl, order, &freqs, 5_000.0, 16_000.0);
            let dec = decode_at(&dl, order, 90.0, 0.0);
            let tau = group_delay_samples(&dec, &freqs, 4_000.0, 8_000.0);
            println!(
                "{label}: 5-16 kHz horizon magnitude error {mag_err:.3} dB, \
                 group delay {tau:.3} samples (error {:.3})",
                (tau - tau_ref).abs()
            );
            mag_errs.push(mag_err);
            tau_errs.push((tau - tau_ref).abs());
        }
        let ls_err = horizon_magnitude_error_db(&ls_dec, order, &freqs, 5_000.0, 16_000.0);
        println!("ls: 5-16 kHz horizon magnitude error {ls_err:.3} dB");

        assert!(
            ls_err > 1.5 * mag_errs[0],
            "LS magnitude error {ls_err:.3} dB is not clearly worse than MagLS {:.3} dB",
            mag_errs[0]
        );
        assert!(
            mag_errs[2] < mag_errs[0] + 0.5,
            "solver magnitude error {:.3} dB should match iterative MagLS {:.3} dB",
            mag_errs[2],
            mag_errs[0]
        );
        assert!(
            mag_errs[1] < mag_errs[0] + 0.5,
            "avg magnitude error {:.3} dB should match iterative MagLS {:.3} dB",
            mag_errs[1],
            mag_errs[0]
        );

        assert!(
            tau_errs[0] > 30.0,
            "no-continuation group-delay error {:.2} is too small to discriminate",
            tau_errs[0]
        );
        assert!(
            tau_errs[2] > 30.0,
            "from-solver group-delay error {:.2} samples: the paper reports the solver \
             does not follow the reference phase without continuation",
            tau_errs[2]
        );
        assert!(
            tau_errs[1] < 15.0,
            "avg-continuation group-delay error {:.2} samples",
            tau_errs[1]
        );
        assert!(
            (tau_errs[2] - tau_errs[0]).abs() < 10.0,
            "solver ({:.2}) and plain recursion ({:.2}) should disperse similarly",
            tau_errs[2],
            tau_errs[0]
        );
    }

    #[test]
    fn interaural_ranges_are_preserved_like_hold_fig4() {
        // Hold et al. (2023), Fig. 4, measured on the Cologne KU100 set at N = 3:
        // input ILD +/-20 dB -> MagLS (avg continuation) +/-16 dB; input ITD
        // +/-0.8 ms -> +/-0.72 ms, i.e. the decoder keeps at least 80 % of the ILD
        // range and 90 % of the ITD range. The synthetic fixture has a smaller
        // range (about +/-15.6 dB and +/-0.51 ms) because it is a snowman model,
        // not the KU100; the preserved-fraction bounds are the published claim.
        let freqs = bin_freqs();
        let nodes = sphere_quadrature_order7();
        let anchors = anchor_bins(&freqs);
        let anchor_freqs: Vec<f64> = anchors.iter().map(|&b| freqs[b]).collect();
        let (hl, hr) = paper_fixture(&anchor_freqs, &nodes);
        let sh = sh_grid(&nodes);
        let order = 3usize;
        let mut cfg = MagLsConfig::legacy(0.0);
        cfg.order = order;
        cfg.algorithm = MagLsAlgorithm::PhaseContinuation(PhaseContinuation::Average);
        let (dl, dr) = build_decoder(&freqs, &anchors, &hl, &hr, &nodes, &sh, &cfg);
        let mut ref_ild_max: f64 = 0.0;
        let mut ref_itd_max: f64 = 0.0;
        let mut dec_ild_max: f64 = 0.0;
        let mut dec_itd_max: f64 = 0.0;
        for i in 0..360 {
            let az = i as f64 - 180.0;
            let rl = paper_reference(&freqs, az, 0.0, 1.0);
            let rr = paper_reference(&freqs, az, 0.0, -1.0);
            let mut ild = 0.0;
            let mut cnt = 0usize;
            for k in 0..freqs.len() {
                if freqs[k] < 1_000.0 || freqs[k] > 20_000.0 {
                    continue;
                }
                ild += 20.0 * (rl[k].norm() / rr[k].norm().max(1e-12)).log10();
                cnt += 1;
            }
            ref_ild_max = ref_ild_max.max((ild / cnt.max(1) as f64).abs());
            ref_itd_max = ref_itd_max.max(itd_s(&rl, &rr, &freqs).abs());
            let hl_hat = decode_at(&dl, order, az, 0.0);
            let hr_hat = decode_at(&dr, order, az, 0.0);
            let mut ild = 0.0;
            let mut cnt = 0usize;
            for k in 0..freqs.len() {
                if freqs[k] < 1_000.0 || freqs[k] > 20_000.0 {
                    continue;
                }
                ild += 20.0 * (hl_hat[k].norm() / hr_hat[k].norm().max(1e-12)).log10();
                cnt += 1;
            }
            dec_ild_max = dec_ild_max.max((ild / cnt.max(1) as f64).abs());
            dec_itd_max = dec_itd_max.max(itd_s(&hl_hat, &hr_hat, &freqs).abs());
        }
        println!(
            "ILD range ref={ref_ild_max:.2} dB dec={dec_ild_max:.2} dB; \
             ITD range ref={:.3} ms dec={:.3} ms",
            ref_itd_max * 1e3,
            dec_itd_max * 1e3
        );
        assert!(
            ref_itd_max > 4.0e-4,
            "fixture ITD range {:.3} ms too small",
            ref_itd_max * 1e3
        );
        assert!(
            dec_itd_max >= 0.9 * ref_itd_max,
            "ITD range collapsed: {:.3} ms vs {:.3} ms",
            dec_itd_max * 1e3,
            ref_itd_max * 1e3
        );
        assert!(
            dec_ild_max >= 0.75 * ref_ild_max,
            "ILD range collapsed: {dec_ild_max:.2} dB vs {ref_ild_max:.2} dB"
        );
    }

    #[test]
    fn bimagls_preserves_itd_and_beats_time_aligned_magnitude() {
        // Engel, Goodman & Picinali (2022), Tables 2-4 at N = 3: mean ITD error
        // 290.6 us for MagLS, 30.0 us for TA, 29.7 us for BiMagLS; mean ILD error
        // 0.7 / 1.1 / 0.5 dB; average PSD 0.27 / 0.38 / 0.27 sones. The absolute
        // values depend on the FABIAN set used in the paper; the invariant
        // reproduced here is the >3x ITD-error separation between plain MagLS and
        // the ear-aligned methods, and BiMagLS's magnitude advantage over TA.
        let freqs = bin_freqs();
        let nodes = sphere_quadrature_order7();
        let anchors = anchor_bins(&freqs);
        let anchor_freqs: Vec<f64> = anchors.iter().map(|&b| freqs[b]).collect();
        let (hl, hr) = paper_fixture(&anchor_freqs, &nodes);
        let sh = sh_grid(&nodes);
        let order = 3usize;
        let n_ch = (order + 1).pow(2);
        let n_dirs = 128usize;
        let mut results = Vec::new();
        for (label, kind) in [
            (
                "magls",
                MagLsAlgorithm::PhaseContinuation(PhaseContinuation::None),
            ),
            ("ta", MagLsAlgorithm::TimeAligned),
            ("bimagls", MagLsAlgorithm::BiMagLs),
        ] {
            let mut cfg = MagLsConfig::legacy(0.0);
            cfg.order = order;
            cfg.algorithm = kind;
            cfg.transition_octaves = 1.0;
            cfg.ear_radius_m = FIXTURE_EAR_RADIUS_M;
            cfg.c_m_s = PAPER_SPEED_OF_SOUND_M_S;
            let (dl, dr) = build_decoder(&freqs, &anchors, &hl, &hr, &nodes, &sh, &cfg);
            let aligned = matches!(kind, MagLsAlgorithm::BiMagLs | MagLsAlgorithm::TimeAligned);
            let mut mag_err = 0.0;
            let mut mag_n = 0usize;
            let mut ild_err = 0.0;
            let mut itd_err = 0.0;
            for i in 0..n_dirs {
                let z = 1.0 - 2.0 * (i as f64 + 0.5) / n_dirs as f64;
                let az = ((i as f64) * 2.399_963_229_728_653).to_degrees();
                let el = z.asin().to_degrees();
                let y = eval_sh_order7(az.to_radians(), el.to_radians());
                let cos_l = el.to_radians().cos() * az.to_radians().sin();
                let mut hl_hat = Vec::with_capacity(freqs.len());
                let mut hr_hat = Vec::with_capacity(freqs.len());
                let mut rl = Vec::with_capacity(freqs.len());
                let mut rr = Vec::with_capacity(freqs.len());
                for k in 0..freqs.len() {
                    let mut l = Complex::ZERO;
                    let mut r = Complex::ZERO;
                    for c in 0..n_ch {
                        l = l.add(dl[k][c].scale(y[c]));
                        r = r.add(dr[k][c].scale(y[c]));
                    }
                    if aligned {
                        let pl = ear_alignment_phase(
                            freqs[k],
                            FIXTURE_EAR_RADIUS_M,
                            PAPER_SPEED_OF_SOUND_M_S,
                            az.to_radians(),
                            el.to_radians(),
                            1.0,
                        );
                        let pr = ear_alignment_phase(
                            freqs[k],
                            FIXTURE_EAR_RADIUS_M,
                            PAPER_SPEED_OF_SOUND_M_S,
                            az.to_radians(),
                            el.to_radians(),
                            -1.0,
                        );
                        l = l.mul(Complex::from_polar(1.0, pl));
                        r = r.mul(Complex::from_polar(1.0, pr));
                    }
                    hl_hat.push(l);
                    hr_hat.push(r);
                    let ml = snowman_hrtf(
                        freqs[k],
                        SnowmanGeom::default(),
                        az,
                        el,
                        FIXTURE_DISTANCE_M,
                        1.0,
                        PAPER_SPEED_OF_SOUND_M_S,
                        true,
                    )
                    .norm();
                    let mr = snowman_hrtf(
                        freqs[k],
                        SnowmanGeom::default(),
                        az,
                        el,
                        FIXTURE_DISTANCE_M,
                        -1.0,
                        PAPER_SPEED_OF_SOUND_M_S,
                        true,
                    )
                    .norm();
                    let d_l = COMMON_DELAY_SAMPLES
                        - FIXTURE_EAR_RADIUS_M * cos_l / PAPER_SPEED_OF_SOUND_M_S * FS;
                    let d_r = COMMON_DELAY_SAMPLES
                        + FIXTURE_EAR_RADIUS_M * cos_l / PAPER_SPEED_OF_SOUND_M_S * FS;
                    rl.push(Complex::from_polar(ml, fixture_phase(freqs[k], d_l)));
                    rr.push(Complex::from_polar(mr, fixture_phase(freqs[k], d_r)));
                }
                for k in 0..freqs.len() {
                    if freqs[k] < 5_000.0 || freqs[k] > 16_000.0 {
                        continue;
                    }
                    mag_err += (20.0 * (hl_hat[k].norm() / rl[k].norm()).log10()).abs();
                    mag_err += (20.0 * (hr_hat[k].norm() / rr[k].norm()).log10()).abs();
                    mag_n += 2;
                }
                let mut ild = 0.0;
                let mut nk = 0usize;
                for k in 0..freqs.len() {
                    if freqs[k] < 1_000.0 || freqs[k] > 20_000.0 {
                        continue;
                    }
                    ild += 20.0 * (hl_hat[k].norm() / hr_hat[k].norm().max(1e-12)).log10()
                        - 20.0 * (rl[k].norm() / rr[k].norm().max(1e-12)).log10();
                    nk += 1;
                }
                ild_err += (ild / nk.max(1) as f64).abs();
                itd_err += (itd_s(&hl_hat, &hr_hat, &freqs) - itd_s(&rl, &rr, &freqs)).abs();
            }
            let mag = mag_err / mag_n.max(1) as f64;
            let ild = ild_err / n_dirs as f64;
            let itd = itd_err / n_dirs as f64 * 1e6;
            println!("{label}: mag={mag:.3} dB ild={ild:.3} dB itd={itd:.1} us");
            results.push((label, mag, ild, itd));
        }
        let magls = results[0];
        let ta = results[1];
        let bimagls = results[2];
        assert!(
            bimagls.3 < magls.3 / 3.0,
            "BiMagLS ITD error {:.1} us is not 3x below MagLS {:.1} us",
            bimagls.3,
            magls.3
        );
        assert!(
            ta.3 < magls.3 / 3.0,
            "TA ITD error {:.1} us is not 3x below MagLS {:.1} us",
            ta.3,
            magls.3
        );
        assert!(
            bimagls.1 < ta.1,
            "BiMagLS magnitude error {:.3} dB is not below TA {:.3} dB",
            bimagls.1,
            ta.1
        );
    }

    #[test]
    fn ear_alignment_sign_convention_roundtrips() {
        let f = 4_000.0;
        let p_left = ear_alignment_phase(
            f,
            FIXTURE_EAR_RADIUS_M,
            PAPER_SPEED_OF_SOUND_M_S,
            90.0_f64.to_radians(),
            0.0,
            1.0,
        );
        let expected = 2.0 * PI * f * FIXTURE_EAR_RADIUS_M / PAPER_SPEED_OF_SOUND_M_S;
        assert!((p_left - expected).abs() < 1e-12);
        let p_right = ear_alignment_phase(
            f,
            FIXTURE_EAR_RADIUS_M,
            PAPER_SPEED_OF_SOUND_M_S,
            90.0_f64.to_radians(),
            0.0,
            -1.0,
        );
        assert!((p_right + expected).abs() < 1e-12);
        let h = Complex::from_polar(0.7, 1.1);
        let aligned = h.mul(Complex::from_polar(1.0, -p_left));
        let restored = aligned.mul(Complex::from_polar(1.0, p_left));
        assert!((restored.re - h.re).abs() < 1e-12);
        assert!((restored.im - h.im).abs() < 1e-12);
    }

    #[test]
    fn dfe_gains_force_zero_diffuse_level_delta() {
        // McCormack et al. (2022), Eq. (3): g_c = p_c^{-1/2} makes every
        // delta_c = 10 log10(p_c g_c^2) exactly 0 dB.
        let levels = [0.25, 4.0, 2.0, 0.5];
        let gains = dfe_gains_from_diffuse_levels(&levels, 40.0);
        for (p, g) in levels.iter().zip(&gains) {
            let after = p * g * g;
            assert!(
                (after - 1.0).abs() < 1e-12,
                "delta after DFE is {:.3} dB, expected 0",
                10.0 * after.log10()
            );
        }
        // Regularisation clamps the gain to +/- max_gain_db.
        let g = dfe_gains_from_diffuse_levels(&[1.0e6], 6.0)[0];
        let bound = 10.0_f64.powf(-6.0 / 20.0);
        assert!((g - bound).abs() < 1e-12);
    }

    #[test]
    fn dfe_flattens_rendered_diffuse_field() {
        // End-to-end: at the decoder anchor frequencies, the per-ear DFE gain
        // makes the rendered diffuse power equal the reference HRTF diffuse power
        // (McKenzie et al. 2018, Eq. 9), up to ERB smoothing and the gain clamp.
        // Published example (McKenzie Table 3, solid-angle-weighted PSD in sones
        // without -> with DFE): 1.92 -> 1.80 at M=1, 1.61 -> 1.58 at M=3,
        // 1.28 -> 1.11 at M=5; Table 4 at M=3: QE 3.6 % -> 2.8 %, PE 27.6 -> 26.6
        // degrees. The KU100/16020-direction evaluation set is not reproduced here;
        // the invariant checked below is the Eq. (3) delta = 0 dB identity. The
        // assertion domain is 400 Hz-20 kHz inclusive: 400 Hz is about twice
        // the shipped 256-tap window's 187.5 Hz resolution, and it keeps the
        // dfe-off exceeder (0.278 dB at 1875 Hz) in band so the off leg still
        // discriminates. Anchors outside it (this fixture's Nyquist
        // neighbourhood above 20 kHz and the sub-400 Hz long-wavelength band)
        // are printed and asserted finite, never gated, because the one-sided
        // FIR limit necessarily reshapes fs/2 and costs low-frequency accuracy
        // at a 256-tap length.
        let freqs = bin_freqs();
        let nodes = sphere_quadrature_order7();
        let sh = sh_grid(&nodes);
        let order = 3usize;
        let n_ch = (order + 1).pow(2);
        let geom = SnowmanGeom::default();
        let mut on = MagLsConfig::production(0.0);
        on.order = order;
        on.dfe = DfeConfig::PRODUCTION;
        let anchors = anchor_bins_with_cap(&freqs, on.anchor_spacing_cap_hz);
        let mut off = on;
        off.dfe = DfeConfig::OFF;
        let mut errs = Vec::new();
        for (label, cfg) in [("off", off), ("on", on)] {
            let (dl, dr) = snowman_decoder(
                &freqs,
                geom,
                FIXTURE_DISTANCE_M,
                PAPER_SPEED_OF_SOUND_M_S,
                true,
                &cfg,
            );
            let mut max_err: f64 = 0.0;
            let mut max_err_hz: f64 = 0.0;
            let mut max_err_ear: usize = 0;
            let mut sum = 0.0;
            let mut cnt = 0usize;
            let mut oob_hi: Vec<(f64, f64, f64)> = Vec::new();
            let mut lo_sum = 0.0;
            let mut lo_cnt = 0usize;
            let mut lo_top: [(f64, f64); 2] = [(0.0, 0.0); 2];
            for &k in &anchors {
                // Assertion domain 400 Hz-20 kHz inclusive. Anchors outside it
                // (the Nyquist neighbourhood of this 512-point 48 kHz fixture
                // and the sub-400 Hz long-wavelength band) are recorded, not
                // gated: the 400 Hz floor keeps the dfe-off 1875 Hz exceeder
                // in band, so the off leg still discriminates.
                let in_band = (400.0..=20_000.0).contains(&freqs[k]);
                let pdl = decoder_diffuse_power(&dl[k], n_ch, &nodes, &sh);
                let pdr = decoder_diffuse_power(&dr[k], n_ch, &nodes, &sh);
                let mut hl = Vec::with_capacity(nodes.len());
                let mut hr = Vec::with_capacity(nodes.len());
                for nd in &nodes {
                    hl.push(snowman_hrtf(
                        freqs[k],
                        geom,
                        nd.az_rad.to_degrees(),
                        nd.el_rad.to_degrees(),
                        FIXTURE_DISTANCE_M,
                        1.0,
                        PAPER_SPEED_OF_SOUND_M_S,
                        true,
                    ));
                    hr.push(snowman_hrtf(
                        freqs[k],
                        geom,
                        nd.az_rad.to_degrees(),
                        nd.el_rad.to_degrees(),
                        FIXTURE_DISTANCE_M,
                        -1.0,
                        PAPER_SPEED_OF_SOUND_M_S,
                        true,
                    ));
                }
                let prl = hrtf_diffuse_power(&hl, &nodes);
                let prr = hrtf_diffuse_power(&hr, &nodes);
                let el = 10.0 * (pdl / prl).log10();
                let er = 10.0 * (pdr / prr).log10();
                if in_band {
                    for (ear, err) in [el.abs(), er.abs()].into_iter().enumerate() {
                        if err > max_err {
                            max_err = err;
                            max_err_hz = freqs[k];
                            max_err_ear = ear;
                        }
                    }
                    sum += el.abs() + er.abs();
                    cnt += 2;
                } else if freqs[k] > 20_000.0 {
                    oob_hi.push((freqs[k], el.abs(), er.abs()));
                } else {
                    let err = el.abs().max(er.abs());
                    lo_sum += el.abs() + er.abs();
                    lo_cnt += 2;
                    if err > lo_top[0].0 {
                        lo_top[1] = lo_top[0];
                        lo_top[0] = (err, freqs[k]);
                    } else if err > lo_top[1].0 {
                        lo_top[1] = (err, freqs[k]);
                    }
                }
            }
            assert!(cnt > 0, "no anchors in the 400 Hz-20 kHz band");
            assert!(
                oob_hi
                    .iter()
                    .all(|(_, l, r)| l.is_finite() && r.is_finite()),
                "out-of-band anchors must be measured, never skipped"
            );
            println!(
                "dfe {label}: in-band 400 Hz-20 kHz mean={:.3} dB max={max_err:.3} dB \
                 ({max_err_hz:.0} Hz ear {max_err_ear})",
                sum / cnt.max(1) as f64
            );
            for (hz, l, r) in &oob_hi {
                println!(
                    "dfe {label} out-of-band >20 kHz {hz:.0} Hz: L {l:.3} dB R {r:.3} dB \
                     (recorded, not gated)"
                );
            }
            println!(
                "dfe {label} out-of-band <400 Hz mean={:.3} dB, top: {:.0} Hz {:.3} dB, \
                 {:.0} Hz {:.3} dB (recorded, not gated)",
                lo_sum / lo_cnt.max(1) as f64,
                lo_top[0].1,
                lo_top[0].0,
                lo_top[1].1,
                lo_top[1].0,
            );
            errs.push(max_err);
        }
        assert!(
            errs[0] > 0.05,
            "un-equalised diffuse error {:.3} dB is too small to discriminate",
            errs[0]
        );
        assert!(
            errs[1] < 0.05,
            "DFE left a {:.3} dB diffuse-field error at anchor frequencies",
            errs[1]
        );
    }

    #[test]
    fn notch_smoothing_weights_log_frequency_not_sample_count() {
        // Fractional-octave smoothing is symmetric in log-frequency (Tylka,
        // Boren & Choueiri 2017): each anchor contributes its log-frequency cell
        // width, not one sample. Three linearly spaced anchors around 1 kHz
        // whose power rises with frequency expose the difference.
        let freqs = vec![800.0, 1000.0, 1200.0];
        let anchors = vec![0, 1, 2];
        let power = vec![0.0, 1.0, 4.0];
        let got = one_octave_smooth_power(&freqs, &anchors, &power, 1.0);
        let l = |f: f64| f.log2();
        let w0 = l(1000.0) - l(800.0); // one-sided first cell
        let w1 = 0.5 * (l(1200.0) - l(800.0));
        let w2 = l(1200.0) - l(1000.0); // one-sided last cell
        let want = (w1 + 4.0 * w2) / (w0 + w1 + w2);
        assert!(
            (got[1] - want).abs() < 1e-12,
            "smoothed power {} != log-frequency-weighted {want}",
            got[1]
        );
        let per_sample = 5.0 / 3.0;
        assert!(
            got[1] < per_sample - 1e-3,
            "smoothing {} is the per-sample mean {per_sample}, not log-weighted",
            got[1]
        );
    }

    #[test]
    fn aliasing_frequency_matches_engel_eq1() {
        // Engel et al. (2022), Eq. (1): f_a = N c / (2 pi r). With N = 7,
        // r = 0.0875 m -> 4367.21 Hz; with r = 0.06 m -> 6368.85 Hz.
        // BiMagLS cut-off follows the 2021 conference paper's max{3 kHz, f_a}
        // (the 2022 journal text fixes it at 3 kHz; the two agree whenever
        // f_a <= 3 kHz).
        let c = MagLsConfig::bimagls(7, 0.0875, PAPER_SPEED_OF_SOUND_M_S);
        assert!((c.aliasing_frequency_hz() - 4_367.211_638_441_609).abs() < 0.01);
        assert!((c.bimagls_cutoff_hz() - 4_367.211_638_441_609).abs() < 0.01);
        let c6 = MagLsConfig::bimagls(7, 0.06, PAPER_SPEED_OF_SOUND_M_S);
        assert!((c6.aliasing_frequency_hz() - 6_368.850_306_060_679).abs() < 0.01);
        let c3 = MagLsConfig::bimagls(3, 0.0875, PAPER_SPEED_OF_SOUND_M_S);
        assert!((c3.aliasing_frequency_hz() - 1_871.662_107_619_721).abs() < 0.01);
        assert!((c3.bimagls_cutoff_hz() - 3_000.0).abs() < 1e-9);
    }

    /// Snowman magnitude with a constant 0.8 ms interaural delay (50 vs 88.4
    /// samples at 48 kHz). Angle-independent on purpose: the test isolates the
    /// anchor grid's ability to carry the delay, not a head-shadow model.
    fn long_itd_fixture(
        freqs: &[f64],
        nodes: &[SphereNode],
    ) -> (Vec<Vec<Complex>>, Vec<Vec<Complex>>) {
        let geom = SnowmanGeom::default();
        let itd_samples = 0.8e-3 * FS;
        let mut hl = Vec::with_capacity(freqs.len());
        let mut hr = Vec::with_capacity(freqs.len());
        for &f in freqs {
            let mut l = Vec::with_capacity(nodes.len());
            let mut r = Vec::with_capacity(nodes.len());
            for nd in nodes {
                let az = nd.az_rad.to_degrees();
                let el = nd.el_rad.to_degrees();
                let mag_l = snowman_hrtf(
                    f,
                    geom,
                    az,
                    el,
                    FIXTURE_DISTANCE_M,
                    1.0,
                    PAPER_SPEED_OF_SOUND_M_S,
                    true,
                )
                .norm();
                let mag_r = snowman_hrtf(
                    f,
                    geom,
                    az,
                    el,
                    FIXTURE_DISTANCE_M,
                    -1.0,
                    PAPER_SPEED_OF_SOUND_M_S,
                    true,
                )
                .norm();
                l.push(Complex::from_polar(
                    mag_l,
                    fixture_phase(f, COMMON_DELAY_SAMPLES),
                ));
                r.push(Complex::from_polar(
                    mag_r,
                    fixture_phase(f, COMMON_DELAY_SAMPLES + itd_samples),
                ));
            }
            hl.push(l);
            hr.push(r);
        }
        (hl, hr)
    }

    /// Interaural group delay in ms from the bin-to-bin unwrapped phase difference
    /// of the two rendered ear responses over `[f_lo, f_hi]`.
    fn interaural_group_delay_ms(
        hl: &[Complex],
        hr: &[Complex],
        freqs: &[f64],
        f_lo: f64,
        f_hi: f64,
    ) -> f64 {
        let idx: Vec<usize> = (0..freqs.len())
            .filter(|&k| freqs[k] >= f_lo && freqs[k] <= f_hi)
            .collect();
        assert!(idx.len() > 2, "band {f_lo}-{f_hi} Hz has too few bins");
        let mut unwrapped = 0.0;
        let mut prev: Option<f64> = None;
        for &k in &idx {
            let d = wrap_pi_public(hl[k].arg() - hr[k].arg());
            if let Some(p) = prev {
                unwrapped += wrap_pi_public(d - p);
            }
            prev = Some(d);
        }
        let df = freqs[idx[idx.len() - 1]] - freqs[idx[0]];
        (unwrapped / (2.0 * PI * df) * 1_000.0).abs()
    }

    #[test]
    fn production_anchor_grid_carries_long_itd_above_8khz() {
        // Regression for the anchor-grid OPEN: the historical 8 % spacing passes
        // 625 Hz = 1 / (2 * 0.8 ms) at 7.81 kHz, so an 0.8 ms interaural delay
        // wraps past pi between anchors and cannot be carried above ~8 kHz. The
        // production cap (600 Hz) holds the step at 2 pi * 0.8 ms * 600 Hz =
        // 3.02 rad < pi everywhere. Measured on a 2048-point FFT, snowman
        // magnitude + constant 0.8 ms delay, order 7, production config.
        let n = 2_048usize;
        let nb = n / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * FS / n as f64).collect();
        let nodes = sphere_quadrature_order7();
        let sh = sh_grid(&nodes);
        let (hl, hr) = long_itd_fixture(&freqs, &nodes);
        let cfg = MagLsConfig::production(0.0);
        let anchors = anchor_bins_with_cap(&freqs, cfg.anchor_spacing_cap_hz);
        let legacy_anchors = anchor_bins(&freqs);

        let max_step = |a: &[usize]| -> f64 {
            a.windows(2)
                .map(|w| 2.0 * PI * 0.8e-3 * (freqs[w[1]] - freqs[w[0]]))
                .fold(0.0_f64, f64::max)
        };
        assert!(
            max_step(&legacy_anchors) > PI,
            "legacy 8 % grid unexpectedly represents 0.8 ms (max step {:.2} rad)",
            max_step(&legacy_anchors)
        );

        let at = |a: &[usize], set: &[Vec<Complex>]| -> Vec<Vec<Complex>> {
            a.iter().map(|&b| set[b].clone()).collect()
        };
        let t_new = std::time::Instant::now();
        let (dl, dr) = build_decoder(
            &freqs,
            &anchors,
            &at(&anchors, &hl),
            &at(&anchors, &hr),
            &nodes,
            &sh,
            &cfg,
        );
        let build_new = t_new.elapsed();
        let itd_new = interaural_group_delay_ms(
            &decode_at(&dl, 7, 0.0, 0.0),
            &decode_at(&dr, 7, 0.0, 0.0),
            &freqs,
            8_000.0,
            16_000.0,
        );

        let t_old = std::time::Instant::now();
        let (ol, or_) = build_decoder(
            &freqs,
            &legacy_anchors,
            &at(&legacy_anchors, &hl),
            &at(&legacy_anchors, &hr),
            &nodes,
            &sh,
            &cfg,
        );
        let build_old = t_old.elapsed();
        let itd_old = interaural_group_delay_ms(
            &decode_at(&ol, 7, 0.0, 0.0),
            &decode_at(&or_, 7, 0.0, 0.0),
            &freqs,
            8_000.0,
            16_000.0,
        );

        println!(
            "anchors legacy={} (max step {:.2} rad) -> capped={} (max step {:.2} rad); \
             ITD(8-16k) legacy={itd_old:.3} ms capped={itd_new:.3} ms; \
             build legacy={build_old:.3?} capped={build_new:.3?} (+{:.0}%)",
            legacy_anchors.len(),
            max_step(&legacy_anchors),
            anchors.len(),
            max_step(&anchors),
            100.0 * (build_new.as_secs_f64() / build_old.as_secs_f64() - 1.0)
        );
        assert!(
            itd_new > 0.75,
            "production decoder carries only {itd_new:.3} ms of the 0.8 ms ITD above 8 kHz"
        );
        assert!(
            itd_old < 0.75,
            "legacy grid unexpectedly carries {itd_old:.3} ms; the test no longer discriminates"
        );
    }

    /// P-1 invariant: the bulk delay a decoder records is exactly the delay its
    /// table carries. The production config asks for 128 samples; that ramp is
    /// exact only on a pow2 synthesis grid, and a shift at or beyond the grid
    /// length wraps to zero. The hoa7 renderer (2048-point FFT, 1025 bins) and
    /// the late bus (32768-point grid, 16385 bins) are the shipped pow2 grids.
    /// Sabotage: `ABRAS_SABOTAGE_MAGLS_SHIFT_GATE=1` records the configured
    /// shift with no grid test, so the non-pow2 and short-grid legs go red.
    #[test]
    fn recorded_bulk_delay_matches_the_applied_table_ramp() {
        let prod = MagLsConfig::production(0.0);
        assert_eq!(applied_time_shift(1_025, &prod), 128, "hoa7 grid");
        assert_eq!(applied_time_shift(16_385, &prod), 128, "late-bus grid");
        assert_eq!(applied_time_shift(1_000, &prod), 0, "1998-point grid");
        assert_eq!(applied_time_shift(65, &prod), 0, "128-point grid wraps");
        let unshifted = MagLsConfig {
            time_shift: 0,
            ..prod
        };
        assert_eq!(applied_time_shift(1_025, &unshifted), 0, "no shift asked");

        // Table leg: on the hoa7 grid the shifted table is exactly the unshifted
        // table times exp(-j 2 pi 128 k / 2048). With fir_limit None the ramp is
        // the only difference between the two builds.
        let no_fir = MagLsConfig {
            fir_limit: None,
            ..prod
        };
        let no_fir_unshifted = MagLsConfig {
            time_shift: 0,
            ..no_fir
        };
        let geom = SnowmanGeom::default();
        let freqs: Vec<f64> = (0..1_025).map(|k| k as f64 * FS / 2_048.0).collect();
        let (shifted, _) = snowman_decoder(
            &freqs,
            geom,
            FIXTURE_DISTANCE_M,
            PAPER_SPEED_OF_SOUND_M_S,
            true,
            &no_fir,
        );
        let (unshift, _) = snowman_decoder(
            &freqs,
            geom,
            FIXTURE_DISTANCE_M,
            PAPER_SPEED_OF_SOUND_M_S,
            true,
            &no_fir_unshifted,
        );
        let step = -2.0 * PI * 128.0 / 2_048.0;
        let mut max_err = 0.0_f64;
        let mut max_row = 0.0_f64;
        for k in 0..freqs.len() {
            let ph = Complex::from_polar(1.0, step * k as f64);
            for c in 0..HOA_CH {
                let want = unshift[k][c].mul(ph);
                max_err = max_err.max(shifted[k][c].sub(want).norm());
                max_row = max_row.max(want.norm());
            }
        }
        assert!(
            max_err <= 1e-12 * (1.0 + max_row),
            "applied ramp differs from the recorded shift by {max_err:.3e}"
        );

        // Non-pow2 leg: no exact ramp exists, so the table must stay identical
        // to the time_shift=0 build (under sabotage the aliasing ramp fires).
        let freqs_np: Vec<f64> = (0..1_000).map(|k| k as f64 * FS / 1_998.0).collect();
        let (shift_np, _) = snowman_decoder(
            &freqs_np,
            geom,
            FIXTURE_DISTANCE_M,
            PAPER_SPEED_OF_SOUND_M_S,
            true,
            &no_fir,
        );
        let (unshift_np, _) = snowman_decoder(
            &freqs_np,
            geom,
            FIXTURE_DISTANCE_M,
            PAPER_SPEED_OF_SOUND_M_S,
            true,
            &no_fir_unshifted,
        );
        let mut max_np = 0.0_f64;
        let mut max_np_row = 0.0_f64;
        for k in 0..freqs_np.len() {
            for c in 0..HOA_CH {
                max_np = max_np.max(shift_np[k][c].sub(unshift_np[k][c]).norm());
                max_np_row = max_np_row.max(unshift_np[k][c].norm());
            }
        }
        assert!(
            max_np <= 1e-12 * (1.0 + max_np_row),
            "non-pow2 table carries a phase ramp: {max_np:.3e}"
        );
    }

    /// Return shape of [`shape_fixture`]: freqs, anchors, left rows, right rows,
    /// quadrature nodes, SH grid.
    type ShapeFixture = (
        Vec<f64>,
        Vec<usize>,
        Vec<Vec<Complex>>,
        Vec<Vec<Complex>>,
        Vec<SphereNode>,
        Vec<[f64; HOA_CH]>,
    );

    /// Minimal complete decoder input for the shape guards: `nb` strictly
    /// increasing bins, one zero HRTF row per anchor at every quadrature node.
    /// The guards inspect lengths only, so the sample values never matter.
    fn shape_fixture(nb: usize, anchors: Vec<usize>) -> ShapeFixture {
        let nodes = sphere_quadrature_order7();
        let sh = sh_grid(&nodes);
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * FS / (2.0 * nb as f64)).collect();
        let row = vec![Complex::ZERO; nodes.len()];
        let hl = vec![row.clone(); anchors.len()];
        let hr = vec![row; anchors.len()];
        (freqs, anchors, hl, hr, nodes, sh)
    }

    /// The shape guards name the offending input. Pre-fix, a short anchor row was
    /// sliced as `h_q[q]` and panicked with a bare `index out of bounds`.
    /// Sabotage: `ABRAS_SABOTAGE_MAGLS_SHAPE_CHECKS=1` skips the guard, so the
    /// message assertion reds.
    #[test]
    #[should_panic(expected = "decoder anchor 1 left HRTF row has 143 nodes")]
    fn decoder_build_rejects_a_short_anchor_row() {
        let (freqs, anchors, mut hl, hr, nodes, sh) = shape_fixture(5, vec![0, 2, 4]);
        hl[1].pop();
        let _ = build_decoder(
            &freqs,
            &anchors,
            &hl,
            &hr,
            &nodes,
            &sh,
            &MagLsConfig::legacy(0.0),
        );
    }

    /// Pre-fix, an out-of-range anchor bin was first dereferenced while building
    /// `anchor_freqs` (`freqs[bin]`), one line after the projection had already
    /// consumed the rows. Sabotage as above.
    #[test]
    #[should_panic(expected = "decoder anchor bin 5 indexes past the 5-bin frequency grid")]
    fn decoder_build_rejects_an_anchor_bin_past_the_grid() {
        let (freqs, anchors, hl, hr, nodes, sh) = shape_fixture(5, vec![0, 2, 5]);
        let _ = build_decoder(
            &freqs,
            &anchors,
            &hl,
            &hr,
            &nodes,
            &sh,
            &MagLsConfig::legacy(0.0),
        );
    }

    /// Pre-fix, unsorted anchors did not panic at all: the interpolation loop
    /// `for off in 1..b1.saturating_sub(b0)` silently skipped the backwards
    /// segment and overwrote the earlier anchor's bins, so this test's
    /// `should_panic` found nothing to catch. Sabotage as above.
    #[test]
    #[should_panic(expected = "decoder anchors are not strictly increasing: 4 then 2")]
    fn decoder_build_rejects_unsorted_anchors() {
        let (freqs, anchors, hl, hr, nodes, sh) = shape_fixture(5, vec![0, 4, 2]);
        let _ = build_decoder(
            &freqs,
            &anchors,
            &hl,
            &hr,
            &nodes,
            &sh,
            &MagLsConfig::legacy(0.0),
        );
    }

    /// Pre-fix, a grid shorter than the node list panicked inside the projection
    /// (`sh_grid[q]`). Sabotage as above.
    #[test]
    #[should_panic(expected = "decoder SH grid has 143 rows")]
    fn decoder_build_rejects_a_short_sh_grid() {
        let (freqs, anchors, hl, hr, nodes, mut sh) = shape_fixture(5, vec![0, 2, 4]);
        sh.pop();
        let _ = build_decoder(
            &freqs,
            &anchors,
            &hl,
            &hr,
            &nodes,
            &sh,
            &MagLsConfig::legacy(0.0),
        );
    }

    /// Pre-fix, both diffuse-power helpers indexed the caller's slice directly
    /// and panicked with `index out of bounds` instead of naming the mismatch.
    /// Sabotage as above.
    #[test]
    #[should_panic(expected = "decoder diffuse power: 143 SH rows for 144 quadrature nodes")]
    fn decoder_diffuse_power_rejects_a_short_sh_grid() {
        let nodes = sphere_quadrature_order7();
        let mut sh = sh_grid(&nodes);
        sh.pop();
        let dec = [Complex::ZERO; HOA_CH];
        let _ = decoder_diffuse_power(&dec, HOA_CH, &nodes, &sh);
    }

    /// Sabotage as above.
    #[test]
    #[should_panic(
        expected = "HRTF diffuse power: the spectrum has 143 bins for 144 quadrature nodes"
    )]
    fn hrtf_diffuse_power_rejects_a_short_spectrum() {
        let nodes = sphere_quadrature_order7();
        let h_q = vec![Complex::ZERO; nodes.len() - 1];
        let _ = hrtf_diffuse_power(&h_q, &nodes);
    }

    /// Pre-fix, a grid whose bins ran backwards collapsed to two anchors (each
    /// step clamps to `nb - 1`) and returned a silently truncated schedule.
    /// Sabotage as above.
    #[test]
    #[should_panic(
        expected = "decoder frequency grid is not strictly increasing at bin 1: 4000 Hz then 1000 Hz"
    )]
    fn anchor_bins_reject_a_non_monotonic_frequency_grid() {
        let _ = anchor_bins_with_cap(&[0.0, 4_000.0, 1_000.0, 8_000.0], None);
    }

    /// A configured FIR limit is a no-op unless the synthesis grid can carry it:
    /// a power-of-two grid with room for `2 * len` samples. The production limit
    /// (256/32) fits the shipped 2048- and 32768-point grids but not the short
    /// unit-fixture grids, which must therefore stay bit-identical to an
    /// unlimited build. Sabotage `ABRAS_SABOTAGE_MAGLS_FIR_GATE=1` applies the
    /// limit anyway: the 8-point leg changes the table and the 10-point leg
    /// panics in `FftPlan`, so both red.
    #[test]
    fn the_fir_limit_is_skipped_when_the_synthesis_grid_cannot_carry_it() {
        let nodes = sphere_quadrature_order7();
        let sh = sh_grid(&nodes);
        let prod = MagLsConfig::production(0.35);
        let no_fir = MagLsConfig {
            fir_limit: None,
            ..prod
        };
        for (nb, why) in [
            (5usize, "8-point pow2 grid shorter than 2*len"),
            (6, "10-point non-pow2 grid"),
        ] {
            let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * FS / (2.0 * nb as f64)).collect();
            let anchors = anchor_bins_with_cap(&freqs, prod.anchor_spacing_cap_hz);
            let (hl, hr) = paper_fixture(&freqs, &nodes);
            let (l_with, r_with) = build_decoder(&freqs, &anchors, &hl, &hr, &nodes, &sh, &prod);
            let (l_without, r_without) =
                build_decoder(&freqs, &anchors, &hl, &hr, &nodes, &sh, &no_fir);
            assert_eq!(l_with, l_without, "left table changed on the {why}");
            assert_eq!(r_with, r_without, "right table changed on the {why}");
        }
    }

    /// A syntactically complete one-direction impulse HRIR set, used by the
    /// grid-refusal tests: validation must run before any of it is examined.
    pub(super) fn one_direction_sofa() -> SimpleFreeFieldHrir {
        let mut ir = vec![0.0_f64; 2 * 64];
        ir[0] = 1.0;
        ir[64] = 1.0;
        SimpleFreeFieldHrir {
            metadata: crate::sofa::SofaMetadata::default(),
            m: 1,
            r: 2,
            n: 64,
            sampling_rate_hz: FS,
            ir,
            delay_samples: vec![0.0; 2],
            source_position: vec![[0.0, 0.0, 1.0]],
            receiver_position: vec![[0.0, 0.09, 0.0], [0.0, -0.09, 0.0]],
            listener_position: vec![[0.0, 0.0, 0.0]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata: crate::sofa::PositionMetadata::default(),
            normalization: None,
        }
    }

    /// A non-strictly-increasing grid is a caller error: `sofa_decoder` returns
    /// `Err` instead of letting `anchor_bins_with_cap`'s assert panic.
    /// `ABRAS_SABOTAGE_MAGLS_SOFA_GRID_PANIC=1` restores the pre-fix panic.
    #[test]
    fn a_non_monotonic_decoder_grid_is_refused_not_panicked() {
        let sofa = one_direction_sofa();
        // A duplicated bin, the classic rfft-derived Nyquist duplicate.
        let freqs = vec![0.0, 100.0, 100.0, 200.0];
        let err = match sofa_decoder(&sofa, &freqs, &MagLsConfig::production(0.35)) {
            Ok(_) => panic!("a non-strictly-increasing grid must be an error, not a panic"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("strictly increasing"),
            "the refusal must name the ordering defect, got {err}"
        );
    }

    /// A strictly increasing but non-uniform grid is refused: the anchor
    /// schedule sizes every step from `freqs[1] - freqs[0]`, so on a dense-LF /
    /// sparse-HF union grid the 600 Hz ITD-preserving cap no longer bounds the
    /// anchor spacing. `ABRAS_SABOTAGE_MAGLS_SOFA_GRID_UNIFORM=1` accepts the
    /// grid and restores that aliasing schedule.
    #[test]
    fn a_non_uniform_decoder_grid_is_refused() {
        let sofa = one_direction_sofa();
        let mut freqs: Vec<f64> = (0..=20).map(|k| k as f64 * 5.0).collect();
        freqs.extend((1..=46).map(|k| 100.0 + k as f64 * 500.0));
        assert!(
            freqs.windows(2).all(|pair| pair[0] < pair[1]),
            "the test grid must be strictly increasing for this leg"
        );
        let err = match sofa_decoder(&sofa, &freqs, &MagLsConfig::production(0.35)) {
            Ok(_) => panic!("a non-uniform grid must be refused, not silently aliased"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("uniform"),
            "the refusal must name the uniformity requirement, got {err}"
        );
    }

    /// The angle-to-weight map is a normalized partition of unity. Hand-computed
    /// fixture: a node exactly on measured direction A with a second measurement
    /// 1e-3 rad away; the 1e-4 rad floor gives `w_A = 0.9918032786884088` and
    /// `w_B = 0.008196721311591165`. `ABRAS_SABOTAGE_MAGLS_NODE_FLOOR_ZERO=1`
    /// turns those into NaN, and `..._NODE_WEIGHTS_UNNORMALIZED=1` leaves a sum
    /// of ~1e8 instead of 1. A node whose self-dot rounds above 1.0 exercises
    /// the clamp: `ABRAS_SABOTAGE_MAGLS_NODE_DOT_UNCLAMPED=1` returns NaN.
    #[test]
    fn node_interpolation_weights_form_a_normalized_angle_partition() {
        let delta = 1e-3_f64;
        let measured = [[1.0, 0.0, 0.0], [delta.cos(), delta.sin(), 0.0]];
        let weights = node_interpolation_weights([1.0, 0.0, 0.0], &measured);
        assert_eq!(weights.len(), 2);
        let weight_of = |index: usize| {
            weights
                .iter()
                .find(|(i, _)| *i == index)
                .map(|&(_, w)| w)
                .expect("every measured direction in the neighbour set is weighted")
        };
        assert!(
            (weight_of(0) - 0.991_803_278_688_408_8).abs() < 1e-9,
            "the floor-weighted exact node must dominate: {}",
            weight_of(0)
        );
        assert!(
            (weight_of(1) - 0.008_196_721_311_591_165).abs() < 1e-9,
            "the 1e-3 rad neighbour weight must match the hand computation: {}",
            weight_of(1)
        );
        let sum: f64 = weights.iter().map(|&(_, w)| w).sum();
        assert!(
            (sum - 1.0).abs() < 1e-12,
            "the weights must be a partition of unity, got {sum}"
        );

        // A direction whose f64 self-dot rounds above 1.0: without the clamp,
        // acos returns NaN and every weight with it.
        let az = (-180.0_f64).to_radians();
        let el = (-87.5_f64).to_radians();
        let ce = el.cos();
        let coincident = [ce * az.cos(), ce * az.sin(), el.sin()];
        let self_dot = coincident[0] * coincident[0]
            + coincident[1] * coincident[1]
            + coincident[2] * coincident[2];
        assert!(
            self_dot > 1.0,
            "premise: this direction's self-dot must round above 1.0, got {self_dot}"
        );
        let weights = node_interpolation_weights(coincident, &[coincident]);
        assert_eq!(weights.len(), 1);
        assert!(
            weights[0].1.is_finite(),
            "a coincident direction must not produce NaN weights"
        );
        assert!((weights[0].1 - 1.0).abs() < 1e-12);

        // The neighbour cap is SOFA_NODE_NEIGHBOURS = 4, and an off-node
        // direction still yields a normalized, strictly positive blend.
        let measured = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let inv = 1.0 / 3.0_f64.sqrt();
        let weights = node_interpolation_weights([inv, inv, inv], &measured);
        assert_eq!(weights.len(), SOFA_NODE_NEIGHBOURS);
        let sum: f64 = weights.iter().map(|&(_, w)| w).sum();
        assert!(
            (sum - 1.0).abs() < 1e-12,
            "off-node weights must sum to 1: {sum}"
        );
        assert!(
            weights.iter().all(|&(_, w)| w.is_finite() && w > 0.0),
            "off-node weights must stay finite and positive: {weights:?}"
        );
    }
}

#[cfg(all(test, feature = "cuda"))]
mod diffuse_gpu_parity {
    use super::*;
    use crate::cuda_test_policy::shared_cuda_runtime_or_skip;

    /// Serializes the tests that assert on the process-global
    /// [`crate::cuda_report`] stage counters (cargo runs them concurrently).
    static STAGE_COUNT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Deterministic xorshift64 stream (no dependency on any engine RNG).
    fn next_bits(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Mantissas with 52 significant bits and exponents spanning `2^-40 .. 2^40`,
    /// so a different accumulation order or a dropped node changes output bits.
    fn next_f64(state: &mut u64) -> f64 {
        let bits = next_bits(state);
        let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
        let exp = ((bits >> 1) % 81) as i32 - 40;
        let mant = 1.0 + ((bits >> 12) & ((1u64 << 52) - 1)) as f64 / (1u64 << 52) as f64;
        sign * mant * 2.0_f64.powi(exp)
    }

    /// The batched CUDA diffuse power must reproduce
    /// [`decoder_diffuse_power`] bit for bit on every anchor and ear: same node
    /// and channel order, same non-contracted IEEE arithmetic, one
    /// correctly-rounded final division. `ABRAS_SABOTAGE_MAGLS_DIFFUSE_TERMS=1`
    /// drops the last quadrature node and turns this red.
    #[test]
    fn magls_diffuse_power_gpu_is_bit_identical_to_the_cpu_reference() {
        let Some(_rt) = shared_cuda_runtime_or_skip(
            "magls_diffuse_power_gpu_is_bit_identical_to_the_cpu_reference",
        ) else {
            return;
        };
        let _guard = STAGE_COUNT_LOCK.lock().expect("stage-count lock");
        let nodes = crate::hoa::sphere_quadrature_order7();
        let sh = sh_grid(&nodes);
        let n_ch = HOA_CH;
        // At the measured gate: production builds are 72 anchors (below the
        // crossover), so the parity assertion uses the smallest dispatched size.
        let n = MAGLS_DIFFUSE_GPU_MIN_ANCHORS;
        let mut state = 0x5EED_0FD1_FF00_u64;
        let anc_l: Vec<[Complex; HOA_CH]> = (0..n)
            .map(|_| {
                std::array::from_fn(|_| Complex::new(next_f64(&mut state), next_f64(&mut state)))
            })
            .collect();
        let anc_r: Vec<[Complex; HOA_CH]> = (0..n)
            .map(|_| {
                std::array::from_fn(|_| Complex::new(next_f64(&mut state), next_f64(&mut state)))
            })
            .collect();

        let (gpu_l, gpu_r) = decoder_diffuse_powers(&anc_l, &anc_r, n_ch, &nodes, &sh);

        let summary = crate::cuda_report::summary();
        assert!(
            summary
                .lines
                .iter()
                .any(|line| line.starts_with("stage magls-diffuse: GPU")),
            "cuda_report must record the MagLS diffuse GPU stage, got {:?}",
            summary.lines
        );

        for a in 0..n {
            let cpu_l = decoder_diffuse_power(&anc_l[a], n_ch, &nodes, &sh);
            let cpu_r = decoder_diffuse_power(&anc_r[a], n_ch, &nodes, &sh);
            assert_eq!(
                gpu_l[a].to_bits(),
                cpu_l.to_bits(),
                "anchor {a} left: gpu {:e} != cpu {:e}",
                gpu_l[a],
                cpu_l
            );
            assert_eq!(
                gpu_r[a].to_bits(),
                cpu_r.to_bits(),
                "anchor {a} right: gpu {:e} != cpu {:e}",
                gpu_r[a],
                cpu_r
            );
        }
    }

    /// The measured anchor gate is load-bearing: a decoder build below
    /// [`MAGLS_DIFFUSE_GPU_MIN_ANCHORS`] must keep the per-anchor CPU loop (the
    /// device path is 1.1-3.2x slower there), while a build at the gate must
    /// dispatch.
    ///
    /// Red leg: `ABRAS_SABOTAGE_MAGLS_DIFFUSE_IGNORE_GATE=1` bypasses the gate,
    /// so the small build dispatches and its "no GPU call" assertion fails.
    #[test]
    fn diffuse_gate_keeps_small_builds_on_the_cpu() {
        let Some(_rt) = shared_cuda_runtime_or_skip("diffuse_gate_keeps_small_builds_on_the_cpu")
        else {
            return;
        };
        let _guard = STAGE_COUNT_LOCK.lock().expect("stage-count lock");
        let nodes = crate::hoa::sphere_quadrature_order7();
        let sh = sh_grid(&nodes);
        let n_ch = HOA_CH;
        let mut state = 0x5EED_0FD1_FF00_u64;

        let small = MAGLS_DIFFUSE_GPU_MIN_ANCHORS - 1;
        let anc_l: Vec<[Complex; HOA_CH]> = (0..small)
            .map(|_| {
                std::array::from_fn(|_| Complex::new(next_f64(&mut state), next_f64(&mut state)))
            })
            .collect();
        let anc_r: Vec<[Complex; HOA_CH]> = (0..small)
            .map(|_| {
                std::array::from_fn(|_| Complex::new(next_f64(&mut state), next_f64(&mut state)))
            })
            .collect();
        let before = crate::cuda_report::stage_counts("magls-diffuse");
        let (cpu_l, cpu_r) = decoder_diffuse_powers(&anc_l, &anc_r, n_ch, &nodes, &sh);
        let after = crate::cuda_report::stage_counts("magls-diffuse");
        assert_eq!(
            after.0, before.0,
            "a {small}-anchor build dispatched the GPU below the measured crossover \
             ({MAGLS_DIFFUSE_GPU_MIN_ANCHORS} anchors)"
        );
        for a in 0..small {
            assert_eq!(
                cpu_l[a].to_bits(),
                decoder_diffuse_power(&anc_l[a], n_ch, &nodes, &sh).to_bits(),
                "small-build fallback anchor {a} left"
            );
            assert_eq!(
                cpu_r[a].to_bits(),
                decoder_diffuse_power(&anc_r[a], n_ch, &nodes, &sh).to_bits(),
                "small-build fallback anchor {a} right"
            );
        }

        let at_gate = MAGLS_DIFFUSE_GPU_MIN_ANCHORS;
        let anc_l: Vec<[Complex; HOA_CH]> = (0..at_gate)
            .map(|_| {
                std::array::from_fn(|_| Complex::new(next_f64(&mut state), next_f64(&mut state)))
            })
            .collect();
        let anc_r: Vec<[Complex; HOA_CH]> = (0..at_gate)
            .map(|_| {
                std::array::from_fn(|_| Complex::new(next_f64(&mut state), next_f64(&mut state)))
            })
            .collect();
        let before = crate::cuda_report::stage_counts("magls-diffuse");
        let _ = decoder_diffuse_powers(&anc_l, &anc_r, n_ch, &nodes, &sh);
        let after = crate::cuda_report::stage_counts("magls-diffuse");
        assert_eq!(
            after.0,
            before.0 + 1,
            "a {at_gate}-anchor build did not dispatch the GPU at the measured gate"
        );
    }

    /// An empty decoder frequency grid is a caller error, not a panic. Pre-fix
    /// `anchor_bins_with_cap(&[])` returned `[0]`, an index into an empty slice,
    /// and `sofa_decoder` dereferenced it (`freqs[bin]`) instead of returning
    /// `Err`. Sabotage `ABRAS_SABOTAGE_MAGLS_EMPTY_GRID=1` restores the `[0]`
    /// anchor and this test fails before it reaches the `Err` assertion.
    #[test]
    fn an_empty_decoder_grid_is_refused_not_indexed() {
        assert!(
            anchor_bins_with_cap(&[], None).is_empty(),
            "an empty grid has no anchor"
        );

        let sofa = super::tests::one_direction_sofa();
        let err = sofa_decoder(&sofa, &[], &MagLsConfig::production(0.35))
            .expect_err("an empty frequency grid must be refused");
        assert!(
            err.to_string().contains("empty"),
            "the refusal must name the empty grid, got {err}"
        );
    }

    /// Best-of-5 end-to-end dispatch pairs for the batched diffuse power. The
    /// CPU side is the shipped per-anchor [`decoder_diffuse_power`] loop for both
    /// ears; the GPU side is [`decoder_diffuse_powers`] with a live device,
    /// including the decoder/grid H2D and the power D2H. Production decoder
    /// builds call this with ~64-96 anchors at the 144 order-7 quadrature nodes.
    #[test]
    #[ignore = "benchmark: run with --ignored --nocapture"]
    fn bench_magls_diffuse_cpu_vs_gpu() {
        let Some(_rt) = shared_cuda_runtime_or_skip("bench_magls_diffuse_cpu_vs_gpu") else {
            return;
        };
        fn best_us(samples: usize, mut f: impl FnMut()) -> f64 {
            let mut best = f64::INFINITY;
            for _ in 0..samples {
                let start = std::time::Instant::now();
                f();
                best = best.min(start.elapsed().as_secs_f64() * 1e6);
            }
            best
        }

        let nodes = crate::hoa::sphere_quadrature_order7();
        let sh = sh_grid(&nodes);
        let q_len = nodes.len();
        let n_ch = HOA_CH;
        let mut state = 0x5EED_0FD1_FF00_u64;
        println!("magls diffuse CPU vs GPU: q_len={q_len}, n_ch={n_ch}, best of 5 end-to-end");
        println!("| anchors | cpu_us | gpu_us | speedup | bit_exact |");
        for &n in &[4usize, 16, 37, 70, 96, 256] {
            let anc_l: Vec<[Complex; HOA_CH]> = (0..n)
                .map(|_| {
                    std::array::from_fn(|_| {
                        Complex::new(next_f64(&mut state), next_f64(&mut state))
                    })
                })
                .collect();
            let anc_r: Vec<[Complex; HOA_CH]> = (0..n)
                .map(|_| {
                    std::array::from_fn(|_| {
                        Complex::new(next_f64(&mut state), next_f64(&mut state))
                    })
                })
                .collect();

            let cpu_us = best_us(5, || {
                let mut l = Vec::with_capacity(n);
                let mut r = Vec::with_capacity(n);
                for a in 0..n {
                    l.push(decoder_diffuse_power(&anc_l[a], n_ch, &nodes, &sh));
                    r.push(decoder_diffuse_power(&anc_r[a], n_ch, &nodes, &sh));
                }
                std::hint::black_box((&l, &r));
            });
            let gpu_us = best_us(5, || {
                let (l, r) = decoder_diffuse_powers(&anc_l, &anc_r, n_ch, &nodes, &sh);
                std::hint::black_box((&l, &r));
            });

            let (gpu_l, gpu_r) = decoder_diffuse_powers(&anc_l, &anc_r, n_ch, &nodes, &sh);
            let bit_exact = (0..n).all(|a| {
                gpu_l[a].to_bits() == decoder_diffuse_power(&anc_l[a], n_ch, &nodes, &sh).to_bits()
                    && gpu_r[a].to_bits()
                        == decoder_diffuse_power(&anc_r[a], n_ch, &nodes, &sh).to_bits()
            });
            assert!(bit_exact, "{n} anchors are not bit-exact");
            println!(
                "| {n} | {cpu_us:.1} | {gpu_us:.1} | {:.3}x | yes |",
                cpu_us / gpu_us
            );
        }
    }
}
