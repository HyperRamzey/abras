//! Phase-coherent 2.0 → 7.1 Primary–Ambient Extraction (PAE) upmixer for feeding
//! directly into the `Plus` binaural renderer.
//!
//! ## Literature Foundation (100% Patent-Clean)
//!
//! 1. **Jianjun He, Ee-Leng Tan & Woon-Seng Gan (IEEE/ACM TASLP 2014 & 2015)** —
//!    *Linear Estimation Based Primary-Ambient Extraction* + *Ambient Spectrum
//!    Estimation (ASE)*: closed-form 2×2 Hermitian covariance eigendecomposition
//!    (`R_xx = λ_1 v_1 v_1^H + λ_2 v_2 v_2^H`) separating directional primary sources
//!    (`λ_1 - λ_2`) from diffuse ambience (`2 λ_2`) without musical noise or rear vocal leak.
//! 2. **He's ASE residual and the analytic APES solution.** He's form defines the
//!    ambient as the exact residual `a = x - p` ([`pae_decompose_bin_exact`], used by
//!    the exact-ITU modes). The analytic APES solution (`AS.m`, Lu, Liang & Shi,
//!    comments on He's APES, IEEE/ACM TASLP 2023) derives the primary by minimising
//!    it on a circle whose centre and radius come from the panning coefficient `k`,
//!    then takes the ambient as the residual; it is not implemented here. The
//!    `Legacy` / `Immersive3d` path uses an ABRAS quadrature variant instead — see
//!    [`pae_decompose_bin`] for the documented deviation and its measured invariant.
//! 3. **Sebastian Kraft & Udo Zölzer (DAFx-15, AES 140th 2016, DAFx-16)** —
//!    *Stereo Signal Decomposition and Upmixing to Surround and 3D Audio*:
//!    azimuth panning extraction into `FL / FC / FR` plus mutually-prime
//!    unit-magnitude Schroeder all-pass decorrelation lattices (`|H(e^{jω})| == 1.0`,
//!    pairwise `|ICC| < 0.10`) so surround beds never comb-filter when folded
//!    into `Plus`. The legacy path uses four branches (`SL / SR / BL / BR`); the
//!    `Immersive3d` path extends the tree to eight (`SL SR BL BR TFL TFR TBL TBR`).
//! 4. **Carlos Avendano & Jean-Marc Jot (JAES 2004)**, *A Frequency-Domain Approach
//!    to Multichannel Upmix*, and **Christof Faller (JAES 2006)** — per-bin
//!    inter-channel coherence on frequency-smoothed spectra separates a coherent
//!    primary image (in-phase → centre) from diffuse ambience (→ surround/height).
//!    The production per-bin decision is this coherence rule: the split weight is
//!    He's quadratic ASE eigen-fraction `((λ1 - λ2) / λ1)^2` (not Avendano's
//!    normalised cross-correlation `|R12| / sqrt(R11 R22)`; the endpoints and
//!    ordering agree, the intermediate weights differ), and the centre gate
//!    `2 a b max(cos φ, 0)` is the Avendano/Faller similarity measure. The
//!    `abras-verify` `coherence_upmix` check drives the production
//!    [`pae_decompose_bin_exact`] + [`route_bin_exact`] through its cases.
//!
//! Output layout matches [`crate::dsp::MASK_7_1`] native plane order:
//! `[0: FL, 1: FR, 2: FC, 3: LFE, 4: BL, 5: BR, 6: SL, 7: SR]`.
//!
//! Pure deterministic `f64` DSP: no external DSP or numerics crates (the config
//! types derive `serde`), and no FMA contraction.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_6, PI, SQRT_2};

use crate::fft::{Complex, FftPlan};
use crate::hoa::{HOA_CH, HOA_ORDER, HoARotation, MagLsDecoder, eval_sh_order7};
use crate::stn::{StnBlock, StnDecomposer, sqrt_hann_cola_window, sr_scale};

/// Channel indices matching [`crate::dsp::MASK_7_1`] (`FL FR FC LFE BL BR SL SR`).
pub const CH_IDX_FL: usize = 0;
pub const CH_IDX_FR: usize = 1;
pub const CH_IDX_FC: usize = 2;
pub const CH_IDX_LFE: usize = 3;
pub const CH_IDX_BL: usize = 4;
pub const CH_IDX_BR: usize = 5;
pub const CH_IDX_SL: usize = 6;
pub const CH_IDX_SR: usize = 7;

/// Non-LFE bed order for the 7.1.4 layout:
/// `FL FR FC BL BR SL SR TFL TFR TBL TBR`.
pub const BED_714_FL: usize = 0;
pub const BED_714_FR: usize = 1;
pub const BED_714_FC: usize = 2;
pub const BED_714_BL: usize = 3;
pub const BED_714_BR: usize = 4;
pub const BED_714_SL: usize = 5;
pub const BED_714_SR: usize = 6;
pub const BED_714_TFL: usize = 7;
pub const BED_714_TFR: usize = 8;
pub const BED_714_TBL: usize = 9;
pub const BED_714_TBR: usize = 10;
/// Number of non-LFE beds in the 7.1.4 layout.
pub const BEDS_714: usize = 11;
/// Number of non-LFE beds in the 9.1.6 layout.
pub const BEDS_916: usize = 15;
/// Maximum non-LFE bed count across the supported layouts.
pub const MAX_BEDS: usize = BEDS_916;

/// Non-LFE bed order for the 9.1.6 layout:
/// `FL FR FC BL BR FLC FRC SL SR TFL TFR TBL TBR TFC TBC`.
pub const BED_916_FL: usize = 0;
pub const BED_916_FR: usize = 1;
pub const BED_916_FC: usize = 2;
pub const BED_916_BL: usize = 3;
pub const BED_916_BR: usize = 4;
pub const BED_916_FLC: usize = 5;
pub const BED_916_FRC: usize = 6;
pub const BED_916_SL: usize = 7;
pub const BED_916_SR: usize = 8;
pub const BED_916_TFL: usize = 9;
pub const BED_916_TFR: usize = 10;
pub const BED_916_TBL: usize = 11;
pub const BED_916_TBR: usize = 12;
pub const BED_916_TFC: usize = 13;
pub const BED_916_TBC: usize = 14;

/// BS.775 stereo fold-down weights for the 9.1.6 layout in
/// `[FL FR FC LFE BL BR FLC FRC SL SR TFL TFR TBL TBR TFC TBC]` order.
///
/// The front-wide and height beds fold at `1/sqrt(2)`; the LFE and the two
/// shared top-centre beds are outside the exact-null fold (`d = 0`).
pub const BS775_STEREO_WEIGHTS_916: [f64; 16] = [
    1.0,
    1.0,
    FRAC_1_SQRT_2,
    0.0,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    0.0,
    0.0,
];

/// BS.775 stereo fold-down weights for the 7.1.4 layout in
/// `[FL FR FC LFE BL BR SL SR TFL TFR TBL TBR]` channel order.
///
/// Heights fold at `1/sqrt(2)` like the horizontal beds; the LFE is excluded
/// from the stereo downmix.
pub const BS775_STEREO_WEIGHTS_714: [f64; 12] = [
    1.0,
    1.0,
    FRAC_1_SQRT_2,
    0.0,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
    FRAC_1_SQRT_2,
];

/// Upmix engine mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum UpmixMode {
    /// Existing PAE + quadrature-ambient (abras variant) 2.0 → 7.1 path, bit-exact
    /// with previous releases.
    #[default]
    Legacy,
    /// Downmix-exact 2.0 → 7.1.4 / 9.1.6: He residual ASE split, smooth ERB
    /// ambient partition, quadrature rotation disabled and no decorrelation, so the
    /// BS.775 stereo fold-down reconstructs the input to machine precision.
    ExactItu,
    /// Immersive 3D: abras quadrature ambient (see [`pae_decompose_bin`]) plus the
    /// Kraft-Zölzer decorrelation tree on the surround and height beds. No exact-null
    /// claim in this mode.
    Immersive3d,
}

/// Target speaker layout for the non-legacy modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum UpmixLayout {
    /// 7.1.4: `FL FR FC LFE BL BR SL SR TFL TFR TBL TBR`.
    #[default]
    #[serde(rename = "7.1.4")]
    Surround714,
    /// 9.1.6: 7.1.4 plus front-wide `FLC/FRC` and top `TFC/TBC`.
    #[serde(rename = "9.1.6")]
    Surround916,
    /// Order-7 HOA rendered straight to binaural L/R by the anechoic
    /// [`HoaBinauralRenderer`]: no speaker bed and no speaker renderer. The
    /// beam is decoded inside the hop, and the listener pose folds into the
    /// MagLS weights once per pose update.
    #[serde(rename = "hoa7")]
    Hoa7,
}

impl UpmixLayout {
    /// Target bed name used in the loss-chain summary.
    pub fn label(self) -> &'static str {
        if upmix_summary_layout_sabotage() {
            return "7.1";
        }
        match self {
            Self::Surround714 => "7.1.4",
            Self::Surround916 => "9.1.6",
            Self::Hoa7 => "hoa7",
        }
    }
}

/// Configuration for the 2.0 → 7.1 PAE upmixer.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct UpmixCfg {
    /// Opt-in switch (`false` by default; only active when source is 2.0 stereo).
    pub enable: bool,
    /// Center-channel extraction lock strength (`0.0..=1.0`, default `0.80`).
    pub center_extract: f64,
    /// Side-surround (`SL/SR`) ambient energy weight (`0.0..=1.5`, default `0.85`).
    pub surround_level: f64,
    /// Rear-surround (`BL/BR`) ambient energy weight (`0.0..=1.5`, default `0.75`).
    pub rear_level: f64,
    /// Extract low-frequency sub energy into `LFE` via causal 4th-order Linkwitz-Riley filter.
    pub lfe_extract: bool,
    /// LFE crossover cutoff frequency in Hz (`60.0..=160.0`, default `120.0`).
    pub lfe_cutoff_hz: f64,
    /// Surround ambient all-pass decorrelation blend (`0.0..=1.0`, default `1.0`).
    pub decorrelate: f64,
    /// Engine mode (default legacy; see [`UpmixMode`]).
    #[serde(default)]
    pub mode: UpmixMode,
    /// Target layout for the non-legacy modes.
    #[serde(default)]
    pub layout: UpmixLayout,
    /// Ceiling high-pass cutoff in Hz (`180.0..=220.0`, default `200.0`).
    #[serde(default = "default_top_hpf_hz")]
    pub top_hpf_hz: f64,
    /// Optional ceiling low-pass cutoff in Hz (`None` = off).
    #[serde(default)]
    pub top_lpf_hz: Option<f64>,
    /// Spectral tilt on the height sends in dB/octave relative to 1 kHz
    /// (`-6.0..=6.0`, default `0.0`).
    #[serde(default)]
    pub tilt_db_per_oct: f64,
    /// Primary share sent to `SL/SR` on wide-pan content (`0.0..=1.0`, default `0.0`).
    #[serde(default)]
    pub wide_pan: f64,
    /// Use the STN decomposer to lock dialogue and protect transients in the
    /// non-legacy modes (default `true`).
    #[serde(default = "default_true")]
    pub stn_assist: bool,
}

fn default_top_hpf_hz() -> f64 {
    200.0
}

fn default_true() -> bool {
    true
}

impl Default for UpmixCfg {
    fn default() -> Self {
        Self {
            enable: false,
            center_extract: 0.80,
            surround_level: 0.85,
            rear_level: 0.75,
            lfe_extract: true,
            lfe_cutoff_hz: 120.0,
            decorrelate: 1.0,
            mode: UpmixMode::Legacy,
            layout: UpmixLayout::Surround714,
            top_hpf_hz: default_top_hpf_hz(),
            top_lpf_hz: None,
            tilt_db_per_oct: 0.0,
            wide_pan: 0.0,
            stn_assist: true,
        }
    }
}

impl UpmixCfg {
    pub fn validate(&self) -> Result<(), String> {
        if !self.enable {
            return Ok(());
        }
        if !(self.center_extract.is_finite() && (0.0..=1.0).contains(&self.center_extract)) {
            return Err(format!(
                "upmix center_extract must be in 0.0..=1.0 (got {})",
                self.center_extract
            ));
        }
        if !(self.surround_level.is_finite() && (0.0..=1.5).contains(&self.surround_level)) {
            return Err(format!(
                "upmix surround_level must be in 0.0..=1.5 (got {})",
                self.surround_level
            ));
        }
        if !(self.rear_level.is_finite() && (0.0..=1.5).contains(&self.rear_level)) {
            return Err(format!(
                "upmix rear_level must be in 0.0..=1.5 (got {})",
                self.rear_level
            ));
        }
        if !(self.lfe_cutoff_hz.is_finite() && (60.0..=160.0).contains(&self.lfe_cutoff_hz)) {
            return Err(format!(
                "upmix lfe_cutoff_hz must be in 60.0..=160.0 Hz (got {})",
                self.lfe_cutoff_hz
            ));
        }
        if !(self.decorrelate.is_finite() && (0.0..=1.0).contains(&self.decorrelate)) {
            return Err(format!(
                "upmix decorrelate must be in 0.0..=1.0 (got {})",
                self.decorrelate
            ));
        }
        if self.mode != UpmixMode::Legacy {
            if !(self.top_hpf_hz.is_finite() && (180.0..=220.0).contains(&self.top_hpf_hz)) {
                return Err(format!(
                    "upmix top_hpf_hz must be in 180..=220 Hz (got {})",
                    self.top_hpf_hz
                ));
            }
            if let Some(f) = self.top_lpf_hz {
                if !(f.is_finite() && (1_000.0..=20_000.0).contains(&f)) {
                    return Err(format!(
                        "upmix top_lpf_hz must be in 1000..=20000 Hz (got {f})"
                    ));
                }
                if f <= self.top_hpf_hz {
                    return Err(format!(
                        "upmix top_lpf_hz ({f}) must be above top_hpf_hz ({})",
                        self.top_hpf_hz
                    ));
                }
            }
            if !(self.tilt_db_per_oct.is_finite() && (-6.0..=6.0).contains(&self.tilt_db_per_oct)) {
                return Err(format!(
                    "upmix tilt_db_per_oct must be in -6..=6 (got {})",
                    self.tilt_db_per_oct
                ));
            }
            if !(self.wide_pan.is_finite() && (0.0..=1.0).contains(&self.wide_pan)) {
                return Err(format!(
                    "upmix wide_pan must be in 0.0..=1.0 (got {})",
                    self.wide_pan
                ));
            }
        }
        Ok(())
    }

    pub fn summary(&self) -> String {
        if !self.enable {
            return "off".to_string();
        }
        let lfe = if self.lfe_extract {
            format!("LFE {:.0} Hz", self.lfe_cutoff_hz)
        } else {
            "LFE off".to_string()
        };
        match self.mode {
            UpmixMode::Legacy => format!(
                "PAE 2.0->7.1 (center {:.0}%, side {:.2}, rear {:.2}, {lfe}, decorr {:.0}%)",
                self.center_extract * 100.0,
                self.surround_level,
                self.rear_level,
                self.decorrelate * 100.0
            ),
            UpmixMode::ExactItu => format!(
                "exact-itu 2.0->{} (center {:.0}%, {lfe}, top HPF {:.0} Hz, tilt {:+.1} dB/oct)",
                self.layout.label(),
                self.center_extract * 100.0,
                self.top_hpf_hz,
                self.tilt_db_per_oct
            ),
            UpmixMode::Immersive3d => format!(
                "immersive-3d 2.0->{} (center {:.0}%, {lfe}, decorr {:.0}%)",
                self.layout.label(),
                self.center_extract * 100.0,
                self.decorrelate * 100.0
            ),
        }
    }
}

/// Result of 2×2 Hermitian covariance PCA + ASE + APES decomposition at one TF bin.
#[derive(Debug, Clone, Copy)]
pub struct PaeBin {
    pub p_l: Complex,
    pub p_r: Complex,
    pub a_l: Complex,
    pub a_r: Complex,
    /// Center-ness weight in `[0.0, 1.0]` (`1.0` = mono in-phase center, `0.0` = hard-panned or antiphase).
    pub centerness: f64,
}

/// Closed-form 2×2 Hermitian covariance EVD (He TASLP 2014/2015 PCA + ASE) with the
/// abras quadrature ambient variant: the correlated residual along `v_1` is rotated
/// into opposite quadrature (`+j` on L, `-j` on R) and the ambient is rescaled to the
/// exact Parseval target `E_in - E_p`.
///
/// This is **not** a published APES form. He's ASE split defines the ambient as the
/// exact residual `a = x - p` ([`pae_decompose_bin_exact`]); the analytic APES
/// solution (`AS.m`, Lu, Liang & Shi, IEEE/ACM TASLP 2023) derives the primary by
/// minimising it on a circle whose centre and radius come from the panning
/// coefficient `k`, which this blind per-bin split does not estimate. The variant is
/// kept because `Legacy` is bit-exact with previous releases and `Immersive3d`'s
/// decorrelation tree is built on its ambient.
///
/// The variant's invariant is exact per-bin Parseval conservation:
/// `|p_l|^2 + |p_r|^2 + |a_l|^2 + |a_r|^2 == |xl|^2 + |xr|^2`, at the cost of
/// `p + a == x` (the identity [`pae_decompose_bin_exact`] preserves instead). Both
/// are measured in
/// `tests::pae_quadrature_variant_and_he_residual_split_hold_their_own_identities`.
#[inline]
pub fn pae_decompose_bin(xl: Complex, xr: Complex, r11: f64, r22: f64, r12: Complex) -> PaeBin {
    let e_in = xl.norm_sq() + xr.norm_sq();
    let tr = r11 + r22;
    if tr <= 1e-24 || e_in <= 1e-30 {
        return PaeBin {
            p_l: Complex::ZERO,
            p_r: Complex::ZERO,
            a_l: Complex::ZERO,
            a_r: Complex::ZERO,
            centerness: 0.0,
        };
    }

    let diff = r11 - r22;
    let r12_abs2 = r12.norm_sq();
    let disc = (diff * diff + 4.0 * r12_abs2).max(0.0).sqrt();
    let lam1 = 0.5 * (tr + disc);
    let lam2 = (0.5 * (tr - disc)).max(0.0);

    // Principal unit eigenvector v1 = [v1_0, v1_1] of R_xx.
    let (v1_0, v1_1, a_mag, b_mag, cos_phi) = if r12_abs2 > 1e-30 {
        let r12_abs = r12_abs2.sqrt();
        let phase = Complex::new(r12.re / r12_abs, r12.im / r12_abs);
        let (a, b) = if r11 >= r22 {
            (lam1 - r22, r12_abs)
        } else {
            (r12_abs, lam1 - r11)
        };
        let nrm = a.hypot(b).max(1e-24);
        let a = a / nrm;
        let b = b / nrm;
        (Complex::new(a, 0.0), phase.conj().scale(b), a, b, phase.re)
    } else if r11 >= r22 {
        (Complex::ONE, Complex::ZERO, 1.0, 0.0, 0.0)
    } else {
        (Complex::ZERO, Complex::ONE, 0.0, 1.0, 0.0)
    };

    // Orthogonal eigenvector v2 = [-conj(v1_1), conj(v1_0)].
    let v2_0 = Complex::new(-v1_1.re, v1_1.im);
    let v2_1 = v1_0.conj();

    // Projections of instantaneous X = [xl, xr]^T onto eigenbasis {v1, v2}.
    let proj1 = v1_0.conj().mul(xl).add(v1_1.conj().mul(xr));
    let proj2 = v2_0.conj().mul(xl).add(v2_1.conj().mul(xr));

    // Jianjun He (2015) ASE primary energy fraction with quadratic Wishart debiasing:
    // `((lam1 - lam2) / lam1)^2` stays exactly 1.0 for coherent point sources (lam2 = 0)
    // while suppressing finite-sample eigenvalue spread on diffuse uncorrelated ambience.
    let raw_coh = ((lam1 - lam2) / lam1.max(1e-24)).clamp(0.0, 1.0);
    let p_frac = raw_coh * raw_coh;
    let w_p = p_frac.sqrt();
    let w_a1 = (1.0 - p_frac).max(0.0).sqrt();

    let p_l = proj1.mul(v1_0).scale(w_p);
    let p_r = proj1.mul(v1_1).scale(w_p);

    // abras quadrature ambient variant (see the function docs; not a published form):
    // rotate the correlated residual along v1 into opposite quadrature (+j on L, -j on R)
    // so ambient L/R do not inherit the primary component's inter-channel phase lock,
    // then normalize ambient power to exact `e_in - e_p` for strict Parseval conservation.
    let r1_l = proj1.mul(v1_0).scale(w_a1);
    let r1_r = proj1.mul(v1_1).scale(w_a1);
    let rot_r1_l = Complex::new(-r1_l.im, r1_l.re); // +j * r1_l
    let rot_r1_r = Complex::new(r1_r.im, -r1_r.re); // -j * r1_r

    let mut a_l = rot_r1_l.add(proj2.mul(v2_0));
    let mut a_r = rot_r1_r.add(proj2.mul(v2_1));

    let e_p = p_l.norm_sq() + p_r.norm_sq();
    let e_a_target = (e_in - e_p).max(0.0);
    let e_a_cur = a_l.norm_sq() + a_r.norm_sq();
    if e_a_cur > 1e-30 && e_a_target > 0.0 {
        let s = (e_a_target / e_a_cur).sqrt();
        a_l = a_l.scale(s);
        a_r = a_r.scale(s);
    } else if e_a_target <= 0.0 {
        a_l = Complex::ZERO;
        a_r = Complex::ZERO;
    }

    // Centerness: 2*a*b*max(cos_phi, 0) equals 1.0 for in-phase mono center and 0.0 for hard L/R.
    let centerness = (2.0 * a_mag * b_mag * cos_phi.max(0.0)).clamp(0.0, 1.0);

    PaeBin {
        p_l,
        p_r,
        a_l,
        a_r,
        centerness,
    }
}

/// Primary/ambient split with the ambience defined as the exact residual
/// `a = x - p` (He 2014/2015 ASE) instead of the abras quadrature rotation.
///
/// This guarantees `p_l + a_l == xl` and `p_r + a_r == xr` per bin, which is
/// what makes the BS.775 stereo fold-down of the routed beds reconstruct the
/// input exactly. The residual retains the coherent remainder, so the
/// `|p|^2 + |a|^2 == |x|^2` identity of [`pae_decompose_bin`] does not apply
/// to this split; the sum identity does.
#[inline]
pub fn pae_decompose_bin_exact(
    xl: Complex,
    xr: Complex,
    r11: f64,
    r22: f64,
    r12: Complex,
) -> PaeBin {
    let mut pae = pae_decompose_bin(xl, xr, r11, r22, r12);
    pae.a_l = xl.sub(pae.p_l);
    pae.a_r = xr.sub(pae.p_r);
    pae
}

/// 5-bin triangular spectral smoothing of the covariance at bin `k`, shared by
/// [`Upmixer::smoothed_cov`] and [`HoaUpmixer::smoothed_cov`] and replayed
/// term-for-term by the batched PAE kernel (`upmix_pae.cu`).
#[inline]
fn smoothed_cov_at(r11: &[f64], r22: &[f64], r12: &[Complex], k: usize) -> (f64, f64, Complex) {
    let nb = r11.len();
    debug_assert_eq!(r22.len(), nb);
    debug_assert_eq!(r12.len(), nb);
    let k_m2 = k.saturating_sub(2);
    let k_m1 = k.saturating_sub(1);
    let k_p1 = (k + 1).min(nb - 1);
    let k_p2 = (k + 2).min(nb - 1);
    let r11 = 0.1 * r11[k_m2] + 0.2 * r11[k_m1] + 0.4 * r11[k] + 0.2 * r11[k_p1] + 0.1 * r11[k_p2];
    let r22 = 0.1 * r22[k_m2] + 0.2 * r22[k_m1] + 0.4 * r22[k] + 0.2 * r22[k_p1] + 0.1 * r22[k_p2];
    let r12 = Complex::new(
        0.1 * r12[k_m2].re
            + 0.2 * r12[k_m1].re
            + 0.4 * r12[k].re
            + 0.2 * r12[k_p1].re
            + 0.1 * r12[k_p2].re,
        0.1 * r12[k_m2].im
            + 0.2 * r12[k_m1].im
            + 0.4 * r12[k].im
            + 0.2 * r12[k_p1].im
            + 0.1 * r12[k_p2].im,
    );
    (r11, r22, r12)
}

/// `ABRAS_SABOTAGE_UPMIX_PAE_SPLIT=1`: dispatch the batched split with the
/// `exact` flag flipped, so the GPU ambient differs from the CPU reference and
/// `pae_gpu_matches_cpu_reference_within_the_documented_tolerance` goes red.
/// Test-only: the shipped library compiles the literal `false`.
#[cfg(all(test, feature = "cuda"))]
fn pae_split_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_UPMIX_PAE_SPLIT")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// `#[cfg(all(feature = "cuda", not(test)))]` twin of [`pae_split_sabotage`]:
/// always off in the shipped library.
#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn pae_split_sabotage() -> bool {
    false
}

/// `ABRAS_PAE_GPU=1` opts the legacy PAE split into the batched CUDA kernel.
///
/// Off by default: the measured production pair (`pae_split_benchmark_table`,
/// `benchmark-split.log`) has the GPU dispatch losing on most shapes
/// (0.02–0.64x over 129–16385 bins) with a single win at the largest
/// exact-mode shape (1.43x at 16385 bins); the dispatch policy keeps a stage
/// on the CPU unless its measured production dispatch wins across the working
/// range. The kernel and its parity test stay compiled under `cuda`/test;
/// only the default dispatch changes. Cached once per process.
#[cfg(feature = "cuda")]
fn pae_gpu_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        let opted_in = matches!(
            std::env::var("ABRAS_PAE_GPU").ok().as_deref(),
            Some("1") | Some("true")
        );
        opted_in || pae_default_gpu_sabotage()
    })
}

/// `#[cfg(not(feature = "cuda"))]` twin of [`pae_gpu_enabled`]: without the
/// feature there is no kernel to dispatch.
#[cfg(not(feature = "cuda"))]
#[inline]
fn pae_gpu_enabled() -> bool {
    false
}

/// `ABRAS_SABOTAGE_UPMIX_PAE_DEFAULT_GPU=1` flips the PAE split default to the
/// GPU, so `the_pae_split_dispatch_is_opt_in_and_records_its_choice` is shown
/// red before it counts. Test-only: the shipped library compiles `false`.
#[cfg(all(test, feature = "cuda"))]
fn pae_default_gpu_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_UPMIX_PAE_DEFAULT_GPU")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// `#[cfg(all(feature = "cuda", not(test)))]` twin of
/// [`pae_default_gpu_sabotage`]: always off in the shipped library.
#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn pae_default_gpu_sabotage() -> bool {
    false
}

/// Batched PAE decomposition of one hop (see
/// [`abras_cuda::AbrasCudaRuntime::run_upmix_pae_bins`]).
///
/// The production dispatch calls this only when `ABRAS_PAE_GPU=1` opts in; the
/// parity test below calls it directly so the kernel stays verified.
///
/// `spec_l`/`spec_r` are the hop's complex spectra and `r11`/`r22`/`r12` the raw
/// per-bin covariance state the kernel smooths (same 5-bin triangular kernel and
/// accumulation order as [`smoothed_cov_at`]). Returns `None` — leaving the
/// caller to run [`pae_decompose_bin`] / [`pae_decompose_bin_exact`] per bin —
/// when the `cuda` feature is off, no runtime is available, the input shapes
/// disagree, or the device call fails; a shape or device failure is recorded as
/// a CPU fallback under stage `"upmix-pae"`.
#[cfg(feature = "cuda")]
fn gpu_pae_bins(
    spec_l: &[Complex],
    spec_r: &[Complex],
    r11: &[f64],
    r22: &[f64],
    r12: &[Complex],
    exact: bool,
) -> Option<Vec<PaeBin>> {
    let nb = spec_l.len();
    if nb == 0 || spec_r.len() != nb || r11.len() != nb || r22.len() != nb || r12.len() != nb {
        crate::cuda_report::record_cpu_fallback(
            "upmix-pae",
            format!(
                "shape mismatch: nb={nb}, spec_r={}, r11={}, r22={}, r12={}",
                spec_r.len(),
                r11.len(),
                r22.len(),
                r12.len()
            ),
        );
        return None;
    }
    let rt = crate::blackwell::shared_cuda_runtime()?;
    let xl_re: Vec<f64> = spec_l.iter().map(|c| c.re).collect();
    let xl_im: Vec<f64> = spec_l.iter().map(|c| c.im).collect();
    let xr_re: Vec<f64> = spec_r.iter().map(|c| c.re).collect();
    let xr_im: Vec<f64> = spec_r.iter().map(|c| c.im).collect();
    let r12_re: Vec<f64> = r12.iter().map(|c| c.re).collect();
    let r12_im: Vec<f64> = r12.iter().map(|c| c.im).collect();
    let exact = exact != pae_split_sabotage();
    match rt.run_upmix_pae_bins(
        &xl_re, &xl_im, &xr_re, &xr_im, r11, r22, &r12_re, &r12_im, nb, exact,
    ) {
        Ok(out) => {
            crate::cuda_report::record_gpu(
                "upmix-pae",
                format!("kernel=abras_upmix_pae_bins, nbins={nb}, exact={exact}"),
            );
            Some(
                (0..nb)
                    .map(|k| PaeBin {
                        p_l: Complex::new(out.p_l_re[k], out.p_l_im[k]),
                        p_r: Complex::new(out.p_r_re[k], out.p_r_im[k]),
                        a_l: Complex::new(out.a_l_re[k], out.a_l_im[k]),
                        a_r: Complex::new(out.a_r_re[k], out.a_r_im[k]),
                        centerness: out.centerness[k],
                    })
                    .collect(),
            )
        }
        Err(e) => {
            crate::cuda_report::record_cpu_fallback("upmix-pae", e);
            None
        }
    }
}

/// `#[cfg(not(feature = "cuda"))]` twin of [`gpu_pae_bins`]: the per-bin CPU
/// loop always runs.
#[cfg(not(feature = "cuda"))]
fn gpu_pae_bins(
    _spec_l: &[Complex],
    _spec_r: &[Complex],
    _r11: &[f64],
    _r22: &[f64],
    _r12: &[Complex],
    _exact: bool,
) -> Option<Vec<PaeBin>> {
    None
}

/// The production dispatch of the batched PAE split.
///
/// The kernel runs only when `ABRAS_PAE_GPU=1` opted in; the default hop
/// records the CPU choice and returns `None`, which keeps every caller
/// (`process_hop_legacy`, `process_hop_exact`, and the HOA hop) on the per-bin
/// CPU split. Direct callers (the parity test) use [`gpu_pae_bins`] instead.
fn pae_split_dispatch(
    spec_l: &[Complex],
    spec_r: &[Complex],
    r11: &[f64],
    r22: &[f64],
    r12: &[Complex],
    exact: bool,
) -> Option<Vec<PaeBin>> {
    if pae_gpu_enabled() {
        gpu_pae_bins(spec_l, spec_r, r11, r22, r12, exact)
    } else {
        crate::cuda_report::record_cpu_fallback(
            "upmix-pae",
            "ABRAS_PAE_GPU unset; PAE split stays on the CPU reference \
             (measured 0.03-0.38x)",
        );
        None
    }
}

/// Serializes the tests that read or write the process-global `"upmix-pae"`
/// report counters, so a direct-kernel parity call cannot land between a
/// dispatch test's before/after snapshot.
#[cfg(all(test, feature = "cuda"))]
static PAE_STAGE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// ERB-rate (Cam) in ERB units for a frequency in Hz.
#[inline]
pub fn erb_rate(f_hz: f64) -> f64 {
    21.4 * (1.0 + 0.00437 * f_hz.max(0.0)).log10()
}

/// Glasberg-Moore ERB bandwidth in Hz at `f_hz`.
#[inline]
pub fn erb_bandwidth_hz(f_hz: f64) -> f64 {
    24.7 * (1.0 + 4.37 * f_hz.max(0.0) / 1000.0)
}

/// Raised-cosine step in ERB-rate units, 0 below the transition and 1 above it.
#[inline]
fn smooth_erb_step(nu: f64, center: f64, width: f64) -> f64 {
    if width <= 0.0 {
        return if nu >= center { 1.0 } else { 0.0 };
    }
    let x = ((nu - (center - 0.5 * width)) / width).clamp(0.0, 1.0);
    0.5 * (1.0 - (PI * x).cos())
}

/// Smooth complementary four-way partition of the ambient spectrum across
/// `[SL, BL, TFL, TBL]` (mirrored on the right).
///
/// Band order is `BL` below the first crossover, `SL` between the first and
/// second, `TFL` between the second and third, and `TBL` above the third.
/// Transitions are raised-cosine ramps in ERB-rate with a full transition
/// width of [`Self::width_erb`]. The weights sum to 1 at every frequency, so
/// the four routed beds fold back to exactly the ambient signal when each is
/// downmixed at `d_m = 1/sqrt(2)`.
#[derive(Clone, Copy, Debug)]
pub struct AmbientPartition {
    /// Crossover frequencies in Hz, ascending.
    pub crossovers_hz: [f64; 3],
    /// Full transition width in ERB units (raised-cosine ramp).
    pub width_erb: f64,
}

impl Default for AmbientPartition {
    fn default() -> Self {
        Self {
            crossovers_hz: [500.0, 2_000.0, 6_000.0],
            width_erb: 0.5,
        }
    }
}

impl AmbientPartition {
    /// Partition weights in `[SL, BL, TFL, TBL]` order.
    pub fn weights(&self, f_hz: f64) -> [f64; 4] {
        let nu = erb_rate(f_hz);
        let t0 = smooth_erb_step(nu, erb_rate(self.crossovers_hz[0]), self.width_erb);
        let t1 = smooth_erb_step(nu, erb_rate(self.crossovers_hz[1]), self.width_erb);
        let t2 = smooth_erb_step(nu, erb_rate(self.crossovers_hz[2]), self.width_erb);
        [t0 - t1, 1.0 - t0, t1 - t2, t2]
    }

    /// Partition weights with a height tilt in dB/octave relative to 1 kHz.
    ///
    /// The height share is reweighted and the whole vector renormalized, so
    /// the weights still sum to 1 and the fold-down stays exact.
    pub fn weights_tilted(&self, f_hz: f64, tilt_db_per_oct: f64) -> [f64; 4] {
        let w = self.weights(f_hz);
        if tilt_db_per_oct == 0.0 {
            return w;
        }
        let octaves = (f_hz.max(1.0) / 1_000.0).log2();
        let gain = 10.0_f64.powf(tilt_db_per_oct * octaves / 20.0);
        let horiz = w[0] + w[1];
        let height = w[2] + w[3];
        let norm = horiz + gain * height;
        if norm <= 1e-30 {
            return w;
        }
        [
            w[0] / norm,
            w[1] / norm,
            w[2] * gain / norm,
            w[3] * gain / norm,
        ]
    }

    /// Ceiling-band portion of the ambient partition with the complementary
    /// one-pole ceiling high-pass (and optional low-pass) and the removed band
    /// redirected to the horizontal beds.
    ///
    /// The low-pass magnitude is the one-pole power response
    /// `LP(f) = 1 / (1 + (f/f_c)^2)` and the high-pass is its exact complement
    /// `HP = 1 - LP`, so `LP + HP == 1` at every frequency. The ceiling share
    /// `w2 + w3` is scaled by `HP` (times the optional top low-pass) and by
    /// `1 - transient_ratio` (STN transients never reach the ceiling), and the
    /// removed share is added back to `SL`/`BL` in proportion to their
    /// weights. The returned weights therefore still sum to 1 exactly, which
    /// is what keeps the BS.775 fold-down null intact.
    pub fn weights_ceiling(
        &self,
        f_hz: f64,
        tilt_db_per_oct: f64,
        top_hpf_hz: f64,
        top_lpf_hz: Option<f64>,
        transient_ratio: f64,
    ) -> [f64; 4] {
        let w = self.weights_tilted(f_hz, tilt_db_per_oct);
        let mut ceiling = 1.0 - one_pole_lp_power(f_hz, top_hpf_hz);
        if let Some(f_lpf) = top_lpf_hz {
            ceiling *= one_pole_lp_power(f_hz, f_lpf);
        }
        let keep = 1.0 - transient_ratio.clamp(0.0, 1.0);
        let ceiling = (ceiling.clamp(0.0, 1.0) * keep).clamp(0.0, 1.0);
        let height = w[2] + w[3];
        let redirected = height * (1.0 - ceiling);
        let horiz = w[0] + w[1];
        let (r_sl, r_bl) = if horiz > 1e-12 {
            (redirected * w[0] / horiz, redirected * w[1] / horiz)
        } else {
            // No horizontal share to scale against: send the redirected bass
            // to BL so the partition still sums to 1.
            (0.0, redirected)
        };
        [w[0] + r_sl, w[1] + r_bl, w[2] * ceiling, w[3] * ceiling]
    }
}

/// DropVox center-lock strength applied to STN sines in the dialogue band.
const DROPVOX_GAIN: f64 = 1.0;
/// DropVox dialogue band, `~150 Hz .. 4 kHz`.
const DROPVOX_LO_HZ: f64 = 150.0;
const DROPVOX_HI_HZ: f64 = 4_000.0;

/// One-pole low-pass power response `1 / (1 + (f/f_c)^2)` in `[0, 1]`.
#[inline]
fn one_pole_lp_power(f_hz: f64, fc_hz: f64) -> f64 {
    let r = f_hz.max(0.0) / fc_hz.max(1e-9);
    1.0 / (1.0 + r * r)
}

/// Per-bin exact-itu routing matrix for one STFT bin.
///
/// Fills `out` in `[FL FR FC BL BR SL SR TFL TFR TBL TBR]` order from the
/// residual-ASE split `pae`. `kappa` is the clamped center-extraction weight,
/// `wide` the wide-pan side send, and `w_left`/`w_right` the ambient partition
/// weights in `[SL BL TFL TBL]` order.
///
/// By construction the primary part satisfies
/// `FL + (1/sqrt2)FC + (1/sqrt2)SL_primary == P_L` (mirrored on the right),
/// and the BS.775-weighted sum of the full output equals `P_L + A_L == X_L`.
pub fn route_bin_exact(
    pae: &PaeBin,
    kappa: f64,
    wide: f64,
    w_left: &[f64; 4],
    w_right: &[f64; 4],
    out: &mut [Complex],
) {
    debug_assert!(out.len() >= BEDS_714);
    let inv_sqrt2 = FRAC_1_SQRT_2;
    let fc = pae.p_l.add(pae.p_r).scale(kappa * inv_sqrt2);
    // Primary side send: the bed itself carries `wide / d_s` so the fold-down
    // sees exactly `wide * P_L`.
    let sl_p = pae.p_l.scale(wide / inv_sqrt2);
    let sr_p = pae.p_r.scale(wide / inv_sqrt2);
    let fl = pae.p_l.sub(fc.scale(inv_sqrt2)).sub(sl_p.scale(inv_sqrt2));
    let fr = pae.p_r.sub(fc.scale(inv_sqrt2)).sub(sr_p.scale(inv_sqrt2));

    // Ambient route gain g_m = W_m / d_m with d_m = 1/sqrt(2).
    let g = 1.0 / inv_sqrt2;
    let sl = pae.a_l.scale(w_left[0] * g).add(sl_p);
    let bl = pae.a_l.scale(w_left[1] * g);
    let tfl = pae.a_l.scale(w_left[2] * g);
    let tbl = pae.a_l.scale(w_left[3] * g);
    let sr = pae.a_r.scale(w_right[0] * g).add(sr_p);
    let br = pae.a_r.scale(w_right[1] * g);
    let tfr = pae.a_r.scale(w_right[2] * g);
    let tbr = pae.a_r.scale(w_right[3] * g);

    out[BED_714_FL] = fl;
    out[BED_714_FR] = fr;
    out[BED_714_FC] = fc;
    out[BED_714_BL] = bl;
    out[BED_714_BR] = br;
    out[BED_714_SL] = sl;
    out[BED_714_SR] = sr;
    out[BED_714_TFL] = tfl;
    out[BED_714_TFR] = tfr;
    out[BED_714_TBL] = tbl;
    out[BED_714_TBR] = tbr;
}

/// Per-bin exact-itu routing matrix for the 9.1.6 layout.
///
/// Fills `out` in `[FL FR FC BL BR FLC FRC SL SR TFL TFR TBL TBR TFC TBC]`
/// non-LFE order. The wide-pan primary send goes to the front-wide `FLC/FRC`
/// beds instead of `SL/SR`, so the front-triad identity becomes
/// `FL + (1/sqrt2)FC + (1/sqrt2)FLC == P_L` (mirrored on the right). The
/// shared top-centre beds `TFC/TBC` are outside the stereo fold (`d = 0`) and
/// stay silent in this router. With `d = 1/sqrt2` on every other non-LFE bed
/// the BS.775 fold of the output reconstructs the input.
pub fn route_bin_exact_916(
    pae: &PaeBin,
    kappa: f64,
    wide: f64,
    w_left: &[f64; 4],
    w_right: &[f64; 4],
    out: &mut [Complex],
) {
    debug_assert!(out.len() >= BEDS_916);
    let inv_sqrt2 = FRAC_1_SQRT_2;
    let fc = pae.p_l.add(pae.p_r).scale(kappa * inv_sqrt2);
    let flc = pae.p_l.scale(wide / inv_sqrt2);
    let frc = pae.p_r.scale(wide / inv_sqrt2);
    let fl = pae.p_l.sub(fc.scale(inv_sqrt2)).sub(flc.scale(inv_sqrt2));
    let fr = pae.p_r.sub(fc.scale(inv_sqrt2)).sub(frc.scale(inv_sqrt2));

    // Ambient route gain g_m = W_m / d_m with d_m = 1/sqrt(2).
    let g = 1.0 / inv_sqrt2;
    let sl = pae.a_l.scale(w_left[0] * g);
    let bl = pae.a_l.scale(w_left[1] * g);
    let tfl = pae.a_l.scale(w_left[2] * g);
    let tbl = pae.a_l.scale(w_left[3] * g);
    let sr = pae.a_r.scale(w_right[0] * g);
    let br = pae.a_r.scale(w_right[1] * g);
    let tfr = pae.a_r.scale(w_right[2] * g);
    let tbr = pae.a_r.scale(w_right[3] * g);

    out[BED_916_FL] = fl;
    out[BED_916_FR] = fr;
    out[BED_916_FC] = fc;
    out[BED_916_BL] = bl;
    out[BED_916_BR] = br;
    out[BED_916_FLC] = flc;
    out[BED_916_FRC] = frc;
    out[BED_916_SL] = sl;
    out[BED_916_SR] = sr;
    out[BED_916_TFL] = tfl;
    out[BED_916_TFR] = tfr;
    out[BED_916_TBL] = tbl;
    out[BED_916_TBR] = tbr;
    out[BED_916_TFC] = Complex::ZERO;
    out[BED_916_TBC] = Complex::ZERO;
}

/// First-order Schroeder all-pass section `(g + z^{-D}) / (1 + g z^{-D})` with exact
/// unit magnitude response `|H(e^{jω})| == 1.0` at every frequency.
#[derive(Debug, Clone)]
struct AllPassSection {
    buf: Vec<f64>,
    idx: usize,
    g: f64,
}

impl AllPassSection {
    fn new(delay: usize, g: f64) -> Self {
        Self {
            buf: vec![0.0; delay.max(1)],
            idx: 0,
            g,
        }
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let delayed = self.buf[self.idx];
        let v = x - self.g * delayed;
        let y = self.g * v + delayed;
        self.buf[self.idx] = v;
        self.idx += 1;
        if self.idx == self.buf.len() {
            self.idx = 0;
        }
        y
    }
}

/// 4-stage cascaded Schroeder all-pass decorrelator lattice (Kraft & Zölzer DAFx-15/16).
#[derive(Debug, Clone)]
pub struct AllPassDecorrelator {
    sections: [AllPassSection; 4],
}

impl AllPassDecorrelator {
    /// Build one of the 8 mutually-prime surround/height decorrelator chains
    /// (`ch in 0..8`), scaled with sample rate so group dispersion spans
    /// ~0.6..6.5 ms. Branches 0..4 (`SL SR BL BR`) are unchanged from the
    /// legacy engine, so the legacy path stays bit-identical.
    pub fn for_surround(ch: usize, sample_rate: u32) -> Self {
        const DELAYS_48K: [[usize; 4]; 8] = [
            [29, 67, 131, 227],  // SL
            [37, 79, 149, 251],  // SR
            [43, 89, 167, 277],  // BL
            [53, 103, 191, 307], // BR
            [31, 71, 137, 233],  // TFL
            [41, 83, 157, 263],  // TFR
            [47, 97, 173, 283],  // TBL
            [59, 107, 179, 311], // TBR
        ];
        const GAINS: [[f64; 4]; 8] = [
            [0.62, -0.58, 0.54, -0.50],
            [-0.60, 0.56, -0.52, 0.48],
            [0.58, 0.54, -0.56, -0.46],
            [-0.56, -0.52, 0.50, 0.54],
            [0.64, 0.57, -0.53, -0.49],
            [-0.58, 0.55, 0.51, -0.47],
            [0.60, -0.55, 0.53, 0.49],
            [0.56, -0.54, 0.52, 0.51],
        ];
        let rate_ratio = (sample_rate.max(8_000) as f64) / 48_000.0;
        let ds = DELAYS_48K[ch % 8];
        let gs = GAINS[ch % 8];
        let scale_d = |d: usize| ((d as f64) * rate_ratio).round().max(3.0) as usize;
        Self {
            sections: [
                AllPassSection::new(scale_d(ds[0]), gs[0]),
                AllPassSection::new(scale_d(ds[1]), gs[1]),
                AllPassSection::new(scale_d(ds[2]), gs[2]),
                AllPassSection::new(scale_d(ds[3]), gs[3]),
            ],
        }
    }

    #[inline]
    pub fn tick(&mut self, x: f64) -> f64 {
        let y0 = self.sections[0].tick(x);
        let y1 = self.sections[1].tick(y0);
        let y2 = self.sections[2].tick(y1);
        self.sections[3].tick(y2)
    }
}

/// Direct Form II Transposed 2nd-order Butterworth biquad.
#[derive(Debug, Clone, Copy)]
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
    fn butterworth_lp(fc: f64, sr: f64) -> Self {
        let w0 = 2.0 * PI * (fc / sr).clamp(1e-4, 0.45);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / SQRT_2;
        let a0 = 1.0 + alpha;
        Self {
            b0: (0.5 * (1.0 - cos_w0)) / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: (0.5 * (1.0 - cos_w0)) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn butterworth_hp(fc: f64, sr: f64) -> Self {
        let w0 = 2.0 * PI * (fc / sr).clamp(1e-4, 0.45);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / SQRT_2;
        let a0 = 1.0 + alpha;
        Self {
            b0: (0.5 * (1.0 + cos_w0)) / a0,
            b1: -(1.0 + cos_w0) / a0,
            b2: (0.5 * (1.0 + cos_w0)) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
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

/// 4th-order Linkwitz-Riley (2× cascaded 2nd-order Butterworth) filter.
#[derive(Debug, Clone, Copy)]
struct Lr4 {
    s1: Biquad,
    s2: Biquad,
}

impl Lr4 {
    fn lowpass(fc: f64, sr: f64) -> Self {
        let b = Biquad::butterworth_lp(fc, sr);
        Self { s1: b, s2: b }
    }

    fn highpass(fc: f64, sr: f64) -> Self {
        let b = Biquad::butterworth_hp(fc, sr);
        Self { s1: b, s2: b }
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        self.s2.tick(self.s1.tick(x))
    }
}

/// Streaming 2.0 → 7.1 PAE upmixer.
pub struct Upmixer {
    cfg: UpmixCfg,
    sample_rate: u32,
    n_fft: usize,
    hop: usize,
    nb: usize,
    plan: FftPlan,
    win: Vec<f64>,
    /// Input sliding stereo frames (length `n_fft`).
    in_l: Vec<f64>,
    in_r: Vec<f64>,
    in_fill: usize,
    /// Per-bin smoothed 2×2 Hermitian covariance matrix entries.
    r11: Vec<f64>,
    r22: Vec<f64>,
    r12: Vec<Complex>,
    cov_alpha: f64,
    /// Overlap-add accumulators for the non-LFE STFT beds. Legacy uses
    /// `0..7` (`FL, FR, FC, BL, BR, SL, SR`); the 3D modes use `0..11`.
    ola: [Vec<f64>; MAX_BEDS],
    /// Kraft–Zölzer all-pass decorrelators: legacy uses the first four
    /// (`SL, SR, BL, BR`); the immersive mode uses all eight.
    decorr: [AllPassDecorrelator; 8],
    /// Optional LR4 LFE low-pass and complementary surround/center high-passes.
    lfe_lp: Lr4,
    surr_hp: [Lr4; 4],
    /// Reusable FFT scratch & per-channel spectral buffers.
    frame_buf: Vec<f64>,
    fft_scratch: Vec<Complex>,
    spec_l: Vec<Complex>,
    spec_r: Vec<Complex>,
    out_specs: [Vec<Complex>; MAX_BEDS],
    out_frame: Vec<f64>,
    /// Pre-pan mono front sum for the LFE feed. Keeping it out of the wide-pan
    /// routing is what makes the extracted LFE independent of `wide_pan`.
    lfe_feed_spec: Vec<Complex>,
    lfe_feed_ola: Vec<f64>,
    /// STN assist (non-legacy modes only): decomposer on the mid signal, the
    /// stereo delay line that aligns the analysis with the causal STN masks,
    /// the mask windows on the upmixer's own `n_fft`/`hop` grid, and the
    /// per-bin sines/transients coverage ratios.
    stn: Option<StnDecomposer>,
    stn_block: StnBlock,
    stn_mid: Vec<f64>,
    delay_l: std::collections::VecDeque<f64>,
    delay_r: std::collections::VecDeque<f64>,
    mask_sines: Vec<f64>,
    mask_trans: Vec<f64>,
    spec_sines: Vec<Complex>,
    spec_trans: Vec<Complex>,
    rho_s: Vec<f64>,
    rho_t: Vec<f64>,
    /// Interleaved conversion scratch.
    planar_in_l: Vec<f64>,
    planar_in_r: Vec<f64>,
    planar_out: [Vec<f64>; 8],
    fed: usize,
    emitted: usize,
}

/// Common prefix of a planar stereo pair, in frames.
///
/// The streaming upmixers are public APIs: a decoder that returns mismatched
/// per-channel lengths must not turn into a slice-index panic, so the shorter
/// channel bounds the block and the longer tail is ignored.
#[inline]
fn planar_pair_len(left: &[f64], right: &[f64]) -> usize {
    #[cfg(test)]
    {
        if upmix_ragged_input_sabotage() {
            return left.len();
        }
    }
    left.len().min(right.len())
}

/// Common prefix of a multichannel planar buffer, in frames. Missing channels
/// (a buffer shorter than the layout) contribute silence.
#[inline]
fn planar_channels_len(src: &[Vec<f64>]) -> usize {
    #[cfg(test)]
    {
        if upmix_bed_ragged_sabotage() {
            return src.first().map_or(0, |c| c.len());
        }
    }
    src.iter().map(|c| c.len()).min().unwrap_or(0)
}

impl Upmixer {
    pub fn new(cfg: UpmixCfg, sample_rate: u32) -> Self {
        assert_ne!(
            cfg.layout,
            UpmixLayout::Hoa7,
            "Upmixer is the speaker-bed engine; hoa7 is rendered by HoaBinauralRenderer"
        );
        let scale = sr_scale(sample_rate);
        let n_fft = 2048 * scale;
        let hop = n_fft / 4;
        let nb = n_fft / 2 + 1;
        let plan = FftPlan::new(n_fft);
        let win = sqrt_hann_cola_window(n_fft);

        // ~150 ms covariance smoothing time constant across hops for low Wishart variance.
        let dt = (hop as f64) / (sample_rate.max(8_000) as f64);
        let cov_alpha = 1.0 - (-dt / 0.150).exp();

        let sr_f = sample_rate.max(8_000) as f64;
        let fc = cfg.lfe_cutoff_hz;
        let hp = Lr4::highpass(fc, sr_f);
        let stn = (cfg.stn_assist && cfg.mode != UpmixMode::Legacy)
            .then(|| StnDecomposer::new(sample_rate));
        let stn_lat = stn.as_ref().map_or(0, |s| s.latency_samples());

        Self {
            cfg,
            sample_rate,
            n_fft,
            hop,
            nb,
            plan,
            win,
            in_l: vec![0.0; n_fft],
            in_r: vec![0.0; n_fft],
            in_fill: 0,
            r11: vec![0.0; nb],
            r22: vec![0.0; nb],
            r12: vec![Complex::ZERO; nb],
            cov_alpha,
            ola: std::array::from_fn(|_| vec![0.0; n_fft]),
            decorr: std::array::from_fn(|ch| AllPassDecorrelator::for_surround(ch, sample_rate)),
            lfe_lp: Lr4::lowpass(fc, sr_f),
            surr_hp: [hp; 4],
            frame_buf: vec![0.0; n_fft],
            fft_scratch: vec![Complex::ZERO; n_fft],
            spec_l: vec![Complex::ZERO; nb],
            spec_r: vec![Complex::ZERO; nb],
            out_specs: std::array::from_fn(|_| vec![Complex::ZERO; nb]),
            out_frame: vec![0.0; n_fft],
            lfe_feed_spec: vec![Complex::ZERO; nb],
            lfe_feed_ola: vec![0.0; n_fft],
            stn,
            stn_block: StnBlock::default(),
            stn_mid: Vec::with_capacity(hop),
            delay_l: std::collections::VecDeque::from(vec![0.0; stn_lat]),
            delay_r: std::collections::VecDeque::from(vec![0.0; stn_lat]),
            mask_sines: vec![0.0; n_fft],
            mask_trans: vec![0.0; n_fft],
            spec_sines: vec![Complex::ZERO; nb],
            spec_trans: vec![Complex::ZERO; nb],
            rho_s: vec![0.0; nb],
            rho_t: vec![0.0; nb],
            planar_in_l: Vec::new(),
            planar_in_r: Vec::new(),
            planar_out: std::array::from_fn(|_| Vec::new()),
            fed: 0,
            emitted: 0,
        }
    }

    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Total algorithmic latency in samples: the STFT OLA (`n_fft - hop`) plus
    /// the STN decomposer delay when the assist is active.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.n_fft - self.hop + self.stn.as_ref().map_or(0, |s| s.latency_samples())
    }

    /// Number of planar output channels for the configured mode and layout.
    #[inline]
    pub fn out_channels(&self) -> usize {
        match self.cfg.mode {
            UpmixMode::Legacy => 8,
            UpmixMode::ExactItu | UpmixMode::Immersive3d => match self.cfg.layout {
                UpmixLayout::Surround714 => 12,
                UpmixLayout::Surround916 => 16,
                UpmixLayout::Hoa7 => unreachable!("hoa7 is rendered by HoaBinauralRenderer"),
            },
        }
    }

    /// Process planar stereo slices `left` and `right`, appending planar frames to `out`.
    /// Legacy channel order: `[FL, FR, FC, LFE, BL, BR, SL, SR]`.
    /// Non-legacy channel order: `[FL, FR, FC, LFE, BL, BR, SL, SR, TFL, TFR, TBL, TBR]`.
    ///
    /// If the two slices differ in length, only their common prefix is
    /// processed: the renderer consumes the samples both channels define and
    /// ignores the longer tail instead of panicking on it.
    pub fn process_planar(&mut self, left: &[f64], right: &[f64], out: &mut [Vec<f64>]) {
        debug_assert_eq!(out.len(), self.out_channels());
        let len = planar_pair_len(left, right);
        if len == 0 {
            return;
        }
        self.fed += len;
        let mut idx = 0;
        let write_start = self.n_fft - self.hop;
        while idx < len {
            let take = (self.hop - self.in_fill).min(len - idx);
            let dst = write_start + self.in_fill;
            if self.stn.is_some() {
                // STN assist: decompose the undelayed mid signal and delay the
                // stereo input by the STN latency, so mask sample `t` lines up
                // with delayed input sample `t`.
                self.stn_mid.clear();
                self.stn_mid
                    .extend((0..take).map(|i| 0.5 * (left[idx + i] + right[idx + i])));
                if let Some(stn) = self.stn.as_mut() {
                    stn.process_into(&self.stn_mid, &mut self.stn_block);
                }
                for i in 0..take {
                    self.delay_l.push_back(left[idx + i]);
                    self.delay_r.push_back(right[idx + i]);
                    self.in_l[dst + i] = self.delay_l.pop_front().unwrap_or(0.0);
                    self.in_r[dst + i] = self.delay_r.pop_front().unwrap_or(0.0);
                    self.mask_sines[dst + i] = self.stn_block.sines[i];
                    self.mask_trans[dst + i] = self.stn_block.transients[i];
                }
            } else {
                self.in_l[dst..dst + take].copy_from_slice(&left[idx..idx + take]);
                self.in_r[dst..dst + take].copy_from_slice(&right[idx..idx + take]);
            }
            self.in_fill += take;
            idx += take;

            if self.in_fill == self.hop {
                self.process_hop(out);
                self.in_l.copy_within(self.hop..self.n_fft, 0);
                self.in_r.copy_within(self.hop..self.n_fft, 0);
                if self.stn.is_some() {
                    self.mask_sines.copy_within(self.hop..self.n_fft, 0);
                    self.mask_trans.copy_within(self.hop..self.n_fft, 0);
                }
                self.in_fill = 0;
            }
        }
    }

    /// Legacy 7.1 entry point (`process` is kept for existing callers and tests).
    ///
    /// This is the fixed 8-channel legacy API: calling it on a 7.1.4 / 9.1.6
    /// engine is a contract error, enforced in release builds too (without the
    /// guard it would surface as an out-of-bounds index deep in the hop loop).
    pub fn process(&mut self, left: &[f64], right: &[f64], out: &mut [Vec<f64>; 8]) {
        #[cfg(test)]
        let legacy_ok = self.cfg.mode == UpmixMode::Legacy || upmix_legacy_guard_sabotage();
        #[cfg(not(test))]
        let legacy_ok = self.cfg.mode == UpmixMode::Legacy;
        assert!(
            legacy_ok,
            "process() is the legacy 8-channel API; use process_planar() for 7.1.4/9.1.6"
        );
        self.process_planar(left, right, out);
    }

    /// Flush remaining buffered algorithmic latency samples into `out`.
    pub fn flush_planar(&mut self, out: &mut [Vec<f64>]) {
        let nch = self.out_channels();
        debug_assert_eq!(out.len(), nch);
        let target_total = self.fed + self.latency_samples();
        let emitted_before = self.emitted;
        if emitted_before >= target_total {
            return;
        }
        let need_zeros = self.latency_samples() + self.hop;
        let zeros = vec![0.0_f64; need_zeros];
        let mut tmp: Vec<Vec<f64>> = (0..nch).map(|_| Vec::new()).collect();
        let saved_fed = self.fed;
        self.process_planar(&zeros, &zeros, &mut tmp);
        self.fed = saved_fed;
        let take = target_total
            .saturating_sub(emitted_before)
            .min(tmp[0].len());
        for ch in 0..nch {
            out[ch].extend_from_slice(&tmp[ch][..take]);
        }
        self.emitted = emitted_before + take;
    }

    /// Legacy 8-channel flush wrapper. Enforces the legacy contract in release
    /// builds like [`Self::process`].
    pub fn flush(&mut self, out: &mut [Vec<f64>; 8]) {
        #[cfg(test)]
        let legacy_ok = self.cfg.mode == UpmixMode::Legacy || upmix_legacy_guard_sabotage();
        #[cfg(not(test))]
        let legacy_ok = self.cfg.mode == UpmixMode::Legacy;
        assert!(
            legacy_ok,
            "flush() is the legacy 8-channel API; use flush_planar() for 7.1.4/9.1.6"
        );
        self.flush_planar(out);
    }

    /// Convenience interleaved wrapper (`2ch f64` -> `8ch 7.1 f64`) for the
    /// legacy render path. A trailing odd sample (a malformed interleaved
    /// buffer) is ignored, not asserted on.
    pub fn process_interleaved(&mut self, stereo_in: &[f64], out_7_1: &mut Vec<f64>) {
        let frames = stereo_in.len() / 2;
        self.planar_in_l.clear();
        self.planar_in_r.clear();
        self.planar_in_l.reserve(frames);
        self.planar_in_r.reserve(frames);
        for f in 0..frames {
            self.planar_in_l.push(stereo_in[2 * f]);
            self.planar_in_r.push(stereo_in[2 * f + 1]);
        }
        let mut in_l = std::mem::take(&mut self.planar_in_l);
        let mut in_r = std::mem::take(&mut self.planar_in_r);
        let mut out_p = std::mem::take(&mut self.planar_out);
        for v in &mut out_p {
            v.clear();
        }
        self.process(&in_l, &in_r, &mut out_p);
        let n_out = out_p[0].len();
        out_7_1.reserve(n_out * 8);
        for i in 0..n_out {
            for ch in &out_p {
                out_7_1.push(ch[i]);
            }
        }
        in_l.clear();
        in_r.clear();
        self.planar_in_l = in_l;
        self.planar_in_r = in_r;
        self.planar_out = out_p;
    }

    /// Flush remaining buffered interleaved 7.1 frames into `out_7_1`.
    pub fn flush_interleaved(&mut self, out_7_1: &mut Vec<f64>) {
        let mut out_p = std::mem::take(&mut self.planar_out);
        for v in &mut out_p {
            v.clear();
        }
        self.flush(&mut out_p);
        let n_out = out_p[0].len();
        out_7_1.reserve(n_out * 8);
        for i in 0..n_out {
            for ch in &out_p {
                out_7_1.push(ch[i]);
            }
        }
        self.planar_out = out_p;
    }

    /// Dispatch one STFT hop to the configured engine.
    fn process_hop(&mut self, out: &mut [Vec<f64>]) {
        match self.cfg.mode {
            UpmixMode::Legacy => self.process_hop_legacy(out),
            // Both non-legacy modes share the exact router; immersive-3d
            // additionally swaps in the APES split and the 8-branch
            // Kraft–Zölzer decorrelation tree (see `process_hop_exact`).
            UpmixMode::ExactItu | UpmixMode::Immersive3d => self.process_hop_exact(out),
        }
    }

    /// Windowed forward FFT of the current stereo hop and covariance update.
    fn analyze_hop(&mut self) {
        for i in 0..self.n_fft {
            self.frame_buf[i] = self.in_l[i] * self.win[i];
        }
        self.plan
            .rfft(&self.frame_buf, &mut self.fft_scratch, &mut self.spec_l);

        for i in 0..self.n_fft {
            self.frame_buf[i] = self.in_r[i] * self.win[i];
        }
        self.plan
            .rfft(&self.frame_buf, &mut self.fft_scratch, &mut self.spec_r);

        let a = self.cov_alpha;
        let one_minus_a = 1.0 - a;
        for k in 0..self.nb {
            let xl = self.spec_l[k];
            let xr = self.spec_r[k];
            self.r11[k] = one_minus_a * self.r11[k] + a * xl.norm_sq();
            self.r22[k] = one_minus_a * self.r22[k] + a * xr.norm_sq();
            let c12 = xl.mul(xr.conj());
            self.r12[k] = Complex::new(
                one_minus_a * self.r12[k].re + a * c12.re,
                one_minus_a * self.r12[k].im + a * c12.im,
            );
        }
    }

    /// 5-bin triangular spectral smoothing of the covariance at bin `k`.
    #[inline]
    fn smoothed_cov(&self, k: usize) -> (f64, f64, Complex) {
        smoothed_cov_at(&self.r11, &self.r22, &self.r12, k)
    }

    /// Per-bin sines/transients coverage ratios from the aligned STN masks on
    /// the upmixer's own window and hop. `rho[k] = |FFT(mask)| / |FFT(mid)|`,
    /// clamped to `[0, 1]`; the mask history is sample-aligned with `in_l/r`.
    fn analyze_masks(&mut self) {
        for i in 0..self.n_fft {
            self.frame_buf[i] = self.mask_sines[i] * self.win[i];
        }
        self.plan
            .rfft(&self.frame_buf, &mut self.fft_scratch, &mut self.spec_sines);
        for i in 0..self.n_fft {
            self.frame_buf[i] = self.mask_trans[i] * self.win[i];
        }
        self.plan
            .rfft(&self.frame_buf, &mut self.fft_scratch, &mut self.spec_trans);
        for k in 0..self.nb {
            let m = self.spec_l[k].add(self.spec_r[k]).scale(0.5).norm();
            let inv = if m > 1e-30 { 1.0 / m } else { 0.0 };
            self.rho_s[k] = (self.spec_sines[k].norm() * inv).clamp(0.0, 1.0);
            self.rho_t[k] = (self.spec_trans[k].norm() * inv).clamp(0.0, 1.0);
        }
    }

    /// Immersive-3d: Kraft–Zölzer decorrelation on the eight 3D beds in
    /// `[SL SR BL BR TFL TFR TBL TBR]` order. Exact-itu never calls this.
    #[inline]
    fn decorate_3d_beds(&mut self, raw: [f64; 8]) -> [f64; 8] {
        let wet = self.cfg.decorrelate.clamp(0.0, 1.0);
        let dry = 1.0 - wet;
        let mut out = raw;
        for (ch, v) in out.iter_mut().enumerate() {
            *v = dry * *v + wet * self.decorr[ch].tick(*v);
        }
        out
    }

    fn process_hop_legacy(&mut self, out: &mut [Vec<f64>]) {
        debug_assert_eq!(self.cfg.mode, UpmixMode::Legacy);
        self.analyze_hop();

        // Ambient bed power-preserving weights across (Front ambient, Side, Rear).
        let w_f = 0.25_f64;
        let w_s = self.cfg.surround_level;
        let w_b = self.cfg.rear_level;
        let amb_norm = (w_f * w_f + w_s * w_s + w_b * w_b).sqrt().max(1e-12);
        let g_f = w_f / amb_norm;
        let g_s = w_s / amb_norm;
        let g_b = w_b / amb_norm;

        let inv_sqrt2 = 1.0 / SQRT_2;

        // The batched CUDA PAE split is opt-in (`ABRAS_PAE_GPU=1`): the measured
        // production dispatch loses to the CPU reference (0.03-0.38x over
        // 129-65537 bins), so the default hop records the CPU split and stays on
        // the per-bin path. `None` also keeps the CPU path when the `cuda`
        // feature is off, no device is available, or the device call fails.
        let pae_gpu = pae_split_dispatch(
            &self.spec_l,
            &self.spec_r,
            &self.r11,
            &self.r22,
            &self.r12,
            false,
        );

        // Per-bin PAE decomposition + 7-bed spectral routing:
        // out_specs order: [0: FL, 1: FR, 2: FC, 3: BL, 4: BR, 5: SL, 6: SR]
        for k in 0..self.nb {
            let xl = self.spec_l[k];
            let xr = self.spec_r[k];

            let pae = match pae_gpu.as_ref() {
                Some(bins) => bins[k],
                None => {
                    // 5-bin triangular spectral covariance smoothing for low-variance
                    // diffuse estimation.
                    let (r11, r22, r12) = self.smoothed_cov(k);
                    pae_decompose_bin(xl, xr, r11, r22, r12)
                }
            };

            // Equal-power front triad azimuth steering: FL / FC / FR.
            let kappa = (self.cfg.center_extract * pae.centerness).clamp(0.0, 1.0);
            let c_gain = kappa.sqrt() * inv_sqrt2;
            let lr_gain = (1.0 - kappa).max(0.0).sqrt();

            let fc = pae.p_l.add(pae.p_r).scale(c_gain);
            let fl = pae.p_l.scale(lr_gain).add(pae.a_l.scale(g_f));
            let fr = pae.p_r.scale(lr_gain).add(pae.a_r.scale(g_f));

            let bl = pae.a_l.scale(g_b);
            let br = pae.a_r.scale(g_b);
            let sl = pae.a_l.scale(g_s);
            let sr = pae.a_r.scale(g_s);

            self.out_specs[0][k] = fl;
            self.out_specs[1][k] = fr;
            self.out_specs[2][k] = fc;
            self.out_specs[3][k] = bl;
            self.out_specs[4][k] = br;
            self.out_specs[5][k] = sl;
            self.out_specs[6][k] = sr;
        }

        // Inverse STFT + synthesis window + OLA for all 7 beds.
        for bed in 0..7 {
            self.plan.irfft(
                &self.out_specs[bed],
                &mut self.fft_scratch,
                &mut self.out_frame,
            );
            for i in 0..self.n_fft {
                self.ola[bed][i] += self.out_frame[i] * self.win[i];
            }
        }

        // Emit `hop` time-domain 7.1 samples with Kraft–Zölzer all-pass decorrelation on
        // surrounds (`SL, SR, BL, BR`) and optional LR4 LFE extraction.
        let dec_wet = self.cfg.decorrelate;
        let dec_dry = 1.0 - dec_wet;
        let do_lfe = self.cfg.lfe_extract;

        for ch in out.iter_mut() {
            ch.reserve(self.hop);
        }

        for i in 0..self.hop {
            let fl = self.ola[0][i];
            let fr = self.ola[1][i];
            let fc = self.ola[2][i];
            let bl_raw = self.ola[3][i];
            let br_raw = self.ola[4][i];
            let sl_raw = self.ola[5][i];
            let sr_raw = self.ola[6][i];

            // Kraft–Zölzer mutually-prime unit-magnitude all-pass decorrelation on surrounds.
            let sl_d = dec_dry * sl_raw + dec_wet * self.decorr[0].tick(sl_raw);
            let sr_d = dec_dry * sr_raw + dec_wet * self.decorr[1].tick(sr_raw);
            let bl_d = dec_dry * bl_raw + dec_wet * self.decorr[2].tick(bl_raw);
            let br_d = dec_dry * br_raw + dec_wet * self.decorr[3].tick(br_raw);

            let (lfe, sl, sr, bl, br) = if do_lfe {
                // Mono sub sum from the front triad at 0.5 gain, plus surrounds
                // high-passed above the LFE cutoff. The LFE carries weight 0 in
                // the BS.775 fold, so this is not a neutral downmix at LF.
                let mono_front = 0.5 * (fl + fr) + inv_sqrt2 * fc;
                let sub = 0.5 * self.lfe_lp.tick(mono_front);
                (
                    sub,
                    self.surr_hp[0].tick(sl_d),
                    self.surr_hp[1].tick(sr_d),
                    self.surr_hp[2].tick(bl_d),
                    self.surr_hp[3].tick(br_d),
                )
            } else {
                (0.0, sl_d, sr_d, bl_d, br_d)
            };

            out[CH_IDX_FL].push(fl);
            out[CH_IDX_FR].push(fr);
            out[CH_IDX_FC].push(fc);
            out[CH_IDX_LFE].push(lfe);
            out[CH_IDX_BL].push(bl);
            out[CH_IDX_BR].push(br);
            out[CH_IDX_SL].push(sl);
            out[CH_IDX_SR].push(sr);
        }
        self.emitted += self.hop;

        // Shift OLA accumulators by `hop`.
        for bed in 0..7 {
            self.ola[bed].copy_within(self.hop..self.n_fft, 0);
            self.ola[bed][(self.n_fft - self.hop)..self.n_fft].fill(0.0);
        }
    }

    /// Exact-ITU hop: residual-ASE split, smooth ERB ambient partition, the
    /// BS.775-exact 7.1.4 / 9.1.6 routing matrix and the STN assist. No
    /// decorrelation and no surround high-pass, so the stereo fold-down
    /// reconstructs the input.
    fn process_hop_exact(&mut self, out: &mut [Vec<f64>]) {
        debug_assert_eq!(out.len(), self.out_channels());
        self.analyze_hop();
        let assist = self.stn.is_some();
        if assist {
            self.analyze_masks();
        }

        let sr = self.sample_rate.max(8_000) as f64;
        let do_lfe = self.cfg.lfe_extract;
        let kappa_cfg = self.cfg.center_extract.clamp(0.0, 1.0);
        let wide = self.cfg.wide_pan.clamp(0.0, 1.0);
        let tilt = self.cfg.tilt_db_per_oct;
        let top_hpf = self.cfg.top_hpf_hz;
        let top_lpf = self.cfg.top_lpf_hz;
        let partition = AmbientPartition::default();
        let beds = match self.cfg.layout {
            UpmixLayout::Surround714 => BEDS_714,
            UpmixLayout::Surround916 => BEDS_916,
            UpmixLayout::Hoa7 => unreachable!("hoa7 is rendered by HoaBinauralRenderer"),
        };
        let mut routed = [Complex::ZERO; MAX_BEDS];

        // Batched CUDA PAE split for the whole hop, `exact` chosen by mode; the
        // opt-in gate keeps the default on the per-bin CPU path and records it.
        let pae_gpu = pae_split_dispatch(
            &self.spec_l,
            &self.spec_r,
            &self.r11,
            &self.r22,
            &self.r12,
            self.cfg.mode != UpmixMode::Immersive3d,
        );

        for k in 0..self.nb {
            let xl = self.spec_l[k];
            let xr = self.spec_r[k];
            // Exact-itu keeps the He residual split `p + a == x`; immersive-3d
            // uses the abras quadrature ambience (not a published APES form; see
            // `pae_decompose_bin`) and pays for it with a non-exact fold-down (the
            // decorrelation tree is the point there).
            let pae = match pae_gpu.as_ref() {
                Some(bins) => bins[k],
                None => {
                    let (r11, r22, r12) = self.smoothed_cov(k);
                    match self.cfg.mode {
                        UpmixMode::Immersive3d => pae_decompose_bin(xl, xr, r11, r22, r12),
                        _ => pae_decompose_bin_exact(xl, xr, r11, r22, r12),
                    }
                }
            };
            let mut kappa = (kappa_cfg * pae.centerness).clamp(0.0, 1.0);
            let f = k as f64 * sr / self.n_fft as f64;
            if assist && (DROPVOX_LO_HZ..=DROPVOX_HI_HZ).contains(&f) {
                // DropVox may only *reinforce* an already-centered primary: the
                // sines lock is gated by centerness, never a bypass of it, or a
                // hard-panned steady harmonic would be collapsed to mono.
                kappa = kappa.max(DROPVOX_GAIN * self.rho_s[k] * pae.centerness);
            }
            let transient = if assist { self.rho_t[k] } else { 0.0 };
            let w = partition.weights_ceiling(f, tilt, top_hpf, top_lpf, transient);
            match self.cfg.layout {
                UpmixLayout::Surround714 => {
                    route_bin_exact(&pae, kappa, wide, &w, &w, &mut routed);
                }
                UpmixLayout::Surround916 => {
                    route_bin_exact_916(&pae, kappa, wide, &w, &w, &mut routed);
                }
                UpmixLayout::Hoa7 => unreachable!("hoa7 is rendered by HoaBinauralRenderer"),
            }
            if do_lfe {
                // The LFE is a pre-pan mono front sum. Deriving it from the
                // routed FL/FR/FC makes it 0.5*(1-wide)*(p_l+p_r), which is
                // silent at wide_pan == 1.0.
                let feed = if lfe_wide_feed_sabotage() {
                    routed[BED_714_FL]
                        .add(routed[BED_714_FR])
                        .scale(0.5)
                        .add(routed[BED_714_FC].scale(FRAC_1_SQRT_2))
                } else {
                    pae.p_l.add(pae.p_r).scale(0.5)
                };
                self.lfe_feed_spec[k] = feed;
            }
            for bed in 0..beds {
                self.out_specs[bed][k] = routed[bed];
            }
        }

        // Inverse STFT + synthesis window + OLA for all non-LFE beds, plus the
        // dedicated pre-pan LFE feed.
        for bed in 0..beds {
            self.plan.irfft(
                &self.out_specs[bed],
                &mut self.fft_scratch,
                &mut self.out_frame,
            );
            for i in 0..self.n_fft {
                self.ola[bed][i] += self.out_frame[i] * self.win[i];
            }
        }
        if do_lfe {
            self.plan.irfft(
                &self.lfe_feed_spec,
                &mut self.fft_scratch,
                &mut self.out_frame,
            );
            for i in 0..self.n_fft {
                self.lfe_feed_ola[i] += self.out_frame[i] * self.win[i];
            }
        }

        // Emit `hop` samples in the layout's native order. The LFE is derived
        // additively from the front triad and stays outside the stereo
        // fold-down (`d_LFE = 0`), so it cannot perturb the null. The shared
        // top-centre beds are also outside the fold and stay silent here.
        let immersive = self.cfg.mode == UpmixMode::Immersive3d;
        for ch in out.iter_mut() {
            ch.reserve(self.hop);
        }

        match self.cfg.layout {
            UpmixLayout::Surround714 => {
                for i in 0..self.hop {
                    let fl = self.ola[BED_714_FL][i];
                    let fr = self.ola[BED_714_FR][i];
                    let fc = self.ola[BED_714_FC][i];
                    let raw = [
                        self.ola[BED_714_SL][i],
                        self.ola[BED_714_SR][i],
                        self.ola[BED_714_BL][i],
                        self.ola[BED_714_BR][i],
                        self.ola[BED_714_TFL][i],
                        self.ola[BED_714_TFR][i],
                        self.ola[BED_714_TBL][i],
                        self.ola[BED_714_TBR][i],
                    ];
                    let b = if immersive {
                        self.decorate_3d_beds(raw)
                    } else {
                        raw
                    };
                    let (sl, sr, bl, br) = (b[0], b[1], b[2], b[3]);
                    let (tfl, tfr, tbl, tbr) = (b[4], b[5], b[6], b[7]);

                    let lfe = if do_lfe {
                        let mono_front = self.lfe_feed_ola[i];
                        0.5 * self.lfe_lp.tick(mono_front)
                    } else {
                        0.0
                    };

                    out[0].push(fl);
                    out[1].push(fr);
                    out[2].push(fc);
                    out[3].push(lfe);
                    out[4].push(bl);
                    out[5].push(br);
                    out[6].push(sl);
                    out[7].push(sr);
                    out[8].push(tfl);
                    out[9].push(tfr);
                    out[10].push(tbl);
                    out[11].push(tbr);
                }
            }
            UpmixLayout::Surround916 => {
                for i in 0..self.hop {
                    let fl = self.ola[BED_916_FL][i];
                    let fr = self.ola[BED_916_FR][i];
                    let fc = self.ola[BED_916_FC][i];
                    let flc = self.ola[BED_916_FLC][i];
                    let frc = self.ola[BED_916_FRC][i];
                    let raw = [
                        self.ola[BED_916_SL][i],
                        self.ola[BED_916_SR][i],
                        self.ola[BED_916_BL][i],
                        self.ola[BED_916_BR][i],
                        self.ola[BED_916_TFL][i],
                        self.ola[BED_916_TFR][i],
                        self.ola[BED_916_TBL][i],
                        self.ola[BED_916_TBR][i],
                    ];
                    let b = if immersive {
                        self.decorate_3d_beds(raw)
                    } else {
                        raw
                    };
                    let (sl, sr, bl, br) = (b[0], b[1], b[2], b[3]);
                    let (tfl, tfr, tbl, tbr) = (b[4], b[5], b[6], b[7]);

                    let lfe = if do_lfe {
                        let mono_front = self.lfe_feed_ola[i];
                        0.5 * self.lfe_lp.tick(mono_front)
                    } else {
                        0.0
                    };

                    out[0].push(fl);
                    out[1].push(fr);
                    out[2].push(fc);
                    out[3].push(lfe);
                    out[4].push(bl);
                    out[5].push(br);
                    out[6].push(flc);
                    out[7].push(frc);
                    out[8].push(sl);
                    out[9].push(sr);
                    out[10].push(tfl);
                    out[11].push(tfr);
                    out[12].push(tbl);
                    out[13].push(tbr);
                    out[14].push(0.0);
                    out[15].push(0.0);
                }
            }
            UpmixLayout::Hoa7 => unreachable!("hoa7 is rendered by HoaBinauralRenderer"),
        }
        self.emitted += self.hop;

        for bed in 0..beds {
            self.ola[bed].copy_within(self.hop..self.n_fft, 0);
            self.ola[bed][(self.n_fft - self.hop)..self.n_fft].fill(0.0);
        }
        if do_lfe {
            self.lfe_feed_ola.copy_within(self.hop..self.n_fft, 0);
            self.lfe_feed_ola[(self.n_fft - self.hop)..self.n_fft].fill(0.0);
        }
    }
}

/// Source bed layout for the multichannel height upmix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BedLayout {
    /// `FL FR FC LFE BL BR`.
    Surround51,
    /// `FL FR FC LFE BL BR SL SR`.
    Surround71,
}

impl BedLayout {
    /// Number of source channels.
    #[inline]
    pub fn channels(self) -> usize {
        match self {
            BedLayout::Surround51 => 6,
            BedLayout::Surround71 => 8,
        }
    }
}

/// Default height-send gain for the 5.1/7.1 layer upmix: `TFL = FL/sqrt2`,
/// `FL_out = FL/2`, so `FL_out + TFL/sqrt2 == FL`.
pub const BED_HEIGHT_GAIN: f64 = 0.5;

/// Upmix a 5.1 or 7.1 bed to 7.1.4 with layer-wise exact downmix back.
///
/// Heights are sends from their own layer: `TFL/TFR` from `FL/FR`; `TBL/TBR`
/// from `SL/SR` when the source has side beds (7.1), otherwise from `BL/BR`
/// (5.1). A 5.1 source has no side information, so its `SL/SR` outputs are
/// silent. Each source channel loses exactly the share it sends, so folding
/// every height back at `1/sqrt2` reconstructs the source channel
/// sample-for-sample: `FL_out + TFL/sqrt2 == FL_in`,
/// `SL_out + TBL/sqrt2 == SL_in`.
///
/// Returns `[FL FR FC LFE BL BR SL SR TFL TFR TBL TBR]`, the
/// [`BS775_STEREO_WEIGHTS_714`] order.
///
/// A malformed bed — ragged per-channel lengths, or fewer channels than
/// `layout` names — is truncated to the common prefix, and a missing channel
/// is treated as silence. The conversion is public, so it must not index-panic
/// on a buffer a decoder handed back short.
pub fn upmix_bed_to_714(src: &[Vec<f64>], layout: BedLayout, height_gain: f64) -> [Vec<f64>; 12] {
    let gain = height_gain.clamp(0.0, 1.0);
    let send = SQRT_2 * gain;
    let n = planar_channels_len(src);
    let mut out: [Vec<f64>; 12] = std::array::from_fn(|_| Vec::with_capacity(n));
    let rear_l = match layout {
        BedLayout::Surround51 => 4, // BL
        BedLayout::Surround71 => 6, // SL
    };
    let has_sides = layout == BedLayout::Surround71;
    let at =
        |ch: usize, i: usize| -> f64 { src.get(ch).and_then(|c| c.get(i)).copied().unwrap_or(0.0) };
    for i in 0..n {
        let fl = at(0, i);
        let fr = at(1, i);
        let rl = at(rear_l, i);
        let rr = at(rear_l + 1, i);
        out[0].push(fl * (1.0 - gain));
        out[1].push(fr * (1.0 - gain));
        out[2].push(at(2, i));
        out[3].push(at(3, i));
        if has_sides {
            out[4].push(at(4, i));
            out[5].push(at(5, i));
            out[6].push(rl * (1.0 - gain));
            out[7].push(rr * (1.0 - gain));
        } else {
            out[4].push(rl * (1.0 - gain));
            out[5].push(rr * (1.0 - gain));
            out[6].push(0.0);
            out[7].push(0.0);
        }
        out[8].push(fl * send);
        out[9].push(fr * send);
        out[10].push(rl * send);
        out[11].push(rr * send);
    }
    out
}

// ---------------------------------------------------------------------------
// 2.0 -> order-7 HOA direct upmix
// ---------------------------------------------------------------------------

/// One STFT bin of the 2.0 -> order-7 HOA direct upmix.
///
/// The frame is `sh = primary + ambient` in ACN/N3D order, i.e. the exact
/// [`eval_sh_order7`] / [`crate::hoa::HOA_CH`] convention (64 channels).
/// `primary` is a single plane wave at `(az_rad, el_rad)`; `ambient` is a
/// full-band diffuse field (all 64 ACN channels, nonzero `W/Y/Z/X`, both
/// hemispheres) orthogonal to `dir_sh`. The order-1 `(W, Y, Z, X)`
/// coefficients of `primary` alone describe the encoded direction; the total
/// frame's order-1 is primary plus diffuse ambient, as in any real HOA mix.
#[derive(Clone, Copy, Debug)]
pub struct HoaBin {
    /// Primary plane-wave SH vector `c * Y(az, el)`.
    pub primary: [Complex; HOA_CH],
    /// Full-band diffuse ambient SH vector, orthogonal to `dir_sh`.
    pub ambient: [Complex; HOA_CH],
    /// Combined frame `primary + ambient`.
    pub sh: [Complex; HOA_CH],
    /// `Y(az_rad, el_rad)` used to build the primary.
    pub dir_sh: [f64; HOA_CH],
    /// Primary azimuth in radians (counter-clockwise from front, `+` left).
    pub az_rad: f64,
    /// Primary elevation in radians (always `0` for a 2.0 source).
    pub el_rad: f64,
}

/// Fixed full-band ambient seed patterns shared by [`hoa_encode_bin`].
///
/// Each seed is a deterministic equal-magnitude ("white") vector in the 64
/// ACN/N3D coefficients: every channel has magnitude `1/sqrt(64)`, so every
/// channel and every SH order carries the same expected share. That equal
/// per-channel variance is exactly the SH-domain signature of a statistically
/// isotropic diffuse field (`E[c_i c_j*] ~ delta_ij`), and it gives every seed
/// nonzero `W/Y/Z/X`, energy in all orders `0..=7`, and decoded energy in both
/// hemispheres including overhead. `left`, `right` and `fallback` are three
/// independent sign realizations so the two ambient residual channels stay
/// decorrelated.
#[derive(Clone, Debug)]
pub struct HoaSeeds {
    /// Left residual seed.
    left: [f64; HOA_CH],
    /// Right residual seed.
    right: [f64; HOA_CH],
    /// Generic deterministic pattern for the (measure-zero) case where the
    /// stereo ambient seed is parallel to the primary direction.
    fallback: [f64; HOA_CH],
}

impl HoaSeeds {
    fn build() -> Self {
        Self {
            left: white_seed(0x5EED_0001_1C0D_E001),
            right: white_seed(0x5EED_0002_1C0D_E002),
            fallback: white_seed(0x5EED_0003_1C0D_E003),
        }
    }

    /// Seed rows in kernel order (`left`, `right`, `fallback`), for the GPU
    /// batch encoder's host packing in [`crate::gpu_hoa_encode`].
    #[cfg(feature = "cuda")]
    pub(crate) fn rows(&self) -> [&[f64; HOA_CH]; 3] {
        [&self.left, &self.right, &self.fallback]
    }
}

/// Deterministic equal-magnitude SH vector: `|c_i| = 1/sqrt(HOA_CH)` for every
/// ACN channel with pseudo-random signs (fixed LCG, no RNG dependency).
fn white_seed(seed: u64) -> [f64; HOA_CH] {
    let mut state = seed;
    let inv = 1.0 / (HOA_CH as f64).sqrt();
    let mut v = [0.0_f64; HOA_CH];
    for x in v.iter_mut() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // Top-ish bit: the low bits of an LCG have very short periods.
        let sign = if ((state >> 33) & 1) != 0 { 1.0 } else { -1.0 };
        *x = sign * inv;
    }
    // Pin the omnidirectional (W, ACN 0) and vertical (Z, ACN 2) signs to +:
    // with independent random signs, `a_l * left[0] + a_r * right[0]` can null
    // W (and likewise Z) for an in-phase residual pair, which would make the
    // diffuse-field share input-dependent. Pinning only the sign leaves the
    // equal-magnitude/white spectrum exactly intact.
    v[0] = inv;
    v[2] = inv;
    v
}

/// The process-wide default ambient seeds (built once, deterministic).
pub fn hoa_seeds() -> &'static HoaSeeds {
    static SEEDS: std::sync::OnceLock<HoaSeeds> = std::sync::OnceLock::new();
    SEEDS.get_or_init(HoaSeeds::build)
}

/// Project `seed` into the part of the full 64-channel SH space orthogonal to
/// the primary direction vector `dir_sh` (all orders, not a subspace).
fn hoa_orthogonalize(seed: &[Complex; HOA_CH], dir_sh: &[f64; HOA_CH]) -> [Complex; HOA_CH] {
    let y_sq: f64 = dir_sh.iter().map(|v| v * v).sum();
    let mut dot = Complex::ZERO;
    for i in 0..HOA_CH {
        dot = dot.add(seed[i].scale(dir_sh[i]));
    }
    let mut out = [Complex::ZERO; HOA_CH];
    if y_sq > 1e-30 {
        let proj = dot.scale(1.0 / y_sq);
        for i in 0..HOA_CH {
            out[i] = seed[i].sub(proj.scale(dir_sh[i]));
        }
    } else {
        out = *seed;
    }
    out
}

/// One bin's inputs for the batched order-7 HOA encoder: the exact-residual
/// primary/ambient split plus the two per-bin controls of
/// [`hoa_encode_bin_with_seeds`].
///
/// Lives here (always compiled) so non-`cuda` builds can stage the same batch
/// without naming the `cuda`-gated [`crate::gpu_hoa_encode`] module.
#[derive(Clone, Copy, Debug)]
pub struct HoaEncodeBinArgs {
    /// Primary L.
    pub p_l: Complex,
    /// Primary R.
    pub p_r: Complex,
    /// Ambient residual L (`a = x - p`).
    pub a_l: Complex,
    /// Ambient residual R (`a = x - p`).
    pub a_r: Complex,
    /// Center lock in `0..=1`.
    pub kappa: f64,
    /// STN `rho_t` in `0..=1`.
    pub transient: f64,
}

/// Whether a hop of `nb` bins should dispatch the batched GPU encoder: only
/// when the `cuda` feature is built and the hop is at or above the measured
/// crossover.
#[cfg(feature = "cuda")]
fn hoa_encode_gpu_eligible(nb: usize) -> bool {
    nb >= crate::gpu_hoa_encode::HOA_ENCODE_GPU_MIN_BINS
}

/// Without `cuda` there is no GPU module; the CPU body always runs.
#[cfg(not(feature = "cuda"))]
fn hoa_encode_gpu_eligible(_nb: usize) -> bool {
    false
}

/// Encode one STFT bin of the exact-residual primary/ambient split
/// ([`pae_decompose_bin_exact`]) into an order-7 ACN/N3D SH frame.
///
/// * `p_l`, `p_r` - primary L/R.
/// * `a_l`, `a_r` - exact ambient residual `a = x - p`.
/// * `kappa` - center lock in `[0, 1]`: pulls the primary azimuth toward the
///   front (`0` keeps the pure stereo pan, `1` locks to centre).
/// * `transient_ratio` - STN `rho_t` in `[0, 1]`: the ambient share is scaled
///   by `1 - rho_t` and the removed energy stays in the primary.
///
/// # Guarantees (per bin)
/// * `sum_i |sh[i]|^2 == |p_l + a_l|^2 + |p_r + a_r|^2`.
/// * `sum_i ambient[i] * dir_sh[i] == 0` over the full 64-channel SH space.
/// * `primary`'s order-1 `(W, Y, Z, X)` coefficients are exactly `c * dir_sh`;
///   `ambient` is a full-band diffuse field, so the total frame's order-1 is
///   primary plus diffuse ambient (as in any HOA mix).
///
/// The azimuth is continuous in the primary L/R magnitude ratio (no channel
/// stepping): `L` at `+30 deg`, `R` at `-30 deg` in the [`eval_sh_order7`]
/// convention, elevation `0` because a 2.0 source carries no height cue.
pub fn hoa_encode_bin(
    p_l: Complex,
    p_r: Complex,
    a_l: Complex,
    a_r: Complex,
    kappa: f64,
    transient_ratio: f64,
) -> HoaBin {
    hoa_encode_bin_with_seeds(p_l, p_r, a_l, a_r, kappa, transient_ratio, hoa_seeds())
}

/// [`hoa_encode_bin`] with caller-provided seeds (the streaming upmixer builds
/// them once; tests use the same public entry point).
pub fn hoa_encode_bin_with_seeds(
    p_l: Complex,
    p_r: Complex,
    a_l: Complex,
    a_r: Complex,
    kappa: f64,
    transient_ratio: f64,
    seeds: &HoaSeeds,
) -> HoaBin {
    let e_in = p_l.add(a_l).norm_sq() + p_r.add(a_r).norm_sq();
    let e_primary = p_l.norm_sq() + p_r.norm_sq();

    // Continuous stereo pan -> azimuth. L at +30 deg, R at -30 deg.
    let g_l = p_l.norm();
    let g_r = p_r.norm();
    let g_sum = g_l + g_r;
    let mut az = if g_sum > 1e-30 {
        FRAC_PI_6 * (g_l - g_r) / g_sum
    } else {
        0.0
    };
    az *= 1.0 - kappa.clamp(0.0, 1.0);
    let el = 0.0;
    let dir_sh = eval_sh_order7(az, el);
    let dir_norm_sq: f64 = dir_sh.iter().map(|v| v * v).sum();

    // Ambient budget: the input bin energy the exact split left outside the
    // primary. A transient (`rho_t`) folds its ambient share into the primary.
    let e_ambient_target = (e_in - e_primary).max(0.0);
    let e_ambient = e_ambient_target * (1.0 - transient_ratio.clamp(0.0, 1.0));

    let mut ambient = [Complex::ZERO; HOA_CH];
    let a_energy = a_l.norm_sq() + a_r.norm_sq();
    if e_ambient > 0.0 && a_energy > 1e-30 {
        let mut seed = [Complex::ZERO; HOA_CH];
        for i in 0..HOA_CH {
            seed[i] = a_l.scale(seeds.left[i]).add(a_r.scale(seeds.right[i]));
        }
        let mut vec = hoa_orthogonalize(&seed, &dir_sh);
        let mut n: f64 = vec.iter().map(|v| v.norm_sq()).sum();
        if n <= 1e-30 * e_ambient.max(1e-30) {
            // Degenerate: the ambient seed was parallel to the primary
            // direction. Use the fixed generic pattern instead.
            let amb = if a_l.add(a_r).norm_sq() > 1e-30 {
                a_l.add(a_r)
            } else if a_l.norm_sq() > 1e-30 {
                a_l
            } else {
                a_r
            };
            for i in 0..HOA_CH {
                vec[i] = amb.scale(seeds.fallback[i]);
            }
            vec = hoa_orthogonalize(&vec, &dir_sh);
            n = vec.iter().map(|v| v.norm_sq()).sum();
        }
        if n > 1e-30 {
            let gain = (e_ambient / n).sqrt();
            for i in 0..HOA_CH {
                ambient[i] = vec[i].scale(gain);
            }
        }
    }

    // The primary carries exactly what the ambient does not, so the frame
    // conserves the input bin energy even on the degenerate fallback paths.
    let a_norm: f64 = ambient.iter().map(|v| v.norm_sq()).sum();
    let e_primary_out = (e_in - a_norm).max(0.0);
    let phase_ref = p_l.add(p_r);
    let phase = if phase_ref.norm_sq() > 1e-30 {
        phase_ref.arg()
    } else if p_l.norm_sq() > 1e-30 {
        p_l.arg()
    } else if p_r.norm_sq() > 1e-30 {
        p_r.arg()
    } else {
        0.0
    };
    let c = Complex::from_polar(
        if e_primary_out > 0.0 && dir_norm_sq > 1e-30 {
            (e_primary_out / dir_norm_sq).sqrt()
        } else {
            0.0
        },
        phase,
    );
    let mut primary = [Complex::ZERO; HOA_CH];
    let mut sh = [Complex::ZERO; HOA_CH];
    for i in 0..HOA_CH {
        primary[i] = c.scale(dir_sh[i]);
        sh[i] = primary[i].add(ambient[i]);
    }

    HoaBin {
        primary,
        ambient,
        sh,
        dir_sh,
        az_rad: az,
        el_rad: el,
    }
}

/// Configuration for the 2.0 -> order-7 HOA direct upmix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoaUpmixCfg {
    /// Center lock strength mixed with the DropVox `rho_s` lock
    /// (`0.0..=1.0`, default `0.80`).
    pub center_extract: f64,
    /// Use the STN decomposer for the DropVox lock and transient ambient
    /// suppression (default `true`).
    pub stn_assist: bool,
}

impl Default for HoaUpmixCfg {
    fn default() -> Self {
        Self {
            center_extract: 0.80,
            stn_assist: true,
        }
    }
}

impl HoaUpmixCfg {
    pub fn validate(&self) -> Result<(), String> {
        if !(self.center_extract.is_finite() && (0.0..=1.0).contains(&self.center_extract)) {
            return Err(format!(
                "hoa upmix center_extract must be in 0.0..=1.0 (got {})",
                self.center_extract
            ));
        }
        Ok(())
    }
}

/// 2.0 -> order-7 HOA direct upmixer (64 ACN/N3D SH output channels).
///
/// Reuses the exact-residual APES/He split ([`pae_decompose_bin_exact`]) and
/// the STN `rho_s`/`rho_t` masks exactly as the bed [`Upmixer`] does;
/// [`hoa_encode_bin`] is the per-bin encoder and this type is the streaming
/// hop wrapper that feeds the World-Space HOA bus.
///
/// Output channel order is the [`eval_sh_order7`] ACN order: `0 = W`,
/// `1..=3 = Y, Z, X` (order 1), `4..=8` order 2, ... up to order 7.
pub struct HoaUpmixer {
    cfg: HoaUpmixCfg,
    sample_rate: u32,
    n_fft: usize,
    hop: usize,
    nb: usize,
    plan: FftPlan,
    win: Vec<f64>,
    in_l: Vec<f64>,
    in_r: Vec<f64>,
    in_fill: usize,
    r11: Vec<f64>,
    r22: Vec<f64>,
    r12: Vec<Complex>,
    cov_alpha: f64,
    ola: [Vec<f64>; HOA_CH],
    frame_buf: Vec<f64>,
    fft_scratch: Vec<Complex>,
    spec_l: Vec<Complex>,
    spec_r: Vec<Complex>,
    out_specs: [Vec<Complex>; HOA_CH],
    out_frame: Vec<f64>,
    stn: Option<StnDecomposer>,
    stn_block: StnBlock,
    stn_mid: Vec<f64>,
    delay_l: std::collections::VecDeque<f64>,
    delay_r: std::collections::VecDeque<f64>,
    mask_sines: Vec<f64>,
    mask_trans: Vec<f64>,
    spec_sines: Vec<Complex>,
    spec_trans: Vec<Complex>,
    rho_s: Vec<f64>,
    rho_t: Vec<f64>,
    fed: usize,
    emitted: usize,
    /// Pose-folded MagLS decode weights. `Some` makes the upmixer a binaural
    /// renderer: two output channels decoded per bin instead of 64 SH channels.
    binaural: Option<HoaBinauralWeights>,
    /// Decoded L/R spectra scratch (allocated only in binaural mode).
    dec_spec_l: Vec<Complex>,
    dec_spec_r: Vec<Complex>,
    /// Last-hop energy ledger `(input stereo, encoded SH, decoded binaural)`.
    last_hop_energy: Option<(f64, f64, f64)>,
}

impl HoaUpmixer {
    /// Order-7 real-SH channel count (`(7 + 1)^2 = 64`).
    pub const CHANNELS: usize = HOA_CH;

    pub fn new(cfg: HoaUpmixCfg, sample_rate: u32) -> Self {
        let scale = sr_scale(sample_rate);
        let n_fft = 2048 * scale;
        let hop = n_fft / 4;
        let nb = n_fft / 2 + 1;
        let plan = FftPlan::new(n_fft);
        let win = sqrt_hann_cola_window(n_fft);
        let dt = (hop as f64) / (sample_rate.max(8_000) as f64);
        let cov_alpha = 1.0 - (-dt / 0.150).exp();
        let stn = cfg.stn_assist.then(|| StnDecomposer::new(sample_rate));
        let stn_lat = stn.as_ref().map_or(0, |s| s.latency_samples());
        Self {
            cfg,
            sample_rate,
            n_fft,
            hop,
            nb,
            plan,
            win,
            in_l: vec![0.0; n_fft],
            in_r: vec![0.0; n_fft],
            in_fill: 0,
            r11: vec![0.0; nb],
            r22: vec![0.0; nb],
            r12: vec![Complex::ZERO; nb],
            cov_alpha,
            ola: std::array::from_fn(|_| vec![0.0; n_fft]),
            frame_buf: vec![0.0; n_fft],
            fft_scratch: vec![Complex::ZERO; n_fft],
            spec_l: vec![Complex::ZERO; nb],
            spec_r: vec![Complex::ZERO; nb],
            out_specs: std::array::from_fn(|_| vec![Complex::ZERO; nb]),
            out_frame: vec![0.0; n_fft],
            stn,
            stn_block: StnBlock::default(),
            stn_mid: Vec::with_capacity(hop),
            delay_l: std::collections::VecDeque::from(vec![0.0; stn_lat]),
            delay_r: std::collections::VecDeque::from(vec![0.0; stn_lat]),
            mask_sines: vec![0.0; n_fft],
            mask_trans: vec![0.0; n_fft],
            spec_sines: vec![Complex::ZERO; nb],
            spec_trans: vec![Complex::ZERO; nb],
            rho_s: vec![0.0; nb],
            rho_t: vec![0.0; nb],
            fed: 0,
            emitted: 0,
            binaural: None,
            dec_spec_l: Vec::new(),
            dec_spec_r: Vec::new(),
            last_hop_energy: None,
        }
    }

    /// Build the binaural variant: the same order-7 encoder, but each hop's SH
    /// bins are decoded to L/R (one analysis STFT, two synthesis IFFTs) instead
    /// of being written as 64 SH channels.
    fn new_binaural(cfg: HoaUpmixCfg, sample_rate: u32, decoder: MagLsDecoder) -> Self {
        let mut up = Self::new(cfg, sample_rate);
        assert_eq!(
            decoder.dec_l.len(),
            up.nb,
            "MagLS decoder has {} bins but the renderer needs {}; build it on \
             HoaBinauralRenderer::bin_frequencies(sample_rate)",
            decoder.dec_l.len(),
            up.nb
        );
        up.dec_spec_l = vec![Complex::ZERO; up.nb];
        up.dec_spec_r = vec![Complex::ZERO; up.nb];
        up.binaural = Some(HoaBinauralWeights::new(decoder));
        up
    }

    /// Set the listener pose, folding the real 64x64 Wigner-D rotation into the
    /// decode weights once. No-op in the 64-channel mode.
    fn set_pose(&mut self, yaw_rad: f64, pitch_rad: f64, roll_rad: f64) {
        if let Some(b) = self.binaural.as_mut() {
            b.set_pose(yaw_rad, pitch_rad, roll_rad);
        }
    }

    fn rotation(&self) -> &HoARotation {
        &self
            .binaural
            .as_ref()
            .expect("rotation() requires the binaural renderer")
            .rotation
    }

    fn decoder(&self) -> &MagLsDecoder {
        &self
            .binaural
            .as_ref()
            .expect("decoder() requires the binaural renderer")
            .decoder
    }

    /// Last-hop energy ledger `(input stereo, encoded SH, decoded binaural)`,
    /// `None` until the first hop in binaural mode.
    fn last_hop_energy(&self) -> Option<(f64, f64, f64)> {
        self.last_hop_energy
    }

    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Total algorithmic latency in samples: the STFT OLA (`n_fft - hop`), the
    /// MagLS decoder's baked bulk delay in binaural mode, and the STN
    /// decomposer delay when the assist is active.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.n_fft - self.hop
            + self.stn.as_ref().map_or(0, |s| s.latency_samples())
            + self
                .binaural
                .as_ref()
                .map_or(0, |b| b.decoder.latency_samples())
    }

    /// Output channel count: 64 ACN/N3D SH channels, or 2 binaural channels.
    #[inline]
    pub fn out_channels(&self) -> usize {
        if self.binaural.is_some() { 2 } else { HOA_CH }
    }

    /// Process planar stereo slices, appending ACN/N3D order-7 SH channels
    /// (or binaural L/R in the binaural variant).
    ///
    /// If the two slices differ in length, only their common prefix is
    /// processed; the longer tail is ignored rather than indexed.
    pub fn process_planar(&mut self, left: &[f64], right: &[f64], out: &mut [Vec<f64>]) {
        debug_assert_eq!(out.len(), self.out_channels());
        let len = planar_pair_len(left, right);
        if len == 0 {
            return;
        }
        self.fed += len;
        let mut idx = 0;
        let write_start = self.n_fft - self.hop;
        while idx < len {
            let take = (self.hop - self.in_fill).min(len - idx);
            let dst = write_start + self.in_fill;
            if self.stn.is_some() {
                self.stn_mid.clear();
                self.stn_mid
                    .extend((0..take).map(|i| 0.5 * (left[idx + i] + right[idx + i])));
                if let Some(stn) = self.stn.as_mut() {
                    stn.process_into(&self.stn_mid, &mut self.stn_block);
                }
                for i in 0..take {
                    self.delay_l.push_back(left[idx + i]);
                    self.delay_r.push_back(right[idx + i]);
                    self.in_l[dst + i] = self.delay_l.pop_front().unwrap_or(0.0);
                    self.in_r[dst + i] = self.delay_r.pop_front().unwrap_or(0.0);
                    self.mask_sines[dst + i] = self.stn_block.sines[i];
                    self.mask_trans[dst + i] = self.stn_block.transients[i];
                }
            } else {
                self.in_l[dst..dst + take].copy_from_slice(&left[idx..idx + take]);
                self.in_r[dst..dst + take].copy_from_slice(&right[idx..idx + take]);
            }
            self.in_fill += take;
            idx += take;

            if self.in_fill == self.hop {
                self.process_hop(out);
                self.in_l.copy_within(self.hop..self.n_fft, 0);
                self.in_r.copy_within(self.hop..self.n_fft, 0);
                if self.stn.is_some() {
                    self.mask_sines.copy_within(self.hop..self.n_fft, 0);
                    self.mask_trans.copy_within(self.hop..self.n_fft, 0);
                }
                self.in_fill = 0;
            }
        }
    }

    /// Flush remaining buffered algorithmic latency samples into `out`.
    pub fn flush_planar(&mut self, out: &mut [Vec<f64>]) {
        let out_ch = self.out_channels();
        debug_assert_eq!(out.len(), out_ch);
        let target_total = self.fed + self.latency_samples();
        let emitted_before = self.emitted;
        if emitted_before >= target_total {
            return;
        }
        let need_zeros = self.latency_samples() + self.hop;
        let zeros = vec![0.0_f64; need_zeros];
        let mut tmp: Vec<Vec<f64>> = (0..out_ch).map(|_| Vec::new()).collect();
        let saved_fed = self.fed;
        self.process_planar(&zeros, &zeros, &mut tmp);
        self.fed = saved_fed;
        let take = target_total
            .saturating_sub(emitted_before)
            .min(tmp[0].len());
        for ch in 0..out_ch {
            out[ch].extend_from_slice(&tmp[ch][..take]);
        }
        self.emitted = emitted_before + take;
    }

    fn analyze_hop(&mut self) {
        for i in 0..self.n_fft {
            self.frame_buf[i] = self.in_l[i] * self.win[i];
        }
        self.plan
            .rfft(&self.frame_buf, &mut self.fft_scratch, &mut self.spec_l);
        for i in 0..self.n_fft {
            self.frame_buf[i] = self.in_r[i] * self.win[i];
        }
        self.plan
            .rfft(&self.frame_buf, &mut self.fft_scratch, &mut self.spec_r);

        let a = self.cov_alpha;
        let one_minus_a = 1.0 - a;
        for k in 0..self.nb {
            let xl = self.spec_l[k];
            let xr = self.spec_r[k];
            self.r11[k] = one_minus_a * self.r11[k] + a * xl.norm_sq();
            self.r22[k] = one_minus_a * self.r22[k] + a * xr.norm_sq();
            let c12 = xl.mul(xr.conj());
            self.r12[k] = Complex::new(
                one_minus_a * self.r12[k].re + a * c12.re,
                one_minus_a * self.r12[k].im + a * c12.im,
            );
        }
    }

    fn smoothed_cov(&self, k: usize) -> (f64, f64, Complex) {
        smoothed_cov_at(&self.r11, &self.r22, &self.r12, k)
    }

    fn analyze_masks(&mut self) {
        for i in 0..self.n_fft {
            self.frame_buf[i] = self.mask_sines[i] * self.win[i];
        }
        self.plan
            .rfft(&self.frame_buf, &mut self.fft_scratch, &mut self.spec_sines);
        for i in 0..self.n_fft {
            self.frame_buf[i] = self.mask_trans[i] * self.win[i];
        }
        self.plan
            .rfft(&self.frame_buf, &mut self.fft_scratch, &mut self.spec_trans);
        for k in 0..self.nb {
            let m = self.spec_l[k].add(self.spec_r[k]).scale(0.5).norm();
            let inv = if m > 1e-30 { 1.0 / m } else { 0.0 };
            self.rho_s[k] = (self.spec_sines[k].norm() * inv).clamp(0.0, 1.0);
            self.rho_t[k] = (self.spec_trans[k].norm() * inv).clamp(0.0, 1.0);
        }
    }

    fn process_hop(&mut self, out: &mut [Vec<f64>]) {
        self.analyze_hop();
        let assist = self.stn.is_some();
        if assist {
            self.analyze_masks();
        }
        let sr = self.sample_rate.max(8_000) as f64;
        let kappa_cfg = self.cfg.center_extract.clamp(0.0, 1.0);
        let seeds = hoa_seeds();
        let binaural_mode = self.binaural.is_some();
        let mut e_in = 0.0_f64;
        let mut e_sh = 0.0_f64;

        // Batched CUDA PAE split for the whole hop; the opt-in gate keeps the
        // default on the per-bin CPU path and records it.
        let pae_gpu = pae_split_dispatch(
            &self.spec_l,
            &self.spec_r,
            &self.r11,
            &self.r22,
            &self.r12,
            true,
        );

        // Batched GPU per-bin encode when the `cuda` feature is built and the
        // hop is at or above the measured crossover (3.25x at the production
        // 1025-bin hop, bit-identical). Below the gate — and in every
        // non-`cuda` build — the CPU body runs exactly as before;
        // `cuda_report` records which path ran.
        let encode_gpu = hoa_encode_gpu_eligible(self.nb);
        let mut encode_args: Vec<HoaEncodeBinArgs> =
            Vec::with_capacity(if encode_gpu { self.nb } else { 0 });

        for k in 0..self.nb {
            let pae = match pae_gpu.as_ref() {
                Some(bins) => bins[k],
                None => {
                    let (r11, r22, r12) = self.smoothed_cov(k);
                    pae_decompose_bin_exact(self.spec_l[k], self.spec_r[k], r11, r22, r12)
                }
            };
            let f = k as f64 * sr / self.n_fft as f64;
            let mut kappa = (kappa_cfg * pae.centerness).clamp(0.0, 1.0);
            if assist && (DROPVOX_LO_HZ..=DROPVOX_HI_HZ).contains(&f) {
                // DropVox: the STN sine coherence reinforces an already-centered
                // primary; gating by centerness keeps hard-panned harmonics on
                // their pan instead of collapsing them to mono.
                kappa = kappa.max(DROPVOX_GAIN * self.rho_s[k] * pae.centerness);
            }
            let transient = if assist { self.rho_t[k] } else { 0.0 };
            if encode_gpu {
                encode_args.push(HoaEncodeBinArgs {
                    p_l: pae.p_l,
                    p_r: pae.p_r,
                    a_l: pae.a_l,
                    a_r: pae.a_r,
                    kappa,
                    transient,
                });
            } else {
                let bin = hoa_encode_bin_with_seeds(
                    pae.p_l, pae.p_r, pae.a_l, pae.a_r, kappa, transient, seeds,
                );
                // Both modes stage the SH bins; the binaural decode below turns
                // them into L/R as one batched CUDA MAC (or per-bin on the CPU
                // fallback), and the 64-channel mode synthesises them as-is.
                for ch in 0..HOA_CH {
                    self.out_specs[ch][k] = bin.sh[ch];
                }
                if binaural_mode {
                    e_in += self.spec_l[k].norm_sq() + self.spec_r[k].norm_sq();
                    e_sh += bin.sh.iter().map(|v| v.norm_sq()).sum::<f64>();
                }
            }
        }
        #[cfg(feature = "cuda")]
        {
            if encode_gpu {
                let bins = crate::gpu_hoa_encode::hoa_encode_bins(&encode_args);
                for k in 0..self.nb {
                    for ch in 0..HOA_CH {
                        self.out_specs[ch][k] = bins.sh[k][ch];
                    }
                    if binaural_mode {
                        e_in += self.spec_l[k].norm_sq() + self.spec_r[k].norm_sq();
                        e_sh += bins.e_sh[k];
                    }
                }
            }
        }

        if binaural_mode {
            let used_gpu = if let Some(b) = self.binaural.as_mut() {
                b.decode_bins(&self.out_specs, &mut self.dec_spec_l, &mut self.dec_spec_r)
            } else {
                false
            };
            if !used_gpu {
                // CPU reference: one 64-term MAC per ear per bin, in the same
                // ascending ACN order the GPU terms are packed in.
                let b = self.binaural.as_ref().expect("binaural mode");
                let mut sh = [Complex::ZERO; HOA_CH];
                for k in 0..self.nb {
                    for ch in 0..HOA_CH {
                        sh[ch] = self.out_specs[ch][k];
                    }
                    let (hl, hr) = b.decode_bin(k, &sh);
                    self.dec_spec_l[k] = hl;
                    self.dec_spec_r[k] = hr;
                }
            }
            let mut e_dec = 0.0_f64;
            for k in 0..self.nb {
                e_dec += self.dec_spec_l[k].norm_sq() + self.dec_spec_r[k].norm_sq();
            }
            self.last_hop_energy = Some((e_in, e_sh, e_dec));
            self.plan
                .irfft(&self.dec_spec_l, &mut self.fft_scratch, &mut self.out_frame);
            for i in 0..self.n_fft {
                self.ola[0][i] += self.out_frame[i] * self.win[i];
            }
            self.plan
                .irfft(&self.dec_spec_r, &mut self.fft_scratch, &mut self.out_frame);
            for i in 0..self.n_fft {
                self.ola[1][i] += self.out_frame[i] * self.win[i];
            }
        } else {
            for ch in 0..HOA_CH {
                self.plan.irfft(
                    &self.out_specs[ch],
                    &mut self.fft_scratch,
                    &mut self.out_frame,
                );
                for i in 0..self.n_fft {
                    self.ola[ch][i] += self.out_frame[i] * self.win[i];
                }
            }
        }

        let out_ch = if binaural_mode { 2 } else { HOA_CH };
        for ch in out.iter_mut().take(out_ch) {
            ch.reserve(self.hop);
        }
        for (ch, ola) in self.ola.iter().take(out_ch).enumerate() {
            out[ch].extend_from_slice(&ola[..self.hop]);
        }
        self.emitted += self.hop;

        for ola in self.ola.iter_mut().take(out_ch) {
            ola.copy_within(self.hop..self.n_fft, 0);
            ola[(self.n_fft - self.hop)..self.n_fft].fill(0.0);
        }
    }
}

/// Pose-folded MagLS decode weights for the anechoic binaural HOA path.
struct HoaBinauralWeights {
    /// Base (identity-pose) decoder; every pose change refolds from these.
    decoder: MagLsDecoder,
    /// Pose-folded left-ear weights `[bin][acn]`.
    dec_l: Vec<[Complex; HOA_CH]>,
    /// Pose-folded right-ear weights `[bin][acn]`.
    dec_r: Vec<[Complex; HOA_CH]>,
    /// Current listener pose as a real order-7 SH rotation.
    rotation: HoARotation,
    /// Term-major packed weights and SH scratch for the CUDA spectral MAC
    /// decode ([`Self::decode_bins`]); absent without `--features cuda`.
    #[cfg(feature = "cuda")]
    packed: PackedDecode,
}

/// Term-major (`acn * nbins + bin`) buffers for the CUDA decode MAC.
///
/// The kernel's per-bin term loop is `acc += mul(x[t], h[t])` over ascending
/// `t`, so the weights are repacked once per pose fold (not once per hop) and
/// only the SH bins are repacked per hop.
#[cfg(feature = "cuda")]
struct PackedDecode {
    l_re: Vec<f64>,
    l_im: Vec<f64>,
    r_re: Vec<f64>,
    r_im: Vec<f64>,
    /// Packed SH bins of the hop being decoded.
    x_re: Vec<f64>,
    x_im: Vec<f64>,
    /// Zero accumulators, one entry per bin.
    zero: Vec<f64>,
}

#[cfg(feature = "cuda")]
impl PackedDecode {
    fn new(nbins: usize) -> Self {
        Self {
            l_re: vec![0.0; HOA_CH * nbins],
            l_im: vec![0.0; HOA_CH * nbins],
            r_re: vec![0.0; HOA_CH * nbins],
            r_im: vec![0.0; HOA_CH * nbins],
            x_re: vec![0.0; HOA_CH * nbins],
            x_im: vec![0.0; HOA_CH * nbins],
            zero: vec![0.0; nbins],
        }
    }

    /// Repack the per-bin ear weights (`[bin][acn]`) into term-major order.
    fn repack(&mut self, dec_l: &[[Complex; HOA_CH]], dec_r: &[[Complex; HOA_CH]]) {
        let nbins = dec_l.len();
        for k in 0..nbins {
            for c in 0..HOA_CH {
                let i = c * nbins + k;
                self.l_re[i] = dec_l[k][c].re;
                self.l_im[i] = dec_l[k][c].im;
                self.r_re[i] = dec_r[k][c].re;
                self.r_im[i] = dec_r[k][c].im;
            }
        }
    }
}

/// `ABRAS_SABOTAGE_UPMIX_HOA_DECODE=1`: dispatch the batched decode with the
/// last ACN term missing, so the GPU result differs from the CPU reference and
/// `hoa_decode_gpu_is_bit_identical_to_the_cpu_reference` goes red. Test-only:
/// the shipped library compiles the literal `false`.
#[cfg(all(test, feature = "cuda"))]
fn hoa_decode_term_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_UPMIX_HOA_DECODE")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// `#[cfg(all(feature = "cuda", not(test)))]` twin of
/// [`hoa_decode_term_sabotage`]: always off in the shipped library.
#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn hoa_decode_term_sabotage() -> bool {
    false
}

impl HoaBinauralWeights {
    fn new(decoder: MagLsDecoder) -> Self {
        let dec_l = decoder.dec_l.clone();
        let dec_r = decoder.dec_r.clone();
        #[cfg(feature = "cuda")]
        let mut packed = PackedDecode::new(dec_l.len());
        #[cfg(feature = "cuda")]
        packed.repack(&dec_l, &dec_r);
        Self {
            decoder,
            dec_l,
            dec_r,
            rotation: HoARotation::identity(),
            #[cfg(feature = "cuda")]
            packed,
        }
    }

    /// Fold a pose into the decode weights.
    ///
    /// Decoding a rotated field `R c` is `sum_i dec[i] * (R c)[i]`, which equals
    /// `sum_j (sum_i R[i][j] dec[i]) * c[j]`: the rotation acts as `R^T` on the
    /// ear weights. `R` is block-diagonal per SH order, so a refold costs
    /// `sum_l (2l+1)^2 = 204` real-times-complex MACs per bin per ear instead
    /// of a 64x64 dense product, and nothing at all per sample or per hop until
    /// the pose changes.
    fn fold(&mut self, rot: &HoARotation) {
        let m = rot.matrix();
        for k in 0..self.dec_l.len() {
            let base_l = self.decoder.dec_l[k];
            let base_r = self.decoder.dec_r[k];
            for n in 0..=HOA_ORDER {
                let base = n * n;
                let dim = 2 * n + 1;
                for j in base..base + dim {
                    let mut l = Complex::ZERO;
                    let mut r = Complex::ZERO;
                    for i in base..base + dim {
                        let w = m[i][j];
                        l = l.add(base_l[i].scale(w));
                        r = r.add(base_r[i].scale(w));
                    }
                    self.dec_l[k][j] = l;
                    self.dec_r[k][j] = r;
                }
            }
        }
        #[cfg(feature = "cuda")]
        self.packed.repack(&self.dec_l, &self.dec_r);
    }

    /// Set the listener pose (`yaw`, `pitch`, `roll` in radians, intrinsic
    /// `Rz(yaw) * Ry(pitch) * Rx(roll)`).
    fn set_pose(&mut self, yaw_rad: f64, pitch_rad: f64, roll_rad: f64) {
        let rot = HoARotation::from_yaw_pitch_roll(yaw_rad, pitch_rad, roll_rad);
        self.fold(&rot);
        self.rotation = rot;
    }

    /// Decode one complex SH bin to `(left, right)`.
    fn decode_bin(&self, k: usize, sh: &[Complex; HOA_CH]) -> (Complex, Complex) {
        let mut l = Complex::ZERO;
        let mut r = Complex::ZERO;
        for c in 0..HOA_CH {
            l = l.add(self.dec_l[k][c].mul(sh[c]));
            r = r.add(self.dec_r[k][c].mul(sh[c]));
        }
        (l, r)
    }

    /// Decode every bin with one batched CUDA spectral MAC per ear.
    ///
    /// The CPU reference ([`Self::decode_bin`]) accumulates
    /// `l = l.add(dec_l[k][c].mul(sh[c][k]))` from zero in ascending ACN order;
    /// this path packs exactly those terms and dispatches them through the
    /// NUPOLA `f64` MAC kernel, whose per-bin term loop applies the same
    /// non-contracted IEEE operations, so the result is bit-identical. Returns
    /// `false` — leaving `out_l`/`out_r` untouched — when the CUDA feature or a
    /// runtime is unavailable or the device call fails, and the caller runs the
    /// per-bin CPU loop.
    fn decode_bins(
        &mut self,
        sh: &[Vec<Complex>; HOA_CH],
        out_l: &mut [Complex],
        out_r: &mut [Complex],
    ) -> bool {
        let nb = self.dec_l.len();
        debug_assert_eq!(out_l.len(), nb);
        debug_assert_eq!(out_r.len(), nb);
        #[cfg(feature = "cuda")]
        {
            for (c, channel) in sh.iter().enumerate() {
                debug_assert_eq!(channel.len(), nb);
                let base = c * nb;
                for (k, v) in channel.iter().enumerate() {
                    self.packed.x_re[base + k] = v.re;
                    self.packed.x_im[base + k] = v.im;
                }
            }
            let n_terms = if hoa_decode_term_sabotage() {
                HOA_CH - 1
            } else {
                HOA_CH
            };
            let need = n_terms * nb;
            let left = crate::try_run_upmix_hoa_decode_mac_f64(
                &self.packed.x_re[..need],
                &self.packed.x_im[..need],
                &self.packed.l_re[..need],
                &self.packed.l_im[..need],
                &self.packed.zero,
                &self.packed.zero,
                nb,
                n_terms,
            );
            let right = crate::try_run_upmix_hoa_decode_mac_f64(
                &self.packed.x_re[..need],
                &self.packed.x_im[..need],
                &self.packed.r_re[..need],
                &self.packed.r_im[..need],
                &self.packed.zero,
                &self.packed.zero,
                nb,
                n_terms,
            );
            if let (Some((lr, li)), Some((rr, ri))) = (left, right) {
                for k in 0..nb {
                    out_l[k] = Complex::new(lr[k], li[k]);
                    out_r[k] = Complex::new(rr[k], ri[k]);
                }
                return true;
            }
            false
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (sh, out_l, out_r, nb);
            false
        }
    }
}

/// Streaming 2.0 -> order-7 HOA -> MagLS binaural renderer for the anechoic path.
///
/// Owns the order-7 encoder (one STFT analysis per hop), a [`MagLsDecoder`]
/// (identity-pose filters) and the current [`HoARotation`]. Each hop stages the
/// SH bins and decodes them to L/R — as one batched CUDA spectral MAC when the
/// `cuda` feature is enabled and a device is present, otherwise with the
/// per-bin CPU MAC — so the 64-channel HOA stream is never synthesized: one
/// analysis and two synthesis IFFTs per hop.
/// [`Self::set_pose`] folds the pose into the decode weights instead of
/// rebuilding filters; between pose updates the rotation costs nothing.
///
/// **Offline / verification renderer.** Its only consumer is the file-render
/// pipeline (`crate::pipeline::render_file`, CLI `--upmix hoa7`); the live
/// `abras-pipewire` daemon never instantiates it — the daemon's tracked/room
/// path decodes through `LateHoaBusEngine` instead. The split is deliberate:
/// this renderer owns an order-7 STFT and a full MagLS decode, and its latency
/// is not part of the daemon's published renderer/processor split.
pub struct HoaBinauralRenderer {
    up: HoaUpmixer,
}

impl HoaBinauralRenderer {
    /// Build the renderer. `decoder` must be built on the renderer's bin grid:
    /// `freqs[k] = k * sample_rate / n_fft` for `k = 0..=n_fft/2`, with
    /// `n_fft = 2048 * sr_scale(sample_rate)` (see [`Self::bin_frequencies`]).
    pub fn new(cfg: HoaUpmixCfg, sample_rate: u32, decoder: MagLsDecoder) -> Self {
        Self {
            up: HoaUpmixer::new_binaural(cfg, sample_rate, decoder),
        }
    }

    /// FFT size used by the renderer at `sample_rate`.
    pub fn n_fft(sample_rate: u32) -> usize {
        2048 * sr_scale(sample_rate)
    }

    /// Output hop size used by the renderer at `sample_rate`.
    pub fn hop(sample_rate: u32) -> usize {
        Self::n_fft(sample_rate) / 4
    }

    /// Bin frequencies the decoder must be built against at `sample_rate`.
    pub fn bin_frequencies(sample_rate: u32) -> Vec<f64> {
        let n_fft = Self::n_fft(sample_rate);
        let sr = sample_rate.max(8_000) as f64;
        (0..=n_fft / 2)
            .map(|k| k as f64 * sr / n_fft as f64)
            .collect()
    }

    /// Set the listener pose, folding the real 64x64 Wigner-D rotation into the
    /// decode weights once (`yaw`, `pitch`, `roll` in radians).
    pub fn set_pose(&mut self, yaw_rad: f64, pitch_rad: f64, roll_rad: f64) {
        self.up.set_pose(yaw_rad, pitch_rad, roll_rad);
    }

    /// Current SH rotation (identity until the first [`Self::set_pose`]).
    pub fn rotation(&self) -> &HoARotation {
        self.up.rotation()
    }

    /// The identity-pose MagLS decoder the weights were folded from.
    pub fn decoder(&self) -> &MagLsDecoder {
        self.up.decoder()
    }

    /// Total algorithmic latency in samples: the STFT OLA (`n_fft - hop` =
    /// 1,536 at 48 kHz), the MagLS decoder's baked bulk delay on the hoa7 grid
    /// (128), plus the STN decomposer delay when the assist is on (13,310 at
    /// 48 kHz with `HoaUpmixCfg::default()`, so 14,974 total; 1,664 with the
    /// assist off).
    pub fn latency_samples(&self) -> usize {
        self.up.latency_samples()
    }

    /// Output channel count (always 2: binaural L/R).
    pub fn out_channels(&self) -> usize {
        self.up.out_channels()
    }

    /// Process planar stereo slices, appending binaural L/R hop blocks.
    pub fn process_planar(&mut self, left: &[f64], right: &[f64], out: &mut [Vec<f64>]) {
        self.up.process_planar(left, right, out);
    }

    /// Flush the remaining algorithmic latency into `out`.
    pub fn flush_planar(&mut self, out: &mut [Vec<f64>]) {
        self.up.flush_planar(out);
    }

    /// Last-hop energy ledger `(input stereo, encoded SH, decoded binaural)`.
    pub fn last_hop_energy(&self) -> Option<(f64, f64, f64)> {
        self.up.last_hop_energy()
    }
}

/// Test hook: `ABRAS_SABOTAGE_LFE_WIDE_FEED=1` derives the LFE from the routed
/// FL/FR/FC again, so it vanishes at `wide_pan == 1.0`.
fn lfe_wide_feed_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_LFE_WIDE_FEED")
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

/// Test hook: `ABRAS_SABOTAGE_UPMIX_RAGGED_INPUT=1` bounds the block by
/// `left.len()` again, so a mismatched planar pair panics instead of being
/// truncated to its common prefix.
#[cfg(test)]
fn upmix_ragged_input_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_UPMIX_RAGGED_INPUT")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Test hook: `ABRAS_SABOTAGE_UPMIX_BED_RAGGED=1` bounds a bed conversion by
/// its first channel again, so a ragged buffer's output length is wrong.
#[cfg(test)]
fn upmix_bed_ragged_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_UPMIX_BED_RAGGED")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Test hook: `ABRAS_SABOTAGE_UPMIX_LEGACY_GUARD=1` drops the release contract
/// check in the legacy 8-channel wrappers, so the misuse surfaces as a
/// different panic and the `should_panic` message assertion reds.
#[cfg(test)]
fn upmix_legacy_guard_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_UPMIX_LEGACY_GUARD")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Test hook: `ABRAS_SABOTAGE_UPMIX_SUMMARY_LAYOUT=1` reports the legacy `"7.1"` bed
/// name for every layout, restoring the pre-audit summary and reding its test.
fn upmix_summary_layout_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_UPMIX_SUMMARY_LAYOUT")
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

    fn energy(v: &[f64]) -> f64 {
        v.iter().map(|x| x * x).sum()
    }

    fn lcg_noise(len: usize, mut seed: u64) -> Vec<f64> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            out.push(2.0 * u - 1.0);
        }
        out
    }

    /// Measured evidence for the documented deviation in [`pae_decompose_bin`]:
    /// the quadrature variant conserves per-bin Parseval exactly, while He's
    /// residual form ([`pae_decompose_bin_exact`]) satisfies `p + a == x` exactly.
    /// Neither satisfies the other's identity. Sabotage legs: drop the ambient
    /// rescale and the Parseval bound reds; return `x` as the residual and the sum
    /// bound reds; drop the `+j/-j` rotation and the sign assertions red.
    #[test]
    fn pae_quadrature_variant_and_he_residual_split_hold_their_own_identities() {
        let mut max_parseval = 0.0f64;
        let mut max_sum_exact = 0.0f64;
        let mut max_sum_quad = 0.0f64;
        let mut cross_q = Complex::ZERO;
        let mut cross_e = Complex::ZERO;
        let (mut ll_q, mut rr_q, mut ll_e, mut rr_e) = (0.0f64, 0.0, 0.0, 0.0);

        // Deterministic sweep: primary model [1, k] + uncorrelated ambient of power
        // `a_pow`, evaluated at fixed instantaneous phases.
        for ki in 1..=9 {
            let k = ki as f64 / 10.0;
            for &p_pow in &[0.25f64, 1.0, 4.0] {
                for &a_pow in &[0.0f64, 0.05, 0.5] {
                    let (r11, r22, r12) = (
                        p_pow + a_pow,
                        k * k * p_pow + a_pow,
                        Complex::new(k * p_pow, 0.0),
                    );
                    let s = Complex::from_polar(1.0, 0.9);
                    let n1 = Complex::from_polar(1.0, 2.1);
                    let n2 = Complex::from_polar(1.0, -0.7);
                    let sa = a_pow.sqrt();
                    let xl = s.add(n1.scale(sa));
                    let xr = s.scale(k).add(n2.scale(sa));
                    let e_in = xl.norm_sq() + xr.norm_sq();
                    let quad = pae_decompose_bin(xl, xr, r11, r22, r12);
                    let exact = pae_decompose_bin_exact(xl, xr, r11, r22, r12);
                    let e_p = quad.p_l.norm_sq() + quad.p_r.norm_sq();
                    let e_a = quad.a_l.norm_sq() + quad.a_r.norm_sq();
                    max_parseval = max_parseval.max(((e_p + e_a) - e_in).abs() / e_in);
                    let sq = quad.p_l.add(quad.a_l).sub(xl).norm()
                        + quad.p_r.add(quad.a_r).sub(xr).norm();
                    max_sum_quad = max_sum_quad.max(sq / (xl.norm() + xr.norm()));
                    let se = exact.p_l.add(exact.a_l).sub(xl).norm()
                        + exact.p_r.add(exact.a_r).sub(xr).norm();
                    max_sum_exact = max_sum_exact.max(se / (xl.norm() + xr.norm()));
                    cross_q = cross_q.add(quad.a_l.conj().mul(quad.a_r));
                    cross_e = cross_e.add(exact.a_l.conj().mul(exact.a_r));
                    ll_q += quad.a_l.norm_sq();
                    rr_q += quad.a_r.norm_sq();
                    ll_e += exact.a_l.norm_sq();
                    rr_e += exact.a_r.norm_sq();
                }
            }
        }
        let icc_q = cross_q.norm() / (ll_q * rr_q).sqrt().max(1e-30);
        let icc_e = cross_e.norm() / (ll_e * rr_e).sqrt().max(1e-30);
        println!(
            "pae evidence: Parseval rel err {max_parseval:.3e}; |p+a-x|/|x| quad \
             {max_sum_quad:.3e} vs He residual {max_sum_exact:.3e}; ambient |ICC| quad \
             {icc_q:.4} vs residual {icc_e:.4}"
        );
        assert!(
            max_parseval < 1e-12,
            "quadrature Parseval drift {max_parseval:.3e}"
        );
        assert!(
            max_sum_exact < 1e-14,
            "He residual sum drift {max_sum_exact:.3e}"
        );
        assert!(
            max_sum_quad > 1e-3,
            "the quadrature split is not supposed to satisfy p + a == x: {max_sum_quad:.3e}"
        );

        // One bin exactly on v1 with primary [1, 0.5] + 0.25 ambient: the v1 residual
        // keeps a positive correlation in He's residual split and flips sign under the
        // quadrature rotation.
        let (r11, r22, r12) = (1.25f64, 0.5f64, Complex::new(0.5f64, 0.0));
        let (v0, v1) = (1.0 / 1.25f64.sqrt(), 0.5 / 1.25f64.sqrt());
        let (xl, xr) = (Complex::new(v0, 0.0), Complex::new(v1, 0.0));
        let quad = pae_decompose_bin(xl, xr, r11, r22, r12);
        let exact = pae_decompose_bin_exact(xl, xr, r11, r22, r12);
        let sign_q = quad.a_l.conj().mul(quad.a_r).re;
        let sign_e = exact.a_l.conj().mul(exact.a_r).re;
        println!(
            "pae evidence: v1 residual cross-correlation quad {sign_q:+.6e}, He residual \
             {sign_e:+.6e}"
        );
        assert!(
            sign_e > 1e-3,
            "He residual should keep the primary phase lock: {sign_e:.3e}"
        );
        assert!(
            sign_q < -1e-3,
            "the quadrature rotation must flip the residual correlation: {sign_q:.3e}"
        );
    }

    #[test]
    fn center_mono_vocal_locks_to_fc_with_negligible_rear_leakage() {
        let sr = 48_000;
        let cfg = UpmixCfg {
            enable: true,
            center_extract: 0.95,
            surround_level: 0.85,
            rear_level: 0.75,
            lfe_extract: false,
            lfe_cutoff_hz: 120.0,
            decorrelate: 1.0,
            ..Default::default()
        };
        let mut up = Upmixer::new(cfg, sr);
        let n = 24_000;
        // Centered mono vocal harmonic complex (300 Hz + 600 Hz + 1200 Hz).
        let mono: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                0.5 * (2.0 * PI * 300.0 * t).sin()
                    + 0.3 * (2.0 * PI * 600.0 * t).sin()
                    + 0.2 * (2.0 * PI * 1_200.0 * t).sin()
            })
            .collect();
        let mut out: [Vec<f64>; 8] = std::array::from_fn(|_| Vec::new());
        up.process(&mono, &mono, &mut out);
        up.flush(&mut out);

        // Evaluate steady-state middle segment (skipping startup & tail).
        let a = 6_000;
        let b = 20_000;
        let e_fc = energy(&out[CH_IDX_FC][a..b]);
        let e_fl = energy(&out[CH_IDX_FL][a..b]);
        let e_fr = energy(&out[CH_IDX_FR][a..b]);
        let e_surr = energy(&out[CH_IDX_SL][a..b])
            + energy(&out[CH_IDX_SR][a..b])
            + energy(&out[CH_IDX_BL][a..b])
            + energy(&out[CH_IDX_BR][a..b]);
        let e_in = 2.0 * energy(&mono[a - up.latency_samples()..b - up.latency_samples()]);

        let leak_db = 10.0 * (e_surr.max(1e-30) / e_fc.max(1e-30)).log10();
        assert!(
            leak_db < -35.0,
            "center mono vocal leaked into surrounds: {leak_db:.2} dB (expected < -35 dB)"
        );
        // FC should capture ~95% of energy (`center_extract = 0.95`).
        let fc_share = e_fc / (e_fc + e_fl + e_fr);
        assert!(
            fc_share > 0.90,
            "expected FC share > 0.90, got {fc_share:.4}"
        );
        // Total energy conservation within 1%.
        let total = e_fc + e_fl + e_fr + e_surr;
        let ratio = total / e_in;
        assert!(
            (ratio - 1.0).abs() < 0.02,
            "energy conservation drifted: total/in = {ratio:.4}"
        );
    }

    #[test]
    fn diffuse_uncorrelated_stereo_routes_to_decorrelated_surrounds() {
        let sr = 48_000;
        let cfg = UpmixCfg {
            enable: true,
            center_extract: 0.85,
            surround_level: 0.90,
            rear_level: 0.85,
            lfe_extract: false,
            lfe_cutoff_hz: 120.0,
            decorrelate: 1.0,
            ..Default::default()
        };
        let mut up = Upmixer::new(cfg, sr);
        let n = 48_000;
        let nl = lcg_noise(n, 0x1111_2222_3333_4444);
        let nr = lcg_noise(n, 0x9999_AAAA_BBBB_CCCC);

        let mut out: [Vec<f64>; 8] = std::array::from_fn(|_| Vec::new());
        up.process(&nl, &nr, &mut out);
        up.flush(&mut out);

        let a = 12_000;
        let b = 42_000;
        let e_fc = energy(&out[CH_IDX_FC][a..b]);
        let e_surr = energy(&out[CH_IDX_SL][a..b])
            + energy(&out[CH_IDX_SR][a..b])
            + energy(&out[CH_IDX_BL][a..b])
            + energy(&out[CH_IDX_BR][a..b]);
        let e_total: f64 = out.iter().map(|c| energy(&c[a..b])).sum();

        // Surround ambient beds must carry the majority (> 60%) of diffuse energy, and FC stays low.
        let surr_frac = e_surr / e_total;
        assert!(
            surr_frac > 0.60,
            "expected diffuse stereo to route >60% energy to surrounds, got {:.1}%",
            surr_frac * 100.0
        );
        assert!(
            e_fc / e_total < 0.15,
            "too much diffuse noise leaked into center: {:.1}%",
            (e_fc / e_total) * 100.0
        );

        // Verify pairwise |ICC| across SL, SR, BL, BR is low (< 0.15) to avoid Plus comb-filtering.
        let surr_ch = [CH_IDX_SL, CH_IDX_SR, CH_IDX_BL, CH_IDX_BR];
        for i in 0..4 {
            for j in (i + 1)..4 {
                let xi = &out[surr_ch[i]][a..b];
                let xj = &out[surr_ch[j]][a..b];
                let dot: f64 = xi.iter().zip(xj.iter()).map(|(u, v)| u * v).sum();
                let icc = (dot / (energy(xi) * energy(xj)).sqrt().max(1e-30)).abs();
                assert!(
                    icc < 0.15,
                    "surround pair ({i},{j}) overly correlated: |ICC| = {icc:.4} (expected < 0.15)"
                );
            }
        }
    }

    #[test]
    fn kraft_zolzer_allpass_decorrelators_are_unit_magnitude_and_uncorrelated() {
        let sr = 48_000;
        let n = 32_768;
        let noise = lcg_noise(n, 0xCAFE_BABE_1234_5678);
        let mut outs = Vec::with_capacity(8);
        for ch in 0..8 {
            let mut dec = AllPassDecorrelator::for_surround(ch, sr);
            let y: Vec<f64> = noise.iter().map(|&x| dec.tick(x)).collect();
            outs.push(y);
        }
        // Energy conservation (unit magnitude all-pass) within 1%.
        let e_in = energy(&noise[2048..]);
        for (ch, y) in outs.iter().enumerate() {
            let ratio = energy(&y[2048..]) / e_in;
            assert!(
                (ratio - 1.0).abs() < 0.015,
                "decorrelator {ch} energy ratio {ratio:.5} deviates from 1.0"
            );
        }
        // Pairwise |ICC| < 0.10 even when fed the EXACT SAME mono noise!
        let mut max_icc = 0.0_f64;
        for i in 0..8 {
            for j in (i + 1)..8 {
                let xi = &outs[i][2048..];
                let xj = &outs[j][2048..];
                let dot: f64 = xi.iter().zip(xj.iter()).map(|(u, v)| u * v).sum();
                let icc = (dot / (energy(xi) * energy(xj)).sqrt()).abs();
                max_icc = max_icc.max(icc);
                assert!(
                    icc < 0.10,
                    "mono-fed decorrelator pair ({i},{j}) |ICC| = {icc:.4} >= 0.10"
                );
            }
        }
        eprintln!("mono-fed 8-branch tree: max |ICC| = {max_icc:.4}");
    }

    #[test]
    fn upmixer_is_chunk_size_invariant() {
        let sr = 48_000;
        let cfg = UpmixCfg {
            enable: true,
            ..Default::default()
        };
        let n = 10_000;
        let left = lcg_noise(n, 0x1234_5678);
        let right = lcg_noise(n, 0x8765_4321);

        let mut u1 = Upmixer::new(cfg.clone(), sr);
        let mut o1: [Vec<f64>; 8] = std::array::from_fn(|_| Vec::new());
        u1.process(&left, &right, &mut o1);
        u1.flush(&mut o1);

        let mut u2 = Upmixer::new(cfg, sr);
        let mut o2: [Vec<f64>; 8] = std::array::from_fn(|_| Vec::new());
        let mut pos = 0;
        let chunks = [1, 7, 63, 257, 1024, 19, 777];
        let mut ci = 0;
        while pos < n {
            let step = chunks[ci % chunks.len()].min(n - pos);
            u2.process(&left[pos..pos + step], &right[pos..pos + step], &mut o2);
            pos += step;
            ci += 1;
        }
        u2.flush(&mut o2);

        let mut max_diff = 0.0_f64;
        for ch in 0..8 {
            assert_eq!(o1[ch].len(), o2[ch].len());
            for (&a, &b) in o1[ch].iter().zip(o2[ch].iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
        }
        assert!(
            max_diff < 1e-13,
            "upmixer chunk invariance drift: {max_diff:e}"
        );
    }

    /// A decoder that hands back mismatched planar lengths must not panic the
    /// streaming API: the common prefix is processed and is bit-identical to
    /// feeding that prefix alone. Sabotage leg: bound the block by
    /// `left.len()` again (`ABRAS_SABOTAGE_UPMIX_RAGGED_INPUT=1`), and the
    /// longer left channel indexes past `right` and the test reds.
    #[test]
    fn ragged_planar_input_processes_the_common_prefix() {
        let sr = 48_000u32;
        let left = lcg_noise(1_000, 0xA1);
        let right = lcg_noise(700, 0xB2);
        for mode in [UpmixMode::Legacy, UpmixMode::ExactItu] {
            let cfg = UpmixCfg {
                enable: true,
                mode,
                ..Default::default()
            };
            let mut ragged = Upmixer::new(cfg.clone(), sr);
            let mut got: Vec<Vec<f64>> = (0..ragged.out_channels()).map(|_| Vec::new()).collect();
            ragged.process_planar(&left, &right, &mut got);
            ragged.flush_planar(&mut got);

            let mut prefix = Upmixer::new(cfg, sr);
            let mut want: Vec<Vec<f64>> = (0..prefix.out_channels()).map(|_| Vec::new()).collect();
            prefix.process_planar(&left[..700], &right, &mut want);
            prefix.flush_planar(&mut want);

            assert_eq!(
                got[0].len(),
                700 + ragged.latency_samples(),
                "{mode:?}: ragged block did not stop at the shorter channel"
            );
            for ch in 0..got.len() {
                assert_eq!(got[ch], want[ch], "{mode:?}: channel {ch} diverged");
            }
            eprintln!(
                "ragged {mode:?}: {} frames == prefix render ({} channels)",
                got[0].len(),
                got.len()
            );
        }

        // The HOA engine shares the same guard.
        let mut hoa = HoaUpmixer::new(HoaUpmixCfg::default(), sr);
        let mut hoa_out: Vec<Vec<f64>> = (0..hoa.out_channels()).map(|_| Vec::new()).collect();
        hoa.process_planar(&left, &right, &mut hoa_out);
        hoa.flush_planar(&mut hoa_out);
        assert_eq!(hoa_out[0].len(), 700 + hoa.latency_samples());
        eprintln!(
            "ragged HOA: {} frames over {} SH channels",
            hoa_out[0].len(),
            hoa_out.len()
        );
    }

    /// A ragged multichannel bed is truncated to its shortest channel, and a
    /// channel the layout names but the buffer omits is silence — never an
    /// index panic. Sabotage leg: `ABRAS_SABOTAGE_UPMIX_BED_RAGGED=1` bounds
    /// the block by the first channel again, so the lengths red.
    #[test]
    fn bed_upmix_truncates_a_ragged_buffer_and_zeros_missing_channels() {
        let long: Vec<f64> = (0..64).map(|i| i as f64 * 0.01).collect();
        let short: Vec<f64> = (0..40).map(|i| -(i as f64) * 0.02).collect();
        let mut src: Vec<Vec<f64>> = (0..6).map(|_| long.clone()).collect();
        src[4] = short.clone(); // BL is ragged

        let out = upmix_bed_to_714(&src, BedLayout::Surround51, BED_HEIGHT_GAIN);
        for (ch, channel) in out.iter().enumerate() {
            assert_eq!(
                channel.len(),
                short.len(),
                "channel {ch} did not truncate to the shortest source"
            );
        }
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        for i in 0..short.len() {
            let fl_fold = out[0][i] + out[8][i] * inv_sqrt2;
            assert!(
                (fl_fold - long[i]).abs() < 1e-14,
                "FL fold at {i}: {fl_fold} vs {}",
                long[i]
            );
            let bl_fold = out[4][i] + out[10][i] * inv_sqrt2;
            assert!(
                (bl_fold - short[i]).abs() < 1e-14,
                "BL fold at {i}: {bl_fold} vs {}",
                short[i]
            );
        }

        // Five channels for a 5.1 layout: BR is missing, so it is silence and
        // the block length comes from the shortest *present* channel.
        let short_src: Vec<Vec<f64>> = (0..5).map(|_| long.clone()).collect();
        let out5 = upmix_bed_to_714(&short_src, BedLayout::Surround51, BED_HEIGHT_GAIN);
        assert_eq!(out5[0].len(), long.len());
        assert!(
            out5[5].iter().all(|&v| v == 0.0),
            "missing BR is not silent"
        );
        assert!(out5[6].iter().all(|&v| v == 0.0), "5.1 has no SL");
        assert!(out5[7].iter().all(|&v| v == 0.0), "5.1 has no SR");
        eprintln!(
            "ragged bed: {} frames (6 channels, 5.1: {} frames with BR silent)",
            out[0].len(),
            out5[0].len()
        );
    }

    /// The 8-channel legacy wrappers are a fixed-layout API: a 7.1.4/9.1.6
    /// engine must be rejected by a release-enforced contract, not by an
    /// out-of-bounds index in the hop loop. Sabotage leg:
    /// `ABRAS_SABOTAGE_UPMIX_LEGACY_GUARD=1` drops the guard and the panic
    /// message no longer matches.
    #[test]
    #[should_panic(expected = "legacy 8-channel")]
    fn legacy_8ch_api_rejects_a_planar_mode_in_every_build() {
        let cfg = UpmixCfg {
            enable: true,
            mode: UpmixMode::ExactItu,
            ..Default::default()
        };
        let mut up = Upmixer::new(cfg, 48_000);
        let x = [0.0_f64; 32];
        let mut out: [Vec<f64>; 8] = std::array::from_fn(|_| Vec::new());
        up.process(&x, &x, &mut out);
    }

    /// The interleaved legacy wrapper tolerates a malformed odd-length buffer
    /// by ignoring the trailing sample instead of asserting.
    #[test]
    fn interleaved_wrapper_ignores_a_trailing_odd_sample() {
        let mut up = Upmixer::new(
            UpmixCfg {
                enable: true,
                ..Default::default()
            },
            48_000,
        );
        let interleaved = vec![0.05_f64; 2 * 300 + 1];
        let mut out = Vec::new();
        up.process_interleaved(&interleaved, &mut out);
        up.flush_interleaved(&mut out);
        let want = 300 + up.latency_samples();
        assert_eq!(
            out.len(),
            want * 8,
            "odd trailing sample changed the frame count"
        );
        assert!(out.iter().all(|v| v.is_finite()));
        eprintln!(
            "interleaved odd buffer: {want} frames, {} samples",
            out.len()
        );
    }

    #[test]
    fn exact_front_triad_identity_holds_per_bin() {
        let p_l = Complex::new(0.7, -0.2);
        let p_r = Complex::new(0.5, 0.3);
        let pae = PaeBin {
            p_l,
            p_r,
            a_l: Complex::ZERO,
            a_r: Complex::ZERO,
            centerness: 0.6,
        };
        let w = [0.3, 0.2, 0.35, 0.15];
        let mut out = [Complex::ZERO; BEDS_714];
        let scale = p_l.norm_sq().sqrt().max(p_r.norm_sq().sqrt()).max(1.0);
        for &kappa in &[0.0, 0.4, 0.8, 1.0] {
            for &wide in &[0.0, 0.25, 1.0] {
                route_bin_exact(&pae, kappa, wide, &w, &w, &mut out);
                let lhs_l = out[BED_714_FL]
                    .add(out[BED_714_FC].scale(FRAC_1_SQRT_2))
                    .add(out[BED_714_SL].scale(FRAC_1_SQRT_2));
                let lhs_r = out[BED_714_FR]
                    .add(out[BED_714_FC].scale(FRAC_1_SQRT_2))
                    .add(out[BED_714_SR].scale(FRAC_1_SQRT_2));
                let err_l = lhs_l.sub(p_l).norm_sq().sqrt();
                let err_r = lhs_r.sub(p_r).norm_sq().sqrt();
                assert!(
                    err_l < 1e-15 * scale,
                    "left front-triad identity kappa={kappa} wide={wide}: {err_l:e}"
                );
                assert!(
                    err_r < 1e-15 * scale,
                    "right front-triad identity kappa={kappa} wide={wide}: {err_r:e}"
                );
            }
        }
        // The LFE is not a bed and its fold weight is zero, so it can never
        // appear on either side of the front-triad identity.
        assert_eq!(BS775_STEREO_WEIGHTS_714[3], 0.0);
    }

    #[test]
    fn ambient_partition_is_unity_and_smooth() {
        let p = AmbientPartition::default();
        assert!(
            (0.25..=0.5).contains(&p.width_erb),
            "transition width {} ERB is outside the 0.25..=0.5 design range",
            p.width_erb
        );
        let df = 48_000.0 / 2048.0;
        let mut prev = p.weights(0.0);
        let mut max_delta: f64 = 0.0;
        for k in 0..=1024 {
            let w = p.weights(k as f64 * df);
            let sum: f64 = w.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-14,
                "partition unity at {:.1} Hz: {sum:.17}",
                k as f64 * df
            );
            assert!(w.iter().all(|&x| x >= -1e-15), "negative weight at bin {k}");
            for i in 0..4 {
                max_delta = max_delta.max((w[i] - prev[i]).abs());
            }
            prev = w;
        }
        // A `k % 4` band assignment would step by 1.0 between adjacent bins.
        assert!(
            max_delta < 0.85,
            "partition is not smooth: max adjacent-bin delta {max_delta:.3}"
        );
        for (idx, crossover) in [(0usize, 500.0), (2, 2_000.0), (3, 6_000.0)] {
            let mut f10 = None;
            let mut f90 = None;
            for k in 1..=1024 {
                let f = k as f64 * df;
                let v = p.weights(f)[idx];
                if f10.is_none() && v >= 0.1 {
                    f10 = Some(f);
                }
                if f90.is_none() && v >= 0.9 {
                    f90 = Some(f);
                }
            }
            let f10 = f10.expect("10% crossing");
            let f90 = f90.expect("90% crossing");
            let span = erb_rate(f90) - erb_rate(f10);
            assert!(
                (0.1..=0.5).contains(&span),
                "crossover {crossover} Hz spans {span:.3} ERB on the {df:.1} Hz grid"
            );
        }
    }

    #[test]
    fn exact_itu_bs775_downmix_null_reconstructs_stereo() {
        let sr = 48_000;
        let cfg = UpmixCfg {
            enable: true,
            mode: UpmixMode::ExactItu,
            center_extract: 0.80,
            lfe_extract: true,
            ..Default::default()
        };
        let mut up = Upmixer::new(cfg, sr);
        assert_eq!(up.out_channels(), 12);

        let n = 48_000;
        let noise_l = lcg_noise(n, 0x1234_5678_9ABC_DEF0);
        let noise_r = lcg_noise(n, 0x0FED_CBA9_8765_4321);
        let mut left = vec![0.0; n];
        let mut right = vec![0.0; n];
        for i in 0..n {
            let t = i as f64 / sr as f64;
            let low = 0.35 * (2.0 * PI * 60.0 * t).sin();
            let center = 0.25 * (2.0 * PI * 440.0 * t).sin();
            let side = 0.20 * (2.0 * PI * 3_000.0 * t).sin();
            left[i] = low + center + side + 0.05 * noise_l[i];
            right[i] = low + center - side + 0.05 * noise_r[i];
        }

        let mut out: Vec<Vec<f64>> = (0..up.out_channels()).map(|_| Vec::new()).collect();
        let chunks = [13usize, 1, 256, 997, 7];
        let mut pos = 0;
        let mut ci = 0;
        while pos < n {
            let step = chunks[ci % chunks.len()].min(n - pos);
            up.process_planar(&left[pos..pos + step], &right[pos..pos + step], &mut out);
            pos += step;
            ci += 1;
        }
        up.flush_planar(&mut out);

        let lat = up.latency_samples();
        assert!(
            out.iter().all(|c| c.len() == n + lat),
            "expected {} samples per bed, got {:?}",
            n + lat,
            out.iter().map(|c| c.len()).collect::<Vec<_>>()
        );
        let c = FRAC_1_SQRT_2;
        let mut max_err = 0.0_f64;
        for i in 0..n {
            let j = i + lat;
            let dl = out[0][j] + c * (out[2][j] + out[4][j] + out[6][j] + out[8][j] + out[10][j]);
            let dr = out[1][j] + c * (out[2][j] + out[5][j] + out[7][j] + out[9][j] + out[11][j]);
            max_err = max_err.max((dl - left[i]).abs()).max((dr - right[i]).abs());
        }
        // LFE is active but outside the fold at d_LFE = 0.
        assert_eq!(BS775_STEREO_WEIGHTS_714[3], 0.0);
        assert!(
            energy(&out[3]) > 0.0,
            "LFE extraction produced silence; the d_LFE = 0 path is not exercised"
        );
        eprintln!("exact-itu BS.775 null: measured max|err| = {max_err:e}");
        assert!(
            max_err < 1e-12,
            "BS.775 null max|err| = {max_err:e} (expected < 1e-12)"
        );
    }

    #[test]
    fn ceiling_partition_keeps_unity_and_redirects_the_removed_band() {
        let p = AmbientPartition::default();
        let df = 48_000.0 / 2048.0;
        for &hpf in &[180.0, 200.0, 220.0] {
            for lpf in [None, Some(8_000.0), Some(16_000.0)] {
                for &tilt in &[-6.0, -3.0, 0.0, 3.0, 6.0] {
                    for k in 0..=1024 {
                        let f = k as f64 * df;
                        let w = p.weights_ceiling(f, tilt, hpf, lpf, 0.0);
                        let sum: f64 = w.iter().sum();
                        assert!(
                            (sum - 1.0).abs() < 1e-14,
                            "ceiling partition unity at {f:.1} Hz (hpf {hpf}, lpf {lpf:?}, tilt {tilt}): {sum:.17}"
                        );
                        assert!(
                            w.iter().all(|&x| x >= -1e-15),
                            "negative ceiling weight at {f:.1} Hz: {w:?}"
                        );
                    }
                    // DC: the one-pole high-pass removes the whole ceiling share.
                    let w0 = p.weights_ceiling(0.0, tilt, hpf, lpf, 0.0);
                    assert!(
                        w0[2].abs() < 1e-14 && w0[3].abs() < 1e-14,
                        "ceiling at DC must be zero, got TFL {} TBL {}",
                        w0[2],
                        w0[3]
                    );
                }
                // Far above the ceiling HPF (and with no top LPF) the ceiling
                // share recovers the full tilted height weight.
                let w_hi = p.weights_ceiling(20_000.0, 0.0, hpf, None, 0.0);
                assert!(
                    w_hi[2] + w_hi[3] > 1.0 - 1e-3,
                    "ceiling share at 20 kHz is {} (expected ~1)",
                    w_hi[2] + w_hi[3]
                );
            }
            // An 8 kHz top LPF must hold the 20 kHz ceiling share at the
            // one-pole response value 1/(1+(20/8)^2) = 0.137931.
            let w_lpf = p.weights_ceiling(20_000.0, 0.0, hpf, Some(8_000.0), 0.0);
            let ceiling = w_lpf[2] + w_lpf[3];
            assert!(
                (ceiling - 0.137_931).abs() < 1e-4,
                "top LPF ceiling share {ceiling:.6} (expected 0.137931)"
            );
        }
        // STN transients: the height share scales by exactly (1 - rho_t), the
        // removed share is redistributed horizontally, and unity still holds.
        for &tau in &[0.0, 0.25, 0.5, 0.75, 1.0] {
            for k in 0..=1024 {
                let f = k as f64 * df;
                let base = p.weights_ceiling(f, 0.0, 200.0, None, 0.0);
                let w = p.weights_ceiling(f, 0.0, 200.0, None, tau);
                let sum: f64 = w.iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-14,
                    "transient partition unity at {f:.1} Hz (tau {tau}): {sum:.17}"
                );
                let base_h = base[2] + base[3];
                let h = w[2] + w[3];
                assert!(
                    (h - base_h * (1.0 - tau)).abs() < 1e-14,
                    "height share at {f:.1} Hz (tau {tau}): {h} vs {}",
                    base_h * (1.0 - tau)
                );
            }
        }
        // A full transient removes the ceiling entirely even at 20 kHz.
        let w_t = p.weights_ceiling(20_000.0, 0.0, 200.0, None, 1.0);
        assert!(w_t[2].abs() < 1e-15 && w_t[3].abs() < 1e-15);
    }

    /// At `wide_pan == 1.0` the routed FL/FR carry no primary, so the old
    /// `mono_front = 0.5*(fl+fr) + fc/sqrt2` extracted a silent LFE. The feed is
    /// now the pre-pan mono sum and must not move when the wide send moves.
    /// Sabotage `ABRAS_SABOTAGE_LFE_WIDE_FEED=1` restores the routed derivation
    /// and this test fails.
    /// The loss-chain summary must name the bed the config actually renders.
    #[test]
    fn upmix_summary_reports_the_configured_layout() {
        let cases = [
            (UpmixMode::Legacy, UpmixLayout::Surround714, "2.0->7.1 "),
            (UpmixMode::ExactItu, UpmixLayout::Surround714, "2.0->7.1.4"),
            (UpmixMode::ExactItu, UpmixLayout::Surround916, "2.0->9.1.6"),
            (UpmixMode::ExactItu, UpmixLayout::Hoa7, "2.0->hoa7"),
            (
                UpmixMode::Immersive3d,
                UpmixLayout::Surround916,
                "2.0->9.1.6",
            ),
        ];
        for (mode, layout, want) in cases {
            let cfg = UpmixCfg {
                enable: true,
                mode,
                layout,
                ..Default::default()
            };
            let summary = cfg.summary();
            assert!(
                summary.contains(want),
                "{mode:?}/{layout:?}: {summary:?} does not name {want:?}"
            );
        }
    }

    #[test]
    fn exact_itu_lfe_survives_full_wide_pan() {
        let sr = 48_000u32;
        let n = 24_000usize;
        let signal: Vec<f64> = (0..n)
            .map(|i| 0.5 * (2.0 * PI * 80.0 * i as f64 / sr as f64).sin())
            .collect();
        let lfe_peak = |wide_pan: f64| {
            let cfg = UpmixCfg {
                enable: true,
                mode: UpmixMode::ExactItu,
                layout: UpmixLayout::Surround714,
                lfe_extract: true,
                wide_pan,
                ..Default::default()
            };
            let mut up = Upmixer::new(cfg, sr);
            let mut out: Vec<Vec<f64>> = (0..up.out_channels()).map(|_| Vec::new()).collect();
            up.process_planar(&signal, &signal, &mut out);
            let peak = out[3].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            (peak, out)
        };
        let (narrow, _) = lfe_peak(0.0);
        let (wide, wide_out) = lfe_peak(1.0);
        assert!(narrow > 1e-3, "narrow-pan LFE is silent: {narrow:e}");
        assert!(
            (wide - narrow).abs() < 1e-12,
            "full-wide LFE {wide:e} differs from narrow LFE {narrow:e}"
        );
        assert!(
            wide_out[3].iter().any(|v| v.abs() > 1e-3),
            "full-wide LFE channel is silent"
        );
    }

    #[test]
    fn exact_itu_null_survives_ceiling_split_tilt_and_wide_pan() {
        let sr = 48_000;
        let cfg = UpmixCfg {
            enable: true,
            mode: UpmixMode::ExactItu,
            center_extract: 0.80,
            lfe_extract: true,
            top_hpf_hz: 200.0,
            top_lpf_hz: Some(8_000.0),
            tilt_db_per_oct: 3.0,
            wide_pan: 0.40,
            ..Default::default()
        };
        let mut up = Upmixer::new(cfg, sr);
        assert_eq!(up.out_channels(), 12);

        let n = 48_000;
        let noise_l = lcg_noise(n, 0x5EED_1111_2222_3333);
        let noise_r = lcg_noise(n, 0x5EED_4444_5555_6666);
        let mut left = vec![0.0; n];
        let mut right = vec![0.0; n];
        for i in 0..n {
            let t = i as f64 / sr as f64;
            let low = 0.35 * (2.0 * PI * 60.0 * t).sin();
            let center = 0.25 * (2.0 * PI * 440.0 * t).sin();
            let side = 0.20 * (2.0 * PI * 3_000.0 * t).sin();
            left[i] = low + center + side + 0.05 * noise_l[i];
            right[i] = low + center - side + 0.05 * noise_r[i];
        }

        let mut out: Vec<Vec<f64>> = (0..up.out_channels()).map(|_| Vec::new()).collect();
        let chunks = [13usize, 1, 256, 997, 7];
        let mut pos = 0;
        let mut ci = 0;
        while pos < n {
            let step = chunks[ci % chunks.len()].min(n - pos);
            up.process_planar(&left[pos..pos + step], &right[pos..pos + step], &mut out);
            pos += step;
            ci += 1;
        }
        up.flush_planar(&mut out);

        let lat = up.latency_samples();
        let c = FRAC_1_SQRT_2;
        let mut max_err = 0.0_f64;
        for i in 0..n {
            let j = i + lat;
            let dl = out[0][j] + c * (out[2][j] + out[4][j] + out[6][j] + out[8][j] + out[10][j]);
            let dr = out[1][j] + c * (out[2][j] + out[5][j] + out[7][j] + out[9][j] + out[11][j]);
            max_err = max_err.max((dl - left[i]).abs()).max((dr - right[i]).abs());
        }
        // The ceiling HPF/LPF, the tilt and the wide-pan send must all be
        // exercised, not bypassed into a degenerate zero-energy path.
        let e_ceiling = energy(&out[8]) + energy(&out[9]) + energy(&out[10]) + energy(&out[11]);
        let e_sides = energy(&out[6]) + energy(&out[7]);
        assert!(e_ceiling > 0.0, "ceiling beds are silent");
        assert!(e_sides > 0.0, "side beds are silent");
        eprintln!("exact-itu split null: measured max|err| = {max_err:e}");
        assert!(
            max_err < 1e-12,
            "BS.775 null with ceiling split max|err| = {max_err:e} (expected < 1e-12)"
        );
    }

    /// Fold the 9.1.6 beds to stereo with the BS.775 weights.
    fn fold_916(out: &[Vec<f64>], j: usize) -> (f64, f64) {
        let c = FRAC_1_SQRT_2;
        let l = out[0][j]
            + c * (out[2][j] + out[4][j] + out[6][j] + out[8][j] + out[10][j] + out[12][j]);
        let r = out[1][j]
            + c * (out[2][j] + out[5][j] + out[7][j] + out[9][j] + out[11][j] + out[13][j]);
        (l, r)
    }

    #[test]
    fn exact_itu_916_bs775_downmix_null_reconstructs_stereo() {
        let sr = 48_000;
        let cfg = UpmixCfg {
            enable: true,
            mode: UpmixMode::ExactItu,
            layout: UpmixLayout::Surround916,
            center_extract: 0.80,
            lfe_extract: true,
            top_lpf_hz: Some(8_000.0),
            tilt_db_per_oct: 2.0,
            wide_pan: 0.35,
            ..Default::default()
        };
        let mut up = Upmixer::new(cfg, sr);
        assert_eq!(up.out_channels(), 16);

        let n = 48_000;
        let noise_l = lcg_noise(n, 0x1111_9999_AAAA_BBBB);
        let noise_r = lcg_noise(n, 0xCCCC_3333_4444_5555);
        let mut left = vec![0.0; n];
        let mut right = vec![0.0; n];
        for i in 0..n {
            let t = i as f64 / sr as f64;
            let low = 0.35 * (2.0 * PI * 60.0 * t).sin();
            let center = 0.25 * (2.0 * PI * 440.0 * t).sin();
            let side = 0.20 * (2.0 * PI * 3_000.0 * t).sin();
            left[i] = low + center + side + 0.05 * noise_l[i];
            right[i] = low + center - side + 0.05 * noise_r[i];
        }

        let mut out: Vec<Vec<f64>> = (0..up.out_channels()).map(|_| Vec::new()).collect();
        let chunks = [5usize, 1, 511, 997, 3];
        let mut pos = 0;
        let mut ci = 0;
        while pos < n {
            let step = chunks[ci % chunks.len()].min(n - pos);
            up.process_planar(&left[pos..pos + step], &right[pos..pos + step], &mut out);
            pos += step;
            ci += 1;
        }
        up.flush_planar(&mut out);

        let lat = up.latency_samples();
        let mut max_err = 0.0_f64;
        for i in 0..n {
            let (dl, dr) = fold_916(&out, i + lat);
            max_err = max_err.max((dl - left[i]).abs()).max((dr - right[i]).abs());
        }
        assert!(
            energy(&out[6]) > 0.0,
            "FLC is silent: wide-pan path not exercised"
        );
        assert!(
            energy(&out[7]) > 0.0,
            "FRC is silent: wide-pan path not exercised"
        );
        assert!(
            out[14].iter().all(|&x| x == 0.0) && out[15].iter().all(|&x| x == 0.0),
            "shared top-centre beds must stay outside the fold (silent)"
        );
        assert_eq!(BS775_STEREO_WEIGHTS_916[3], 0.0);
        assert_eq!(BS775_STEREO_WEIGHTS_916[14], 0.0);
        assert_eq!(BS775_STEREO_WEIGHTS_916[15], 0.0);
        eprintln!("exact-itu 9.1.6 BS.775 null: measured max|err| = {max_err:e}");
        assert!(
            max_err < 1e-12,
            "9.1.6 BS.775 null max|err| = {max_err:e} (expected < 1e-12)"
        );
    }

    #[test]
    fn exact_916_front_triad_identity_includes_flc() {
        let p_l = Complex::new(0.7, -0.2);
        let p_r = Complex::new(0.5, 0.3);
        let pae = PaeBin {
            p_l,
            p_r,
            a_l: Complex::ZERO,
            a_r: Complex::ZERO,
            centerness: 0.6,
        };
        let w = [0.3, 0.2, 0.35, 0.15];
        let mut out = [Complex::ZERO; BEDS_916];
        let scale = p_l.norm().max(p_r.norm()).max(1.0);
        for &kappa in &[0.0, 0.4, 0.8, 1.0] {
            for &wide in &[0.0, 0.25, 1.0] {
                route_bin_exact_916(&pae, kappa, wide, &w, &w, &mut out);
                let lhs_l = out[BED_916_FL]
                    .add(out[BED_916_FC].scale(FRAC_1_SQRT_2))
                    .add(out[BED_916_FLC].scale(FRAC_1_SQRT_2));
                let lhs_r = out[BED_916_FR]
                    .add(out[BED_916_FC].scale(FRAC_1_SQRT_2))
                    .add(out[BED_916_FRC].scale(FRAC_1_SQRT_2));
                assert!(
                    lhs_l.sub(p_l).norm() < 1e-15 * scale,
                    "9.1.6 left identity kappa={kappa} wide={wide}: {:e}",
                    lhs_l.sub(p_l).norm()
                );
                assert!(
                    lhs_r.sub(p_r).norm() < 1e-15 * scale,
                    "9.1.6 right identity kappa={kappa} wide={wide}: {:e}",
                    lhs_r.sub(p_r).norm()
                );
                assert_eq!(out[BED_916_TFC], Complex::ZERO);
                assert_eq!(out[BED_916_TBC], Complex::ZERO);
            }
        }
    }

    #[test]
    fn stn_dropvox_locks_centered_harmonics() {
        let sr = 48_000;
        let cfg = UpmixCfg {
            enable: true,
            mode: UpmixMode::ExactItu,
            center_extract: 0.20,
            lfe_extract: false,
            ..Default::default()
        };
        let mut up = Upmixer::new(cfg, sr);
        let n = 48_000;
        let mono: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                0.5 * (2.0 * PI * 300.0 * t).sin()
                    + 0.3 * (2.0 * PI * 600.0 * t).sin()
                    + 0.2 * (2.0 * PI * 1_200.0 * t).sin()
            })
            .collect();
        let mut out: Vec<Vec<f64>> = (0..up.out_channels()).map(|_| Vec::new()).collect();
        up.process_planar(&mono, &mono, &mut out);
        up.flush_planar(&mut out);

        let lat = up.latency_samples();
        let a = lat + 6_000;
        let b = lat + 20_000;
        let e_fc = energy(&out[2][a..b]);
        let e_fl = energy(&out[0][a..b]);
        let e_fr = energy(&out[1][a..b]);
        let e_ceil = energy(&out[8][a..b])
            + energy(&out[9][a..b])
            + energy(&out[10][a..b])
            + energy(&out[11][a..b]);
        let e_surr = energy(&out[4][a..b])
            + energy(&out[5][a..b])
            + energy(&out[6][a..b])
            + energy(&out[7][a..b]);
        let e_in = 2.0 * energy(&mono[6_000..20_000]);
        let fc_share = e_fc / (e_fc + e_fl + e_fr);
        let ceil_db = 10.0 * (e_ceil.max(1e-300) / e_in.max(1e-300)).log10();
        let surr_db = 10.0 * (e_surr.max(1e-300) / e_in.max(1e-300)).log10();
        eprintln!(
            "DropVox: FC share {fc_share:.4}, ceiling {ceil_db:.1} dB, surround {surr_db:.1} dB"
        );
        // `center_extract` alone would put only 20% in FC; the STN sines lock
        // must lift the centred harmonic complex into FC.
        assert!(
            fc_share > 0.90,
            "DropVox FC share {fc_share:.4} (expected > 0.90)"
        );
        assert!(ceil_db < -40.0, "DropVox ceiling leakage {ceil_db:.1} dB");
        assert!(surr_db < -40.0, "DropVox surround leakage {surr_db:.1} dB");
    }

    /// Render a stereo pair through the exact-itu bed upmixer, returning the
    /// planar channels and the algorithm latency.
    fn render_bed_exact(
        layout: UpmixLayout,
        left: &[f64],
        right: &[f64],
        center_extract: f64,
        stn_assist: bool,
    ) -> (Vec<Vec<f64>>, usize) {
        let cfg = UpmixCfg {
            enable: true,
            mode: UpmixMode::ExactItu,
            layout,
            center_extract,
            lfe_extract: false,
            stn_assist,
            ..Default::default()
        };
        let mut up = Upmixer::new(cfg, 48_000);
        let mut out: Vec<Vec<f64>> = (0..up.out_channels()).map(|_| Vec::new()).collect();
        up.process_planar(left, right, &mut out);
        up.flush_planar(&mut out);
        let lat = up.latency_samples();
        (out, lat)
    }

    /// BUG 1 (bed path): DropVox must not collapse a hard-panned steady
    /// harmonic to centre in either immersive layout. The sines lock is gated
    /// by PAE centerness, so with the assist on a hard-left 1 kHz tone stays in
    /// FL and FC carries nothing. Before the fix this was FC share 0.5.
    #[test]
    fn stn_dropvox_does_not_center_a_hard_left_harmonic() {
        let n = 48_000usize;
        let left: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 1_000.0 * i as f64 / 48_000.0).sin())
            .collect();
        let right = vec![0.0_f64; n];
        let e_in = energy(&left[6_000..20_000]);
        for (name, layout, fl, fr, fc) in [
            (
                "7.1.4",
                UpmixLayout::Surround714,
                BED_714_FL,
                BED_714_FR,
                BED_714_FC,
            ),
            (
                "9.1.6",
                UpmixLayout::Surround916,
                BED_916_FL,
                BED_916_FR,
                BED_916_FC,
            ),
        ] {
            let (out, lat) = render_bed_exact(layout, &left, &right, 0.80, true);
            let a = lat + 6_000;
            let b = lat + 20_000;
            let e_fl = energy(&out[fl][a..b]);
            let e_fr = energy(&out[fr][a..b]);
            let e_fc = energy(&out[fc][a..b]);
            let fc_share = e_fc / (e_fc + e_fl + e_fr).max(1e-300);
            let fl_ratio = e_fl / e_in.max(1e-300);
            eprintln!("DropVox {name} hard-left: FC share {fc_share:.6}, FL/in {fl_ratio:.4}");
            assert!(
                fc_share < 0.01,
                "DropVox {name} centred a hard-left tone (FC share {fc_share:.4})"
            );
            assert!(
                (fl_ratio - 1.0).abs() < 0.02,
                "DropVox {name} FL/in {fl_ratio:.4} (expected 1.0)"
            );
        }
    }

    /// BUG 1 (bed path, 9.1.6): the centred counterpart still locks to FC, so
    /// the centerness gate did not weaken the legitimate DropVox lock.
    #[test]
    fn stn_dropvox_locks_centered_harmonics_916() {
        let mono: Vec<f64> = (0..48_000)
            .map(|i| {
                let t = i as f64 / 48_000.0;
                0.5 * (2.0 * PI * 300.0 * t).sin()
                    + 0.3 * (2.0 * PI * 600.0 * t).sin()
                    + 0.2 * (2.0 * PI * 1_200.0 * t).sin()
            })
            .collect();
        let (out, lat) = render_bed_exact(UpmixLayout::Surround916, &mono, &mono, 0.20, true);
        let a = lat + 6_000;
        let b = lat + 20_000;
        let e_fc = energy(&out[BED_916_FC][a..b]);
        let e_fl = energy(&out[BED_916_FL][a..b]);
        let e_fr = energy(&out[BED_916_FR][a..b]);
        let fc_share = e_fc / (e_fc + e_fl + e_fr).max(1e-300);
        eprintln!("DropVox 9.1.6 centred: FC share {fc_share:.4}");
        assert!(
            fc_share > 0.90,
            "DropVox 9.1.6 FC share {fc_share:.4} (expected > 0.90)"
        );
    }

    #[test]
    fn stn_front_delta_has_no_prering_and_no_ceiling_smear() {
        let sr = 48_000;
        let cfg = UpmixCfg {
            enable: true,
            mode: UpmixMode::ExactItu,
            lfe_extract: false,
            ..Default::default()
        };
        let mut up = Upmixer::new(cfg, sr);
        let n = 24_000;
        let mut left = vec![0.0; n];
        let mut right = vec![0.0; n];
        left[12_000] = 1.0;
        right[12_000] = 1.0;
        let mut out: Vec<Vec<f64>> = (0..up.out_channels()).map(|_| Vec::new()).collect();
        up.process_planar(&left, &right, &mut out);
        up.flush_planar(&mut out);

        let lat = up.latency_samples();
        let arrival = 12_000 + lat;
        let c = FRAC_1_SQRT_2;
        let fold =
            |j: usize| out[0][j] + c * (out[2][j] + out[4][j] + out[6][j] + out[8][j] + out[10][j]);
        let mut peak = 0.0_f64;
        for i in 0..n {
            peak = peak.max(fold(i + lat).abs());
        }
        let mut pre = 0.0_f64;
        for ch in &out {
            for &v in &ch[..arrival] {
                pre = pre.max(v.abs());
            }
        }
        let e_ceil: f64 = out[8..12].iter().map(|ch| energy(ch)).sum();
        let e_in = 1.0; // unit impulse
        let pre_db = 20.0 * (pre.max(1e-300) / peak.max(1e-300)).log10();
        let ceil_db = 10.0 * (e_ceil.max(1e-300) / e_in).log10();
        let peak_db = 20.0 * peak.log10();
        eprintln!("front delta: peak {peak_db:.3} dB, pre {pre_db:.1} dB, ceiling {ceil_db:.1} dB");
        assert!(
            pre_db < -60.0,
            "pre-arrival energy {pre_db:.1} dB (expected < -60)"
        );
        assert!(
            peak_db.abs() < 1.0,
            "peak {peak_db:.3} dB from unity (expected within 1 dB)"
        );
        assert!(
            ceil_db < -40.0,
            "ceiling transient leakage {ceil_db:.1} dB (expected < -40)"
        );
    }

    #[test]
    fn stn_transient_assist_suppresses_diffuse_ceiling() {
        let sr = 48_000;
        let n = 24_000;
        // A short burst of decorrelated L/R noise: a transient with real
        // ambient content, unlike a coherent delta.
        let burst_l = lcg_noise(96, 0xB0B0_1111);
        let burst_r = lcg_noise(96, 0xB0B0_2222);
        let mut left = vec![0.0; n];
        let mut right = vec![0.0; n];
        left[12_000..12_096].copy_from_slice(&burst_l);
        right[12_000..12_096].copy_from_slice(&burst_r);

        let measure = |assist: bool| {
            let cfg = UpmixCfg {
                enable: true,
                mode: UpmixMode::ExactItu,
                lfe_extract: false,
                stn_assist: assist,
                ..Default::default()
            };
            let mut up = Upmixer::new(cfg, sr);
            let mut out: Vec<Vec<f64>> = (0..up.out_channels()).map(|_| Vec::new()).collect();
            up.process_planar(&left, &right, &mut out);
            up.flush_planar(&mut out);
            let lat = up.latency_samples();
            let a = 12_000 + lat;
            let b = (a + 2_048).min(out[0].len());
            let e_ceil: f64 = out[8..12].iter().map(|ch| energy(&ch[a..b])).sum();
            e_ceil
        };
        let e_off = measure(false);
        let e_on = measure(true);
        let ratio_db = 10.0 * (e_on.max(1e-300) / e_off.max(1e-300)).log10();
        eprintln!("transient ceiling energy: off {e_off:e}, on {e_on:e}, {ratio_db:.1} dB");
        assert!(e_off > 0.0, "unassisted burst produced no ceiling energy");
        assert!(
            ratio_db < -10.0,
            "STN transient assist only cut the ceiling by {:.1} dB (expected > 10 dB)",
            -ratio_db
        );
    }

    #[test]
    fn bed_upmix_51_71_folds_back_exactly() {
        let n = 4_096;
        let src51: Vec<Vec<f64>> = [0.9, 0.7, 0.5, 0.3, 0.8, 0.6]
            .iter()
            .enumerate()
            .map(|(ch, &g)| {
                lcg_noise(n, 0x5100 + ch as u64)
                    .iter()
                    .map(|x| g * x)
                    .collect()
            })
            .collect();
        let src71: Vec<Vec<f64>> = [0.9, 0.7, 0.5, 0.3, 0.8, 0.6, 0.4, 0.2]
            .iter()
            .enumerate()
            .map(|(ch, &g)| {
                lcg_noise(n, 0x7100 + ch as u64)
                    .iter()
                    .map(|x| g * x)
                    .collect()
            })
            .collect();
        let c = FRAC_1_SQRT_2;
        for (src, layout) in [
            (&src51, BedLayout::Surround51),
            (&src71, BedLayout::Surround71),
        ] {
            let out = upmix_bed_to_714(src, layout, BED_HEIGHT_GAIN);
            for i in 0..n {
                assert!(
                    (out[0][i] + c * out[8][i] - src[0][i]).abs() < 1e-12,
                    "FL fold-back {layout:?} at {i}"
                );
                assert!(
                    (out[1][i] + c * out[9][i] - src[1][i]).abs() < 1e-12,
                    "FR fold-back {layout:?} at {i}"
                );
                assert_eq!(out[2][i], src[2][i], "FC must be untouched");
                assert_eq!(out[3][i], src[3][i], "LFE must be untouched");
                if layout == BedLayout::Surround71 {
                    // Sides are present: heights are sends from the side layer.
                    assert_eq!(out[4][i], src[4][i], "BL must be untouched for 7.1");
                    assert_eq!(out[5][i], src[5][i], "BR must be untouched for 7.1");
                    assert!(
                        (out[6][i] + c * out[10][i] - src[6][i]).abs() < 1e-12,
                        "SL fold-back at {i}"
                    );
                    assert!(
                        (out[7][i] + c * out[11][i] - src[7][i]).abs() < 1e-12,
                        "SR fold-back at {i}"
                    );
                } else {
                    // 5.1 has no sides: heights are sends from the rear layer.
                    assert_eq!(out[6][i], 0.0);
                    assert_eq!(out[7][i], 0.0);
                    assert!(
                        (out[4][i] + c * out[10][i] - src[4][i]).abs() < 1e-12,
                        "BL fold-back at {i}"
                    );
                    assert!(
                        (out[5][i] + c * out[11][i] - src[5][i]).abs() < 1e-12,
                        "BR fold-back at {i}"
                    );
                }
            }
            // Measured worst case, recomputed for the record (assertions above are strict).
            let mut max_err = 0.0_f64;
            for i in 0..n {
                max_err = max_err
                    .max((out[0][i] + c * out[8][i] - src[0][i]).abs())
                    .max((out[1][i] + c * out[9][i] - src[1][i]).abs());
                if layout == BedLayout::Surround71 {
                    max_err = max_err
                        .max((out[6][i] + c * out[10][i] - src[6][i]).abs())
                        .max((out[7][i] + c * out[11][i] - src[7][i]).abs());
                } else {
                    max_err = max_err
                        .max((out[4][i] + c * out[10][i] - src[4][i]).abs())
                        .max((out[5][i] + c * out[11][i] - src[5][i]).abs());
                }
            }
            eprintln!("G5 {layout:?} layer fold-back: max|err| = {max_err:e}");
        }
    }

    #[test]
    fn exact_itu_is_chunk_size_invariant() {
        let sr = 48_000;
        let cfg = UpmixCfg {
            enable: true,
            mode: UpmixMode::ExactItu,
            lfe_extract: false,
            ..Default::default()
        };
        let n = 10_000;
        let left = lcg_noise(n, 0x0BAD_F00D_1234_5678);
        let right = lcg_noise(n, 0xFEED_FACE_8765_4321);

        let mut u1 = Upmixer::new(cfg.clone(), sr);
        let mut o1: Vec<Vec<f64>> = (0..u1.out_channels()).map(|_| Vec::new()).collect();
        u1.process_planar(&left, &right, &mut o1);
        u1.flush_planar(&mut o1);

        let mut u2 = Upmixer::new(cfg, sr);
        let mut o2: Vec<Vec<f64>> = (0..u2.out_channels()).map(|_| Vec::new()).collect();
        let mut pos = 0;
        let chunks = [1, 7, 63, 257, 1024, 19, 777];
        let mut ci = 0;
        while pos < n {
            let step = chunks[ci % chunks.len()].min(n - pos);
            u2.process_planar(&left[pos..pos + step], &right[pos..pos + step], &mut o2);
            pos += step;
            ci += 1;
        }
        u2.flush_planar(&mut o2);

        let mut max_diff = 0.0_f64;
        for ch in 0..o1.len() {
            assert_eq!(o1[ch].len(), o2[ch].len());
            for (&a, &b) in o1[ch].iter().zip(o2[ch].iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
        }
        assert!(
            max_diff < 1e-13,
            "exact-itu chunk invariance drift: {max_diff:e}"
        );
    }

    /// G4: the eight 3D beds of the immersive-3d tree must be pairwise
    /// decorrelated on diffuse input (|ICC| < 0.15), measured through the
    /// real chunked upmix pipeline rather than on the raw branches.
    #[test]
    fn g4_immersive_3d_beds_are_pairwise_decorrelated() {
        let sr = 48_000;
        let cfg = UpmixCfg {
            enable: true,
            mode: UpmixMode::Immersive3d,
            layout: UpmixLayout::Surround714,
            center_extract: 0.5,
            decorrelate: 1.0,
            lfe_extract: false,
            ..Default::default()
        };
        let mut up = Upmixer::new(cfg, sr);
        assert_eq!(up.out_channels(), 12);

        let n = 96_000;
        let left = lcg_noise(n, 0x5151_2222_3333_4444);
        let right = lcg_noise(n, 0x7676_AAAA_BBBB_CCCC);
        let mut out: Vec<Vec<f64>> = (0..up.out_channels()).map(|_| Vec::new()).collect();
        // Real chunked pipeline, not one giant block.
        let chunks = [256usize, 1, 997, 13, 1024];
        let mut pos = 0;
        let mut ci = 0;
        while pos < n {
            let step = chunks[ci % chunks.len()].min(n - pos);
            up.process_planar(&left[pos..pos + step], &right[pos..pos + step], &mut out);
            pos += step;
            ci += 1;
        }
        up.flush_planar(&mut out);

        let a = 24_000;
        let b = 90_000;
        // 7.1.4 emission order: FL FR FC LFE BL BR SL SR TFL TFR TBL TBR.
        let beds = [6usize, 7, 4, 5, 8, 9, 10, 11];
        let names = ["SL", "SR", "BL", "BR", "TFL", "TFR", "TBL", "TBR"];
        let total: f64 = beds.iter().map(|&ch| energy(&out[ch][a..b])).sum();
        assert!(total > 0.0);
        for (pos, &ch) in beds.iter().enumerate() {
            let frac = energy(&out[ch][a..b]) / total;
            assert!(
                frac > 1e-5,
                "bed {} carries {frac:e} of the ambient energy; ICC would be vacuous",
                names[pos]
            );
        }

        let mut max_icc = 0.0_f64;
        let mut worst = (0, 0);
        for i in 0..beds.len() {
            for j in (i + 1)..beds.len() {
                let xi = &out[beds[i]][a..b];
                let xj = &out[beds[j]][a..b];
                let dot: f64 = xi.iter().zip(xj.iter()).map(|(u, v)| u * v).sum();
                let icc = (dot / (energy(xi) * energy(xj)).sqrt().max(1e-30)).abs();
                if icc > max_icc {
                    max_icc = icc;
                    worst = (i, j);
                }
                assert!(
                    icc < 0.15,
                    "G4: 3D bed pair ({}, {}) |ICC| = {icc:.4} >= 0.15",
                    names[i],
                    names[j]
                );
            }
        }
        eprintln!(
            "G4 pairwise |ICC| max = {max_icc:.4} at ({}, {})",
            names[worst.0], names[worst.1]
        );
    }

    /// G4: every branch of the tree is unit magnitude — response flat within
    /// +-0.25 dB on a 1-ERB grid from 100 Hz to 16 kHz.
    #[test]
    fn g4_each_decorrelation_branch_is_flat_within_quarter_db_per_erb() {
        let sr = 48_000u32;
        let fs = sr as f64;
        let n = 48_000usize;
        let settle = 4_096usize;
        // 1-ERB grid: invert erb_rate(f) = 21.4 * log10(1 + 0.00437 f).
        let mut freqs = Vec::new();
        let e_hi = erb_rate(16_000.0);
        let mut e = erb_rate(100.0);
        while e <= e_hi {
            freqs.push((10f64.powf(e / 21.4) - 1.0) / 0.00437);
            e += 1.0;
        }
        assert!(freqs.len() >= 30, "ERB grid too coarse: {}", freqs.len());

        let mut max_db = 0.0_f64;
        for ch in 0..8 {
            let mut dec = AllPassDecorrelator::for_surround(ch, sr);
            for &f in &freqs {
                let w = 2.0 * PI * f / fs;
                let mut e_in = 0.0;
                let mut e_out = 0.0;
                for i in 0..n {
                    let x = (w * i as f64).sin();
                    let y = dec.tick(x);
                    if i >= settle {
                        e_in += x * x;
                        e_out += y * y;
                    }
                }
                let ratio = (e_out / e_in).sqrt();
                let db = 20.0 * ratio.log10();
                max_db = max_db.max(db.abs());
                assert!(
                    db.abs() < 0.25,
                    "branch {ch} at {f:.1} Hz deviates {db:+.3} dB from unity (limit 0.25)"
                );
            }
        }
        eprintln!("G4 branch magnitude flatness: max |dev| = {max_db:.4} dB over 1-ERB grid");
    }

    // -- 2.0 -> order-7 HOA direct upmix --------------------------------------

    fn hoa_lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5
    }

    /// HOA gate (i): per-bin sum of squared SH coefficients equals the exact
    /// input bin energy `|L|^2 + |R|^2` (here `|p_l + a_l|^2 + |p_r + a_r|^2`)
    /// to 1e-12 relative, across random and corner primary/ambient splits.
    #[test]
    fn hoa_bin_conserves_input_energy_per_bin() {
        let mut seed = 0x00D1_5EA5_E0C0_FFEE_u64;
        let mut max_err = 0.0_f64;
        let mut checked = 0usize;
        let mut check = |p_l: Complex, p_r: Complex, a_l: Complex, a_r: Complex, k: f64, t: f64| {
            let bin = hoa_encode_bin(p_l, p_r, a_l, a_r, k, t);
            let e_in = p_l.add(a_l).norm_sq() + p_r.add(a_r).norm_sq();
            let e_sh: f64 = bin.sh.iter().map(|v| v.norm_sq()).sum();
            max_err = max_err.max((e_sh - e_in).abs() / e_in.max(1e-30));
            checked += 1;
        };

        for i in 0..96 {
            let p_l = Complex::new(hoa_lcg(&mut seed) * 2.0, hoa_lcg(&mut seed) * 2.0);
            let p_r = Complex::new(hoa_lcg(&mut seed) * 2.0, hoa_lcg(&mut seed) * 2.0);
            let a_l = Complex::new(hoa_lcg(&mut seed) * 2.0, hoa_lcg(&mut seed) * 2.0);
            let a_r = Complex::new(hoa_lcg(&mut seed) * 2.0, hoa_lcg(&mut seed) * 2.0);
            let k = (i % 17) as f64 / 16.0;
            let t = (i % 23) as f64 / 22.0;
            check(p_l, p_r, a_l, a_r, k, t);
        }
        // Corners: hard L, hard R, mono in phase, silence, and an ambient-only bin.
        let amb = (Complex::new(0.3, -0.2), Complex::new(-0.1, 0.4));
        for &(l, r) in &[(1.0_f64, 0.0_f64), (0.0, 1.0), (0.5, 0.5), (0.0, 0.0)] {
            check(
                Complex::new(l, 0.0),
                Complex::new(r, 0.0),
                amb.0,
                amb.1,
                0.5,
                0.0,
            );
        }
        check(Complex::ZERO, Complex::ZERO, amb.0, amb.1, 0.0, 0.0);

        eprintln!("HOA (i) per-bin energy: {checked} bins, max rel err = {max_err:.3e}");
        assert!(
            max_err < 1e-12,
            "HOA per-bin energy error {max_err:.3e} (limit 1e-12)"
        );
    }

    /// Directional energy of an SH frame over the quadrature nodes with
    /// `sin(el) > min_sin_el` (pass `-2.0` for the whole sphere).
    fn hoa_field_energy(
        sh: &[Complex; HOA_CH],
        nodes: &[crate::hoa::SphereNode],
        min_sin_el: f64,
    ) -> f64 {
        let mut e = 0.0_f64;
        for nd in nodes {
            if nd.sin_el <= min_sin_el {
                continue;
            }
            let y = eval_sh_order7(nd.az_rad, nd.el_rad);
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for i in 0..HOA_CH {
                re += sh[i].re * y[i];
                im += sh[i].im * y[i];
            }
            e += nd.weight * (re * re + im * im);
        }
        e
    }

    /// HOA gate (ii): the encoded ambient is orthogonal to the full
    /// 64-channel primary direction vector (`|dot| < 1e-12`).
    #[test]
    fn hoa_ambient_is_orthogonal_to_the_primary_direction() {
        let mut max_dot = 0.0_f64;
        for i in 0..=32 {
            let pan = i as f64 / 32.0;
            let p_l = Complex::new(0.1 + 0.9 * pan, 0.0);
            let p_r = Complex::new(0.1 + 0.9 * (1.0 - pan), 0.0);
            let a_l = Complex::new(0.3 + 0.01 * i as f64, -0.2);
            let a_r = Complex::new(-0.15, 0.4 - 0.005 * i as f64);
            let bin = hoa_encode_bin(p_l, p_r, a_l, a_r, (i % 3) as f64 * 0.5, 0.0);
            let mut dot_re = 0.0_f64;
            let mut dot_im = 0.0_f64;
            for ch in 0..HOA_CH {
                dot_re += bin.ambient[ch].re * bin.dir_sh[ch];
                dot_im += bin.ambient[ch].im * bin.dir_sh[ch];
            }
            max_dot = max_dot.max(dot_re.hypot(dot_im));
        }
        eprintln!("HOA (ii) orthogonality: max |<ambient, dir>| = {max_dot:.3e}");
        assert!(
            max_dot < 1e-12,
            "HOA ambient/primary dot product {max_dot:.3e} (limit 1e-12)"
        );
    }

    /// HOA gate (iii): the *primary* SH vector's order-1 `W, Y, Z, X`
    /// coefficients match the encoded direction within 1e-12 relative. The
    /// total frame's order-1 deliberately also carries the full-band diffuse
    /// ambient, so this gate is against `primary`, not `sh`.
    #[test]
    fn hoa_order1_coefficients_match_the_encoded_direction() {
        let mut max_rel = 0.0_f64;
        for i in 0..=32 {
            let pan = i as f64 / 32.0;
            let p_l = Complex::new(0.1 + 0.9 * pan, 0.0);
            let p_r = Complex::new(0.1 + 0.9 * (1.0 - pan), 0.0);
            let a_l = Complex::new(0.2, -0.1);
            let a_r = Complex::new(-0.05, 0.3);
            let bin = hoa_encode_bin(p_l, p_r, a_l, a_r, 0.0, 0.0);
            let y = eval_sh_order7(bin.az_rad, bin.el_rad);
            let c = bin.primary[0]; // c * Y_00 with Y_00 == 1
            assert!(
                c.re > 0.0 && c.im.abs() < 1e-12,
                "unexpected primary phase {c:?}"
            );
            for ch in 0..4 {
                let got = bin.primary[ch].div(c);
                let want = y[ch] / y[0];
                assert!(
                    got.im.abs() < 1e-12,
                    "order-1 channel {ch} has imaginary ratio {:e}",
                    got.im.abs()
                );
                if want.abs() < 1e-12 {
                    // ACN 2 (Z) is exactly zero for a horizontal direction.
                    assert!(
                        got.re.abs() < 1e-12,
                        "order-1 channel {ch}: got {:e}, want 0",
                        got.re
                    );
                    continue;
                }
                let err = (got.re - want).abs() / want.abs();
                max_rel = max_rel.max(err);
                assert!(
                    err < 1e-12,
                    "order-1 channel {ch}: got {:.15}, want {:.15}",
                    got.re,
                    want
                );
            }
            assert!(bin.el_rad == 0.0);
            assert!(bin.primary[2].norm() <= 1e-12 * bin.primary[0].norm().max(1e-30));
            // The ambient is full-band, so the total frame legitimately has a
            // nonzero diffuse Z (the primary's Z is zero).
            assert!(bin.ambient[2].norm() > 0.0);
        }
        eprintln!("HOA (iii) primary order-1 direction match: max rel err = {max_rel:.3e}");
    }

    /// Per-seed measurements used by [`hoa_seeds_are_full_band_isotropic`].
    struct SeedStats {
        name: &'static str,
        e_tot: f64,
        upper_share: f64,
        overhead_share: f64,
        w_share: f64,
        z_share: f64,
        max_mag_err: f64,
        order_shares: [f64; 8],
        quadrature_rel_err: f64,
    }

    /// HOA full-band gate: each deterministic seed is an equal-magnitude
    /// (white) SH vector, i.e. exactly `(2l+1)/64` of the energy in every
    /// order and nonzero W/Z, and it covers both hemispheres including the
    /// overhead cap.
    ///
    /// The region gates run before the exact-isotropy gates on purpose: a seed
    /// that drops a hemisphere must fail as a *coverage* failure, not be
    /// masked by the equal-magnitude check that its construction also breaks.
    #[test]
    fn hoa_seeds_are_full_band_isotropic() {
        let seeds = hoa_seeds();
        let nodes = crate::hoa::sphere_quadrature_order7();
        let names = ["left", "right", "fallback"];
        let list = [&seeds.left, &seeds.right, &seeds.fallback];
        let mut stats = Vec::new();
        for (name, seed) in names.iter().zip(list.iter()) {
            let e_tot: f64 = seed.iter().map(|v| v * v).sum();
            let sh: [Complex; HOA_CH] = std::array::from_fn(|i| Complex::new(seed[i], 0.0));
            let e_full = hoa_field_energy(&sh, &nodes, -2.0);
            let e_up = hoa_field_energy(&sh, &nodes, 0.0);
            let e_oh = hoa_field_energy(&sh, &nodes, 60.0_f64.to_radians().sin());
            let mut order_shares = [0.0_f64; 8];
            for (l, share) in order_shares.iter_mut().enumerate() {
                let e_l: f64 = seed[l * l..(l + 1) * (l + 1)].iter().map(|v| v * v).sum();
                *share = e_l / e_tot;
            }
            let max_mag_err = seed
                .iter()
                .map(|v| (v.abs() - 1.0 / (HOA_CH as f64).sqrt()).abs())
                .fold(0.0_f64, f64::max);
            stats.push(SeedStats {
                name,
                e_tot,
                upper_share: e_up / e_tot,
                overhead_share: e_oh / e_tot,
                w_share: seed[0] * seed[0] / e_tot,
                z_share: seed[2] * seed[2] / e_tot,
                max_mag_err,
                order_shares,
                quadrature_rel_err: (e_full - e_tot).abs() / e_tot,
            });
        }

        // 1. Region coverage: both hemispheres and the overhead cap.
        let min_upper = stats
            .iter()
            .map(|s| s.upper_share)
            .fold(f64::INFINITY, f64::min);
        let min_overhead = stats
            .iter()
            .map(|s| s.overhead_share)
            .fold(f64::INFINITY, f64::min);
        let mean_overhead: f64 =
            stats.iter().map(|s| s.overhead_share).sum::<f64>() / stats.len() as f64;
        for s in &stats {
            eprintln!(
                "HOA seed {}: upper share {:.4}, overhead share {:.4}",
                s.name, s.upper_share, s.overhead_share
            );
        }
        assert!(
            min_upper > 0.25,
            "seed upper-hemisphere share {min_upper:.3} (a down-biased seed must fail here)"
        );
        // A single realization of a statistically isotropic field is spatially
        // speckled: its cap energy is a random variable, not the cap's solid
        // angle. So the per-seed cap gate is "nonzero" and the ensemble mean is
        // gated against the cap fraction (6.7% of the sphere).
        assert!(
            min_overhead > 1e-4,
            "seed overhead-cap share {min_overhead:.6}"
        );
        assert!(
            mean_overhead > 0.02,
            "mean seed overhead-cap share {mean_overhead:.4}"
        );

        // 2. Exact SH-space isotropy (the white-vector contract).
        for s in &stats {
            eprintln!(
                "HOA seed {}: norm {:.15}, W share {:.6}, Z share {:.6}, per-order {:?}",
                s.name, s.e_tot, s.w_share, s.z_share, s.order_shares
            );
            assert!(
                (s.e_tot - 1.0).abs() < 1e-12,
                "{} seed norm {}",
                s.name,
                s.e_tot
            );
            assert!(
                (s.w_share - 1.0 / 64.0).abs() < 1e-12,
                "{} W share {:.6} (expected 1/64)",
                s.name,
                s.w_share
            );
            assert!(
                s.z_share >= 0.2 / 64.0,
                "{} Z share {:.6}",
                s.name,
                s.z_share
            );
            assert!(
                s.max_mag_err < 1e-15,
                "{} channel magnitude is off 1/sqrt(64) by {:.3e}",
                s.name,
                s.max_mag_err
            );
            for (l, share) in s.order_shares.iter().enumerate() {
                let want = (2 * l + 1) as f64 / 64.0;
                assert!(
                    (share - want).abs() < 1e-12,
                    "{} order {l} share {share:.6} (expected {want:.6})",
                    s.name
                );
            }
            assert!(
                s.quadrature_rel_err < 1e-12,
                "{} quadrature rel err {:.3e}",
                s.name,
                s.quadrature_rel_err
            );
        }
    }

    /// HOA full-band gate: the encoded ambient carries nonzero energy in every
    /// SH order, a sane diffuse W share, and energy in both hemispheres and the
    /// overhead cap, across a pan/direction sweep.
    #[test]
    fn hoa_ambient_is_full_band_over_the_sphere() {
        let nodes = crate::hoa::sphere_quadrature_order7();
        let mut min_w_share = f64::INFINITY;
        let mut min_order_share = f64::INFINITY;
        let mut min_upper_share = f64::INFINITY;
        let mut min_overhead_share = f64::INFINITY;
        for i in 0..=32 {
            let pan = i as f64 / 32.0;
            let p_l = Complex::new(0.1 + 0.9 * pan, 0.0);
            let p_r = Complex::new(0.1 + 0.9 * (1.0 - pan), 0.0);
            // Near-in-phase residuals of unequal magnitude: an exactly
            // anti-phase pair can null W for any fixed pair of seeds.
            let a_l = Complex::new(0.6 + 0.004 * i as f64, -0.1);
            let a_r = Complex::new(0.15, 0.03);
            let bin = hoa_encode_bin(p_l, p_r, a_l, a_r, (i % 3) as f64 * 0.5, 0.0);
            let e_tot: f64 = bin.ambient.iter().map(|v| v.norm_sq()).sum();
            assert!(e_tot > 0.0);
            min_w_share = min_w_share.min(bin.ambient[0].norm_sq() / e_tot);
            for l in 0..=7 {
                let e_l: f64 = bin.ambient[l * l..(l + 1) * (l + 1)]
                    .iter()
                    .map(|v| v.norm_sq())
                    .sum();
                min_order_share = min_order_share.min(e_l / e_tot);
            }
            let e_full = hoa_field_energy(&bin.ambient, &nodes, -2.0);
            assert!(
                (e_full - e_tot).abs() < 1e-12 * e_tot,
                "ambient quadrature {e_full:.15} vs Parseval {e_tot:.15}"
            );
            let e_up = hoa_field_energy(&bin.ambient, &nodes, 0.0);
            let e_oh = hoa_field_energy(&bin.ambient, &nodes, 60.0_f64.to_radians().sin());
            min_upper_share = min_upper_share.min(e_up / e_tot);
            min_overhead_share = min_overhead_share.min(e_oh / e_tot);
        }
        eprintln!(
            "HOA ambient full-band: min W share {min_w_share:.5} (1/64 = 0.015625), min order share {min_order_share:.5}, min upper {min_upper_share:.3}, min overhead {min_overhead_share:.4}"
        );
        assert!(
            min_w_share >= 0.2 / 64.0,
            "ambient W share {min_w_share:.6} (limit 0.2/64)"
        );
        assert!(
            min_upper_share > 0.25,
            "ambient upper-hemisphere share {min_upper_share:.3}"
        );
        assert!(
            min_order_share >= 0.005,
            "an SH order carries only {min_order_share:.6} of the ambient"
        );
        // Same speckle argument as the seed gate: nonzero coverage, not a
        // fixed cap fraction, for a single realization of a diffuse field.
        assert!(
            min_overhead_share > 1e-4,
            "ambient overhead-cap share {min_overhead_share:.6}"
        );
    }

    /// Continuous azimuth: sweeping the primary pan ratio moves the encoded
    /// azimuth smoothly from -30 to +30 degrees, with no `k % 64` stepping.
    #[test]
    fn hoa_azimuth_is_continuous_in_the_primary_pan_ratio() {
        let mut prev = 0.0_f64;
        let mut max_step = 0.0_f64;
        let steps = 1_000;
        for i in 0..=steps {
            let pan = i as f64 / steps as f64; // 0 = hard R, 1 = hard L
            let bin = hoa_encode_bin(
                Complex::new(pan, 0.0),
                Complex::new(1.0 - pan, 0.0),
                Complex::ZERO,
                Complex::ZERO,
                0.0,
                0.0,
            );
            if i > 0 {
                max_step = max_step.max((bin.az_rad - prev).abs());
            }
            prev = bin.az_rad;
        }
        let hard_r = hoa_encode_bin(
            Complex::new(0.0, 0.0),
            Complex::new(1.0, 0.0),
            Complex::ZERO,
            Complex::ZERO,
            0.0,
            0.0,
        );
        let hard_l = hoa_encode_bin(
            Complex::new(1.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::ZERO,
            Complex::ZERO,
            0.0,
            0.0,
        );
        let step_deg = max_step.to_degrees();
        eprintln!(
            "HOA azimuth: R {:.3} deg, L {:.3} deg, max step {step_deg:.5} deg over {steps} pans",
            hard_r.az_rad.to_degrees(),
            hard_l.az_rad.to_degrees()
        );
        assert!((hard_r.az_rad.to_degrees() + 30.0).abs() < 1e-12);
        assert!((hard_l.az_rad.to_degrees() - 30.0).abs() < 1e-12);
        assert!(
            step_deg < 0.1,
            "azimuth jumps {step_deg:.3} deg per pan step"
        );
    }

    /// STN transient ratio: `rho_t == 1` moves the whole ambient share into the
    /// primary (no spread) while conserving the bin energy.
    #[test]
    fn hoa_transient_ratio_moves_ambient_energy_into_the_primary() {
        let p_l = Complex::new(0.7, 0.1);
        let p_r = Complex::new(0.2, -0.3);
        let a_l = Complex::new(0.4, 0.2);
        let a_r = Complex::new(-0.1, 0.5);
        let dry = hoa_encode_bin(p_l, p_r, a_l, a_r, 0.0, 0.0);
        let trans = hoa_encode_bin(p_l, p_r, a_l, a_r, 0.0, 1.0);
        let e_in = p_l.add(a_l).norm_sq() + p_r.add(a_r).norm_sq();
        let e_dry: f64 = dry.sh.iter().map(|v| v.norm_sq()).sum();
        let e_trans: f64 = trans.sh.iter().map(|v| v.norm_sq()).sum();
        let a_dry: f64 = dry.ambient.iter().map(|v| v.norm_sq()).sum();
        let a_trans: f64 = trans.ambient.iter().map(|v| v.norm_sq()).sum();
        eprintln!(
            "HOA rho_t: ambient {:.3e} -> {:.3e}, total {:.6} -> {:.6} (input {:.6})",
            a_dry, a_trans, e_dry, e_trans, e_in
        );
        assert!(a_dry > 1e-6, "dry ambient is empty");
        assert!(a_trans == 0.0, "rho_t=1 left ambient energy {a_trans:.3e}");
        assert!((e_trans - e_in).abs() / e_in < 1e-12);
    }

    /// HOA gate (iv): an `L == R` harmonic produces no ambient spread: the
    /// output frame projects onto the centre direction to below -40 dB.
    #[test]
    fn hoa_centered_harmonic_has_no_ambient_spread() {
        let sr = 48_000u32;
        let n = 48_000usize;
        let tone: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 1_000.0 * i as f64 / sr as f64).sin())
            .collect();
        let mut up = HoaUpmixer::new(HoaUpmixCfg::default(), sr);
        let mut out: Vec<Vec<f64>> = (0..HOA_CH).map(|_| Vec::new()).collect();
        up.process_planar(&tone, &tone, &mut out);
        up.flush_planar(&mut out);

        let y = eval_sh_order7(0.0, 0.0);
        let y2: f64 = y.iter().map(|v| v * v).sum();
        let a = up.latency_samples() + 8_192;
        let b = (a + 16_384).min(out[0].len());
        let mut e_tot = 0.0_f64;
        let mut e_amb = 0.0_f64;
        for (off, _) in out[0][a..b].iter().enumerate() {
            let t = a + off;
            let mut tot = 0.0_f64;
            let mut dot = 0.0_f64;
            for ch in 0..HOA_CH {
                let v = out[ch][t];
                tot += v * v;
                dot += v * y[ch];
            }
            e_tot += tot;
            e_amb += (tot - dot * dot / y2).max(0.0);
        }
        let spread_db = 10.0 * (e_amb.max(1e-300) / e_tot.max(1e-300)).log10();
        eprintln!(
            "HOA (iv) L==R harmonic: ambient spread {spread_db:.1} dB (limit -40), ambient energy {e_amb:.3e}"
        );
        assert!(
            spread_db < -40.0,
            "centred harmonic ambient spread {spread_db:.1} dB (limit -40)"
        );
    }

    /// HOA gate (iv, transient half): a front delta shows no pre-ring and no
    /// ambient spread.
    #[test]
    fn hoa_front_delta_has_no_prering_or_spread() {
        let sr = 48_000u32;
        let n = 24_000usize;
        let mut left = vec![0.0_f64; n];
        let mut right = vec![0.0_f64; n];
        left[12_000] = 1.0;
        right[12_000] = 1.0;
        let mut up = HoaUpmixer::new(HoaUpmixCfg::default(), sr);
        let mut out: Vec<Vec<f64>> = (0..HOA_CH).map(|_| Vec::new()).collect();
        up.process_planar(&left, &right, &mut out);
        up.flush_planar(&mut out);

        let lat = up.latency_samples();
        let arrival = 12_000 + lat;
        let mut peak = 0.0_f64;
        let mut pre = 0.0_f64;
        for ch in &out {
            for (t, &v) in ch.iter().enumerate() {
                peak = peak.max(v.abs());
                if t < arrival {
                    pre = pre.max(v.abs());
                }
            }
        }
        let y = eval_sh_order7(0.0, 0.0);
        let y2: f64 = y.iter().map(|v| v * v).sum();
        let b = (arrival + 4_096).min(out[0].len());
        let mut e_tot = 0.0_f64;
        let mut e_amb = 0.0_f64;
        for (off, _) in out[0][arrival..b].iter().enumerate() {
            let t = arrival + off;
            let mut tot = 0.0_f64;
            let mut dot = 0.0_f64;
            for ch in 0..HOA_CH {
                let v = out[ch][t];
                tot += v * v;
                dot += v * y[ch];
            }
            e_tot += tot;
            e_amb += (tot - dot * dot / y2).max(0.0);
        }
        let pre_db = 20.0 * (pre.max(1e-300) / peak.max(1e-300)).log10();
        let spread_db = 10.0 * (e_amb.max(1e-300) / e_tot.max(1e-300)).log10();
        eprintln!(
            "HOA front delta: peak {:.3} dB, pre {pre_db:.1} dB, spread {spread_db:.1} dB",
            20.0 * peak.log10()
        );
        assert!(pre_db < -60.0, "HOA pre-arrival {pre_db:.1} dB (limit -60)");
        assert!(
            spread_db < -40.0,
            "HOA delta ambient spread {spread_db:.1} dB (limit -40)"
        );
    }

    /// Render a stereo pair through the HOA upmixer and return the W (ACN 0)
    /// and Y (ACN 1) channel energies in a steady-state window.
    fn hoa_wy_energies(left: &[f64], right: &[f64], assist: bool) -> (f64, f64) {
        let cfg = HoaUpmixCfg {
            center_extract: 0.8,
            stn_assist: assist,
        };
        let mut up = HoaUpmixer::new(cfg, 48_000);
        let mut out: Vec<Vec<f64>> = (0..HOA_CH).map(|_| Vec::new()).collect();
        up.process_planar(left, right, &mut out);
        up.flush_planar(&mut out);
        let a = 12_000 + up.latency_samples();
        let b = (a + 16_384).min(out[0].len());
        (energy(&out[0][a..b]), energy(&out[1][a..b]))
    }

    /// BUG 1 (HOA path): DropVox must not centre a hard-panned harmonic. The
    /// STN sines lock is gated by PAE centerness, so a hard-left 1 kHz tone
    /// keeps its order-1 `Y/W` pan with the assist on. (The previous -40 dB
    /// assertion encoded the bug: rho_s bypassed centerness and collapsed the
    /// tone to mono.)
    #[test]
    fn hoa_dropvox_does_not_center_a_hard_left_harmonic() {
        let n = 48_000usize;
        let left: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 1_000.0 * i as f64 / 48_000.0).sin())
            .collect();
        let right = vec![0.0_f64; n];
        let (w_off, y_off) = hoa_wy_energies(&left, &right, false);
        let (w_on, y_on) = hoa_wy_energies(&left, &right, true);
        let off_db = 10.0 * (y_off.max(1e-300) / w_off.max(1e-300)).log10();
        let on_db = 10.0 * (y_on.max(1e-300) / w_on.max(1e-300)).log10();
        eprintln!("HOA DropVox hard-left: Y/W off {off_db:.2} dB, on {on_db:.2} dB");
        // A hard-left primary sits at az = +30 deg, so Y/W = sqrt(3)*sin(30)
        // in amplitude -> -1.25 dB; the assist must not move it.
        assert!(
            off_db > -3.0,
            "unassisted hard-left harmonic should keep its Y pan ({off_db:.2} dB)"
        );
        assert!(
            on_db > -6.0,
            "DropVox centred a hard-left harmonic to Y/W {on_db:.2} dB"
        );
        assert!(
            (on_db - off_db).abs() < 0.5,
            "DropVox moved the hard-left pan by {:.2} dB (off {off_db:.2}, on {on_db:.2})",
            on_db - off_db
        );
    }

    /// BUG 1 (HOA path): a genuinely centred harmonic is still locked to
    /// centre by the STN sines mask (centerness == 1 there, so the gate does
    /// not weaken DropVox).
    #[test]
    fn hoa_dropvox_locks_a_centered_harmonic() {
        let n = 48_000usize;
        let mono: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 1_000.0 * i as f64 / 48_000.0).sin())
            .collect();
        let (w_on, y_on) = hoa_wy_energies(&mono, &mono, true);
        let on_db = 10.0 * (y_on.max(1e-300) / w_on.max(1e-300)).log10();
        eprintln!("HOA DropVox centred: Y/W on {on_db:.2} dB");
        assert!(
            on_db < -40.0,
            "DropVox lock left the centred harmonic at Y/W {on_db:.2} dB (limit -40)"
        );
    }

    /// BUG 1 (HOA path): DropVox still pulls a *near*-centred harmonic to
    /// centre. A strictly L==R source sits at az=0 by symmetry, so kappa is
    /// not observable there; a 1.0/0.8 coherent pan starts at 3.33 deg and
    /// `center_extract = 0.8` alone takes it to -33.1 dB, so the sines lock
    /// (centerness 0.976) must add the remaining ~19 dB.
    #[test]
    fn hoa_dropvox_pulls_a_near_centered_harmonic_to_center() {
        let n = 48_000usize;
        let left: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 1_000.0 * i as f64 / 48_000.0).sin())
            .collect();
        let right: Vec<f64> = left.iter().map(|v| 0.8 * v).collect();
        let (w_off, y_off) = hoa_wy_energies(&left, &right, false);
        let (w_on, y_on) = hoa_wy_energies(&left, &right, true);
        let off_db = 10.0 * (y_off.max(1e-300) / w_off.max(1e-300)).log10();
        let on_db = 10.0 * (y_on.max(1e-300) / w_on.max(1e-300)).log10();
        eprintln!("HOA DropVox near-centred 1.0/0.8: Y/W off {off_db:.2} dB, on {on_db:.2} dB");
        assert!(
            off_db > -40.0,
            "center_extract alone should leave a visible Y pan ({off_db:.2} dB)"
        );
        assert!(
            on_db < -45.0,
            "DropVox did not pull the near-centred harmonic to centre (Y/W {on_db:.2} dB)"
        );
    }

    /// BUG 1 diagnostic: a 70/30 coherent amplitude pan has eigenvector
    /// centerness `2ab = 0.724` by construction (a = 0.7/|pan|, b = 0.3/|pan|),
    /// so the centre lock moves the azimuth to `30 deg * 0.4 * (1 - kappa)`.
    /// Printed, loosely gated: the number is the contract, not the tolerance.
    #[test]
    fn hoa_seventy_thirty_pan_diagnostic() {
        let xl = Complex::new(0.7, 0.0);
        let xr = Complex::new(0.3, 0.0);
        let r11 = xl.norm_sq();
        let r22 = xr.norm_sq();
        let r12 = xl.mul(xr.conj());
        let pae = pae_decompose_bin_exact(xl, xr, r11, r22, r12);
        let kappa = 0.8 * pae.centerness; // no STN bin context in this diagnostic
        let bin = hoa_encode_bin(pae.p_l, pae.p_r, pae.a_l, pae.a_r, kappa, 0.0);
        let az_deg = bin.az_rad.to_degrees();
        eprintln!(
            "HOA 70/30 pan: centerness {:.6} (2ab = 0.724138), kappa {kappa:.6}, az {az_deg:.3} deg",
            pae.centerness
        );
        assert!(
            (pae.centerness - 0.724_138).abs() < 0.01,
            "70/30 centerness {:.6}",
            pae.centerness
        );
        assert!((4.0..=6.5).contains(&az_deg), "70/30 az {az_deg:.3} deg");
    }

    /// The production decoder on the renderer's bin grid (built once; the
    /// Snowman MagLS build is deterministic).
    fn hoa_test_decoder(sample_rate: u32) -> MagLsDecoder {
        assert_eq!(sample_rate, 48_000, "test decoder is pinned at 48 kHz");
        static DECODER: std::sync::OnceLock<MagLsDecoder> = std::sync::OnceLock::new();
        DECODER
            .get_or_init(|| {
                MagLsDecoder::build(
                    &HoaBinauralRenderer::bin_frequencies(sample_rate),
                    crate::scattering::SnowmanGeom::default(),
                    2.0,
                    343.0,
                    true,
                    0.35,
                )
            })
            .clone()
    }

    /// Binaural gate (a), unit level: at the identity pose the folded weights
    /// reproduce the base MagLS decoder bit-exactly, and a hard-left encoded bin
    /// decodes exactly as the decoder applied directly to the encoded direction
    /// (az = +30 deg).
    #[test]
    fn hoa_binaural_identity_pose_matches_the_direct_bin_decode() {
        let sr = 48_000u32;
        let decoder = hoa_test_decoder(sr);
        let renderer = HoaBinauralRenderer::new(HoaUpmixCfg::default(), sr, decoder.clone());
        let weights = renderer.up.binaural.as_ref().unwrap();
        let mut max_fold = 0.0_f64;
        for k in 0..decoder.dec_l.len() {
            for c in 0..HOA_CH {
                max_fold = max_fold.max((weights.dec_l[k][c].re - decoder.dec_l[k][c].re).abs());
                max_fold = max_fold.max((weights.dec_l[k][c].im - decoder.dec_l[k][c].im).abs());
                max_fold = max_fold.max((weights.dec_r[k][c].re - decoder.dec_r[k][c].re).abs());
                max_fold = max_fold.max((weights.dec_r[k][c].im - decoder.dec_r[k][c].im).abs());
            }
        }
        // 1 kHz lands in bin 43; the exact bin is irrelevant for the identity.
        let k = (1_000.0 * 2_048.0 / sr as f64).round() as usize;
        let c = Complex::from_polar(0.7, 0.31);
        let bin = hoa_encode_bin(c, Complex::ZERO, Complex::ZERO, Complex::ZERO, 0.0, 0.0);
        let amb = bin.ambient.iter().map(|v| v.norm()).fold(0.0_f64, f64::max);
        let (hl, hr) = weights.decode_bin(k, &bin.sh);
        let (ref_l, ref_r) = decoder.decode_direction(30.0, 0.0);
        let g = bin.primary[0];
        let want_l = g.mul(ref_l[k]);
        let want_r = g.mul(ref_r[k]);
        let scale = want_l.norm().max(want_r.norm()).max(1e-300);
        let err = ((hl.re - want_l.re).abs()
            + (hl.im - want_l.im).abs()
            + (hr.re - want_r.re).abs()
            + (hr.im - want_r.im).abs())
            / scale;
        eprintln!(
            "HOA binaural identity: fold err {max_fold:.3e}, direct-bin rel err {err:.3e}, ambient {amb:.3e}"
        );
        assert_eq!(
            max_fold, 0.0,
            "identity pose must reproduce the base weights bit-exactly"
        );
        assert_eq!(amb, 0.0, "a pure-primary bin must carry no ambient");
        assert!(
            err < 1e-12,
            "binaural bin decode differs from the direct decoder by {err:.3e}"
        );
    }

    /// Binaural gate (a), end to end: a hard-left 1 kHz stream decodes with the
    /// decoder's own L/R energy ratio at az = +30 deg (the ratio is immune to
    /// tone amplitude and window scaling; an L-to-both-ears or wrong-direction
    /// decode cannot match it).
    #[test]
    fn hoa_binaural_stream_applies_the_decoder() {
        let sr = 48_000u32;
        let decoder = hoa_test_decoder(sr);
        let mut r = HoaBinauralRenderer::new(HoaUpmixCfg::default(), sr, decoder.clone());
        let n = 48_000usize;
        let left: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 1_000.0 * i as f64 / sr as f64).sin())
            .collect();
        let right = vec![0.0_f64; n];
        let mut out: Vec<Vec<f64>> = (0..2).map(|_| Vec::new()).collect();
        r.process_planar(&left, &right, &mut out);
        r.flush_planar(&mut out);
        let a = r.latency_samples() + 6_000;
        let b = (a + 20_000).min(out[0].len());
        let e_l = energy(&out[0][a..b]);
        let e_r = energy(&out[1][a..b]);
        let got_db = 10.0 * (e_l.max(1e-300) / e_r.max(1e-300)).log10();
        let k = (1_000.0 * 2_048.0 / sr as f64).round() as usize;
        let (hl, hr) = decoder.decode_direction(30.0, 0.0);
        let want_db = 20.0 * (hl[k].norm().max(1e-300) / hr[k].norm().max(1e-300)).log10();
        eprintln!(
            "HOA binaural stream: L/R {got_db:.3} dB at 1 kHz, decoder predicts {want_db:.3} dB"
        );
        assert!(
            (got_db - want_db).abs() < 0.5,
            "stream L/R {got_db:.2} dB vs direct decode {want_db:.2} dB"
        );
    }

    /// Binaural gate (b): a frontal plane wave with yaw 30 deg decodes exactly
    /// as the base decoder at az = +30 deg, so the pose rotation is observable.
    #[test]
    fn hoa_binaural_pose_rotates_the_frontal_wave() {
        let sr = 48_000u32;
        let decoder = hoa_test_decoder(sr);
        let mut r = HoaBinauralRenderer::new(HoaUpmixCfg::default(), sr, decoder.clone());
        let yaw = 30.0_f64.to_radians();
        let y0 = eval_sh_order7(0.0, 0.0);
        let mut rotated = y0;
        HoARotation::from_yaw_pitch_roll(yaw, 0.0, 0.0).apply_in_place(&mut rotated);
        let want30 = eval_sh_order7(yaw, 0.0);
        let want_m30 = eval_sh_order7(-yaw, 0.0);
        let diff = |a: &[f64; HOA_CH], b: &[f64; HOA_CH]| {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max)
        };
        let err30 = diff(&rotated, &want30);
        let err_m30 = diff(&rotated, &want_m30);
        assert!(
            err30 < 1e-12 && err_m30 > 1e-3,
            "rotation sign convention changed: +30 err {err30:.3e}, -30 err {err_m30:.3e}"
        );

        r.set_pose(yaw, 0.0, 0.0);
        let k = (1_000.0 * 2_048.0 / sr as f64).round() as usize;
        let sh: [Complex; HOA_CH] = std::array::from_fn(|i| Complex::new(y0[i], 0.0));
        let (hl, hr) = r.up.binaural.as_ref().unwrap().decode_bin(k, &sh);
        let (ref_l, ref_r) = decoder.decode_direction(30.0, 0.0);
        let scale = ref_l[k].norm().max(ref_r[k].norm()).max(1e-300);
        let err = ((hl.re - ref_l[k].re).abs()
            + (hl.im - ref_l[k].im).abs()
            + (hr.re - ref_r[k].re).abs()
            + (hr.im - ref_r[k].im).abs())
            / scale;
        let (front_l, _) = decoder.decode_direction(0.0, 0.0);
        let separation = hl.sub(front_l[k]).norm() / hl.norm().max(1e-300);
        eprintln!(
            "HOA binaural pose: plane-wave err {err30:.3e}, decode err {err:.3e}, separation from front {separation:.3}"
        );
        assert!(
            err < 1e-12,
            "pose-folded decode differs from the az=30 decode by {err:.3e}"
        );
        assert!(
            separation > 0.05,
            "yaw 30 deg is not observable (separation {separation:.3})"
        );

        // Returning to the identity pose must restore the base weights to fp
        // rounding: `from_yaw_pitch_roll(0,0,0)` re-derives the block factors
        // through cos/sin and the Wigner-d recursion (the initial identity fold
        // is bit-exact and is asserted in the identity-pose test).
        r.set_pose(0.0, 0.0, 0.0);
        let w = r.up.binaural.as_ref().unwrap();
        let mut max_id = 0.0_f64;
        for c in 0..HOA_CH {
            max_id = max_id.max((w.dec_l[k][c].re - decoder.dec_l[k][c].re).abs());
            max_id = max_id.max((w.dec_l[k][c].im - decoder.dec_l[k][c].im).abs());
            max_id = max_id.max((w.dec_r[k][c].re - decoder.dec_r[k][c].re).abs());
            max_id = max_id.max((w.dec_r[k][c].im - decoder.dec_r[k][c].im).abs());
        }
        assert!(
            max_id < 1e-15,
            "identity pose must restore the base weights (err {max_id:.3e})"
        );
    }

    /// Binaural gate (c): the latency is exactly the STFT OLA (`n_fft - hop` =
    /// 1,536), the MagLS decoder's baked bulk delay (128 on the hoa7 grid) and
    /// the STN decomposer delay when the assist is on (13,310 at 48 kHz with
    /// the current median lengths, so 14,974 total), 512-sample hops, and
    /// bit-identical output for arbitrary input chunk sizes.
    #[test]
    fn hoa_binaural_latency_and_chunk_alignment() {
        let sr = 48_000u32;
        assert_eq!(HoaBinauralRenderer::n_fft(sr), 2_048);
        assert_eq!(HoaBinauralRenderer::hop(sr), 512);
        assert_eq!(HoaBinauralRenderer::bin_frequencies(sr).len(), 1_025);
        let decoder = hoa_test_decoder(sr);
        let mut whole = HoaBinauralRenderer::new(HoaUpmixCfg::default(), sr, decoder.clone());
        let stn_lat = StnDecomposer::new(sr).latency_samples();
        let decoder_lat = decoder.latency_samples();
        assert_eq!(decoder_lat, 128, "hoa7 decoder bulk delay");
        assert_eq!(
            whole.latency_samples(),
            2_048 - 512 + decoder_lat + stn_lat,
            "renderer latency must be the STFT OLA plus the decoder bulk delay plus the STN delay"
        );
        assert_eq!(whole.out_channels(), 2);
        let n = 12_345usize;
        let left = lcg_noise(n, 0x51);
        let right = lcg_noise(n, 0x52);
        let mut a: Vec<Vec<f64>> = (0..2).map(|_| Vec::new()).collect();
        whole.process_planar(&left, &right, &mut a);
        whole.flush_planar(&mut a);

        let mut chunked = HoaBinauralRenderer::new(HoaUpmixCfg::default(), sr, decoder);
        let mut b: Vec<Vec<f64>> = (0..2).map(|_| Vec::new()).collect();
        let sizes = [1usize, 7, 64, 511, 129, 2_048, 3];
        let mut idx = 0usize;
        let mut si = 0usize;
        while idx < n {
            let take = sizes[si % sizes.len()].min(n - idx);
            chunked.process_planar(&left[idx..idx + take], &right[idx..idx + take], &mut b);
            idx += take;
            si += 1;
        }
        chunked.flush_planar(&mut b);
        let want_len = n + whole.latency_samples();
        assert_eq!(a[0].len(), want_len);
        assert_eq!(a[1].len(), want_len);
        let mut max_diff = 0.0_f64;
        for ch in 0..2 {
            for (x, y) in a[ch].iter().zip(b[ch].iter()) {
                max_diff = max_diff.max((x - y).abs());
            }
        }
        eprintln!(
            "HOA binaural latency: {} samples (STFT 1536 + decoder {decoder_lat} + STN {stn_lat}), output len {}, chunked max diff {max_diff:.3e}",
            whole.latency_samples(),
            a[0].len()
        );
        assert!(
            max_diff < 1e-12,
            "chunked render differs from the whole render by {max_diff:.3e}"
        );
    }

    /// Binaural gate (c), measured rather than arithmetic: with the STN assist
    /// off, the reported latency must equal where an impulse actually arrives.
    /// The shipped MagLS decoder bakes a 128-sample bulk delay into the hoa7
    /// table; a renderer that omits it reports 1,536 while the impulse lands
    /// near 1,664 and `flush_planar` stops 128 samples early. The linear-phase
    /// delay puts the energy peak a few samples before the nominal value, so
    /// the windows allow the documented zero-phase lead but nothing near a
    /// whole 128-sample shift.
    #[test]
    fn hoa_binaural_reported_latency_matches_the_measured_impulse_onset() {
        let sr = 48_000u32;
        let decoder = hoa_test_decoder(sr);
        let cfg = HoaUpmixCfg {
            stn_assist: false,
            ..HoaUpmixCfg::default()
        };
        let mut r = HoaBinauralRenderer::new(cfg, sr, decoder);
        let n = 8_000usize;
        let mut left = vec![0.0_f64; n];
        let mut right = vec![0.0_f64; n];
        left[0] = 1.0;
        right[0] = 1.0;
        let mut out: Vec<Vec<f64>> = (0..2).map(|_| Vec::new()).collect();
        r.process_planar(&left, &right, &mut out);
        r.flush_planar(&mut out);

        let latency = r.latency_samples();
        assert_eq!(out[0].len(), n + latency, "flush must emit fed + latency");
        assert_eq!(out[1].len(), n + latency);

        // Energy envelope over both ears, so an interaural delay cannot split
        // the onset between channels.
        let envelope: Vec<f64> = out[0]
            .iter()
            .zip(&out[1])
            .map(|(l, r)| l * l + r * r)
            .collect();
        let peak = envelope.iter().copied().fold(0.0_f64, f64::max);
        assert!(peak > 0.0, "the impulse rendered to silence");
        let peak_index = envelope.iter().position(|e| *e == peak).expect("peak");
        let onset = envelope
            .iter()
            .position(|e| *e >= 0.1 * peak)
            .expect("10% energy onset");
        let lead = latency as isize - onset as isize;
        eprintln!(
            "HOA binaural measured onset (stn off): reported latency {latency}, 10% energy \
             onset {onset}, peak {peak_index} (onset lead {lead} samples), output {} samples",
            out[0].len()
        );
        assert!(
            peak_index.abs_diff(latency) <= 32,
            "impulse peak at {peak_index} does not match the reported latency {latency}: \
             the renderer is reporting a latency it does not have"
        );
        assert!(
            onset.abs_diff(latency) <= 64,
            "10% energy onset at {onset} does not match the reported latency {latency}: \
             the renderer is reporting a latency it does not have"
        );
    }

    /// Binaural gate (d): per hop, the encoded SH energy equals the input stereo
    /// bin energy (Parseval through the renderer path), the decoded binaural
    /// energy is finite, and its gain over the SH energy is stable across hops
    /// for a stationary diffuse input.
    #[test]
    fn hoa_binaural_hop_energy_is_conserved() {
        let sr = 48_000u32;
        let decoder = hoa_test_decoder(sr);
        let mut r = HoaBinauralRenderer::new(HoaUpmixCfg::default(), sr, decoder);
        let n = 24_000usize;
        let left = lcg_noise(n, 0x61);
        let right = lcg_noise(n, 0x62);
        let mut out: Vec<Vec<f64>> = (0..2).map(|_| Vec::new()).collect();
        let hop = HoaBinauralRenderer::hop(sr);
        let mut max_rel = 0.0_f64;
        let mut min_gain = f64::INFINITY;
        let mut max_gain = 0.0_f64;
        let mut hops = 0usize;
        let mut signal_hops = 0usize;
        let mut gains: Vec<f64> = Vec::new();
        let mut idx = 0usize;
        while idx + hop <= n {
            r.process_planar(&left[idx..idx + hop], &right[idx..idx + hop], &mut out);
            idx += hop;
            hops += 1;
            let (e_in, e_sh, e_dec) = r.last_hop_energy().expect("hop just processed");
            // With the STN assist the analysis input is delayed by
            // `StnDecomposer::latency_samples()` (13,310 at 48 kHz: the 14,974
            // renderer latency minus the 1,536 STFT OLA and the 128-sample
            // decoder bulk delay), so the leading hops carry the delay line's
            // zeros by design.
            if e_in == 0.0 {
                assert_eq!(e_sh, 0.0, "a zero-energy input hop must encode to zero");
                continue;
            }
            assert!(e_sh > 0.0, "signal-carrying hop encoded to zero energy");
            max_rel = max_rel.max((e_sh - e_in).abs() / e_in);
            let gain = e_dec / e_sh;
            min_gain = min_gain.min(gain);
            max_gain = max_gain.max(gain);
            gains.push(gain);
            signal_hops += 1;
        }
        // The first signal hop straddles the STN delay-line boundary (part of
        // the analysis window is still zeros); the interior hops are stationary.
        // The encoded primary direction still changes per hop for noise, so the
        // gain band is a sanity guard, not a tight invariant.
        let interior = if gains.len() > 8 {
            &gains[3..gains.len() - 3]
        } else {
            &gains[..]
        };
        let i_min = interior.iter().copied().fold(f64::INFINITY, f64::min);
        let i_max = interior.iter().copied().fold(0.0_f64, f64::max);
        eprintln!(
            "HOA binaural energy: {hops} hops ({signal_hops} with signal), max |e_sh - e_in|/e_in {max_rel:.3e}, decode gain overall {min_gain:.6}..{max_gain:.6}, interior {} hops {i_min:.6}..{i_max:.6}",
            interior.len()
        );
        // The analysis input is delayed by exactly `stn_latency` samples, so
        // the first floor(stn_latency / hop) hops carry only delay-line zeros.
        // At 48 kHz that is floor(13,310 / 512) = 25 of 46 hops, leaving
        // exactly 21 with signal. Derive the count from the renderer's own
        // latency so the check tracks the signal path, not a stale literal.
        let stn_latency = r.latency_samples()
            - (HoaBinauralRenderer::n_fft(sr) - hop)
            - r.decoder().latency_samples();
        let expected_signal_hops = hops.saturating_sub(stn_latency / hop);
        assert_eq!(
            signal_hops, expected_signal_hops,
            "signal-carrying hops: expected {expected_signal_hops} of {hops} \
             (STN latency {stn_latency} samples, hop {hop}), got {signal_hops}"
        );
        assert!(
            max_rel < 1e-12,
            "per-hop encoded SH energy differs from the input by {max_rel:.3e}"
        );
        assert!(min_gain > 0.0 && min_gain.is_finite() && max_gain.is_finite());
        assert!(
            i_max / i_min < 1.5,
            "decode gain swings across stationary interior hops: {i_min:.6}..{i_max:.6}"
        );
    }

    /// The PAE split dispatch is opt-in: with `ABRAS_PAE_GPU` unset a legacy hop
    /// must record the CPU reference, and with `ABRAS_PAE_GPU=1` (and a device)
    /// it must record the batched GPU kernel. Run this test once in each mode
    /// (`cargo test ... the_pae_split_dispatch`). Sabotage
    /// `ABRAS_SABOTAGE_UPMIX_PAE_DEFAULT_GPU=1` flips the default and turns the
    /// unset leg red.
    #[test]
    fn the_pae_split_dispatch_is_opt_in_and_records_its_choice() {
        let opted_in = matches!(
            std::env::var("ABRAS_PAE_GPU").ok().as_deref(),
            Some("1") | Some("true")
        );
        // The cached predicate must follow the exported opt-in exactly. The
        // test-only sabotage flips it while the variable stays unset, so this
        // is the red leg.
        #[cfg(feature = "cuda")]
        assert_eq!(
            pae_gpu_enabled(),
            opted_in,
            "the PAE split dispatch must follow ABRAS_PAE_GPU exactly"
        );

        // The report is process-global: hold the stage lock across the fallback
        // probe and the hop so a concurrent direct-kernel parity call cannot
        // move the counters between the snapshots.
        #[cfg(feature = "cuda")]
        let _stage_guard = PAE_STAGE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        #[cfg(feature = "cuda")]
        {
            // The CPU fallback must stay live even with the opt-in on: a shape
            // mismatch records the reason and returns the per-bin CPU path.
            let (_, fallback_before) = crate::cuda_report::stage_counts("upmix-pae");
            let refused = gpu_pae_bins(
                &[Complex::ZERO; 2],
                &[Complex::ZERO; 3],
                &[0.0; 2],
                &[0.0; 2],
                &[Complex::ZERO; 2],
                false,
            );
            let (_, fallback_after) = crate::cuda_report::stage_counts("upmix-pae");
            assert!(
                refused.is_none(),
                "a shape mismatch must keep the per-bin CPU split"
            );
            assert!(
                fallback_after > fallback_before,
                "the CPU fallback must still record its reason \
                 ({fallback_before} -> {fallback_after} calls)"
            );
            eprintln!(
                "PAE_GPU_SWITCH: shape mismatch -> CPU fallback recorded \
                 ({fallback_before} -> {fallback_after} calls)"
            );
        }

        let (gpu_before, cpu_before) = crate::cuda_report::stage_counts("upmix-pae");
        let sr = 48_000;
        let cfg = UpmixCfg {
            enable: true,
            lfe_extract: false,
            ..Default::default()
        };
        let mut up = Upmixer::new(cfg, sr);
        let signal: Vec<f64> = (0..8_000)
            .map(|i| 0.5 * (2.0 * PI * 440.0 * i as f64 / sr as f64).sin())
            .collect();
        let mut out: [Vec<f64>; 8] = std::array::from_fn(|_| Vec::new());
        up.process(&signal, &signal, &mut out);
        let (gpu_after, cpu_after) = crate::cuda_report::stage_counts("upmix-pae");
        let rendered: f64 = out
            .iter()
            .map(|channel| channel.iter().map(|x| x * x).sum::<f64>())
            .sum();
        assert!(
            rendered.is_finite() && rendered > 0.0,
            "the hop must render output on both paths (energy {rendered:e})"
        );

        if !opted_in {
            assert_eq!(
                gpu_after, gpu_before,
                "ABRAS_PAE_GPU is unset; the hop must never dispatch the PAE kernel \
                 (upmix-pae gpu {gpu_before} -> {gpu_after})"
            );
            assert!(
                cpu_after > cpu_before,
                "ABRAS_PAE_GPU is unset; the hop must record the CPU split \
                 (upmix-pae gpu/cpu {gpu_before}/{cpu_before} -> {gpu_after}/{cpu_after})"
            );
            eprintln!(
                "PAE_GPU_SWITCH: unset -> CPU split recorded ({cpu_before} -> {cpu_after} calls), \
                 GPU {gpu_before} -> {gpu_after}, rendered energy {rendered:.3e}"
            );
            return;
        }

        #[cfg(feature = "cuda")]
        {
            let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
                "the_pae_split_dispatch_is_opt_in_and_records_its_choice",
            ) else {
                return;
            };
            assert!(
                gpu_after > gpu_before,
                "ABRAS_PAE_GPU=1 must dispatch the batched PAE kernel \
                 (upmix-pae gpu/cpu {gpu_before}/{cpu_before} -> {gpu_after}/{cpu_after})"
            );
            eprintln!(
                "PAE_GPU_SWITCH: ABRAS_PAE_GPU=1 -> GPU split recorded \
                 ({gpu_before} -> {gpu_after} calls), rendered energy {rendered:.3e}"
            );
        }
        #[cfg(not(feature = "cuda"))]
        assert!(
            cpu_after > cpu_before,
            "without the cuda feature the split is always the CPU reference"
        );
    }

    /// CPU-vs-GPU production pair for the batched PAE split (stage
    /// `"upmix-pae"`): the CPU column is the per-bin smoothed covariance plus
    /// the decomposition the default dispatch runs; the GPU column is
    /// [`gpu_pae_bins`] including host packing, H2D, the kernel, and D2H. Run:
    ///
    /// `cargo test --release -p abras-core --features cuda --lib \
    ///  pae_split_benchmark_table -- --ignored --nocapture`
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "PAE split CPU-vs-GPU benchmark: run with --release --ignored --nocapture"]
    fn pae_split_benchmark_table() {
        use std::time::Instant;

        let Some(_rt) =
            crate::cuda_test_policy::shared_cuda_runtime_or_skip("pae_split_benchmark_table")
        else {
            return;
        };
        println!(
            "{:>7} {:>9} {:>12} {:>12} {:>9} {:>10}",
            "bins", "variant", "cpu_us/op", "gpu_us/op", "speedup", "parity"
        );
        for &nb in &[129usize, 513, 1_025, 4_097, 16_385] {
            let xl: Vec<Complex> = (0..nb)
                .map(|k| Complex::from_polar(1.0, 0.37 * k as f64))
                .collect();
            let xr: Vec<Complex> = (0..nb)
                .map(|k| Complex::from_polar(0.8, -0.21 * k as f64))
                .collect();
            let r11: Vec<f64> = (0..nb).map(|k| 1.0 + 0.5 * (k % 7) as f64).collect();
            let r22: Vec<f64> = (0..nb).map(|k| 0.7 + 0.4 * (k % 5) as f64).collect();
            let r12: Vec<Complex> = (0..nb)
                .map(|k| Complex::new(0.14, 0.03 + 0.01 * (k % 3) as f64))
                .collect();
            for &exact in &[false, true] {
                let cpu_once = || {
                    let mut checksum = 0.0_f64;
                    for k in 0..nb {
                        let (s11, s22, s12) = smoothed_cov_at(&r11, &r22, &r12, k);
                        let bin = if exact {
                            pae_decompose_bin_exact(xl[k], xr[k], s11, s22, s12)
                        } else {
                            pae_decompose_bin(xl[k], xr[k], s11, s22, s12)
                        };
                        checksum += bin.centerness + bin.p_l.re;
                    }
                    checksum
                };
                let gpu_once = || {
                    let bins = gpu_pae_bins(&xl, &xr, &r11, &r22, &r12, exact)
                        .expect("the batched PAE kernel must run when a device is required");
                    let mut checksum = 0.0_f64;
                    for bin in bins {
                        checksum += bin.centerness + bin.p_l.re;
                    }
                    checksum
                };
                assert!(cpu_once().is_finite() && gpu_once().is_finite());
                let iters = ((2_000_000.0 / (nb as f64 * 8.0)) as usize).clamp(3, 500);
                let t = Instant::now();
                let mut cpu_sum = 0.0;
                for _ in 0..iters {
                    cpu_sum += cpu_once();
                }
                let cpu_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let t = Instant::now();
                let mut gpu_sum = 0.0;
                for _ in 0..iters {
                    gpu_sum += gpu_once();
                }
                let gpu_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
                assert!(cpu_sum.is_finite() && gpu_sum.is_finite());
                println!(
                    "{nb:>7} {:>9} {cpu_us:>12.3} {gpu_us:>12.3} {:>8.2}x {:>10}",
                    if exact { "exact" } else { "quad" },
                    cpu_us / gpu_us,
                    "parity-tested"
                );
            }
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod hoa_decode_gpu_parity {
    use super::*;
    use crate::cuda_test_policy::shared_cuda_runtime_or_skip;

    /// Deterministic xorshift64 stream (no dependency on any engine RNG).
    fn next_bits(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Mantissas with 52 significant bits and exponents spanning `2^-40 .. 2^40`,
    /// so a different accumulation order or a dropped term changes output bits.
    fn next_f64(state: &mut u64) -> f64 {
        let bits = next_bits(state);
        let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
        let exp = ((bits >> 1) % 81) as i32 - 40;
        let mant = 1.0 + ((bits >> 12) & ((1u64 << 52) - 1)) as f64 / (1u64 << 52) as f64;
        sign * mant * 2.0_f64.powi(exp)
    }

    /// The batched CUDA decode must reproduce [`HoaBinauralWeights::decode_bin`]
    /// bit for bit on every bin and ear: same terms, same order, same
    /// non-contracted IEEE arithmetic. `ABRAS_SABOTAGE_UPMIX_HOA_DECODE=1`
    /// dispatches one term short and turns this red.
    #[test]
    fn hoa_decode_gpu_is_bit_identical_to_the_cpu_reference() {
        let Some(_rt) =
            shared_cuda_runtime_or_skip("hoa_decode_gpu_is_bit_identical_to_the_cpu_reference")
        else {
            return;
        };
        // The production grid at 48 kHz: HoaBinauralRenderer::n_fft(48_000) / 2 + 1.
        let nb = 1025usize;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let dec_l: Vec<[Complex; HOA_CH]> = (0..nb)
            .map(|_| {
                std::array::from_fn(|_| Complex::new(next_f64(&mut state), next_f64(&mut state)))
            })
            .collect();
        let dec_r: Vec<[Complex; HOA_CH]> = (0..nb)
            .map(|_| {
                std::array::from_fn(|_| Complex::new(next_f64(&mut state), next_f64(&mut state)))
            })
            .collect();
        let sh: [Vec<Complex>; HOA_CH] = std::array::from_fn(|_| {
            (0..nb)
                .map(|_| Complex::new(next_f64(&mut state), next_f64(&mut state)))
                .collect()
        });
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * 48_000.0 / 2048.0).collect();
        let decoder = MagLsDecoder {
            freqs,
            dec_l,
            dec_r,
            time_shift: 0,
        };
        let mut weights = HoaBinauralWeights::new(decoder);

        let mut cpu_l = vec![Complex::ZERO; nb];
        let mut cpu_r = vec![Complex::ZERO; nb];
        let mut sh_bin = [Complex::ZERO; HOA_CH];
        for k in 0..nb {
            for c in 0..HOA_CH {
                sh_bin[c] = sh[c][k];
            }
            let (l, r) = weights.decode_bin(k, &sh_bin);
            cpu_l[k] = l;
            cpu_r[k] = r;
        }

        let mut gpu_l = vec![Complex::ZERO; nb];
        let mut gpu_r = vec![Complex::ZERO; nb];
        assert!(
            weights.decode_bins(&sh, &mut gpu_l, &mut gpu_r),
            "the batched CUDA decode must run when a device is required"
        );

        for k in 0..nb {
            let pairs = [
                ("left re", gpu_l[k].re, cpu_l[k].re),
                ("left im", gpu_l[k].im, cpu_l[k].im),
                ("right re", gpu_r[k].re, cpu_r[k].re),
                ("right im", gpu_r[k].im, cpu_r[k].im),
            ];
            for (what, gpu, cpu) in pairs {
                assert_eq!(
                    gpu.to_bits(),
                    cpu.to_bits(),
                    "bin {k} {what}: gpu {gpu:e} != cpu {cpu:e}"
                );
            }
        }

        let summary = crate::cuda_report::summary();
        assert!(
            summary
                .lines
                .iter()
                .any(|line| line.starts_with("stage upmix-hoa-decode: GPU")),
            "cuda_report must record the upmix decode GPU stage, got {:?}",
            summary.lines
        );
    }
}

#[cfg(all(test, feature = "cuda"))]
mod pae_gpu_parity {
    use super::*;
    use crate::cuda_test_policy::shared_cuda_runtime_or_skip;

    /// Deterministic xorshift64 stream (no dependency on any engine RNG).
    fn next_bits(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Mantissas with 52 significant bits and exponents spanning `2^-40 .. 2^40`,
    /// so a different accumulation order or a dropped term changes output bits.
    fn next_f64(state: &mut u64) -> f64 {
        let bits = next_bits(state);
        let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
        let exp = ((bits >> 1) % 81) as i32 - 40;
        let mant = 1.0 + ((bits >> 12) & ((1u64 << 52) - 1)) as f64 / (1u64 << 52) as f64;
        sign * mant * 2.0_f64.powi(exp)
    }

    fn next_unit(state: &mut u64) -> f64 {
        (next_bits(state) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Covariance eigenvalues spanning `1e-6 .. 1e6`.
    fn next_decade(state: &mut u64) -> f64 {
        10.0_f64.powi((next_bits(state) % 13) as i32 - 6)
    }

    const PARITY_BINS: usize = 1025;

    struct ParityInput {
        xl: Vec<Complex>,
        xr: Vec<Complex>,
        r11: Vec<f64>,
        r22: Vec<f64>,
        r12: Vec<Complex>,
    }

    /// The fixed parity matrix: exponents spanning `2^-40 .. 2^40`, silent runs,
    /// tied diagonals and zero cross-covariance bins.
    fn parity_input() -> ParityInput {
        let nb = PARITY_BINS;
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut xl = Vec::with_capacity(nb);
        let mut xr = Vec::with_capacity(nb);
        let mut r11 = Vec::with_capacity(nb);
        let mut r22 = Vec::with_capacity(nb);
        let mut r12 = Vec::with_capacity(nb);
        for k in 0..nb {
            // Digital silence: the run at 100..=110 gives five consecutive zero
            // covariance rows so the interior bins take the `tr <= 1e-24`
            // short-circuit; scattered silent bins cover the mixed case.
            let silent = (100..=110).contains(&k) || k % 29 == 0;
            let l = if silent {
                Complex::ZERO
            } else {
                Complex::new(next_f64(&mut state), next_f64(&mut state))
            };
            let r = if silent {
                Complex::ZERO
            } else {
                Complex::new(next_f64(&mut state), next_f64(&mut state))
            };
            xl.push(l);
            xr.push(r);
            if silent {
                r11.push(0.0);
                r22.push(0.0);
                r12.push(Complex::ZERO);
                continue;
            }
            let a = next_decade(&mut state);
            // k % 23 == 1 ties the diagonal entries (the `r11 >= r22` branch);
            // k % 23 == 2 leaves r12 zero (the r12_abs2 <= 1e-30 eigenvector
            // branch). Coherence stays <= 0.5 so the ambient target stays away
            // from the rank-1 limit; the `hypot` deviation can still be
            // amplified near an output null and by the ambient energy
            // condition number, which is why `assert_close` carries both
            // scales rather than normalising by the output alone.
            let b = if k % 23 == 1 {
                a
            } else {
                next_decade(&mut state)
            };
            let c12 = if k % 23 == 2 {
                Complex::ZERO
            } else {
                let coh = 0.5 * (2.0 * next_unit(&mut state) - 1.0);
                let theta = std::f64::consts::TAU * next_unit(&mut state);
                let mag = (a * b).sqrt() * coh;
                Complex::new(mag * theta.cos(), mag * theta.sin())
            };
            r11.push(a);
            r22.push(b);
            r12.push(c12);
        }
        ParityInput {
            xl,
            xr,
            r11,
            r22,
            r12,
        }
    }

    /// The only CPU operation the device does not replay bit for bit is
    /// `f64::hypot` in the eigenvector normalisation (the device computes a
    /// correctly-rounded `sqrt(a*a + b*b)`). The two norms agree to 1 ULP, so the
    /// unit eigenvector differs by ~1 ULP, and the deviation propagates along two
    /// paths:
    ///
    /// * the projections are linear in the input and cancel in the output near a
    ///   null, where an output-relative bound is unbounded — hence the
    ///   `max(|out|, |xl| + |xr|)` term;
    /// * the quadrature ambient passes through
    ///   `sqrt((e_in - e_p) / e_a_cur)`. Near a rank-1 bin `e_p -> e_in`, so the
    ///   eigenvector perturbation is amplified by the condition number
    ///   `e_in / (e_in - e_p)`, which the ambient term carries explicitly.
    ///
    /// The measured worst case is 3.0 ULP of that bound over 1025 bins x 2
    /// variants; the tolerance is 64 ULP of it. The measured value is printed.
    const PAE_REL_TOL: f64 = 64.0 * f64::EPSILON;

    fn assert_close(
        what: &str,
        k: usize,
        gpu: f64,
        cpu: f64,
        in_amp: f64,
        cond: f64,
        worst: &mut f64,
    ) {
        if gpu == cpu {
            return;
        }
        let out_scale = gpu.abs().max(cpu.abs());
        let bound = PAE_REL_TOL * (out_scale.max(in_amp) + out_scale * cond);
        let frac = (gpu - cpu).abs() / bound;
        *worst = worst.max(frac);
        assert!(
            frac <= 1.0,
            "bin {k} {what}: gpu {gpu:e} vs cpu {cpu:e} (|diff| {frac:.3} x the bound \
             {bound:e} = {PAE_REL_TOL:e} * (max(|out|, in_amp) + |out| * cond {cond:e}))"
        );
    }

    /// The batched CUDA PAE split must reproduce [`pae_decompose_bin`] and
    /// [`pae_decompose_bin_exact`] on the same smoothed covariance within the
    /// documented `hypot` bound (see [`assert_close`]), for both the quadrature
    /// and the He-residual variant. `ABRAS_SABOTAGE_UPMIX_PAE_SPLIT=1` flips the
    /// dispatched `exact` flag and turns this red (the primary `p` matches across
    /// variants, so the ambient `a` fields are the discriminating ones).
    #[test]
    fn pae_gpu_matches_cpu_reference_within_the_documented_tolerance() {
        let Some(_rt) = shared_cuda_runtime_or_skip(
            "pae_gpu_matches_cpu_reference_within_the_documented_tolerance",
        ) else {
            return;
        };
        // Serialize with the dispatch test's counter snapshots: the kernel
        // records into the same process-global `"upmix-pae"` stage.
        let _stage_guard = super::PAE_STAGE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let ParityInput {
            xl,
            xr,
            r11,
            r22,
            r12,
        } = parity_input();
        let nb = PARITY_BINS;

        let mut worst = 0.0_f64;
        for exact in [false, true] {
            let gpu = gpu_pae_bins(&xl, &xr, &r11, &r22, &r12, exact)
                .expect("the batched PAE kernel must run when a device is required");
            assert_eq!(gpu.len(), nb);
            for k in 0..nb {
                let (s11, s22, s12) = smoothed_cov_at(&r11, &r22, &r12, k);
                let cpu = if exact {
                    pae_decompose_bin_exact(xl[k], xr[k], s11, s22, s12)
                } else {
                    pae_decompose_bin(xl[k], xr[k], s11, s22, s12)
                };
                let g = &gpu[k];
                let in_amp = xl[k].norm() + xr[k].norm();
                // The quadrature ambient normalises by
                // `sqrt((e_in - e_p) / e_a_cur)`; the energy difference makes its
                // sensitivity to the eigenvector `e_in / (e_in - e_p)`. The
                // primary fields and the He residual do not pass through it.
                let e_in = xl[k].norm_sq() + xr[k].norm_sq();
                let e_p = cpu.p_l.norm_sq() + cpu.p_r.norm_sq();
                let e_a = e_in - e_p;
                let amb_cond = if !exact && e_a > 0.0 {
                    (e_in / e_a).max(1.0)
                } else {
                    1.0
                };
                assert_close("p_l.re", k, g.p_l.re, cpu.p_l.re, in_amp, 1.0, &mut worst);
                assert_close("p_l.im", k, g.p_l.im, cpu.p_l.im, in_amp, 1.0, &mut worst);
                assert_close("p_r.re", k, g.p_r.re, cpu.p_r.re, in_amp, 1.0, &mut worst);
                assert_close("p_r.im", k, g.p_r.im, cpu.p_r.im, in_amp, 1.0, &mut worst);
                assert_close(
                    "a_l.re", k, g.a_l.re, cpu.a_l.re, in_amp, amb_cond, &mut worst,
                );
                assert_close(
                    "a_l.im", k, g.a_l.im, cpu.a_l.im, in_amp, amb_cond, &mut worst,
                );
                assert_close(
                    "a_r.re", k, g.a_r.re, cpu.a_r.re, in_amp, amb_cond, &mut worst,
                );
                assert_close(
                    "a_r.im", k, g.a_r.im, cpu.a_r.im, in_amp, amb_cond, &mut worst,
                );
                assert_close(
                    "centerness",
                    k,
                    g.centerness,
                    cpu.centerness,
                    in_amp,
                    1.0,
                    &mut worst,
                );
            }
        }
        eprintln!(
            "PAE GPU parity: max deviation {worst:.3} x the documented bound over {nb} bins x 2 \
             variants (bound = {PAE_REL_TOL:.3e} of the conditioning-aware scale)"
        );

        let summary = crate::cuda_report::summary();
        assert!(
            summary
                .lines
                .iter()
                .any(|line| line.starts_with("stage upmix-pae: GPU")),
            "cuda_report must record the PAE upmix GPU stage, got {:?}",
            summary.lines
        );
    }
}
