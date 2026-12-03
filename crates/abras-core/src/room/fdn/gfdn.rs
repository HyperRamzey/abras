//! Grouped feedback delay network (GFDN) with per-band absorption.
//!
//! Implements the architecture of O. Das, G. Dal Santo, S. J. Schlecht,
//! V. Välimäki, and Z. Cvetković, "Differentiable grouped feedback delay
//! networks for learning coupled volume acoustics," accepted for publication
//! in *IEEE Trans. Audio Speech Lang. Process.* 2026, arXiv:2508.06686.
//! The arXiv LaTeX source was consulted so that every equation below is
//! transcribed from the authors' source rather than from OCR.
//!
//! # Equations implemented
//!
//! * Eq. (1): `H(z) = cᵀ(x,z) (D_m⁻¹(z) Γ⁻¹(z) − A)⁻¹ b(x,z) + d(z)`.
//! * Eq. (2): per-band absorption gains
//!   `γ_{k,b} = exp(−6.91 m_k / (fs T60_{k,b}))`, element-wise over the delay
//!   lines of group `k`.
//! * Eq. (3): block feedback `A_{kl} = Φ_{kl} M_k M_l`.
//! * Eq. (15): `M_k = exp(W_{k,Tr} − W_{k,Tr}ᵀ)`.
//! * Eq. (23): the band-wise impulse responses are summed over bands.
//! * Eqs. (17)–(20): the EDR, EDC, spectral, and sparsity losses.
//!
//! # Inconsistency in the paper
//!
//! Eq. (7) prints the decoupled group transfer as
//! `(D_mk⁻¹ Γ_k⁻¹ − M_k)⁻¹` and Eq. (19) prints `(D_mk⁻¹(ω_q) − M_k)⁻¹`,
//! whereas Eq. (3) gives the diagonal block `Φ_kk M_k²` and Eq. (14) — the
//! position-invariant matrix actually used by the training transfer function,
//! Eq. (16) — is `diag(M_1², …, M_G²)`. The LaTeX source shows both forms
//! (the earlier, commented-out derivation used `M_k`). The architecture of
//! Eqs. (1), (3) and (14) is implemented here: the mixing matrix is applied
//! once at each side of the coupling, so a group's self-feedback block is
//! `M_k²`. The spectral loss is evaluated on that same diagonal block, so it
//! measures the network that is actually synthesised. With `G = 1` the model
//! reduces exactly to a standard FDN with feedback matrix `M_1²`, and the
//! time-domain test pins that identity down.
//!
//! The paper's position-dependent source/receiver filters, learned by an MLP
//! (Eq. 21), are exposed here as per-group gain vectors passed to
//! [`Gfdn::band_transfer_with_gains`]; the MLP itself and end-to-end training
//! on measured RIRs are not part of this module.
//!
//! # Offline synthesis only
//!
//! This is an offline transfer-function / impulse-response model: it has no
//! `tick`, `process`, or any per-sample streaming entry point. [`Gfdn::transfer`]
//! and [`Gfdn::ir`] synthesize the whole power-of-two `n_ir` response in one
//! call from the current parameters, and a parameter change is heard only in
//! the next synthesis. A realtime, parameter-varying late tail uses
//! `ScatteringFdn::tick` (`room.rs`) or a pre-rendered IR convolved by the late
//! bus (NUPOLA); a resident-state GFDN would be a different multirate
//! algorithm, not a method on this type.

use crate::fft::{Complex, FftPlan};
use crate::room::Pcg64;

use super::linalg::{cmat_inverse, cmat_inverse_with_scratch, expm_skew, rmat_mul};

/// Pure predicate for this file's test-only sabotage legs: only the exact
/// strings `1` and `true` enable a leg. `0`, empty, padded, or any other value
/// is disabled, so a gate or profiling matrix that exports every flag as `0`
/// cannot perturb a green run.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Define one `ABRAS_SABOTAGE_*` leg for the FDN invariants below: a cached
/// test-only predicate plus a `false` production stub. Each leg is read once
/// per process, so the per-bin and per-sample production calls pay no `getenv`
/// after the first one; the shipped library compiles the branch away.
macro_rules! sabotage_leg {
    ($(#[$doc:meta])* $name:ident, $env:literal) => {
        $(#[$doc])*
        #[cfg(test)]
        #[inline]
        fn $name() -> bool {
            static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FLAG.get_or_init(|| {
                sabotage_flag_enabled(std::env::var($env).ok().as_deref())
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

sabotage_leg!(
    /// `ABRAS_SABOTAGE_GFDN_ABSORPTION=1`: make every absorption gain one
    /// (lossless lines). Reds `per_band_absorption_gives_the_requested_t60`.
    sabotage_gfdn_absorption,
    "ABRAS_SABOTAGE_GFDN_ABSORPTION"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_GFDN_COUPLING=1`: read `Φ` transposed in
    /// `feedback_matrix`. Reds
    /// `coupled_feedback_follows_eq3_and_the_time_domain_recursion`.
    sabotage_gfdn_coupling,
    "ABRAS_SABOTAGE_GFDN_COUPLING"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_GFDN_COUPLING_CHECK=1`: skip the unitarity check on
    /// `φ`. Reds `non_orthogonal_coupling_is_rejected`.
    sabotage_gfdn_coupling_check,
    "ABRAS_SABOTAGE_GFDN_COUPLING_CHECK"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_GFDN_RECURSION=1`: drop the `1/γ` diagonal of
    /// `D_m⁻¹Γ⁻¹ − A` in `band_transfer_cpu`. Reds
    /// `single_group_matches_the_time_domain_recursion`.
    sabotage_gfdn_recursion,
    "ABRAS_SABOTAGE_GFDN_RECURSION"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_GFDN_SPECTRAL=1`: evaluate Eq. (19) on the printed
    /// `M_k` instead of the synthesised `Φ_kk M_k²`. Reds
    /// `spectral_loss_matches_a_hand_computed_two_by_two_inverse`.
    sabotage_gfdn_spectral,
    "ABRAS_SABOTAGE_GFDN_SPECTRAL"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_GFDN_SPARSITY=1`: use the paper's printed
    /// `N√N − 1` denominator instead of the reference implementations'
    /// `N(√N − 1)`. Reds
    /// `sparsity_denominator_is_n_sqrt_n_minus_one_at_n4_and_n8`.
    sabotage_gfdn_sparsity,
    "ABRAS_SABOTAGE_GFDN_SPARSITY"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_GFDN_EDC=1`: accumulate the EDC forward (energy up to
    /// `n`) instead of backward (energy from `n` on). Reds
    /// `edc_slope_recovers_a_known_exponential`.
    sabotage_gfdn_edc,
    "ABRAS_SABOTAGE_GFDN_EDC"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_GFDN_EDR=1`: take the EDR from the amplitude STFT
    /// (`5 log10 P`) instead of the power STFT (`10 log10 P`). Reds
    /// `edr_shifts_by_twenty_db_under_a_tenth_amplitude_scale`.
    sabotage_gfdn_edr,
    "ABRAS_SABOTAGE_GFDN_EDR"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_GFDN_TRANSFER_BAND=1`: keep only the last band in the
    /// public `transfer`. Reds
    /// `cpu_transfer_matches_the_public_transfer_exactly` (train.rs).
    sabotage_gfdn_transfer_band,
    "ABRAS_SABOTAGE_GFDN_TRANSFER_BAND"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_GFDN_STFT_TRUNCATE=1`: truncate the final partial STFT
    /// hop instead of zero-padding it. Reds
    /// `stft_frame_policy_zero_pads_a_non_hop_aligned_ir_in_both_stfts`
    /// (train.rs).
    sabotage_gfdn_stft_truncate,
    "ABRAS_SABOTAGE_GFDN_STFT_TRUNCATE"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_GFDN_SCRATCH=1`: skip the per-bin scratch zeroing in
    /// `band_transfer_cpu` (test builds only). Reds
    /// `band_transfer_cpu_refreshes_its_per_bin_scratch`. Only an explicit
    /// `1`/`true` enables it; `inverse` is the separate linalg.rs value.
    sabotage_gfdn_scratch,
    "ABRAS_SABOTAGE_GFDN_SCRATCH"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_GFDN_OFFLINE=1`: return only the first half of `ir`,
    /// the shape a block-streaming API would have. Reds
    /// `gfdn_ir_is_a_one_shot_offline_synthesis`.
    sabotage_gfdn_offline,
    "ABRAS_SABOTAGE_GFDN_OFFLINE"
);

/// Decibel-to-neper constant used by the paper, Eq. (2). `ln(1000) = 6.9078`;
/// the paper rounds it to `6.91` and so does this implementation.
pub const T60_CONSTANT: f64 = 6.91;

/// Errors returned by the GFDN construction and evaluation routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GfdnError {
    /// The configuration violates one of the documented invariants.
    InvalidConfig,
    /// Two inputs that must have equal length do not.
    LengthMismatch,
    /// `D_m⁻¹Γ⁻¹ − A` was numerically singular at a half-spectrum bin.
    SingularAtBin(usize),
}

impl core::fmt::Display for GfdnError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidConfig => write!(f, "invalid GFDN configuration"),
            Self::LengthMismatch => write!(f, "GFDN input lengths do not match"),
            Self::SingularAtBin(k) => write!(f, "singular GFDN system at bin {k}"),
        }
    }
}

impl std::error::Error for GfdnError {}

/// GFDN construction parameters.
///
/// `delays[k][i]` is the length in samples of line `i` in group `k`
/// (`m_k` in Eq. 2); `t60[k][b]` is the common decay time of group `k` in
/// band `b`. All groups must have the same number of lines and all groups the
/// same number of bands.
#[derive(Debug, Clone, PartialEq)]
pub struct GfdnConfig {
    pub delays: Vec<Vec<usize>>,
    pub t60: Vec<Vec<f64>>,
    pub sample_rate: f64,
    /// Synthesis length in samples; must be a power of two. The half-spectrum
    /// of a real signal of this length has `n_ir / 2 + 1` bins.
    pub n_ir: usize,
    /// Row-major `G × G` unitary coupling matrix `Φ` (Eq. 3). Empty means the
    /// identity, i.e. the decoupled GFDN.
    pub phi: Vec<f64>,
    /// Direct-path and early-reflection FIR `d(z)` (Eq. 1). Empty means the
    /// late-reverberation model only.
    pub direct_path: Vec<f64>,
    pub seed: u64,
}

/// Grouped FDN with per-band absorption, Eq. (1).
#[derive(Debug, Clone)]
pub struct Gfdn {
    cfg: GfdnConfig,
    g: usize,
    np: usize,
    n: usize,
    n_bands: usize,
    /// `W_k`, the strictly upper-triangular parameters of Eq. (15). Public so a
    /// trainer or a test can set them before rebuilding [`Self::m`].
    pub w: Vec<Vec<f64>>,
    /// `M_k = exp(W_{k,Tr} − W_{k,Tr}ᵀ)`.
    m: Vec<Vec<f64>>,
    phi: Vec<f64>,
    /// Per-group input and output gains `b_k`, `c_k`.
    b: Vec<Vec<f64>>,
    c: Vec<Vec<f64>>,
}

impl Gfdn {
    /// Construct the network with the paper's initialization: `W_k` entries
    /// from `U[−1/√N, 1/√N]` and `b, c` from `U[−1/N, 1/N]`, with `N` the
    /// total number of delay lines (Sec. VI).
    pub fn new(cfg: GfdnConfig) -> Result<Self, GfdnError> {
        let g = cfg.delays.len();
        if g == 0 {
            return Err(GfdnError::InvalidConfig);
        }
        let np = cfg.delays[0].len();
        if np == 0
            || cfg.delays.iter().any(|d| d.len() != np)
            || cfg.delays.iter().flatten().any(|&m| m == 0)
        {
            return Err(GfdnError::InvalidConfig);
        }
        if cfg.t60.len() != g {
            return Err(GfdnError::InvalidConfig);
        }
        let n_bands = cfg.t60[0].len();
        if n_bands == 0
            || cfg.t60.iter().any(|t| t.len() != n_bands)
            || cfg
                .t60
                .iter()
                .flatten()
                .any(|&t| !t.is_finite() || t <= 0.0)
        {
            return Err(GfdnError::InvalidConfig);
        }
        if !cfg.sample_rate.is_finite() || cfg.sample_rate <= 0.0 {
            return Err(GfdnError::InvalidConfig);
        }
        if cfg.n_ir < 64 || !cfg.n_ir.is_power_of_two() {
            return Err(GfdnError::InvalidConfig);
        }
        if cfg.direct_path.len() > cfg.n_ir || cfg.direct_path.iter().any(|v| !v.is_finite()) {
            return Err(GfdnError::InvalidConfig);
        }
        let phi = if cfg.phi.is_empty() {
            let mut id = vec![0.0_f64; g * g];
            for k in 0..g {
                id[k * g + k] = 1.0;
            }
            id
        } else {
            if cfg.phi.len() != g * g || cfg.phi.iter().any(|v| !v.is_finite()) {
                return Err(GfdnError::InvalidConfig);
            }
            let mut err = 0.0_f64;
            for i in 0..g {
                for j in 0..g {
                    let mut acc = 0.0_f64;
                    for k in 0..g {
                        acc += cfg.phi[k * g + i] * cfg.phi[k * g + j];
                    }
                    let target = if i == j { 1.0 } else { 0.0 };
                    err = err.max((acc - target).abs());
                }
            }
            if err > 1e-8 && !sabotage_gfdn_coupling_check() {
                return Err(GfdnError::InvalidConfig);
            }
            cfg.phi.clone()
        };

        let n = g * np;
        let mut rng = Pcg64::new(cfg.seed, 0x6FD);
        let w_lim = 1.0 / (n as f64).sqrt();
        let bc_lim = 1.0 / n as f64;
        let mut w = vec![vec![0.0_f64; np * np]; g];
        let mut m = vec![vec![0.0_f64; np * np]; g];
        let mut b = vec![vec![0.0_f64; np]; g];
        let mut c = vec![vec![0.0_f64; np]; g];
        for k in 0..g {
            for i in 0..np {
                for j in (i + 1)..np {
                    w[k][i * np + j] = (2.0 * rng.next_f64() - 1.0) * w_lim;
                }
                b[k][i] = (2.0 * rng.next_f64() - 1.0) * bc_lim;
                c[k][i] = (2.0 * rng.next_f64() - 1.0) * bc_lim;
            }
            m[k] = expm_skew(&skew_paper(&w[k], np), np);
        }

        Ok(Self {
            cfg,
            g,
            np,
            n,
            n_bands,
            w,
            m,
            phi,
            b,
            c,
        })
    }

    /// Number of groups `G`.
    pub fn groups(&self) -> usize {
        self.g
    }

    /// Number of delay lines per group `N'`.
    pub fn lines_per_group(&self) -> usize {
        self.np
    }

    /// Number of frequency bands `B`.
    pub fn n_bands(&self) -> usize {
        self.n_bands
    }

    /// Number of bins in the half-spectrum of the synthesis length.
    pub fn n_bins(&self) -> usize {
        self.cfg.n_ir / 2 + 1
    }

    /// The construction parameters, including the delay lengths and the
    /// synthesis length `n_ir`.
    pub fn config(&self) -> &GfdnConfig {
        &self.cfg
    }

    /// The learned mixing matrix of group `k`, Eq. (15).
    pub fn mixing_matrix(&self, k: usize) -> &[f64] {
        &self.m[k]
    }

    /// The `G × G` unitary coupling matrix `Φ` of Eq. (3), row-major.
    pub fn coupling_matrix(&self) -> &[f64] {
        &self.phi
    }

    /// The position-invariant input gains `b`, one vector per group.
    pub fn input_gains(&self) -> &[Vec<f64>] {
        &self.b
    }

    /// The position-invariant output gains `c`, one vector per group.
    pub fn output_gains(&self) -> &[Vec<f64>] {
        &self.c
    }

    /// The strictly-upper parameters `W_k` of Eq. (15), one matrix per group.
    pub fn skew_params(&self) -> &[Vec<f64>] {
        &self.w
    }

    /// Replace the input gains `b`. The shape must be `G × N'`.
    pub fn set_input_gains(&mut self, b: &[Vec<f64>]) -> Result<(), GfdnError> {
        if b.len() != self.g || b.iter().any(|v| v.len() != self.np) {
            return Err(GfdnError::InvalidConfig);
        }
        if b.iter().flatten().any(|v| !v.is_finite()) {
            return Err(GfdnError::InvalidConfig);
        }
        self.b = b.to_vec();
        Ok(())
    }

    /// Replace the output gains `c`. The shape must be `G × N'`.
    pub fn set_output_gains(&mut self, c: &[Vec<f64>]) -> Result<(), GfdnError> {
        if c.len() != self.g || c.iter().any(|v| v.len() != self.np) {
            return Err(GfdnError::InvalidConfig);
        }
        if c.iter().flatten().any(|v| !v.is_finite()) {
            return Err(GfdnError::InvalidConfig);
        }
        self.c = c.to_vec();
        Ok(())
    }

    /// Replace `W_k` and rebuild `M_k = exp(W_k,Tr − W_k,Trᵀ)`, Eq. (15).
    /// Entries on and below the diagonal are ignored.
    pub fn set_skew_params(&mut self, w: &[Vec<f64>]) -> Result<(), GfdnError> {
        if w.len() != self.g || w.iter().any(|v| v.len() != self.np * self.np) {
            return Err(GfdnError::InvalidConfig);
        }
        if w.iter().flatten().any(|v| !v.is_finite()) {
            return Err(GfdnError::InvalidConfig);
        }
        for k in 0..self.g {
            self.w[k].clone_from(&w[k]);
            self.m[k] = expm_skew(&skew_paper(&self.w[k], self.np), self.np);
        }
        Ok(())
    }

    /// Per-band absorption gains, Eq. (2): `gamma[k][i]` for group `k`,
    /// line `i`, band `band`.
    ///
    /// # Panics
    ///
    /// Panics if `band >= self.n_bands()`. Every in-tree caller iterates
    /// `0..n_bands` or validates `band` first (`band_transfer_with_gains`),
    /// and the per-band table is indexed directly to keep the synthesis loop
    /// free of a second bounds check.
    #[must_use]
    pub fn gamma(&self, band: usize) -> Vec<Vec<f64>> {
        let no_absorption = sabotage_gfdn_absorption();
        (0..self.g)
            .map(|k| {
                (0..self.np)
                    .map(|i| {
                        if no_absorption {
                            1.0
                        } else {
                            let m = self.cfg.delays[k][i] as f64;
                            (-T60_CONSTANT * m / (self.cfg.sample_rate * self.cfg.t60[k][band]))
                                .exp()
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// Full block feedback matrix `A`, Eq. (3), row-major `N × N` with
    /// `N = G·N'`. Group `k` occupies rows and columns `k·N' .. (k+1)·N'`.
    #[must_use]
    pub fn feedback_matrix(&self) -> Vec<f64> {
        let transposed = sabotage_gfdn_coupling();
        let mut a = vec![0.0_f64; self.n * self.n];
        for k in 0..self.g {
            for l in 0..self.g {
                let coupling = if transposed {
                    self.phi[l * self.g + k]
                } else {
                    self.phi[k * self.g + l]
                };
                if coupling == 0.0 {
                    continue;
                }
                let mm = rmat_mul(&self.m[k], &self.m[l], self.np);
                for i in 0..self.np {
                    for j in 0..self.np {
                        a[(k * self.np + i) * self.n + (l * self.np + j)] =
                            coupling * mm[i * self.np + j];
                    }
                }
            }
        }
        a
    }

    /// Point on the half unit circle used by the paper's frequency sampling:
    /// `z_q = exp(j π q / (N/2))`, `q = 0 … N/2`.
    pub(super) fn z_at(&self, q: usize) -> Complex {
        let half = (self.cfg.n_ir / 2) as f64;
        Complex::from_polar(1.0, core::f64::consts::PI * q as f64 / half)
    }

    /// Decoupled band transfer, Eq. (7) with the Eq. (3) diagonal block, at
    /// unit source/receiver gains.
    pub fn band_transfer(&self, band: usize) -> Result<Vec<Complex>, GfdnError> {
        let ones = vec![1.0_f64; self.g];
        self.band_transfer_with_gains(band, &ones, &ones)
    }

    /// Band transfer with the position-dependent per-group gains of Eq. (21):
    /// `b_k(x,z) = b_k g_{i,k}(x,z)` and `c_k(x,z) = c_k g_{o,k}(x,z)`.
    pub fn band_transfer_with_gains(
        &self,
        band: usize,
        g_in: &[f64],
        g_out: &[f64],
    ) -> Result<Vec<Complex>, GfdnError> {
        if band >= self.n_bands || g_in.len() != self.g || g_out.len() != self.g {
            return Err(GfdnError::InvalidConfig);
        }
        #[cfg(feature = "cuda")]
        {
            let gamma = self.gamma(band);
            let mut delays = Vec::with_capacity(self.n);
            let mut diag_scale = Vec::with_capacity(self.n);
            let mut b_flat = Vec::with_capacity(self.n);
            let mut c_flat = Vec::with_capacity(self.n);
            for k in 0..self.g {
                for i in 0..self.np {
                    delays.push(self.cfg.delays[k][i]);
                    diag_scale.push(1.0 / gamma[k][i]);
                    b_flat.push(self.b[k][i] * g_in[k]);
                    c_flat.push(self.c[k][i] * g_out[k]);
                }
            }
            let a = self.feedback_matrix();
            let bins: Vec<usize> = (0..self.n_bins()).collect();
            if let Some(gpu) = crate::try_run_fdn_bin_transfer_gpu(
                self.cfg.n_ir,
                &delays,
                &diag_scale,
                &a,
                &b_flat,
                &c_flat,
                &bins,
                true,
            ) {
                return Ok(gpu
                    .into_iter()
                    .map(|(re, im)| Complex::new(re, im))
                    .collect());
            }
        }
        self.band_transfer_cpu(band, g_in, g_out)
    }

    /// CPU reference implementation of [`Self::band_transfer_with_gains`].
    ///
    /// This is the exact path the GPU shim is tested against: no device code,
    /// no host-specific assumptions. The trainer calls it directly so that the
    /// forward pass and its analytic gradients share one implementation.
    pub(super) fn band_transfer_cpu(
        &self,
        band: usize,
        g_in: &[f64],
        g_out: &[f64],
    ) -> Result<Vec<Complex>, GfdnError> {
        debug_assert!(band < self.n_bands && g_in.len() == self.g && g_out.len() == self.g);
        let gamma = self.gamma(band);
        let a = self.feedback_matrix();
        let n = self.n;
        // Per-bin scratch hoisted out of the bin loop: the transfer path inverts
        // one n x n matrix per bin (65,544 per `SubbandGfdn::ir()`), so the old
        // per-bin `sys`/copy/inverse/`y` allocations dominated the allocation
        // count. `ABRAS_SABOTAGE_GFDN_SCRATCH=1` skips the per-bin zeroing (test
        // builds only) and reds `band_transfer_cpu_refreshes_its_per_bin_scratch`.
        //
        // The cached leg is defined with the file's other sabotage switches.
        let sabotage = sabotage_gfdn_scratch();
        let drop_absorption = sabotage_gfdn_recursion();
        let mut sys = vec![Complex::ZERO; n * n];
        let mut work = vec![Complex::ZERO; n * n];
        let mut inv = vec![Complex::ZERO; n * n];
        let mut y = vec![Complex::ZERO; n];
        let mut out = Vec::with_capacity(self.n_bins());
        for q in 0..self.n_bins() {
            let z = self.z_at(q);
            // G = D_m^{-1} Gamma^{-1} - A, Eq. (1).
            if !sabotage {
                sys.fill(Complex::ZERO);
            }
            for k in 0..self.g {
                for i in 0..self.np {
                    let idx = k * self.np + i;
                    let delay = self.cfg.delays[k][i];
                    let diagonal_scale = if drop_absorption {
                        1.0
                    } else {
                        1.0 / gamma[k][i]
                    };
                    sys[idx * n + idx] = cpow(z, delay).scale(diagonal_scale);
                }
            }
            for (s, &ai) in sys.iter_mut().zip(&a) {
                *s = s.sub(Complex::new(ai, 0.0));
            }
            cmat_inverse_with_scratch(&sys, n, &mut work, &mut inv)
                .ok_or(GfdnError::SingularAtBin(q))?;
            // y = G^{-1} b(x,z).
            if !sabotage {
                y.fill(Complex::ZERO);
            }
            for i in 0..n {
                let bi = self.b[i / self.np][i % self.np] * g_in[i / self.np];
                if bi == 0.0 {
                    continue;
                }
                for j in 0..n {
                    y[j] = y[j].add(inv[j * n + i].scale(bi));
                }
            }
            let mut h = Complex::ZERO;
            for i in 0..n {
                let ci = self.c[i / self.np][i % self.np] * g_out[i / self.np];
                h = h.add(y[i].scale(ci));
            }
            out.push(h);
        }
        Ok(out)
    }

    /// Impulse response of one band, Eq. (23) for a single `b`.
    pub fn band_ir(&self, band: usize) -> Result<Vec<f64>, GfdnError> {
        let bins = self.band_transfer(band)?;
        Ok(irfft(&bins, self.cfg.n_ir))
    }

    /// Full transfer function: `Σ_b H_b(z) + d(z)`, Eq. (1) with the band
    /// decomposition of Eq. (23).
    pub fn transfer(&self) -> Result<Vec<Complex>, GfdnError> {
        let last_band_only = sabotage_gfdn_transfer_band();
        let mut out = vec![Complex::ZERO; self.n_bins()];
        for band in 0..self.n_bands {
            if last_band_only && band + 1 != self.n_bands {
                continue;
            }
            for (o, h) in out.iter_mut().zip(self.band_transfer(band)?) {
                *o = o.add(h);
            }
        }
        self.add_direct_path(&mut out);
        Ok(out)
    }

    /// CPU-only full transfer function. This never calls the GPU shim, so it is
    /// the reference the trainer differentiates and the GPU port is compared
    /// against.
    pub fn transfer_cpu(&self) -> Result<Vec<Complex>, GfdnError> {
        let ones = vec![1.0_f64; self.g];
        let mut out = vec![Complex::ZERO; self.n_bins()];
        for band in 0..self.n_bands {
            for (o, h) in out
                .iter_mut()
                .zip(self.band_transfer_cpu(band, &ones, &ones)?)
            {
                *o = o.add(h);
            }
        }
        self.add_direct_path(&mut out);
        Ok(out)
    }

    /// Full impulse response, the inverse DFT of [`Self::transfer`].
    ///
    /// This is the offline entry point: it returns all `n_ir` samples in one
    /// call and keeps no streaming state. Realtime tails use
    /// `ScatteringFdn::tick` or pre-rendered IR convolution instead.
    pub fn ir(&self) -> Result<Vec<f64>, GfdnError> {
        let mut out = irfft(&self.transfer()?, self.cfg.n_ir);
        // ABRAS_SABOTAGE_GFDN_OFFLINE=1 emulates a block-streaming shape.
        if sabotage_gfdn_offline() {
            out.truncate(self.cfg.n_ir / 2);
        }
        Ok(out)
    }

    /// CPU-only impulse response, the inverse DFT of [`Self::transfer_cpu`].
    pub fn ir_cpu(&self) -> Result<Vec<f64>, GfdnError> {
        Ok(irfft(&self.transfer_cpu()?, self.cfg.n_ir))
    }

    /// Add the direct-path spectrum `d(z)` of Eq. (1) to `out`.
    pub(super) fn add_direct_path(&self, out: &mut [Complex]) {
        if self.cfg.direct_path.is_empty() {
            return;
        }
        let plan = FftPlan::new(self.cfg.n_ir);
        let mut padded = vec![0.0_f64; self.cfg.n_ir];
        padded[..self.cfg.direct_path.len()].copy_from_slice(&self.cfg.direct_path);
        let mut scratch = vec![Complex::ZERO; self.cfg.n_ir];
        let mut spec = vec![Complex::ZERO; self.n_bins()];
        plan.rfft(&padded, &mut scratch, &mut spec);
        for (o, d) in out.iter_mut().zip(spec) {
            *o = o.add(d);
        }
    }

    /// Spectral colouration loss of each group, Eq. (19):
    /// `L_k = (1/Q) Σ_q (|c_kᵀ(D_mk⁻¹(ω_q) − A_kk)⁻¹ b_k| − 1)²`,
    /// evaluated on the lossless prototype (`Γ = I`).
    ///
    /// `A_kk = Φ_kk M_k²` is the diagonal block of Eq. (3), i.e. the feedback
    /// matrix of the group that is actually synthesised; see the module note
    /// on Eq. (19)'s printed `M_k`.
    pub fn spectral_losses(&self) -> Result<Vec<f64>, GfdnError> {
        let nb = self.n_bins();
        let inv_q = 1.0 / nb as f64;
        let printed_m = sabotage_gfdn_spectral();
        let mut out = Vec::with_capacity(self.g);
        for k in 0..self.g {
            let m2 = if printed_m {
                self.m[k].clone()
            } else {
                rmat_mul(&self.m[k], &self.m[k], self.np)
            };
            let coupling = self.phi[k * self.g + k];
            let mut loss = 0.0_f64;
            for q in 0..nb {
                let z = self.z_at(q);
                let mut sys = vec![Complex::ZERO; self.np * self.np];
                for i in 0..self.np {
                    sys[i * self.np + i] = cpow(z, self.cfg.delays[k][i]);
                    for j in 0..self.np {
                        sys[i * self.np + j] = sys[i * self.np + j]
                            .sub(Complex::new(coupling * m2[i * self.np + j], 0.0));
                    }
                }
                let inv = cmat_inverse(&sys, self.np).ok_or(GfdnError::SingularAtBin(q))?;
                let mut y = vec![Complex::ZERO; self.np];
                for i in 0..self.np {
                    for j in 0..self.np {
                        y[i] = y[i].add(inv[i * self.np + j].scale(self.b[k][j]));
                    }
                }
                let mut h = Complex::ZERO;
                for i in 0..self.np {
                    h = h.add(y[i].scale(self.c[k][i]));
                }
                let d = h.norm() - 1.0;
                loss += inv_q * d * d;
            }
            out.push(loss);
        }
        Ok(out)
    }

    /// Sparsity loss of each group, as implemented by the reference code:
    /// `(N'√N' − Σ_ij |M_k(i,j)|) / (N'(√N' − 1))` — identity → 1,
    /// Hadamard → 0, bounded to `[0, 1]`.
    ///
    /// The GFDN paper's Eq. (20) prints the denominator as `N'√N' − 1`, but
    /// both reference implementations (`gdalsanto/diff-fdn-colorless`,
    /// `orchidas/DiffGFDN`, `sparsity_loss.forward`) divide by
    /// `N(√N − 1)`; the reference code is what this port follows. With
    /// `N'√N' − 1` the identity matrix would score `4/7` at `N' = 4` instead
    /// of `1`, so the two forms are not interchangeable.
    ///
    /// The denominator is zero for `N' = 1`, where the loss is undefined; that
    /// case returns zero for every group.
    #[must_use]
    pub fn sparsity_losses(&self) -> Vec<f64> {
        if self.np < 2 {
            return vec![0.0_f64; self.g];
        }
        let np = self.np as f64;
        let denom = sparsity_denominator(self.np);
        self.m
            .iter()
            .map(|mk| (np * np.sqrt() - mk.iter().map(|v| v.abs()).sum::<f64>()) / denom)
            .collect()
    }
}

/// Denominator `N'(√N' − 1)` shared by the sparsity loss and its gradient.
///
/// Both reference implementations use this form (not the `N'√N' − 1` printed
/// in the GFDN paper's Eq. 20); see [`Gfdn::sparsity_losses`].
#[must_use]
pub(crate) fn sparsity_denominator(n: usize) -> f64 {
    if sabotage_gfdn_sparsity() {
        n as f64 * (n as f64).sqrt() - 1.0
    } else {
        n as f64 * ((n as f64).sqrt() - 1.0)
    }
}

/// `S = W_Tr − W_Trᵀ`, the skew-symmetric argument of Eq. (15).
fn skew_paper(w: &[f64], n: usize) -> Vec<f64> {
    let mut s = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let v = w[i * n + j];
            s[i * n + j] = v;
            s[j * n + i] = -v;
        }
    }
    s
}

/// `z^e` for a non-negative integer exponent by binary exponentiation.
fn cpow(z: Complex, mut e: usize) -> Complex {
    let mut acc = Complex::ONE;
    let mut base = z;
    while e > 0 {
        if e & 1 == 1 {
            acc = acc.mul(base);
        }
        base = base.mul(base);
        e >>= 1;
    }
    acc
}

/// CPU evaluation of the generic per-bin FDN system shared by [`DiffFdn`],
/// [`Gfdn`] and `crates/abras-cuda/kernels/fdn_bins.cu`.
///
/// `S_ij(q) = δ_ij · z_q^{delays[i]} · diag_scale[i] − a_eff[i][j]`,
/// `y = S^{-1} b`, `H_i = c_i y_i`, `z_q = exp(j π q / (n_ir/2))`. With
/// `sum_channels` the single output is `Σ_i H_i`; otherwise all `n` channels
/// are returned interleaved per bin. This is the CPU peer of
/// [`crate::try_run_fdn_bin_transfer_gpu`]: the kernel reproduces
/// [`cmat_inverse`] op-for-op (same pivot rule, same eliminate order), so the
/// two agree to the kernel parity tolerance rather than bit-for-bit.
///
/// [`DiffFdn`]: super::diff::DiffFdn
#[allow(clippy::too_many_arguments)]
pub fn fdn_bin_response_cpu(
    n_ir: usize,
    delays: &[usize],
    diag_scale: &[f64],
    a_eff: &[f64],
    b: &[f64],
    c: &[f64],
    bins: &[usize],
    sum_channels: bool,
) -> Result<Vec<Complex>, String> {
    let n = delays.len();
    if n == 0 {
        return Err("FDN response needs at least one delay line".into());
    }
    if n > 32 {
        return Err(format!("FDN response supports at most 32 lines, got {n}"));
    }
    if diag_scale.len() != n || b.len() != n || c.len() != n {
        return Err("FDN response input length mismatch".into());
    }
    if a_eff.len() != n * n {
        return Err(format!(
            "FDN feedback matrix must be {n}x{n}, got {} entries",
            a_eff.len()
        ));
    }
    if n_ir < 2 || !n_ir.is_power_of_two() {
        return Err("FDN response needs a power-of-two n_ir >= 2".into());
    }
    let half = (n_ir / 2) as f64;
    let n_out = if sum_channels { 1 } else { n };
    let mut out = Vec::with_capacity(bins.len() * n_out);
    for &q in bins {
        if q > n_ir / 2 {
            return Err(format!(
                "FDN response bin {q} is outside the half-spectrum 0..={}",
                n_ir / 2
            ));
        }
        let z = Complex::from_polar(1.0, core::f64::consts::PI * q as f64 / half);
        let mut sys = vec![Complex::ZERO; n * n];
        for i in 0..n {
            sys[i * n + i] = cpow(z, delays[i]).scale(diag_scale[i]);
        }
        for (s, &ai) in sys.iter_mut().zip(a_eff) {
            *s = s.sub(Complex::new(ai, 0.0));
        }
        let inv =
            cmat_inverse(&sys, n).ok_or_else(|| format!("FDN system is singular at bin {q}"))?;
        // y = X b, accumulated in the same order as the kernel.
        let mut y = vec![Complex::ZERO; n];
        for i in 0..n {
            let bi = b[i];
            if bi == 0.0 {
                continue;
            }
            for j in 0..n {
                y[j] = y[j].add(inv[j * n + i].scale(bi));
            }
        }
        if sum_channels {
            let mut h = Complex::ZERO;
            for i in 0..n {
                h = h.add(y[i].scale(c[i]));
            }
            out.push(h);
        } else {
            for i in 0..n {
                out.push(y[i].scale(c[i]));
            }
        }
    }
    Ok(out)
}

/// Inverse real FFT of a half-spectrum into `n_ir` samples.
fn irfft(bins: &[Complex], n_ir: usize) -> Vec<f64> {
    let plan = FftPlan::new(n_ir);
    let mut scratch = vec![Complex::ZERO; n_ir];
    let mut out = vec![0.0_f64; n_ir];
    plan.irfft(bins, &mut scratch, &mut out);
    out
}

// ---------------------------------------------------------------------------
// Loss functions, Eqs. (17)–(20).
// ---------------------------------------------------------------------------

/// Energy decay curve in decibels, Eq. (18):
/// `EDC(n) = 10 log10(Σ_{l=n}^{Q-1} h²(l))`.
#[must_use]
pub fn edc_db(ir: &[f64]) -> Vec<f64> {
    let forward = sabotage_gfdn_edc();
    let mut tail = 0.0_f64;
    let mut out = vec![0.0_f64; ir.len()];
    if forward {
        for n in 0..ir.len() {
            tail += ir[n] * ir[n];
            out[n] = 10.0 * tail.max(f64::MIN_POSITIVE).log10();
        }
    } else {
        for n in (0..ir.len()).rev() {
            tail += ir[n] * ir[n];
            out[n] = 10.0 * tail.max(f64::MIN_POSITIVE).log10();
        }
    }
    out
}

/// EDC loss, Eq. (18): `(1/Q) Σ_n |EDC_target(n) − EDC_pred(n)|`.
///
/// An empty input has no terms, so the loss is zero — the same convention as
/// [`edc_loss_masked`] with an all-false mask and [`edr_loss`] with an
/// all-zero target.
pub fn edc_loss(target: &[f64], pred: &[f64]) -> Result<f64, GfdnError> {
    if target.len() != pred.len() {
        return Err(GfdnError::LengthMismatch);
    }
    if target.is_empty() {
        return Ok(0.0);
    }
    let a = edc_db(target);
    let b = edc_db(pred);
    Ok(a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum::<f64>() / a.len() as f64)
}

/// EDC loss with the paper's Bernoulli time-index masking: only indices with
/// `keep[n] == true` contribute. The mask is supplied by the caller so that
/// the loss itself is deterministic.
pub fn edc_loss_masked(target: &[f64], pred: &[f64], keep: &[bool]) -> Result<f64, GfdnError> {
    if target.len() != pred.len() || keep.len() != target.len() {
        return Err(GfdnError::LengthMismatch);
    }
    let a = edc_db(target);
    let b = edc_db(pred);
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for n in 0..a.len() {
        if keep[n] {
            sum += (a[n] - b[n]).abs();
            count += 1;
        }
    }
    Ok(if count == 0 { 0.0 } else { sum / count as f64 })
}

/// Frame layout shared by the EDR STFTs: a periodic Hann window of `frame`
/// samples, a hop of `frame / 2`, and the signal zero-padded up to the next
/// hop multiple. The authors' reference implementation does exactly this
/// (`get_stft_torch` in `diff_gfdn/losses.py`: `if time_samps % hop_size != 0`
/// then `F.pad(...)` before `torch.stft(..., center=False)`), so no sample of
/// the IR is dropped. `frame` must be a power of two of at least 8 and
/// `len >= frame`. Returns `(hop, frames)`.
pub(crate) fn stft_layout(len: usize, frame: usize) -> Result<(usize, usize), GfdnError> {
    if frame < 8 || !frame.is_power_of_two() || len < frame {
        return Err(GfdnError::InvalidConfig);
    }
    let hop = frame / 2;
    let padded = if sabotage_gfdn_stft_truncate() {
        len - len % hop
    } else {
        len.div_ceil(hop) * hop
    };
    Ok((hop, 1 + (padded - frame) / hop))
}

/// Short-time Fourier transform power, used by the EDR loss.
///
/// The paper defines the EDR from the STFT of the impulse response but leaves
/// the window and hop to its reference implementation; [`stft_layout`] fixes
/// both and zero-pads the final partial hop instead of truncating it. Returns
/// `[frame][bin]` power.
pub fn stft_power(ir: &[f64], frame: usize) -> Result<Vec<Vec<f64>>, GfdnError> {
    let (hop, frames) = stft_layout(ir.len(), frame)?;
    let window: Vec<f64> = (0..frame)
        .map(|n| {
            let x = 2.0 * core::f64::consts::PI * n as f64 / frame as f64;
            0.5 - 0.5 * x.cos()
        })
        .collect();
    let plan = FftPlan::new(frame);
    let mut scratch = vec![Complex::ZERO; frame];
    let mut spec = vec![Complex::ZERO; frame / 2 + 1];
    let mut out = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut buf = vec![0.0_f64; frame];
        for n in 0..frame {
            let idx = f * hop + n;
            buf[n] = if idx < ir.len() { ir[idx] } else { 0.0 } * window[n];
        }
        plan.rfft(&buf, &mut scratch, &mut spec);
        out.push(spec.iter().map(|v| v.norm_sq()).collect());
    }
    Ok(out)
}

/// Energy decay relief in decibels, Eq. (17):
/// `EDR(k,j) = 10 log10(Σ_{τ=j}^{J-1} |H(k,τ)|²)`, indexed `[bin][frame]`.
pub fn edr_db(ir: &[f64], frame: usize) -> Result<Vec<Vec<f64>>, GfdnError> {
    let power = stft_power(ir, frame)?;
    let bins = power[0].len();
    let frames = power.len();
    let db_scale = if sabotage_gfdn_edr() { 5.0 } else { 10.0 };
    let mut out = vec![vec![0.0_f64; frames]; bins];
    for k in 0..bins {
        let mut tail = 0.0_f64;
        for j in (0..frames).rev() {
            tail += power[j][k];
            out[k][j] = db_scale * tail.max(f64::MIN_POSITIVE).log10();
        }
    }
    Ok(out)
}

/// EDR loss, Eq. (17):
/// `Σ_k Σ_j |EDR(k,j) − ÊDR(k,j)| / Σ_k Σ_j |EDR(k,j)|`.
///
/// `target` and `pred` must have the same length; a mismatch is
/// [`GfdnError::LengthMismatch`] rather than a silent prefix comparison.
pub fn edr_loss(target: &[f64], pred: &[f64], frame: usize) -> Result<f64, GfdnError> {
    if target.len() != pred.len() {
        return Err(GfdnError::LengthMismatch);
    }
    let a = edr_db(target, frame)?;
    let b = edr_db(pred, frame)?;
    let frames = a[0].len();
    let bins = a.len();
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for k in 0..bins {
        for j in 0..frames {
            num += (a[k][j] - b[k][j]).abs();
            den += a[k][j].abs();
        }
    }
    Ok(if den > 0.0 { num / den } else { 0.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Red/green matrix for the invariants in this module. Each row names the
    // `ABRAS_SABOTAGE_GFDN_*` leg (defined at the top of this file) that reds
    // the test; the leg's doc states the perturbation.
    //
    //   band_transfer_cpu_refreshes_its_per_bin_scratch  <- GFDN_SCRATCH
    //   single_group_matches_the_time_domain_recursion   <- GFDN_RECURSION
    //   per_band_absorption_gives_the_requested_t60      <- GFDN_ABSORPTION
    //   two_groups_produce_a_multi_slope_decay           <- GFDN_ABSORPTION
    //   coupled_feedback_follows_eq3_and_...             <- GFDN_COUPLING
    //   non_orthogonal_coupling_is_rejected              <- GFDN_COUPLING_CHECK
    //   spectral_loss_matches_a_hand_computed_...        <- GFDN_SPECTRAL
    //   sparsity_denominator_is_n_sqrt_n_minus_one_...   <- GFDN_SPARSITY
    //   sparsity_loss_is_one_for_identity_...            <- GFDN_SPARSITY
    //   edc_slope_recovers_a_known_exponential           <- GFDN_EDC
    //   edr_shifts_by_twenty_db_under_a_tenth_...        <- GFDN_EDR
    //   gfdn_ir_is_a_one_shot_offline_synthesis          <- GFDN_OFFLINE

    fn small_cfg(delays: Vec<Vec<usize>>, t60: Vec<Vec<f64>>, n_ir: usize) -> GfdnConfig {
        GfdnConfig {
            delays,
            t60,
            sample_rate: 48_000.0,
            n_ir,
            phi: Vec::new(),
            direct_path: Vec::new(),
            seed: 7,
        }
    }

    /// Direct time-domain recursion of Eq. (1):
    /// `s_i[n] = γ_i (Σ_j A_ij s_j[n−m_i] + b_i δ[n−m_i])`, `y = Σ_i c_i s_i`.
    fn time_domain_ir(
        a: &[f64],
        gamma: &[f64],
        b: &[f64],
        c: &[f64],
        delays: &[usize],
        n_ir: usize,
    ) -> Vec<f64> {
        let n = delays.len();
        let mut s = vec![0.0_f64; n_ir * n];
        let mut y = vec![0.0_f64; n_ir];
        for t in 0..n_ir {
            for i in 0..n {
                let mi = delays[i];
                if t < mi {
                    continue;
                }
                let base = (t - mi) * n;
                let mut acc = 0.0_f64;
                for j in 0..n {
                    acc += a[i * n + j] * s[base + j];
                }
                if t == mi {
                    acc += b[i];
                }
                s[t * n + i] = gamma[i] * acc;
            }
            let mut out = 0.0_f64;
            for i in 0..n {
                out += c[i] * s[t * n + i];
            }
            y[t] = out;
        }
        y
    }

    fn max_abs(v: &[f64]) -> f64 {
        v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
    }

    /// T60 from the EDC by least squares between two dB levels **relative to
    /// `EDC(0)`** (the EDC is not normalized to 0 dB).
    fn t60_from_edc(ir: &[f64], fs: f64, lo_db: f64, hi_db: f64) -> f64 {
        let e = edc_db(ir);
        let start = e[0];
        let lo = start + lo_db;
        let hi = start + hi_db;
        let n0 = e
            .iter()
            .position(|&v| v <= lo)
            .expect("EDC reaches the low level");
        let n1 = e
            .iter()
            .rposition(|&v| v >= hi)
            .expect("EDC reaches the high level");
        let mut count = 0.0_f64;
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        let mut sxx = 0.0_f64;
        let mut sxy = 0.0_f64;
        for (offset, &y) in e[n0..=n1].iter().enumerate() {
            let x = (n0 + offset) as f64;
            count += 1.0;
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
        }
        let slope = (count * sxy - sx * sy) / (count * sxx - sx * sx);
        -60.0 / (slope * fs)
    }

    #[test]
    fn single_group_matches_the_time_domain_recursion() {
        let _fdn_lock = crate::cuda_test_policy::fdn_stage_test_lock();
        // Short T60 so the 1024-sample IR captures the whole tail: the tail at
        // n_ir is exp(-6.91 * 1024 / 240) ~ 2e-13 and does not alias.
        let cfg = small_cfg(vec![vec![29, 37, 43, 53]], vec![vec![0.005]], 1024);
        let net = Gfdn::new(cfg).unwrap();
        let a = net.feedback_matrix();
        let gamma: Vec<f64> = net.gamma(0).concat();
        let b: Vec<f64> = net.b.concat();
        let c: Vec<f64> = net.c.concat();
        let delays: Vec<usize> = net.cfg.delays.concat();
        let y = time_domain_ir(&a, &gamma, &b, &c, &delays, 1024);

        let h = net.band_transfer(0).unwrap();
        let spec = crate::fft::rfft(&y);
        assert_eq!(spec.len(), h.len());
        let scale = max_abs(&y).max(1.0);
        let mut err = 0.0_f64;
        for (s, hk) in spec.iter().zip(&h) {
            err = err.max(s.sub(*hk).norm());
        }
        assert!(err < 1e-9 * scale, "transfer mismatch: {err:e}");

        let ir = net.band_ir(0).unwrap();
        let time_err = ir
            .iter()
            .zip(&y)
            .fold(0.0_f64, |m, (x, z)| m.max((x - z).abs()));
        assert!(time_err < 1e-9 * scale, "IR mismatch: {time_err:e}");
    }

    /// `band_transfer_cpu` must refresh its hoisted per-bin scratch every bin:
    /// the optimised path must be bit-identical to the pre-hoist algorithm,
    /// which builds a fresh system matrix and output vector per bin and inverts
    /// through the allocating [`cmat_inverse`].
    /// `ABRAS_SABOTAGE_GFDN_SCRATCH=1` skips the per-bin zeroing and reds
    /// this test.
    #[test]
    fn band_transfer_cpu_refreshes_its_per_bin_scratch() {
        let mut cfg = small_cfg(
            vec![vec![29, 37], vec![43, 53]],
            vec![vec![0.05, 0.08], vec![0.06, 0.09]],
            512,
        );
        // Orthogonal group coupling with off-diagonal terms, so a stale system
        // matrix changes the inverse relative to the freshly built one.
        let (c, s) = (0.8_f64, 0.6_f64);
        cfg.phi = vec![c, -s, s, c];
        let net = Gfdn::new(cfg).unwrap();
        let g_in = vec![1.0; net.g];
        let g_out = vec![1.0; net.g];
        let got = net.band_transfer_cpu(1, &g_in, &g_out).expect("transfer");

        // Reference: the wave-12 per-bin allocation path, bit for bit.
        let gamma = net.gamma(1);
        let a = net.feedback_matrix();
        let n = net.n;
        let mut want = Vec::with_capacity(net.n_bins());
        for q in 0..net.n_bins() {
            let z = net.z_at(q);
            let mut sys = vec![Complex::ZERO; n * n];
            for k in 0..net.g {
                for i in 0..net.np {
                    let idx = k * net.np + i;
                    sys[idx * n + idx] = cpow(z, net.cfg.delays[k][i]).scale(1.0 / gamma[k][i]);
                }
            }
            for (s, &ai) in sys.iter_mut().zip(&a) {
                *s = s.sub(Complex::new(ai, 0.0));
            }
            let inv = cmat_inverse(&sys, n).expect("invertible");
            let mut y = vec![Complex::ZERO; n];
            for i in 0..n {
                let bi = net.b[i / net.np][i % net.np] * g_in[i / net.np];
                if bi == 0.0 {
                    continue;
                }
                for j in 0..n {
                    y[j] = y[j].add(inv[j * n + i].scale(bi));
                }
            }
            let mut h = Complex::ZERO;
            for i in 0..n {
                let ci = net.c[i / net.np][i % net.np] * g_out[i / net.np];
                h = h.add(y[i].scale(ci));
            }
            want.push(h);
        }

        assert_eq!(got.len(), want.len());
        let mut mismatch = 0usize;
        for (x, y) in got.iter().zip(&want) {
            if x.re.to_bits() != y.re.to_bits() || x.im.to_bits() != y.im.to_bits() {
                mismatch += 1;
            }
        }
        assert_eq!(
            mismatch, 0,
            "band_transfer_cpu diverged from the per-bin allocation path"
        );
    }

    #[test]
    fn per_band_absorption_gives_the_requested_t60() {
        let cfg = small_cfg(
            vec![vec![29, 37, 43, 53]],
            vec![vec![0.10, 0.20, 0.40]],
            32_768,
        );
        let net = Gfdn::new(cfg).unwrap();
        let mut measured = Vec::new();
        for band in 0..3 {
            // Eq. (2) exactly.
            let gamma = net.gamma(band);
            for (i, &m) in net.cfg.delays[0].iter().enumerate() {
                let expect = (-T60_CONSTANT * m as f64 / (48_000.0 * net.cfg.t60[0][band])).exp();
                assert!((gamma[0][i] - expect).abs() < 1e-15);
            }
            let ir = net.band_ir(band).unwrap();
            let t60 = t60_from_edc(&ir, 48_000.0, -5.0, -25.0);
            measured.push(t60);
            let target = net.cfg.t60[0][band];
            assert!(
                (t60 - target).abs() / target < 0.05,
                "band {band}: measured {t60:.4} s, target {target:.4} s"
            );
        }
        assert!(measured[0] < measured[1] && measured[1] < measured[2]);
    }

    #[test]
    fn two_groups_produce_a_multi_slope_decay() {
        let _fdn_lock = crate::cuda_test_policy::fdn_stage_test_lock();
        let mut cfg = small_cfg(
            vec![vec![29, 37, 43, 53], vec![31, 41, 47, 59]],
            vec![vec![0.10], vec![0.40]],
            32_768,
        );
        cfg.seed = 11;
        let mut net = Gfdn::new(cfg).unwrap();
        // Give the fast group 16x the energy of the slow one (amplitude 4x
        // per line), so the EDC starts on the fast slope and transitions to
        // the slow slope near -12 dB.
        for i in 0..4 {
            net.b[0][i] = 2.0;
            net.c[0][i] = 2.0;
            net.b[1][i] = 0.5;
            net.c[1][i] = 0.5;
        }
        // Decoupled groups add in the transfer function.
        let all = net.band_transfer(0).unwrap();
        let g0 = net
            .band_transfer_with_gains(0, &[1.0, 0.0], &[1.0, 0.0])
            .unwrap();
        let g1 = net
            .band_transfer_with_gains(0, &[0.0, 1.0], &[0.0, 1.0])
            .unwrap();
        for q in 0..all.len() {
            let sum = g0[q].add(g1[q]);
            assert!(sum.sub(all[q]).norm() < 1e-12);
        }
        let ir = net.ir().unwrap();
        // The early EDC follows the fast group (T60 = 0.10 s); once its
        // 16x-larger energy has decayed, the slow group (0.40 s) dominates.
        let early = t60_from_edc(&ir, 48_000.0, -1.0, -8.0);
        let late = t60_from_edc(&ir, 48_000.0, -25.0, -40.0);
        assert!(early < 0.18, "early T60 {early:.3} s");
        assert!(late > 0.30, "late T60 {late:.3} s");
        assert!(late > 2.0 * early, "early {early:.3}, late {late:.3}");
    }

    #[test]
    fn coupled_feedback_follows_eq3_and_the_time_domain_recursion() {
        let _fdn_lock = crate::cuda_test_policy::fdn_stage_test_lock();
        let theta = 0.4_f64;
        let (s, c) = theta.sin_cos();
        let mut cfg = small_cfg(
            vec![vec![13, 19], vec![23, 29]],
            vec![vec![0.004], vec![0.004]],
            1024,
        );
        cfg.phi = vec![c, -s, s, c];
        let net = Gfdn::new(cfg).unwrap();

        // Block structure: A_11 = phi00 M1², A_12 = phi01 M1 M2, etc.
        let a = net.feedback_matrix();
        let m1m2 = rmat_mul(&net.m[0], &net.m[1], 2);
        let m2m1 = rmat_mul(&net.m[1], &net.m[0], 2);
        let m1sq = rmat_mul(&net.m[0], &net.m[0], 2);
        let m2sq = rmat_mul(&net.m[1], &net.m[1], 2);
        let blocks = [
            (0, 0, c, &m1sq),
            (0, 1, -s, &m1m2),
            (1, 0, s, &m2m1),
            (1, 1, c, &m2sq),
        ];
        for (k, l, phi, mm) in blocks {
            for i in 0..2 {
                for j in 0..2 {
                    let got = a[(k * 2 + i) * 4 + (l * 2 + j)];
                    assert!((got - phi * mm[i * 2 + j]).abs() < 1e-15);
                }
            }
        }

        // Full coupled transfer against the recursion with the same A.
        let gamma: Vec<f64> = net.gamma(0).concat();
        let b: Vec<f64> = net.b.concat();
        let cg: Vec<f64> = net.c.concat();
        let delays: Vec<usize> = net.cfg.delays.concat();
        let y = time_domain_ir(&a, &gamma, &b, &cg, &delays, 1024);
        let h = net.band_transfer(0).unwrap();
        let spec = crate::fft::rfft(&y);
        let scale = max_abs(&y).max(1.0);
        let mut err = 0.0_f64;
        for (sv, hv) in spec.iter().zip(&h) {
            err = err.max(sv.sub(*hv).norm());
        }
        assert!(err < 1e-9 * scale, "coupled mismatch: {err:e}");

        // Coupling changes the response.
        let mut decoupled = net.clone();
        decoupled.phi = vec![1.0, 0.0, 0.0, 1.0];
        let di = decoupled.ir().unwrap();
        let ci = net.ir().unwrap();
        let diff = ci
            .iter()
            .zip(&di)
            .fold(0.0_f64, |m, (x, z)| m.max((x - z).abs()));
        assert!(diff > 1e-3 * max_abs(&di), "coupling had no effect");
    }

    #[test]
    fn non_orthogonal_coupling_is_rejected() {
        // One `t60` row per group: a single row would already be rejected by
        // the shape check, and the assertion below would then pass without
        // ever reaching the unitarity check (the
        // `ABRAS_SABOTAGE_GFDN_COUPLING_CHECK` leg reds it only with the
        // shapes right).
        let mut cfg = small_cfg(vec![vec![13], vec![17]], vec![vec![0.1], vec![0.1]], 256);
        cfg.phi = vec![1.0, 0.5, 0.0, 1.0];
        assert_eq!(Gfdn::new(cfg).unwrap_err(), GfdnError::InvalidConfig);
    }

    #[test]
    fn spectral_loss_matches_a_hand_computed_two_by_two_inverse() {
        // N' = 2, b = c = [1, 0], so H = (G^{-1})_00 = g11 / det(G) with
        // G = diag(z^{m0}, z^{m1}) - M². This is Eq. (19) written out.
        let cfg = small_cfg(vec![vec![3, 5]], vec![vec![0.1]], 256);
        let mut net = Gfdn::new(cfg).unwrap();
        net.w[0] = vec![0.0, 0.4, 0.0, 0.0];
        net.m[0] = expm_skew(&skew_paper(&net.w[0], 2), 2);
        net.b[0] = vec![1.0, 0.0];
        net.c[0] = vec![1.0, 0.0];
        let m2 = rmat_mul(&net.m[0], &net.m[0], 2);

        let nb = net.n_bins();
        let mut expected = 0.0_f64;
        for q in 0..nb {
            let z = net.z_at(q);
            let g00 = cpow(z, 3).sub(Complex::new(m2[0], 0.0));
            let g01 = Complex::new(-m2[1], 0.0);
            let g10 = Complex::new(-m2[2], 0.0);
            let g11 = cpow(z, 5).sub(Complex::new(m2[3], 0.0));
            let det = g00.mul(g11).sub(g01.mul(g10));
            let h = g11.div(det);
            let d = h.norm() - 1.0;
            expected += d * d / nb as f64;
        }
        let got = net.spectral_losses().unwrap()[0];
        assert!(
            (got - expected).abs() < 1e-12,
            "got {got}, expected {expected}"
        );

        // With M (not M²) the value differs, so the test discriminates the
        // diagonal block of Eq. (3) from the printed M of Eq. (19).
        let mut alt = 0.0_f64;
        for q in 0..nb {
            let z = net.z_at(q);
            let mk = &net.m[0];
            let g00 = cpow(z, 3).sub(Complex::new(mk[0], 0.0));
            let g01 = Complex::new(-mk[1], 0.0);
            let g10 = Complex::new(-mk[2], 0.0);
            let g11 = cpow(z, 5).sub(Complex::new(mk[3], 0.0));
            let det = g00.mul(g11).sub(g01.mul(g10));
            let h = g11.div(det);
            let d = h.norm() - 1.0;
            alt += d * d / nb as f64;
        }
        assert!((alt - got).abs() > 1e-6, "M and M² losses coincide");
    }

    /// The reference implementations (`gdalsanto/diff-fdn-colorless`,
    /// `orchidas/DiffGFDN`) divide by `N(√N − 1)`; the paper's Eq. (20) prints
    /// `N√N − 1`. Pin the two sizes the audit names.
    #[test]
    fn sparsity_denominator_is_n_sqrt_n_minus_one_at_n4_and_n8() {
        let d4 = sparsity_denominator(4);
        assert!((d4 - 4.0).abs() < 1e-15, "N=4 denominator {d4}");
        assert!(
            (d4 - 7.0).abs() > 1.0,
            "N=4 is the paper form, not the reference"
        );
        let d8 = sparsity_denominator(8);
        assert!(
            (d8 - 14.627_416_997_969_522).abs() < 1e-12,
            "N=8 denominator {d8}"
        );
        assert!(
            (d8 - 21.627_416_997_969_522).abs() > 1.0,
            "N=8 is the paper form, not the reference"
        );
    }

    #[test]
    fn sparsity_loss_is_one_for_identity_and_zero_for_hadamard() {
        let cfg = small_cfg(vec![vec![3, 5, 7, 11]], vec![vec![0.1]], 128);
        let mut net = Gfdn::new(cfg).unwrap();
        net.m[0] = vec![
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        let identity = net.sparsity_losses()[0];
        assert!((identity - 1.0).abs() < 1e-15, "identity N=4 {identity}");

        let cfg8 = small_cfg(vec![vec![2, 3, 5, 7, 11, 13, 17, 19]], vec![vec![0.1]], 128);
        let mut net8 = Gfdn::new(cfg8).unwrap();
        let mut id8 = vec![0.0_f64; 64];
        for i in 0..8 {
            id8[i * 8 + i] = 1.0;
        }
        net8.m[0] = id8;
        let identity8 = net8.sparsity_losses()[0];
        assert!((identity8 - 1.0).abs() < 1e-15, "identity N=8 {identity8}");

        net.m[0] = vec![
            0.5, 0.5, 0.5, 0.5, //
            0.5, -0.5, 0.5, -0.5, //
            0.5, 0.5, -0.5, -0.5, //
            0.5, -0.5, -0.5, 0.5,
        ];
        let hadamard = net.sparsity_losses()[0];
        assert!(hadamard.abs() < 1e-15, "Hadamard {hadamard}");
    }

    #[test]
    fn edc_slope_recovers_a_known_exponential() {
        let fs = 48_000.0_f64;
        let t60 = 0.1_f64;
        let n = 48_000usize;
        let a = (-T60_CONSTANT / (fs * t60)).exp();
        let mut ir = vec![0.0_f64; n];
        let mut amp = 1.0_f64;
        for v in &mut ir {
            *v = amp;
            amp *= a;
        }
        let e = edc_db(&ir);
        // The residual tail beyond n is exp(-13.82 * 43_000 / 4800) ~ 1e-54.
        // The rate follows the paper's 6.91 constant, not exactly ln(1000)
        // (6.9078), so the expectation is derived from `a` itself.
        for &(n1, n2) in &[(1_000usize, 5_000usize), (2_000, 20_000)] {
            let expected = -20.0 * (n2 - n1) as f64 * a.log10();
            let got = e[n1] - e[n2];
            assert!(
                (got - expected).abs() < 1e-6,
                "EDC slope: got {got} dB, expected {expected} dB"
            );
        }
        // A 0.1x amplitude scaling shifts the EDC by exactly -20 dB.
        let scaled: Vec<f64> = ir.iter().map(|v| 0.1 * v).collect();
        let loss = edc_loss(&ir, &scaled).unwrap();
        assert!((loss - 20.0).abs() < 1e-9, "EDC loss {loss}");
        let keep = vec![true; n];
        assert!((edc_loss_masked(&ir, &scaled, &keep).unwrap() - 20.0).abs() < 1e-9);
    }

    #[test]
    fn edr_shifts_by_twenty_db_under_a_tenth_amplitude_scale() {
        let n = 4096usize;
        let mut ir = vec![0.0_f64; n];
        let mut env = 1.0_f64;
        for (i, v) in ir.iter_mut().enumerate() {
            *v = env * (i as f64 * 0.1).sin();
            if i % 64 == 63 {
                env *= 0.5;
            }
        }
        let frame = 256usize;
        let a = edr_db(&ir, frame).unwrap();
        let scaled: Vec<f64> = ir.iter().map(|v| 0.1 * v).collect();
        let b = edr_db(&scaled, frame).unwrap();
        assert_eq!(a.len(), frame / 2 + 1);
        let mut max_err = 0.0_f64;
        for k in 0..a.len() {
            for j in 0..a[k].len() {
                max_err = max_err.max((a[k][j] - b[k][j] - 20.0).abs());
            }
        }
        assert!(max_err < 1e-9, "EDR shift error {max_err:e}");
        assert_eq!(edr_loss(&ir, &ir, frame).unwrap(), 0.0);
        let loss = edr_loss(&ir, &scaled, frame).unwrap();
        assert!(loss > 0.0);
    }

    /// Validation contract, not a modelling invariant: the EDC loss treats an
    /// empty input as zero terms (not `0/0`), and the EDR loss refuses
    /// mismatched lengths instead of silently comparing prefixes.
    #[test]
    fn loss_functions_validate_their_inputs() {
        assert_eq!(edc_loss(&[], &[]).unwrap(), 0.0);
        assert_eq!(
            edc_loss(&[1.0], &[]).unwrap_err(),
            GfdnError::LengthMismatch
        );
        assert_eq!(
            edr_loss(&[0.0; 8], &[0.0; 9], 8).unwrap_err(),
            GfdnError::LengthMismatch
        );
        assert_eq!(edr_loss(&[0.0; 8], &[0.0; 8], 8).unwrap(), 0.0);
    }

    /// The sabotage predicate accepts only an explicit affirmative; a gate or
    /// profiling matrix that exports every flag as `0`/`false`/empty must not
    /// perturb a green run.
    #[test]
    fn sabotage_flag_semantics_require_an_explicit_affirmative() {
        for on in [Some("1"), Some("true")] {
            assert!(sabotage_flag_enabled(on), "{on:?} must enable a leg");
        }
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
        ] {
            assert!(!sabotage_flag_enabled(off), "{off:?} must disable a leg");
        }
    }

    /// `Gfdn` is an offline one-shot IR model, not a streaming network: one
    /// call returns the whole `n_ir` response, repeated calls are bit-identical
    /// (no hidden sample state), and a parameter change is heard only when the
    /// whole response is re-synthesized. Realtime, parameter-varying tails use
    /// `ScatteringFdn::tick` or pre-rendered IR convolution instead.
    /// `ABRAS_SABOTAGE_GFDN_OFFLINE=1` truncates `ir` to half length and reds
    /// this test.
    #[test]
    fn gfdn_ir_is_a_one_shot_offline_synthesis() {
        let cfg = small_cfg(vec![vec![29, 37, 43, 53]], vec![vec![0.05]], 1024);
        let mut net = Gfdn::new(cfg.clone()).expect("GFDN");
        let first = net.ir().expect("IR");
        assert_eq!(first.len(), cfg.n_ir, "one call must return the whole IR");
        assert_eq!(
            net.transfer().expect("transfer").len(),
            cfg.n_ir / 2 + 1,
            "the half-spectrum is the whole offline transfer"
        );
        // No hidden streaming state: an unchanged synthesis is bit-identical,
        // and a fresh instance reproduces it.
        assert_eq!(net.ir().expect("IR"), first);
        assert_eq!(
            Gfdn::new(cfg.clone()).expect("GFDN").ir().expect("IR"),
            first
        );
        // Parameters are offline too: changing b is heard only in the next
        // complete synthesis.
        let mut b = net.input_gains().to_vec();
        b[0][0] += 0.1;
        net.set_input_gains(&b).expect("gains");
        assert_ne!(net.ir().expect("IR"), first);
    }
}
