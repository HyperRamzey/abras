//! Differentiable FDN (DiffFDN) for colorless reverberation.
//!
//! Implements the optimization framework of Dal Santo, Prawda, Schlecht and
//! Välimäki (DAFx 2023) and its frequency-batched successor (EURASIP JASMP
//! 2025). The FDN is evaluated by frequency sampling,
//!
//! ```text
//! H_i(z) = c_i · [(D_m(z) − U Γ)^{-1} b]_i ,   Γ = diag(γ^{m_j}),
//! ```
//!
//! with `U = expm(Wᵀ − W)` re-parameterized at every step so the prototype is
//! exactly orthogonal. Gradients are analytic (Wirtinger for the complex
//! responses, forward-mode Fréchet for the matrix exponential), not numerical.
//!
//! Two losses are provided:
//!
//! * [`DiffFdnLoss::Dafx2023`] — eq. (17) of the DAFx paper: an asymmetric
//!   spectral exponent (`p = 2` below unit magnitude, `p = 4` above) plus the
//!   temporal `‖h‖₂ / ‖h‖₁` ratio computed from the zero-padded IDFT.
//! * [`DiffFdnLoss::Eurasip2025`] — eq. (16)/(18): channel-wise plus summed
//!   mean-squared magnitude error, plus the normalized sparsity loss on `U`
//!   that replaces the IDFT (the paper's stated speed-up).
//!
//! Frequency grid: bins `k = 0 … K/2` of a `K`-point real FFT, i.e.
//! `z_k = exp(jπk/(K/2))`. This is the half-spectrum grid, so the IDFT used by
//! the temporal loss is the exact inverse of the sampled response. The papers
//! write `K = 480 000` samples (10 s at 48 kHz); this implementation uses a
//! power of two because the crate's FFT is radix-2, and exposes `n_ir` so the
//! window can be chosen to exceed the target `T60`.

use crate::fft::{Complex, FftPlan};
use crate::room::Pcg64;
use std::f64::consts::PI;

use super::linalg::{cmat_inverse, expm_skew, expm_skew_param_grad, skew_from_upper};

/// Delay set 1 from Table 1 of the DAFx 2023 paper (48 kHz), reused as the
/// only set in the EURASIP 2025 paper.
pub const DAFX_DELAYS_N4: [usize; 4] = [1499, 1889, 2381, 2999];
pub const DAFX_DELAYS_N6: [usize; 6] = [997, 1153, 1327, 1559, 1801, 2099];
pub const DAFX_DELAYS_N8: [usize; 8] = [809, 877, 937, 1049, 1151, 1249, 1373, 1499];

/// Delay set 2 from Table 1 of the DAFx 2023 paper (48 kHz). The short
/// leading delays in the N = 8 set concentrate modes at low frequencies and
/// were used by the authors to test that the optimizer is not tuned to one
/// delay distribution.
pub const DAFX_DELAYS_SET2_N4: [usize; 4] = [797, 839, 2381, 2999];
pub const DAFX_DELAYS_SET2_N6: [usize; 6] = [887, 911, 941, 1699, 1951, 2053];
pub const DAFX_DELAYS_SET2_N8: [usize; 8] = [241, 263, 281, 293, 1193, 1319, 1453, 1597];

/// Which published loss to minimize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffFdnLoss {
    Dafx2023,
    Eurasip2025,
}

/// Errors from configuration or a singular frequency response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FdnError {
    /// A configuration field is outside its valid domain.
    InvalidConfig,
    /// `D − UΓ` was numerically singular at the reported bin.
    SingularAtBin(usize),
}

impl std::fmt::Display for FdnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig => write!(f, "invalid DiffFDN configuration"),
            Self::SingularAtBin(k) => write!(f, "singular DiffFDN response at bin {k}"),
        }
    }
}

impl std::error::Error for FdnError {}

/// Training configuration.
#[derive(Debug, Clone)]
pub struct DiffFdnConfig {
    /// Delay-line lengths in samples (fixed during training).
    pub delays: Vec<usize>,
    /// Gain per sample `γ ∈ (0, 1)`; `T60 = -3 / (fs · log10 γ)`.
    pub gamma: f64,
    pub sample_rate: f64,
    /// Power-of-two IR length `K` used by the IDFT and the frequency grid.
    pub n_ir: usize,
    /// Frequency bins per optimizer step.
    pub batch_bins: usize,
    pub learning_rate: f64,
    /// Weight of the second loss term (`α` in both papers).
    pub alpha: f64,
    pub loss: DiffFdnLoss,
    pub max_epochs: usize,
    /// Evaluate the full-grid temporal loss every this many optimizer steps.
    pub temporal_every: usize,
    pub seed: u64,
}

impl DiffFdnConfig {
    /// The paper's N = 4/6/8 configuration: `fs = 48 kHz`, `γ = 0.9999`
    /// (`T60 = 1.439 s`), `lr = 1e-3`, `K = 2^17` (2.73 s).
    #[must_use]
    pub fn paper(n: usize, loss: DiffFdnLoss) -> Option<Self> {
        let delays = match n {
            4 => DAFX_DELAYS_N4.to_vec(),
            6 => DAFX_DELAYS_N6.to_vec(),
            8 => DAFX_DELAYS_N8.to_vec(),
            _ => return None,
        };
        Some(Self {
            delays,
            gamma: 0.9999,
            sample_rate: 48_000.0,
            n_ir: 1 << 17,
            batch_bins: 2000,
            learning_rate: 1e-3,
            // DAFx: α chosen so both loss terms have similar magnitude; the
            // reference implementation defaults to 2. EURASIP: α = 1.
            alpha: if loss == DiffFdnLoss::Dafx2023 {
                2.0
            } else {
                1.0
            },
            loss,
            max_epochs: 15,
            temporal_every: 10,
            seed: 0x0FD_2023,
        })
    }

    /// The EURASIP 2025 comparison configuration: same delays, gains, and
    /// losses as [`Self::paper`], but 20 epochs, the schedule used for every
    /// row of the paper's Table 3 (DAFx23 and DiffFDN-O). The frequency grid
    /// is the crate's power-of-two half-spectrum rather than the paper's
    /// 480 000-point grid; see the module documentation.
    #[must_use]
    pub fn paper_jasmp(n: usize, loss: DiffFdnLoss, delay_set: u8) -> Option<Self> {
        let delays = match (n, delay_set) {
            (4, 1) => DAFX_DELAYS_N4.to_vec(),
            (6, 1) => DAFX_DELAYS_N6.to_vec(),
            (8, 1) => DAFX_DELAYS_N8.to_vec(),
            (4, 2) => DAFX_DELAYS_SET2_N4.to_vec(),
            (6, 2) => DAFX_DELAYS_SET2_N6.to_vec(),
            (8, 2) => DAFX_DELAYS_SET2_N8.to_vec(),
            _ => return None,
        };
        let mut cfg = Self::paper(n, loss)?;
        cfg.delays = delays;
        cfg.max_epochs = 20;
        Some(cfg)
    }
}

/// Learnable parameters. `w` is row-major `N × N`; only its strictly upper
/// triangle is used, so `U = expm(Wᵀ − W)` is orthogonal by construction.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffFdnParams {
    pub w: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
}

/// Gradient of the training loss with respect to [`DiffFdnParams`].
#[derive(Debug, Clone, PartialEq)]
pub struct DiffFdnGrad {
    pub w: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
}

impl DiffFdnGrad {
    fn zeros(n: usize) -> Self {
        Self {
            w: vec![0.0; n * n],
            b: vec![0.0; n],
            c: vec![0.0; n],
        }
    }
}

/// Adam state, matching `torch.optim.Adam` defaults (`β₁ = 0.9`, `β₂ = 0.999`,
/// `ε = 1e-8`).
#[derive(Debug, Clone)]
struct Adam {
    m_w: Vec<f64>,
    v_w: Vec<f64>,
    m_b: Vec<f64>,
    v_b: Vec<f64>,
    m_c: Vec<f64>,
    v_c: Vec<f64>,
    t: u32,
    learning_rate: f64,
}

impl Adam {
    fn new(n: usize, learning_rate: f64) -> Self {
        Self {
            m_w: vec![0.0; n * n],
            v_w: vec![0.0; n * n],
            m_b: vec![0.0; n],
            v_b: vec![0.0; n],
            m_c: vec![0.0; n],
            v_c: vec![0.0; n],
            t: 0,
            learning_rate,
        }
    }

    fn step_slice(
        params: &mut [f64],
        (m, v): (&mut [f64], &mut [f64]),
        grad: &[f64],
        t: u32,
        lr: f64,
    ) {
        const B1: f64 = 0.9;
        const B2: f64 = 0.999;
        let c1 = 1.0 - B1.powi(t as i32);
        let c2 = 1.0 - B2.powi(t as i32);
        for i in 0..params.len() {
            let g = grad[i];
            m[i] = B1 * m[i] + (1.0 - B1) * g;
            v[i] = B2 * v[i] + (1.0 - B2) * g * g;
            let mh = m[i] / c1;
            let vh = v[i] / c2;
            params[i] -= lr * mh / (vh.sqrt() + 1e-8);
        }
    }

    fn step(&mut self, p: &mut DiffFdnParams, g: &DiffFdnGrad) {
        self.t += 1;
        let t = self.t;
        let lr = self.learning_rate;
        Self::step_slice(&mut p.w, (&mut self.m_w, &mut self.v_w), &g.w, t, lr);
        Self::step_slice(&mut p.b, (&mut self.m_b, &mut self.v_b), &g.b, t, lr);
        Self::step_slice(&mut p.c, (&mut self.m_c, &mut self.v_c), &g.c, t, lr);
    }
}

/// One frequency bin's response and the intermediate vectors needed by the
/// analytic gradient.
struct BinTerms {
    /// Channel outputs `H_i = c_i y_i`.
    h: Vec<Complex>,
    /// `X = (D − UΓ)^{-1}`, row-major.
    x: Vec<Complex>,
    /// `y = X b`.
    y: Vec<Complex>,
}

/// Result of a training run.
#[derive(Debug, Clone)]
pub struct TrainingReport {
    /// Full-grid training loss recorded at the end of each epoch.
    pub epoch_losses: Vec<f64>,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub steps: usize,
}

/// Differentiable FDN with its Adam optimizer and RNG.
#[derive(Debug)]
pub struct DiffFdn {
    cfg: DiffFdnConfig,
    params: DiffFdnParams,
    adam: Adam,
    rng: Pcg64,
    n: usize,
    gamma_m: Vec<f64>,
}

/// `z^m` for a unit-modulus `z`, by binary exponentiation (keeps the phase
/// error at one rounding per multiply instead of evaluating `cos(mθ)`).
fn cpow(mut base: Complex, mut exp: usize) -> Complex {
    let mut acc = Complex::ONE;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = acc.mul(base);
        }
        base = base.mul(base);
        exp >>= 1;
    }
    acc
}

impl DiffFdn {
    /// Construct and initialize the network, then apply the average-energy
    /// normalization of the reference implementation (input and output gains
    /// divided by `E^{1/4}`, `E` the mean `|H|²` over a coarse grid).
    pub fn new(cfg: DiffFdnConfig) -> Result<Self, FdnError> {
        let n = cfg.delays.len();
        if n < 2
            || cfg.delays.contains(&0)
            || !cfg.gamma.is_finite()
            || cfg.gamma <= 0.0
            || cfg.gamma >= 1.0
            || !cfg.sample_rate.is_finite()
            || cfg.sample_rate <= 0.0
            || cfg.n_ir < 64
            || !cfg.n_ir.is_power_of_two()
            || cfg.batch_bins == 0
            || cfg.batch_bins > cfg.n_ir / 2 + 1
            || !cfg.learning_rate.is_finite()
            || cfg.learning_rate <= 0.0
            || cfg.temporal_every == 0
        {
            return Err(FdnError::InvalidConfig);
        }
        let mut rng = Pcg64::new(cfg.seed, 0xFD3);
        let std_bc = 1.0 / (n as f64).sqrt();
        let w_range = 1.0 / (n as f64).sqrt();
        let mut w = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in (i + 1)..n {
                w[i * n + j] = (2.0 * rng.next_f64() - 1.0) * w_range;
            }
        }
        let b: Vec<f64> = (0..n).map(|_| std_bc * normal(&mut rng)).collect();
        let c: Vec<f64> = (0..n).map(|_| std_bc * normal(&mut rng)).collect();
        let gamma_m = (0..n)
            .map(|j| cfg.gamma.powi(cfg.delays[j] as i32))
            .collect();
        let mut net = Self {
            adam: Adam::new(n, cfg.learning_rate),
            cfg,
            params: DiffFdnParams { w, b, c },
            rng,
            n,
            gamma_m,
        };
        net.normalize();
        Ok(net)
    }

    #[must_use]
    pub fn params(&self) -> &DiffFdnParams {
        &self.params
    }

    #[must_use]
    pub fn config(&self) -> &DiffFdnConfig {
        &self.cfg
    }

    /// The unilossless matrix `U = expm(Wᵀ − W)`, i.e. the feedback matrix
    /// before the per-delay absorption `Γ`. The name is historical; the
    /// physical feedback matrix is `U Γ`.
    #[must_use]
    pub fn feedback_matrix(&self) -> Vec<f64> {
        expm_skew(&skew_from_upper(&self.params.w, self.n), self.n)
    }

    /// Alias of [`Self::feedback_matrix`] with the quantity it returns.
    #[must_use]
    pub fn unitary_matrix(&self) -> Vec<f64> {
        self.feedback_matrix()
    }

    fn n_bins(&self) -> usize {
        self.cfg.n_ir / 2 + 1
    }

    fn z_at(&self, k: usize) -> Complex {
        // Half-spectrum grid of a K-point real FFT.
        Complex::from_polar(1.0, PI * k as f64 / (self.cfg.n_ir / 2) as f64)
    }

    fn bin_terms(&self, u: &[f64], k: usize) -> Result<BinTerms, FdnError> {
        let n = self.n;
        let z = self.z_at(k);
        let mut g = vec![Complex::ZERO; n * n];
        for i in 0..n {
            for j in 0..n {
                let a = u[i * n + j] * self.gamma_m[j];
                let d = if i == j {
                    cpow(z, self.cfg.delays[i])
                } else {
                    Complex::ZERO
                };
                g[i * n + j] = d.sub(Complex::new(a, 0.0));
            }
        }
        let x = cmat_inverse(&g, n).ok_or(FdnError::SingularAtBin(k))?;
        let mut y = vec![Complex::ZERO; n];
        for i in 0..n {
            let mut acc = Complex::ZERO;
            for j in 0..n {
                acc = acc.add(x[i * n + j].scale(self.params.b[j]));
            }
            y[i] = acc;
        }
        let h = (0..n)
            .map(|i| y[i].scale(self.params.c[i]))
            .collect::<Vec<_>>();
        Ok(BinTerms { h, x, y })
    }

    /// Mean `|H|²` over `batch_bins` points spanning `[0, π]`, used by the
    /// initialization normalization.
    fn mean_energy(&self) -> f64 {
        let u = self.feedback_matrix();
        let nb = self.n_bins();
        let count = self.cfg.batch_bins.min(nb);
        let mut acc = 0.0;
        for i in 0..count {
            let k = if count <= 1 {
                0
            } else {
                i * (nb - 1) / (count - 1)
            };
            if let Ok(t) = self.bin_terms(&u, k) {
                let sum: Complex = t.h.iter().fold(Complex::ZERO, |a, v| a.add(*v));
                acc += sum.norm_sq();
            }
        }
        acc / count as f64
    }

    fn normalize(&mut self) {
        let e = self.mean_energy();
        if e > 0.0 && e.is_finite() {
            let scale = e.powf(-0.25);
            for v in &mut self.params.b {
                *v *= scale;
            }
            for v in &mut self.params.c {
                *v *= scale;
            }
        }
    }

    /// Effective feedback matrix `U * Γ`, row-major, as the GPU kernel expects.
    #[cfg(feature = "cuda")]
    fn effective_feedback(&self, u: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut a = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = u[i * n + j] * self.gamma_m[j];
            }
        }
        a
    }

    /// Channel responses at the requested bins, always on the CPU. This is the
    /// bit-exact reference the GPU path is tested against.
    pub fn responses_cpu(&self, bins: &[usize]) -> Result<Vec<Vec<Complex>>, FdnError> {
        let u = self.feedback_matrix();
        bins.iter().map(|&k| Ok(self.bin_terms(&u, k)?.h)).collect()
    }

    /// Summed transfer function at every bin, always on the CPU.
    pub fn full_transfer_cpu(&self) -> Result<Vec<Complex>, FdnError> {
        let u = self.feedback_matrix();
        let nb = self.n_bins();
        let mut out = Vec::with_capacity(nb);
        for k in 0..nb {
            let t = self.bin_terms(&u, k)?;
            out.push(t.h.iter().fold(Complex::ZERO, |a, v| a.add(*v)));
        }
        Ok(out)
    }

    /// Channel responses at the requested bins. Tries the `abras-cuda` bin kernel
    /// first (recorded in [`crate::cuda_report`] as stage `"fdn"`) and falls back
    /// to [`Self::responses_cpu`] when no runtime is available.
    pub fn responses(&self, bins: &[usize]) -> Result<Vec<Vec<Complex>>, FdnError> {
        #[cfg(feature = "cuda")]
        {
            let u = self.feedback_matrix();
            let a = self.effective_feedback(&u);
            let ones = vec![1.0_f64; self.n];
            if let Some(gpu) = crate::try_run_fdn_bin_transfer_gpu(
                self.cfg.n_ir,
                &self.cfg.delays,
                &ones,
                &a,
                &self.params.b,
                &self.params.c,
                bins,
                false,
            ) {
                let n = self.n;
                return Ok(gpu
                    .chunks_exact(n)
                    .map(|row| row.iter().map(|&(re, im)| Complex::new(re, im)).collect())
                    .collect());
            }
        }
        self.responses_cpu(bins)
    }

    /// Summed transfer function `Σ_i H_i` at every bin of the half-spectrum.
    /// Tries the `abras-cuda` bin kernel first and falls back to
    /// [`Self::full_transfer_cpu`].
    pub fn full_transfer(&self) -> Result<Vec<Complex>, FdnError> {
        #[cfg(feature = "cuda")]
        {
            let u = self.feedback_matrix();
            let a = self.effective_feedback(&u);
            let ones = vec![1.0_f64; self.n];
            let bins: Vec<usize> = (0..self.n_bins()).collect();
            if let Some(gpu) = crate::try_run_fdn_bin_transfer_gpu(
                self.cfg.n_ir,
                &self.cfg.delays,
                &ones,
                &a,
                &self.params.b,
                &self.params.c,
                &bins,
                true,
            ) {
                return Ok(gpu
                    .into_iter()
                    .map(|(re, im)| Complex::new(re, im))
                    .collect());
            }
        }
        self.full_transfer_cpu()
    }

    /// Impulse response of the FDN (length `n_ir`) by the half-spectrum IDFT.
    pub fn impulse_response(&self) -> Result<Vec<f64>, FdnError> {
        let bins = self.full_transfer()?;
        let plan = FftPlan::new(self.cfg.n_ir);
        let mut scratch = vec![Complex::ZERO; self.cfg.n_ir];
        let mut out = vec![0.0_f64; self.cfg.n_ir];
        plan.irfft(&bins, &mut scratch, &mut out);
        Ok(out)
    }

    /// Spectral (and, for [`DiffFdnLoss::Dafx2023`], temporal) loss on `bins`,
    /// without gradients.
    pub fn loss(&self, bins: &[usize], temporal: bool) -> Result<f64, FdnError> {
        let (l, _) = self.loss_and_grad(bins, temporal)?;
        Ok(l)
    }

    /// Full-grid loss used for evaluation and early stopping.
    pub fn full_loss(&self) -> Result<f64, FdnError> {
        let bins: Vec<usize> = (0..self.n_bins()).collect();
        let temporal = self.cfg.loss == DiffFdnLoss::Dafx2023;
        self.loss(&bins, temporal)
    }

    /// Loss and analytic gradient over `bins`.
    ///
    /// When `temporal` is set and the loss is [`DiffFdnLoss::Dafx2023`], the
    /// temporal term and its gradient are evaluated on the **full** grid (the
    /// IDFT needs every bin), while the spectral term stays on `bins`.
    pub fn loss_and_grad(
        &self,
        bins: &[usize],
        temporal: bool,
    ) -> Result<(f64, DiffFdnGrad), FdnError> {
        let n = self.n;
        let u = self.feedback_matrix();
        let inv_bins = 1.0 / bins.len().max(1) as f64;
        let mut grad = DiffFdnGrad::zeros(n);
        let mut loss = 0.0;
        let mut g_a = vec![Complex::ZERO; n * n];
        let mut g_b = vec![0.0_f64; n];
        let mut g_c = vec![0.0_f64; n];
        for &k in bins {
            let t = self.bin_terms(&u, k)?;
            let mut wl = vec![Complex::ZERO; n];
            match self.cfg.loss {
                DiffFdnLoss::Dafx2023 => {
                    // L = (1/μ) Σ_i (|H_i| − 1)^p, p = 2 below, 4 above.
                    for i in 0..n {
                        let r = t.h[i].norm();
                        let (p, pp) = if r <= 1.0 { (2.0, 1.0) } else { (4.0, 3.0) };
                        let d = r - 1.0;
                        loss += d.powf(p) * inv_bins;
                        if r > 1e-30 {
                            let coef = inv_bins * p * d.powf(pp) * 0.5 / r;
                            wl[i] = t.h[i].scale(coef);
                        }
                    }
                }
                DiffFdnLoss::Eurasip2025 => {
                    // L = (1/μ)[ (1/N) Σ_i (|H_i|−1)² + (|Σ_i H_i|−1)² ].
                    let mut sum = Complex::ZERO;
                    for &hi in &t.h {
                        sum = sum.add(hi);
                    }
                    let rsum = sum.norm();
                    let dsum = rsum - 1.0;
                    loss += inv_bins * dsum * dsum;
                    for i in 0..n {
                        let r = t.h[i].norm();
                        let d = r - 1.0;
                        loss += inv_bins * d * d / n as f64;
                        if r > 1e-30 {
                            wl[i] = wl[i].add(t.h[i].scale(inv_bins * d / (n as f64 * r)));
                        }
                    }
                    if rsum > 1e-30 {
                        let cs = sum.scale(inv_bins * dsum / rsum);
                        for v in &mut wl {
                            *v = v.add(cs);
                        }
                    }
                }
            }
            // Chain through H_i = c_i y_i and y = (D − UΓ)^{-1} b.
            for j in 0..n {
                let mut acc = Complex::ZERO;
                for i in 0..n {
                    let ci = Complex::new(self.params.c[i], 0.0);
                    acc = acc.add(wl[i].mul(ci.mul(t.x[i * n + j]).conj()));
                }
                g_b[j] += 2.0 * acc.re;
            }
            for j in 0..n {
                g_c[j] += 2.0 * wl[j].mul(t.y[j].conj()).re;
            }
            for m in 0..n {
                for nn in 0..n {
                    let ym = t.y[nn];
                    let mut acc = Complex::ZERO;
                    for i in 0..n {
                        let xim = t.x[i * n + m];
                        acc = acc.add(
                            wl[i].mul(Complex::new(self.params.c[i], 0.0).mul(xim).mul(ym).conj()),
                        );
                    }
                    g_a[m * n + nn] = g_a[m * n + nn].add(acc);
                }
            }
        }
        // Real gradient w.r.t. U: dL/dU = 2 Γ ⊙ Re(∂L/∂A).
        let mut g_u = vec![0.0_f64; n * n];
        for m in 0..n {
            for nn in 0..n {
                g_u[m * n + nn] = 2.0 * self.gamma_m[nn] * g_a[m * n + nn].re;
            }
        }
        grad.w = expm_skew_param_grad(&self.params.w, &g_u, n);
        grad.b = g_b;
        grad.c = g_c;

        // EURASIP sparsity loss on U (replaces the temporal term).
        //
        // Primary source: Dal Santo, Prawda, Schlecht & Välimäki, "Optimizing
        // tiny colorless feedback delay networks", EURASIP JASMP 2025,
        // eq. (18): (Σ|U| − N√N) / (N(1 − √N)), i.e. the denominator below.
        // It maps orthogonal U onto [0, 1] (a permutation is 1, a Hadamard
        // matrix is 0). The GFDN paper (arXiv:2508.06686 eq. (20)) prints
        // N'√N' − 1, but both of its reference implementations use the
        // N'(√N' − 1) form, so `gfdn.rs` and `train.rs` share
        // `sparsity_denominator` with this loss; `ABRAS_SABOTAGE_GFDN_SPARSITY`
        // swaps in the printed form to keep the two constants pinned apart.
        if self.cfg.loss == DiffFdnLoss::Eurasip2025 {
            let u_full = &u;
            let sum_abs: f64 = u_full.iter().map(|v| v.abs()).sum();
            let nf = n as f64;
            let denom = nf * (nf.sqrt() - 1.0);
            let sparsity = (nf * nf.sqrt() - sum_abs) / denom;
            loss += self.cfg.alpha * sparsity;
            let mut g_sp = vec![0.0_f64; n * n];
            for idx in 0..n * n {
                g_sp[idx] = -u_full[idx].signum() / denom;
            }
            let g_w_sp = expm_skew_param_grad(&self.params.w, &g_sp, n);
            for (a, b) in grad.w.iter_mut().zip(&g_w_sp) {
                *a += self.cfg.alpha * b;
            }
        } else if temporal {
            // DAFx temporal term: α‖h‖₂/‖h‖₁ with h = irfft(zero-padded H_sum).
            let (l_t, g_bins) = self.temporal_loss_and_adjoint()?;
            loss += self.cfg.alpha * l_t;
            // Second pass: chain the adjoint of Σ_i H_i through the model.
            let mut gb_t = vec![0.0_f64; n];
            let mut gc_t = vec![0.0_f64; n];
            let mut ga_t = vec![Complex::ZERO; n * n];
            for (k, gk) in g_bins.iter().enumerate() {
                if gk.re == 0.0 && gk.im == 0.0 {
                    continue;
                }
                let t = self.bin_terms(&u, k)?;
                let wl = vec![*gk; n];
                for j in 0..n {
                    let mut acc = Complex::ZERO;
                    for i in 0..n {
                        let ci = Complex::new(self.params.c[i], 0.0);
                        acc = acc.add(wl[i].mul(ci.mul(t.x[i * n + j]).conj()));
                    }
                    gb_t[j] += 2.0 * acc.re;
                }
                for j in 0..n {
                    gc_t[j] += 2.0 * wl[j].mul(t.y[j].conj()).re;
                }
                for m in 0..n {
                    for nn in 0..n {
                        let ym = t.y[nn];
                        let mut acc = Complex::ZERO;
                        for i in 0..n {
                            let xim = t.x[i * n + m];
                            acc =
                                acc.add(wl[i].mul(
                                    Complex::new(self.params.c[i], 0.0).mul(xim).mul(ym).conj(),
                                ));
                        }
                        ga_t[m * n + nn] = ga_t[m * n + nn].add(acc);
                    }
                }
            }
            let mut g_u_t = vec![0.0_f64; n * n];
            for m in 0..n {
                for nn in 0..n {
                    g_u_t[m * n + nn] =
                        2.0 * self.cfg.alpha * self.gamma_m[nn] * ga_t[m * n + nn].re;
                }
            }
            let g_w_t = expm_skew_param_grad(&self.params.w, &g_u_t, n);
            for (a, b) in grad.w.iter_mut().zip(&g_w_t) {
                *a += b;
            }
            for j in 0..n {
                grad.b[j] += self.cfg.alpha * gb_t[j];
                grad.c[j] += self.cfg.alpha * gc_t[j];
            }
        }
        Ok((loss, grad))
    }

    /// Temporal loss `‖h‖₂/‖h‖₁` and its gradient with respect to the
    /// half-spectrum, for `h` the real `n_ir`-sample IR of `Σ_i H_i`.
    fn temporal_loss_and_adjoint(&self) -> Result<(f64, Vec<Complex>), FdnError> {
        let h = self.impulse_response()?;
        let n_ir = self.cfg.n_ir;
        let r2 = h.iter().map(|v| v * v).sum::<f64>().sqrt();
        let s1: f64 = h.iter().map(|v| v.abs()).sum();
        if r2 <= 0.0 || s1 <= 0.0 || r2.is_nan() || s1.is_nan() {
            return Ok((0.0, vec![Complex::ZERO; self.n_bins()]));
        }
        let loss = r2 / s1;
        // h is real, so ∂(r2/s1)/∂h_j = h_j/(r2 s1) − r2·sign(h_j)/s1²; there is
        // no Wirtinger 1/2 here.
        let mut g = vec![0.0_f64; n_ir];
        for (j, &hj) in h.iter().enumerate() {
            let mut v = hj / (r2 * s1);
            if hj != 0.0 {
                v -= r2 * hj / (s1 * s1 * hj.abs());
            }
            g[j] = v;
        }
        // Adjoint of irfft under dL/dθ = 2 Re(w·conj(∂H/∂θ)): interior bins
        // rfft(g)/K, endpoints rfft(g)/(2K).
        let plan = FftPlan::new(n_ir);
        let mut scratch = vec![Complex::ZERO; n_ir];
        let mut spec = vec![Complex::ZERO; n_ir / 2 + 1];
        plan.rfft(&g, &mut scratch, &mut spec);
        let inv_k = 1.0 / n_ir as f64;
        let nb = self.n_bins();
        let mut out = Vec::with_capacity(nb);
        for (k, sk) in spec.iter().take(nb).enumerate() {
            if k == 0 || k + 1 == nb {
                out.push(Complex::new(sk.re * 0.5 * inv_k, 0.0));
            } else {
                out.push(sk.scale(inv_k));
            }
        }
        Ok((loss, out))
    }

    /// One training epoch over a shuffled permutation of all bins, in batches
    /// of `batch_bins`. Returns the mean per-batch loss and the number of Adam
    /// updates.
    pub fn train_epoch(&mut self, epoch: usize) -> Result<(f64, usize), FdnError> {
        let nb = self.n_bins();
        let mut order: Vec<usize> = (0..nb).collect();
        for i in (1..nb).rev() {
            let j = (self.rng.next_f64() * (i + 1) as f64) as usize;
            order.swap(i, j.min(i));
        }
        // StepLR(step_size=10, gamma=0.1), as in the reference trainer.
        if epoch > 0 && epoch.is_multiple_of(10) {
            self.adam.learning_rate *= 0.1;
        }
        let temporal = self.cfg.loss == DiffFdnLoss::Dafx2023;
        let mut total = 0.0;
        let mut steps = 0usize;
        for (bi, chunk) in order.chunks(self.cfg.batch_bins).enumerate() {
            if chunk.len() < self.cfg.batch_bins {
                break; // drop_last, matching the reference DataLoader.
            }
            let use_temporal = temporal && (bi % self.cfg.temporal_every == 0);
            let (l, g) = self.loss_and_grad(chunk, use_temporal)?;
            self.adam.step(&mut self.params, &g);
            total += l;
            steps += 1;
        }
        Ok((if steps > 0 { total / steps as f64 } else { 0.0 }, steps))
    }

    /// Train for `max_epochs` with early stopping (patience 5, `Δ = 1e-4`),
    /// recording the full-grid loss at the end of each epoch. Patience resets
    /// only when the loss improves on the best by more than `Δ`; a smaller
    /// improvement, a stall, or a divergence all consume it.
    pub fn train(&mut self) -> Result<TrainingReport, FdnError> {
        let initial_loss = self.full_loss()?;
        let mut epoch_losses = Vec::with_capacity(self.cfg.max_epochs);
        let mut steps = 0usize;
        let mut best = initial_loss;
        let mut stale = 0usize;
        for epoch in 0..self.cfg.max_epochs {
            let (_, epoch_steps) = self.train_epoch(epoch)?;
            steps += epoch_steps;
            let full = self.full_loss()?;
            epoch_losses.push(full);
            let stop = early_stop_step(best, full, &mut stale);
            best = best.min(full);
            if stop {
                break;
            }
        }
        let final_loss = *epoch_losses.last().unwrap_or(&initial_loss);
        Ok(TrainingReport {
            epoch_losses,
            initial_loss,
            final_loss,
            steps,
        })
    }
}

/// Test-only sabotage predicate: only the exact strings `1` and `true` enable
/// a leg, so a gate or profiling matrix that exports every flag as `0` cannot
/// perturb a green run.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Early-stopping bookkeeping for one epoch, with patience 5 and `Δ = 1e-4`.
///
/// The patience counter resets only when `full` improves on `best` by **more**
/// than `Δ` (`full < best − 1e-4`). Every other outcome — an improvement
/// within `Δ`, a stall, or a divergence (`full > best + Δ`) — increments it.
/// A divergence is not "no change": treating it as one resets patience exactly
/// when the loss is moving away and lets training run on to `max_epochs`.
///
/// Returns `true` once the counter reaches 5. `ABRAS_SABOTAGE_DIFF_EARLY_STOP=1`
/// restores the old `|best − full|` predicate (test builds only) and reds
/// [`tests::early_stopping_counts_divergence_as_staleness`]; any other value
/// leaves it disabled.
fn early_stop_step(best: f64, full: f64, stale: &mut usize) -> bool {
    #[cfg(test)]
    let improved = if sabotage_flag_enabled(
        std::env::var("ABRAS_SABOTAGE_DIFF_EARLY_STOP")
            .ok()
            .as_deref(),
    ) {
        (best - full).abs() > 1e-4
    } else {
        full < best - 1e-4
    };
    #[cfg(not(test))]
    let improved = full < best - 1e-4;
    if improved {
        *stale = 0;
    } else {
        *stale += 1;
    }
    *stale >= 5
}

/// Standard normal sample by Box–Muller.
fn normal(rng: &mut Pcg64) -> f64 {
    let u1 = rng.next_f64().max(1e-300);
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::MutexGuard;

    /// `Some(guard)` in a normal run: the crate-wide stage-fdn lock serializes
    /// every test that can record the process-global `stage fdn: GPU` counter
    /// (`full_transfer`, `responses` and the DAFx-2023 temporal loss all reach
    /// it), so a sibling's GPU dispatch cannot land inside the counting test's
    /// CPU-reference window. `ABRAS_SABOTAGE_FDN_TRANSFER_LOCK=1` (or `true`)
    /// returns `None`, so the exclusion disappears and the original race
    /// reproduces, keeping the guard's discrimination demonstrable. Any other
    /// value leaves the lock on.
    fn fdn_transfer_guard() -> Option<MutexGuard<'static, ()>> {
        if matches!(
            std::env::var("ABRAS_SABOTAGE_FDN_TRANSFER_LOCK").as_deref(),
            Ok("1") | Ok("true")
        ) {
            return None;
        }
        Some(crate::cuda_test_policy::fdn_stage_test_lock())
    }

    fn small_config(loss: DiffFdnLoss) -> DiffFdnConfig {
        DiffFdnConfig {
            delays: vec![29, 37, 43, 53],
            // T60 = -3 / (fs log10 0.97) = 0.0047 s = 227 samples, so the
            // 1024-sample IR is fully decayed; a record shorter than the decay
            // would make the DFT of the truncated IR differ from the true H(z)
            // at the sampled bins.
            gamma: 0.97,
            sample_rate: 48_000.0,
            n_ir: 1024,
            batch_bins: 64,
            learning_rate: 1e-2,
            alpha: if loss == DiffFdnLoss::Dafx2023 {
                0.5
            } else {
                1.0
            },
            loss,
            max_epochs: 1,
            temporal_every: 1,
            seed: 7,
        }
    }

    /// The frequency-sampled model must equal the DFT of the time-domain FDN.
    #[test]
    fn frequency_response_matches_the_time_domain_recursion() {
        let _transfer_guard = fdn_transfer_guard();
        let cfg = small_config(DiffFdnLoss::Eurasip2025);
        let net = DiffFdn::new(cfg.clone()).expect("valid config");
        let u = net.feedback_matrix();
        let n = cfg.delays.len();
        // Time-domain recursion: w[n] = A u[n] + b x[n]; u_i delayed by m_i.
        let gamma_m: Vec<f64> = cfg
            .delays
            .iter()
            .map(|&m| cfg.gamma.powi(m as i32))
            .collect();
        let mut a = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = u[i * n + j] * gamma_m[j];
            }
        }
        let len = cfg.n_ir;
        let mut ir = vec![0.0_f64; len];
        let mut lines: Vec<Vec<f64>> = cfg.delays.iter().map(|&m| vec![0.0; m]).collect();
        let mut pos = vec![0usize; n];
        for (t, ir_t) in ir.iter_mut().enumerate() {
            let mut y = vec![0.0_f64; n];
            for i in 0..n {
                y[i] = lines[i][pos[i]];
            }
            let x = if t == 0 { 1.0 } else { 0.0 };
            *ir_t = (0..n).map(|i| net.params().c[i] * y[i]).sum();
            let mut fb = vec![0.0_f64; n];
            for i in 0..n {
                let mut acc = net.params().b[i] * x;
                for j in 0..n {
                    acc += a[i * n + j] * y[j];
                }
                fb[i] = acc;
            }
            for i in 0..n {
                lines[i][pos[i]] = fb[i];
                pos[i] = (pos[i] + 1) % cfg.delays[i];
            }
        }
        let expect = crate::fft::rfft(&ir);
        let got = net.full_transfer().expect("invertible");
        assert_eq!(got.len(), expect.len());
        for k in 0..got.len() {
            let d = got[k].sub(expect[k]).norm();
            assert!(
                d < 1e-8,
                "bin {k}: freq {:?} vs time-domain {:?} (|d| = {d:e})",
                got[k],
                expect[k]
            );
        }
        let ir2 = net.impulse_response().expect("ir");
        for (t, &v) in ir2.iter().enumerate() {
            assert!((v - ir[t]).abs() < 1e-9, "sample {t}: {v} vs {}", ir[t]);
        }
    }

    #[test]
    fn analytic_gradient_matches_finite_differences_for_both_losses() {
        // The DAFx-2023 leg evaluates a temporal loss for every finite-
        // difference probe; each probe dispatches `full_transfer`, which
        // records the process-global `fdn` GPU stage. Hold the transfer guard
        // so those records cannot land in the counting test's sample window.
        let _transfer_guard = fdn_transfer_guard();
        for loss in [DiffFdnLoss::Dafx2023, DiffFdnLoss::Eurasip2025] {
            let cfg = small_config(loss);
            let net = DiffFdn::new(cfg).expect("valid");
            let bins: Vec<usize> = (0..net.n_bins()).step_by(3).collect();
            let temporal = loss == DiffFdnLoss::Dafx2023;
            let (_, g) = net.loss_and_grad(&bins, temporal).expect("loss");
            let p = net.params().clone();
            let h = 1e-6;
            let base = net.loss(&bins, temporal).expect("base");
            // Check every free parameter (w upper, b, c).
            let n = (p.w.len() as f64).sqrt() as usize;
            let mut checks = Vec::new();
            for i in 0..n {
                for j in (i + 1)..n {
                    checks.push((i * n + j, false, 0usize));
                }
            }
            for j in 0..n {
                checks.push((j, true, j));
            }
            for j in 0..n {
                checks.push((j, true, n + j));
            }
            for (idx, is_bc, slot) in checks {
                let orig = if is_bc {
                    if slot < n { p.b[slot] } else { p.c[slot - n] }
                } else {
                    p.w[idx]
                };
                let mut pp = p.clone();
                let mut pm = p.clone();
                if is_bc {
                    if slot < n {
                        pp.b[slot] += h;
                        pm.b[slot] -= h;
                    } else {
                        pp.c[slot - n] += h;
                        pm.c[slot - n] -= h;
                    }
                } else {
                    pp.w[idx] += h;
                    pm.w[idx] -= h;
                }
                let lp = net.loss_with(&pp, &bins, temporal);
                let lm = net.loss_with(&pm, &bins, temporal);
                let numeric = (lp - lm) / (2.0 * h);
                let analytic = if is_bc {
                    if slot < n { g.b[slot] } else { g.c[slot - n] }
                } else {
                    g.w[idx]
                };
                assert!(
                    (analytic - numeric).abs() < 2e-5 * (1.0 + numeric.abs()),
                    "{loss:?} param {idx}/{slot}: analytic {analytic} numeric {numeric} (base {base}, orig {orig})"
                );
            }
        }
    }

    impl DiffFdn {
        /// Loss at alternative parameters without mutating the network (test
        /// helper for the finite-difference gradient check).
        fn loss_with(&self, p: &DiffFdnParams, bins: &[usize], temporal: bool) -> f64 {
            let clone = DiffFdn {
                cfg: self.cfg.clone(),
                params: p.clone(),
                adam: Adam::new(self.n, self.cfg.learning_rate),
                rng: self.rng,
                n: self.n,
                gamma_m: self.gamma_m.clone(),
            };
            clone.loss(bins, temporal).expect("loss")
        }
    }

    #[test]
    fn skew_parameterization_stays_orthogonal_after_updates() {
        let mut cfg = small_config(DiffFdnLoss::Eurasip2025);
        cfg.max_epochs = 2;
        let mut net = DiffFdn::new(cfg).expect("valid");
        let _ = net.train().expect("train");
        let u = net.feedback_matrix();
        let n = net.n;
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for k in 0..n {
                    acc += u[k * n + i] * u[k * n + j];
                }
                let expect = if i == j { 1.0 } else { 0.0 };
                assert!((acc - expect).abs() < 1e-13, "{i},{j}: {acc}");
            }
        }
    }

    /// Sparsity component of `loss_and_grad`, with the spectral part removed
    /// by an identical clone whose `alpha` is zero.
    fn sparsity_component(net: &DiffFdn, bins: &[usize]) -> f64 {
        let (l, _) = net.loss_and_grad(bins, false).expect("loss");
        let mut c = net.cfg.clone();
        c.alpha = 0.0;
        let spectral_only = DiffFdn {
            cfg: c,
            params: net.params.clone(),
            adam: Adam::new(net.n, 1e-3),
            rng: net.rng,
            n: net.n,
            gamma_m: net.gamma_m.clone(),
        };
        l - spectral_only.loss(bins, false).expect("spectral")
    }

    #[test]
    fn sparsity_loss_matches_eurasip_eq18_not_the_gfdn_eq20_denominator() {
        // EURASIP JASMP 2025 eq. (18) (arXiv:2402.11216):
        //   L = (Σ|U| − N√N) / (N(1 − √N)) = (N√N − Σ|U|) / (N(√N − 1)),
        // which bounds the loss to [0, 1] over orthogonal U: identity
        // (sparsest, Σ|U| = N) is 1 and a Hadamard matrix (Σ|U| = N√N) is 0.
        // The GFDN paper's eq. (20) uses N'√N' − 1, mapping identity to
        // (N'√N' − N')/(N'√N' − 1); this test pins the EURASIP constant and
        // shows the two normalizations are numerically distinct.
        let mut cfg = small_config(DiffFdnLoss::Eurasip2025);
        cfg.alpha = 1.0;
        let mut net = DiffFdn::new(cfg).expect("valid");
        let n = net.n;
        let bins = [0usize];
        let nf = n as f64;
        let denom_eurasip = nf * (nf.sqrt() - 1.0);
        let denom_gfdn = nf * nf.sqrt() - 1.0;

        // W = 0 makes U = I, the sparsest orthogonal matrix.
        net.params.w.iter_mut().for_each(|v| *v = 0.0);
        let sparsity = sparsity_component(&net, &bins);
        assert!((sparsity - 1.0).abs() < 1e-12, "identity {sparsity}");
        let identity_gfdn = (nf * nf.sqrt() - nf) / denom_gfdn;
        assert!(
            (sparsity - identity_gfdn).abs() > 0.1,
            "normalizations do not discriminate: {sparsity} vs {identity_gfdn}"
        );

        // A generic rotation gives a non-identity orthogonal U; the expected
        // value is recomputed from its actual Σ|U|.
        net.params.w[1] = 0.3; // w[0, 1]
        net.params.w[2 * n + 3] = -0.2; // w[2, 3]
        let u = net.feedback_matrix();
        let sum_abs: f64 = u.iter().map(|v| v.abs()).sum();
        assert!(
            sum_abs > nf + 0.01 && sum_abs < nf * nf.sqrt() - 0.01,
            "not a generic orthogonal U: Σ|U| = {sum_abs}"
        );
        let sparsity = sparsity_component(&net, &bins);
        let expected = (nf * nf.sqrt() - sum_abs) / denom_eurasip;
        let gfdn = (nf * nf.sqrt() - sum_abs) / denom_gfdn;
        assert!(
            (sparsity - expected).abs() < 1e-12,
            "sparsity {sparsity} != eq. (18) {expected}"
        );
        assert!(
            (sparsity - gfdn).abs() > 1e-3,
            "sparsity {sparsity} indistinguishable from eq. (20) {gfdn}"
        );
    }

    /// Early stopping must treat a divergence as staleness, not as "no
    /// change": only an improvement beyond `Δ` resets patience.
    /// `ABRAS_SABOTAGE_DIFF_EARLY_STOP=1` restores the old `|best − full|`
    /// predicate, which resets on divergence, and reds this test.
    #[test]
    fn early_stopping_counts_divergence_as_staleness() {
        let best = 1.0_f64;
        // Four changes within Δ consume patience without resetting it.
        let mut stale = 0usize;
        for full in [1.0 - 5e-5, 1.0 + 5e-5, 1.0, 1.0 - 9e-5] {
            assert!(!early_stop_step(best, full, &mut stale), "full = {full}");
        }
        assert_eq!(stale, 4);
        // A divergence beyond Δ is the fifth stale epoch, not a reset.
        assert!(
            early_stop_step(best, 1.0 + 0.5, &mut stale),
            "a divergence must exhaust patience, not reset it"
        );
        assert_eq!(stale, 5);
        // An improvement beyond Δ resets the counter...
        let mut stale = 4usize;
        assert!(!early_stop_step(1.0, 1.0 - 2e-4, &mut stale));
        assert_eq!(stale, 0);
        // ...while one within Δ does not.
        let mut stale = 3usize;
        assert!(!early_stop_step(1.0, 1.0 - 1e-4, &mut stale));
        assert_eq!(stale, 4);
    }

    #[test]
    fn training_reduces_the_full_grid_loss() {
        let mut cfg = small_config(DiffFdnLoss::Eurasip2025);
        cfg.n_ir = 4096;
        cfg.batch_bins = 256;
        cfg.max_epochs = 6;
        let mut net = DiffFdn::new(cfg).expect("valid");
        let report = net.train().expect("train");
        assert!(
            report.final_loss < 0.6 * report.initial_loss,
            "loss did not fall: {} -> {}",
            report.initial_loss,
            report.final_loss
        );
        assert!(!report.epoch_losses.is_empty());
    }

    #[test]
    fn invalid_configurations_are_rejected() {
        let mut cfg = small_config(DiffFdnLoss::Eurasip2025);
        cfg.gamma = 1.0;
        assert_eq!(DiffFdn::new(cfg).unwrap_err(), FdnError::InvalidConfig);
        let mut cfg = small_config(DiffFdnLoss::Eurasip2025);
        cfg.n_ir = 500;
        assert_eq!(DiffFdn::new(cfg).unwrap_err(), FdnError::InvalidConfig);
        let mut cfg = small_config(DiffFdnLoss::Eurasip2025);
        cfg.delays.clear();
        assert_eq!(DiffFdn::new(cfg).unwrap_err(), FdnError::InvalidConfig);
    }

    /// Number of successful GPU dispatches recorded for the `fdn` stage.
    fn fdn_gpu_stage_calls() -> usize {
        for line in crate::cuda_report::summary().lines {
            if let Some(rest) = line.strip_prefix("stage fdn: GPU (")
                && let Some(n) = rest.split_whitespace().next()
            {
                return n.parse().unwrap_or(0);
            }
        }
        0
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cpu_only_build_records_no_fdn_gpu_stage() {
        let cfg = small_config(DiffFdnLoss::Eurasip2025);
        let net = DiffFdn::new(cfg).expect("valid config");
        let before = fdn_gpu_stage_calls();
        let _ = net.full_transfer().expect("transfer");
        assert_eq!(
            fdn_gpu_stage_calls(),
            before,
            "a CPU-only build must not record an fdn GPU stage"
        );
    }

    /// The rendering path must dispatch to the `abras-cuda` bin kernel when a
    /// runtime exists (recording stage `"fdn"`), and the explicit CPU reference
    /// must not touch the report.
    #[cfg(feature = "cuda")]
    #[test]
    fn gpu_transfer_records_the_fdn_stage_and_matches_the_cpu_reference() {
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "gpu_transfer_records_the_fdn_stage_and_matches_the_cpu_reference",
        ) else {
            return;
        };
        let _transfer_guard = fdn_transfer_guard();
        let cfg = small_config(DiffFdnLoss::Eurasip2025);
        let net = DiffFdn::new(cfg).expect("valid config");
        let before = fdn_gpu_stage_calls();
        let gpu = net.full_transfer().expect("transfer");
        let after_gpu = fdn_gpu_stage_calls();
        assert!(
            after_gpu > before,
            "full_transfer did not record the fdn GPU stage (before {before}, after {after_gpu})"
        );
        let cpu = net.full_transfer_cpu().expect("cpu reference");
        assert_eq!(
            fdn_gpu_stage_calls(),
            after_gpu,
            "the CPU reference must not record a GPU fdn stage"
        );
        let scale = cpu.iter().fold(1.0_f64, |m, h| m.max(h.norm()));
        for (k, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
            assert!(
                (g.re - c.re).abs() < 1e-8 * scale && (g.im - c.im).abs() < 1e-8 * scale,
                "bin {k}: GPU {g:?} vs CPU {c:?} (scale {scale:e})"
            );
        }
    }

    /// Only the exact strings `1` and `true` enable a sabotage leg, so a gate
    /// or profiling matrix that exports every flag as `0`/`false` cannot
    /// perturb a green run (`checks.rs:5041` policy).
    #[test]
    fn sabotage_flag_semantics_require_an_explicit_affirmative() {
        assert!(!sabotage_flag_enabled(None));
        assert!(!sabotage_flag_enabled(Some("")));
        assert!(!sabotage_flag_enabled(Some("0")));
        assert!(!sabotage_flag_enabled(Some("false")));
        assert!(!sabotage_flag_enabled(Some("stale")));
        assert!(sabotage_flag_enabled(Some("1")));
        assert!(sabotage_flag_enabled(Some("true")));
    }
}
