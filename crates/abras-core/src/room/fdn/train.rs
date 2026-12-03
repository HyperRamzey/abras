//! DiffGFDN training on the CPU.
//!
//! Implements Sec. V, "Proposed Parameter Learning", of O. Das, G. Dal Santo,
//! S. J. Schlecht, V. Välimäki, and Z. Cvetković, "Differentiable grouped
//! feedback delay networks for learning coupled volume acoustics," IEEE
//! Trans. Audio Speech Lang. Process., 2026, arXiv:2508.06686. The authors'
//! LaTeX source and reference implementation (`github.com/orchidas/DiffGFDN`)
//! were consulted for the details the paper leaves to the code.
//!
//! # What is learned
//!
//! * `b, c ∈ R^{N×1}`: the position-invariant input/output gains (Sec. V-B),
//!   updated by Adam, Eq. (16).
//! * `W_k`: the strictly-upper parameters of the unitary mixing matrices
//!   `M_k = exp(W_k,Tr − W_k,Trᵀ)`, Eq. (15), updated through the Fréchet
//!   derivative of the matrix exponential.
//! * The position-dependent per-group gains `g_i(x)`, `g_o(x)` of Eq. (21),
//!   produced by one MLP each (input/source and output/receiver). Following
//!   the reference implementation, the MLP output passes through a scaled
//!   sigmoid into `(gain_min, gain_max)`, and the position is encoded with
//!   `3 · 2 · N_f` Fourier features,
//!   `η(x) = [sin(πℓ_k x), cos(πℓ_k x)]_k`,
//!   `ℓ_k = f_min (f_max/f_min)^{k/(N_f−1)}`.
//! * The fixed parameters (`m`, `γ_k(z)`, `Φ`, `d(z)`) are not updated: they
//!   are the paper's fixed parameters (Sec. V-A).
//!
//! # Loss
//!
//! `L = λ_EDC L_EDC + λ_EDR L_EDR + Σ_k (λ_spectral L_spectral,k +
//! λ_sparsity L_sparsity,k)`, Eq. (24). `L_EDC` is Eq. (18) with the paper's
//! Bernoulli(0.5) time masking, `L_EDR` is Eq. (17) with a periodic Hann
//! window and 50 % hop (the paper leaves the window to the reference
//! implementation, which uses `win = 4096`, `hop = 2048`), `L_spectral` is
//! Eq. (19) and `L_sparsity` Eq. (20). The dB conversion follows the
//! reference implementation (`utils.db`): `10 log10(x + ε_f32)`, clipped at
//! `−200 dB`. With `ε_f32 = 1.19e-7` this floors the decay curves at about
//! `−69.25 dB`; without that floor the `1/x` in the gradient is unbounded at
//! the tail. (The literal Eq. 17/18 use `10 log10(x)`; the floor is the
//! reference implementation's stabilisation and is not in the paper text.)
//!
//! # Sample-count convention `K` (power-of-two IDFT variant)
//!
//! The paper evaluates the EDC/EDR over `K = 480_000` samples, the 10 s
//! window at 48 kHz used by its training schedule (Sec. V-C and Eq. 18; see
//! `learning.tex` lines 89–115 in the cached LaTeX source). This
//! implementation uses the **power-of-two IDFT variant** `K = 2^19 =
//! 524_288`, the next power of two above 480,000 and the length the repo's
//! radix-2 FFT supports, so the window is 9.2 % longer (524288/480000 =
//! 1.0923). The paper's own frequency-sampling rule,
//! `Q = 2^{ceil(log2(T60max fs))}`, rounds `480_000` up to `524_288` for
//! `T60max = 10 s` at 48 kHz, so the longer window is the rule's rounding,
//! not an extra modelling choice; it is not presented here as the paper's
//! exact 480,000-sample schedule. Measured effect
//! (`k_window_extension_has_a_measured_effect`, 48 kHz, `pred = 1.05 ·
//! target`): for a 2 s decay `L_EDC` is 0.139458 at `K = 524_288` vs 0.152326
//! at `K = 480_000` (Δ = −0.012867); the extra 44,288 samples are below the
//! dB floor and only dilute the `1/K` mean, and the ratio is exactly
//! `524288/480000 = 1.09227`. For a 10 s decay `L_EDC` is 0.423783 vs
//! 0.423785 (Δ = −2.4e-6; every sample is above the floor and a constant
//! 0.4238 dB offset dominates). The corresponding `L_EDR` values are 2.097e-5
//! vs 2.285e-5 (Δ = −1.9e-6) and 7.2e-5 vs 4.9e-3 (Δ = −4.9e-3); the second
//! EDR difference is a dB-floor crossing (the 10.9 s window's last frames fall
//! below `ε_f32`, where the pred/target difference vanishes), not a physical
//! tail effect.
//!
//! # Gradient
//!
//! Every gradient below is analytic; no finite differences are used in
//! training. The frequency-sampled transfer function is differentiated
//! through its resolvent: with `u = G⁻¹ b(x)`, `v = G⁻ᵀ c(x)` and `G =
//! D_m⁻¹Γ⁻¹ − A` at each bin, `∂H/∂b_i = v_i`, `∂H/∂c_i = u_i`,
//! `∂H/∂A_ij = v_i u_j`, `∂H/∂g_in,k = Σ_{i∈k} b_i v_i` and
//! `∂H/∂g_out,k = Σ_{i∈k} c_i u_i`. The time-domain losses are pulled back
//! through the inverse DFT and the STFT with their exact adjoints. Mixing
//! matrices are differentiated through `W_k` with the Fréchet derivative of
//! `expm` (forward mode over the `N'(N'−1)/2` free parameters, exact for
//! `N' ≤ 8`).
//!
//! The CPU path here is the bit-exact reference. The GPU shim
//! ([`crate::try_run_fdn_bin_transfer_gpu`]) is **not** used for training:
//! its output is not bit-identical to the CPU solve, and a gradient computed
//! against a different forward would not be the reference gradient. Training
//! on the GPU is the unfulfilled part of the Task 3 grant; the API here
//! has no host-only assumptions, so a kernel can be dropped in later.

use crate::fft::{Complex, FftPlan, irfft, rfft};
use crate::room::Pcg64;

use super::gfdn::{Gfdn, GfdnError, sparsity_denominator, stft_layout};
use super::linalg::{cmat_inverse, expm_skew_param_grad};

/// Pure predicate for this file's test-only sabotage legs: only the exact
/// strings `1` and `true` enable a leg. `0`, empty, padded, or any other value
/// is disabled, so a gate or profiling matrix that exports every flag as `0`
/// cannot perturb a green run.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Define one `ABRAS_SABOTAGE_*` leg for the trainer invariants below: a
/// cached test-only predicate plus a `false` production stub. Each leg is read
/// once per process, and the shipped library compiles the branch away.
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
    /// `ABRAS_SABOTAGE_MLP_ENCODE=1`: space the Fourier frequencies by
    /// `k/N_f` instead of `k/(N_f−1)`. Reds
    /// `fourier_features_match_the_paper_formula`.
    sabotage_mlp_encode,
    "ABRAS_SABOTAGE_MLP_ENCODE"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_MLP_GRAD=1`: drop the LayerNorm centering term in the
    /// backward pass. Reds `mlp_gradient_matches_finite_difference`.
    sabotage_mlp_grad,
    "ABRAS_SABOTAGE_MLP_GRAD"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_FFT_ADJOINT=1`: use the un-normalised interior bins
    /// (`1/n` instead of `2/n`) in `cotangent_irfft`. Reds
    /// `fft_adjoint_pair_matches_finite_difference`.
    sabotage_fft_adjoint,
    "ABRAS_SABOTAGE_FFT_ADJOINT"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_EDC_GRAD=1`: drop the tail accumulation of the EDC
    /// gradient (per-sample instead of cumulative). Reds
    /// `edc_gradient_matches_finite_difference`.
    sabotage_edc_grad,
    "ABRAS_SABOTAGE_EDC_GRAD"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_EDC_SUM=1`: report the EDC loss as the unnormalised
    /// sum instead of the `1/Q` mean (the gradient scales with it). Reds
    /// `k_window_extension_has_a_measured_effect`.
    sabotage_edc_sum,
    "ABRAS_SABOTAGE_EDC_SUM"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_EDR_GRAD=1`: drop the factor 2 of `dP/dS` in the EDR
    /// gradient. Reds `edr_gradient_matches_finite_difference`.
    sabotage_edr_grad,
    "ABRAS_SABOTAGE_EDR_GRAD"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_TRANSFER_GRAD=1`: transpose the `v u` outer product in
    /// `∂H/∂A`. Reds `transfer_gradient_matches_finite_difference`.
    sabotage_transfer_grad,
    "ABRAS_SABOTAGE_TRANSFER_GRAD"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_SPARSITY_GRAD=1`: flip the sign of `∂L/∂M` in the
    /// sparsity gradient. Reds `sparsity_gradient_matches_finite_difference`.
    sabotage_sparsity_grad,
    "ABRAS_SABOTAGE_SPARSITY_GRAD"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_NORMALIZE_GAINS=1`: normalise only `b`, not `c`. Reds
    /// `normalisation_gives_unit_group_energy`.
    sabotage_normalize_gains,
    "ABRAS_SABOTAGE_NORMALIZE_GAINS"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_ADAM_ASCENT=1`: take the Adam step uphill. Reds
    /// `training_reduces_the_loss_on_a_synthetic_target`.
    sabotage_adam_ascent,
    "ABRAS_SABOTAGE_ADAM_ASCENT"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_TRAIN_NONDETERMINISM=1`: re-seed the shuffle from the
    /// wall clock. Reds `training_is_deterministic_for_a_fixed_seed`.
    sabotage_train_nondeterminism,
    "ABRAS_SABOTAGE_TRAIN_NONDETERMINISM"
);

/// `f32::EPSILON` as `f64`: the additive floor of the reference
/// implementation's `db` helper. See [`db_power`].
pub const DB_EPS: f64 = 1.192_092_895_507_812_5e-7;
/// Lower clip of the reference implementation's `db` helper.
pub const DB_MIN: f64 = -200.0;

const LN10: f64 = core::f64::consts::LN_10;
const LN_EPS: f64 = 1e-5;

// ---------------------------------------------------------------------------
// Fourier features and the position MLP, Eq. (21).
// ---------------------------------------------------------------------------

/// Configuration of one position MLP, Eq. (21).
///
/// `hidden_layers` counts the repeated `Linear → LayerNorm → ReLU` blocks
/// *after* the input projection, matching the reference implementation's
/// `num_hidden_layers` (the paper's "N hidden layers", Sec. VI). The full
/// network is `Linear(6N_f, H) → LN → ReLU`, `hidden_layers × (Linear(H,H) →
/// LN → ReLU)`, `Linear(H, out)`.
#[derive(Debug, Clone, PartialEq)]
pub struct MlpConfig {
    pub hidden_layers: usize,
    pub neurons: usize,
    /// `N_f`, the number of Fourier frequencies (paper: 20).
    pub n_freq: usize,
    /// `f_min` in inverse metres (paper: 1).
    pub f_min: f64,
    /// `f_max` in inverse metres (paper: 32).
    pub f_max: f64,
    /// Lower output limit of the scaled sigmoid (reference: −1).
    pub gain_min: f64,
    /// Upper output limit of the scaled sigmoid (reference: +1).
    pub gain_max: f64,
    pub seed: u64,
}

impl Default for MlpConfig {
    fn default() -> Self {
        Self {
            hidden_layers: 1,
            neurons: 16,
            n_freq: 20,
            f_min: 1.0,
            f_max: 32.0,
            gain_min: -1.0,
            gain_max: 1.0,
            seed: 0,
        }
    }
}

#[derive(Debug, Clone)]
struct MlpLayer {
    n_in: usize,
    n_out: usize,
    has_ln: bool,
    w_off: usize,
    b_off: usize,
    g_off: usize,
    bb_off: usize,
}

#[derive(Debug, Clone)]
struct LayerCache {
    input: Vec<f64>,
    xhat: Vec<f64>,
    /// Post-ReLU activation `max(γ ⊙ x̂ + β, 0)`; `act[i] > 0` is the ReLU
    /// mask (the ReLU is applied to the LayerNorm output, not to `z`).
    act: Vec<f64>,
    inv_std: f64,
}

#[derive(Debug, Clone)]
struct MlpCache {
    layers: Vec<LayerCache>,
    sig: Vec<f64>,
}

/// One position MLP with the paper's Fourier encoding and He-initialised
/// `Linear → LayerNorm → ReLU` stack.
#[derive(Debug, Clone)]
pub struct PositionMlp {
    cfg: MlpConfig,
    n_out: usize,
    n_features: usize,
    layers: Vec<MlpLayer>,
    params: Vec<f64>,
}

impl PositionMlp {
    /// Build an MLP mapping a 3-D position to `n_out` gains.
    pub fn new(n_out: usize, cfg: MlpConfig) -> Result<Self, GfdnError> {
        if n_out == 0
            || cfg.neurons == 0
            || cfg.n_freq == 0
            || !cfg.f_min.is_finite()
            || cfg.f_min <= 0.0
            || !cfg.f_max.is_finite()
            || cfg.f_max < cfg.f_min
            || !cfg.gain_min.is_finite()
            || !cfg.gain_max.is_finite()
            || cfg.gain_max <= cfg.gain_min
        {
            return Err(GfdnError::InvalidConfig);
        }
        let n_features = 3 * 2 * cfg.n_freq;
        let mut dims: Vec<(usize, usize, bool)> = Vec::new();
        dims.push((n_features, cfg.neurons, true));
        for _ in 0..cfg.hidden_layers {
            dims.push((cfg.neurons, cfg.neurons, true));
        }
        dims.push((cfg.neurons, n_out, false));

        let mut layers = Vec::with_capacity(dims.len());
        let mut n_params = 0usize;
        for (n_in, n_out_l, has_ln) in dims {
            let w_off = n_params;
            n_params += n_in * n_out_l;
            let b_off = n_params;
            n_params += n_out_l;
            let (g_off, bb_off) = if has_ln {
                let g = n_params;
                n_params += n_out_l;
                let bb = n_params;
                n_params += n_out_l;
                (g, bb)
            } else {
                (0, 0)
            };
            layers.push(MlpLayer {
                n_in,
                n_out: n_out_l,
                has_ln,
                w_off,
                b_off,
                g_off,
                bb_off,
            });
        }

        let mut params = vec![0.0_f64; n_params];
        let mut rng = Pcg64::new(cfg.seed, 0x004D_4C50);
        for layer in &layers {
            let bound = (6.0 / layer.n_in as f64).sqrt();
            for v in &mut params[layer.w_off..layer.w_off + layer.n_in * layer.n_out] {
                *v = (2.0 * rng.next_f64() - 1.0) * bound;
            }
            if layer.has_ln {
                for v in &mut params[layer.g_off..layer.g_off + layer.n_out] {
                    *v = 1.0;
                }
            }
        }
        Ok(Self {
            cfg,
            n_out,
            n_features,
            layers,
            params,
        })
    }

    /// Number of Fourier features, `6 N_f`.
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Number of trainable scalars.
    pub fn n_params(&self) -> usize {
        self.params.len()
    }

    /// The flat parameter vector.
    pub fn params(&self) -> &[f64] {
        &self.params
    }

    /// Mutable access to the flat parameter vector, for the optimiser.
    pub fn params_mut(&mut self) -> &mut [f64] {
        &mut self.params
    }

    /// The paper's Fourier encoding of Eq. (21), in the reference
    /// implementation's order: for each frequency `ℓ_k`, the three sine
    /// features followed by the three cosine features.
    pub fn encode(&self, x: &[f64]) -> Vec<f64> {
        debug_assert_eq!(x.len(), 3);
        let mut out = Vec::with_capacity(self.n_features);
        let ratio = self.cfg.f_max / self.cfg.f_min;
        let spacing = if sabotage_mlp_encode() {
            self.cfg.n_freq
        } else {
            self.cfg.n_freq - 1
        };
        for k in 0..self.cfg.n_freq {
            let ell = if self.cfg.n_freq == 1 {
                self.cfg.f_min
            } else {
                self.cfg.f_min * ratio.powf(k as f64 / spacing as f64)
            };
            for &v in x {
                out.push((core::f64::consts::PI * ell * v).sin());
            }
            for &v in x {
                out.push((core::f64::consts::PI * ell * v).cos());
            }
        }
        out
    }

    /// Forward pass without caching.
    pub fn output(&self, x: &[f64]) -> Result<Vec<f64>, GfdnError> {
        Ok(self.forward_cached(x)?.0)
    }

    fn forward_cached(&self, x: &[f64]) -> Result<(Vec<f64>, MlpCache), GfdnError> {
        if x.len() != 3 || x.iter().any(|v| !v.is_finite()) {
            return Err(GfdnError::InvalidConfig);
        }
        let features = self.encode(x);
        let mut cur = features.clone();
        let mut caches = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let input = cur.clone();
            let mut z = vec![0.0_f64; layer.n_out];
            for o in 0..layer.n_out {
                let mut acc = self.params[layer.b_off + o];
                let row = layer.w_off + o * layer.n_in;
                for i in 0..layer.n_in {
                    acc += self.params[row + i] * input[i];
                }
                z[o] = acc;
            }
            let (xhat, inv_std, act) = if layer.has_ln {
                let mean = z.iter().sum::<f64>() / layer.n_out as f64;
                let var = z
                    .iter()
                    .map(|v| {
                        let d = v - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / layer.n_out as f64;
                let inv_std = 1.0 / (var + LN_EPS).sqrt();
                let xhat: Vec<f64> = z.iter().map(|v| (v - mean) * inv_std).collect();
                let act: Vec<f64> = xhat
                    .iter()
                    .enumerate()
                    .map(|(i, &xh)| {
                        let v = self.params[layer.g_off + i] * xh + self.params[layer.bb_off + i];
                        if v > 0.0 { v } else { 0.0 }
                    })
                    .collect();
                (xhat, inv_std, act)
            } else {
                (Vec::new(), 1.0, z.clone())
            };
            caches.push(LayerCache {
                input,
                xhat,
                act: act.clone(),
                inv_std,
            });
            cur = act;
        }

        let (lo, hi) = (self.cfg.gain_min, self.cfg.gain_max);
        let mut gains = vec![0.0_f64; self.n_out];
        let mut sig = vec![0.0_f64; self.n_out];
        for i in 0..self.n_out {
            let s = 1.0 / (1.0 + (-cur[i]).exp());
            sig[i] = s;
            gains[i] = lo + (hi - lo) * s;
        }
        Ok((
            gains,
            MlpCache {
                layers: caches,
                sig,
            },
        ))
    }

    /// Backpropagate `d_gains = ∂L/∂gains` into `grads` (accumulating).
    fn backward(
        &self,
        cache: &MlpCache,
        d_gains: &[f64],
        grads: &mut [f64],
    ) -> Result<(), GfdnError> {
        if d_gains.len() != self.n_out || grads.len() != self.params.len() {
            return Err(GfdnError::InvalidConfig);
        }
        let (lo, hi) = (self.cfg.gain_min, self.cfg.gain_max);
        let skip_centering = sabotage_mlp_grad();
        let mut d = vec![0.0_f64; self.n_out];
        for i in 0..self.n_out {
            d[i] = d_gains[i] * (hi - lo) * cache.sig[i] * (1.0 - cache.sig[i]);
        }
        for li in (0..self.layers.len()).rev() {
            let layer = &self.layers[li];
            let c = &cache.layers[li];
            let dz: Vec<f64> = if layer.has_ln {
                let mut dln = vec![0.0_f64; layer.n_out];
                for i in 0..layer.n_out {
                    dln[i] = if c.act[i] > 0.0 { d[i] } else { 0.0 };
                }
                let mut dxhat = vec![0.0_f64; layer.n_out];
                for i in 0..layer.n_out {
                    grads[layer.g_off + i] += dln[i] * c.xhat[i];
                    grads[layer.bb_off + i] += dln[i];
                    dxhat[i] = dln[i] * self.params[layer.g_off + i];
                }
                let mean_dxhat = dxhat.iter().sum::<f64>() / layer.n_out as f64;
                let mean_dxhat_xhat =
                    dxhat.iter().zip(&c.xhat).map(|(a, b)| a * b).sum::<f64>() / layer.n_out as f64;
                (0..layer.n_out)
                    .map(|i| {
                        let centered = if skip_centering {
                            dxhat[i]
                        } else {
                            dxhat[i] - mean_dxhat - c.xhat[i] * mean_dxhat_xhat
                        };
                        c.inv_std * centered
                    })
                    .collect()
            } else {
                d.clone()
            };
            for o in 0..layer.n_out {
                let row = layer.w_off + o * layer.n_in;
                for i in 0..layer.n_in {
                    grads[row + i] += dz[o] * c.input[i];
                }
                grads[layer.b_off + o] += dz[o];
            }
            if li == 0 {
                break;
            }
            let mut dx = vec![0.0_f64; layer.n_in];
            for (o, &dzo) in dz.iter().enumerate() {
                let row = layer.w_off + o * layer.n_in;
                for i in 0..layer.n_in {
                    dx[i] += self.params[row + i] * dzo;
                }
            }
            d = dx;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Positions.
// ---------------------------------------------------------------------------

/// Per-axis min/max used to normalise positions to `[0, 1]` before the
/// Fourier encoding, as the reference implementation does in its dataloader.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositionRanges {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl PositionRanges {
    /// Compute the ranges of a set of positions. Returns `None` for an empty
    /// set or a non-finite coordinate.
    pub fn from_points(points: impl Iterator<Item = [f64; 3]>) -> Option<Self> {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        let mut any = false;
        for p in points {
            if p.iter().any(|v| !v.is_finite()) {
                return None;
            }
            any = true;
            for k in 0..3 {
                min[k] = min[k].min(p[k]);
                max[k] = max[k].max(p[k]);
            }
        }
        if any { Some(Self { min, max }) } else { None }
    }

    /// `(x − min) / (max − min)`, per axis; a degenerate axis maps to zero.
    pub fn normalize(&self, p: &[f64; 3]) -> [f64; 3] {
        let mut out = [0.0_f64; 3];
        for k in 0..3 {
            let span = self.max[k] - self.min[k];
            out[k] = if span.abs() < 1e-12 {
                0.0
            } else {
                (p[k] - self.min[k]) / span
            };
        }
        out
    }
}

/// One source-receiver measurement.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetPair {
    /// Source position in metres (or any consistent unit).
    pub source: [f64; 3],
    /// Receiver position.
    pub receiver: [f64; 3],
    /// Target RIR in the time domain, exactly `n_ir` samples.
    pub ir: Vec<f64>,
}

// ---------------------------------------------------------------------------
// Training configuration and report.
// ---------------------------------------------------------------------------

/// Training hyper-parameters. The defaults are the paper's Sec. VI values
/// (`λ_EDC = 10`, `λ_sparsity = 2`, all others 1, 15 epochs) and the
/// reference implementation's optimiser settings (Adam, `lr = 0.01`,
/// `StepLR(step = 10 epochs, γ = 0.1)`, batch 32).
#[derive(Debug, Clone, PartialEq)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    /// Learning rate for the position MLPs.
    pub learning_rate: f64,
    /// Learning rate for the position-invariant gains `b, c`.
    pub io_learning_rate: f64,
    /// Learning rate for the mixing parameters `W_k`.
    pub coupling_learning_rate: f64,
    pub lr_step_epochs: usize,
    pub lr_gamma: f64,
    pub lambda_edc: f64,
    pub lambda_edr: f64,
    pub lambda_spectral: f64,
    pub lambda_sparsity: f64,
    /// STFT frame for the EDR loss (paper's window is fixed by the reference
    /// implementation: 4096 samples, hop 2048).
    pub edr_frame: usize,
    /// Draw the paper's Bernoulli(0.5) EDC time mask once per batch step.
    pub edc_mask: bool,
    /// Apply the paper's per-step unit-energy normalisation to `b, c`.
    pub normalize_gains: bool,
    /// Normalise positions to `[0, 1]` per axis over the training set.
    pub normalize_positions: bool,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 15,
            batch_size: 32,
            learning_rate: 1e-2,
            io_learning_rate: 1e-2,
            coupling_learning_rate: 1e-2,
            lr_step_epochs: 10,
            lr_gamma: 0.1,
            lambda_edc: 10.0,
            lambda_edr: 1.0,
            lambda_spectral: 1.0,
            lambda_sparsity: 2.0,
            edr_frame: 4096,
            edc_mask: true,
            normalize_gains: true,
            normalize_positions: true,
            seed: 0,
        }
    }
}

/// The individual loss terms of one batch.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LossTerms {
    pub total: f64,
    pub edc: f64,
    pub edr: f64,
    pub spectral: f64,
    pub sparsity: f64,
}

/// Result of [`DiffGfdn::train`].
#[derive(Debug, Clone, PartialEq)]
pub struct TrainReport {
    /// Mean total loss of each epoch.
    pub epoch_losses: Vec<f64>,
    /// Loss terms of the last batch of the last epoch.
    pub final_terms: LossTerms,
    /// Number of optimiser steps taken.
    pub steps: usize,
}

// ---------------------------------------------------------------------------
// DiffGFDN: network + position MLPs.
// ---------------------------------------------------------------------------

/// A GFDN with its two position MLPs, Eq. (21).
#[derive(Debug, Clone)]
pub struct DiffGfdn {
    pub net: Gfdn,
    /// Source-gain MLP. `None` fixes the source gains at unity, the paper's
    /// evaluation setting ("with a fixed source, unit-magnitude source gains
    /// are used", Sec. VI).
    pub input_mlp: Option<PositionMlp>,
    pub output_mlp: PositionMlp,
    pub source_ranges: Option<PositionRanges>,
    pub receiver_ranges: Option<PositionRanges>,
}

/// Source and receiver gains plus the caches needed for their backward pass.
type GainPair = (Vec<f64>, Vec<f64>, Option<MlpCache>, MlpCache);

/// Per-group losses and gradients with respect to `b`, `c`, and `W`.
type SpectralGrad = (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>);

/// STFT complex spectra and power spectra, one row per frame.
type StftPower = (Vec<Vec<Complex>>, Vec<Vec<f64>>);

impl DiffGfdn {
    /// Build the position MLPs around an existing network.
    pub fn new(
        net: Gfdn,
        input_cfg: Option<MlpConfig>,
        output_cfg: MlpConfig,
    ) -> Result<Self, GfdnError> {
        let g = net.groups();
        let input_mlp = match input_cfg {
            Some(cfg) => Some(PositionMlp::new(g, cfg)?),
            None => None,
        };
        let output_mlp = PositionMlp::new(g, output_cfg)?;
        Ok(Self {
            net,
            input_mlp,
            output_mlp,
            source_ranges: None,
            receiver_ranges: None,
        })
    }

    fn normalize_source(&self, p: [f64; 3]) -> [f64; 3] {
        self.source_ranges.as_ref().map_or(p, |r| r.normalize(&p))
    }

    fn normalize_receiver(&self, p: [f64; 3]) -> [f64; 3] {
        self.receiver_ranges.as_ref().map_or(p, |r| r.normalize(&p))
    }

    /// The position-dependent per-group gains `(g_in, g_out)` of Eq. (21).
    pub fn gains(
        &self,
        source: [f64; 3],
        receiver: [f64; 3],
    ) -> Result<(Vec<f64>, Vec<f64>), GfdnError> {
        let s = self.normalize_source(source);
        let r = self.normalize_receiver(receiver);
        let g_in = match &self.input_mlp {
            Some(mlp) => mlp.output(&s)?,
            None => vec![1.0_f64; self.net.groups()],
        };
        let g_out = self.output_mlp.output(&r)?;
        Ok((g_in, g_out))
    }

    fn gains_cached(&self, source: [f64; 3], receiver: [f64; 3]) -> Result<GainPair, GfdnError> {
        let s = self.normalize_source(source);
        let r = self.normalize_receiver(receiver);
        let (g_in, cin) = match &self.input_mlp {
            Some(mlp) => {
                let (g, c) = mlp.forward_cached(&s)?;
                (g, Some(c))
            }
            None => (vec![1.0_f64; self.net.groups()], None),
        };
        let (g_out, cout) = self.output_mlp.forward_cached(&r)?;
        Ok((g_in, g_out, cin, cout))
    }

    /// Full transfer function `H(x, z)`, Eq. (1), on the CPU reference path.
    pub fn response(
        &self,
        source: [f64; 3],
        receiver: [f64; 3],
    ) -> Result<Vec<Complex>, GfdnError> {
        let (g_in, g_out) = self.gains(source, receiver)?;
        let mut out = vec![Complex::ZERO; self.net.n_bins()];
        for band in 0..self.net.n_bands() {
            for (o, h) in out
                .iter_mut()
                .zip(self.net.band_transfer_cpu(band, &g_in, &g_out)?)
            {
                *o = o.add(h);
            }
        }
        self.net.add_direct_path(&mut out);
        Ok(out)
    }

    /// Full impulse response `ĥ(x, n)`, the inverse DFT of [`Self::response`].
    pub fn ir(&self, source: [f64; 3], receiver: [f64; 3]) -> Result<Vec<f64>, GfdnError> {
        Ok(irfft(&self.response(source, receiver)?))
    }

    /// Train the DiffGFDN end to end, Sec. V.
    pub fn train(
        &mut self,
        pairs: &[TargetPair],
        cfg: &TrainConfig,
    ) -> Result<TrainReport, GfdnError> {
        let n_ir = self.net.config().n_ir;
        validate_training(self, pairs, cfg, n_ir)?;
        if cfg.normalize_positions {
            self.source_ranges = PositionRanges::from_points(pairs.iter().map(|p| p.source));
            self.receiver_ranges = PositionRanges::from_points(pairs.iter().map(|p| p.receiver));
        }

        let g = self.net.groups();
        let np = self.net.lines_per_group();
        let n = g * np;
        let n_bands = self.net.n_bands();
        let nbins = self.net.n_bins();

        let mut b = self.net.input_gains().to_vec();
        let mut c = self.net.output_gains().to_vec();
        let mut w = self.net.skew_params().to_vec();

        let mut adam_b = AdamSlot::new(n);
        let mut adam_c = AdamSlot::new(n);
        let mut adam_w = AdamSlot::new(g * np * np);
        let mlp_in_params = self.input_mlp.as_ref().map_or(0, PositionMlp::n_params);
        let mlp_out_params = self.output_mlp.n_params();
        let mut adam_mlp_in = AdamSlot::new(mlp_in_params);
        let mut adam_mlp_out = AdamSlot::new(mlp_out_params);
        let mut gmlp_in = vec![0.0_f64; mlp_in_params];
        let mut gmlp_out = vec![0.0_f64; mlp_out_params];

        let shuffle_seed = if sabotage_train_nondeterminism() {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos() as u64);
            cfg.seed ^ now
        } else {
            cfg.seed
        };
        let mut rng = Pcg64::new(shuffle_seed, 0x0007_EA11);
        let mut order: Vec<usize> = (0..pairs.len()).collect();
        let mut epoch_losses = Vec::with_capacity(cfg.epochs);
        let mut final_terms = LossTerms::default();
        let mut steps = 0usize;

        for epoch in 0..cfg.epochs {
            let lr_epoch = epoch.checked_div(cfg.lr_step_epochs).unwrap_or(0);
            let decay = cfg.lr_gamma.powi(lr_epoch as i32);
            let lr_mlp = cfg.learning_rate * decay;
            let lr_io = cfg.io_learning_rate * decay;
            let lr_coupling = cfg.coupling_learning_rate * decay;

            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                order.swap(i, j);
            }

            let mut epoch_total = 0.0_f64;
            let mut epoch_batches = 0usize;

            for batch in order.chunks(cfg.batch_size) {
                // The paper normalises the gains before each training step
                // (reference `Trainer::normalize`), so the forward pass sees
                // the normalised network.
                self.net.set_input_gains(&b)?;
                self.net.set_output_gains(&c)?;
                self.net.set_skew_params(&w)?;
                if cfg.normalize_gains {
                    normalize_gains(&mut b, &mut c, &self.net);
                    self.net.set_input_gains(&b)?;
                    self.net.set_output_gains(&c)?;
                }

                let mut gb = vec![vec![0.0_f64; np]; g];
                let mut gc = vec![vec![0.0_f64; np]; g];
                let mut ga = vec![0.0_f64; n * n];
                gmlp_in.fill(0.0);
                gmlp_out.fill(0.0);
                let keep: Vec<bool> = if cfg.edc_mask {
                    (0..n_ir).map(|_| rng.next_f64() < 0.5).collect()
                } else {
                    vec![true; n_ir]
                };

                let mut edc_sum = 0.0_f64;
                let mut edr_sum = 0.0_f64;
                for &pi in batch {
                    let pair = &pairs[pi];
                    let (g_in, g_out, cin, cout) = self.gains_cached(pair.source, pair.receiver)?;

                    let mut spec = vec![Complex::ZERO; nbins];
                    for band in 0..n_bands {
                        for (o, h) in spec
                            .iter_mut()
                            .zip(self.net.band_transfer_cpu(band, &g_in, &g_out)?)
                        {
                            *o = o.add(h);
                        }
                    }
                    self.net.add_direct_path(&mut spec);
                    let h = irfft(&spec);

                    let (edc, d_edc) = edc_loss_and_grad(&pair.ir, &h, &keep)?;
                    let (edr, d_edr) = edr_loss_and_grad(&pair.ir, &h, cfg.edr_frame)?;
                    edc_sum += edc;
                    edr_sum += edr;

                    let mut dh = vec![0.0_f64; n_ir];
                    for i in 0..n_ir {
                        dh[i] = cfg.lambda_edc * d_edc[i] + cfg.lambda_edr * d_edr[i];
                    }
                    let cot = cotangent_irfft(&dh, n_ir);
                    let mut gg_in = vec![0.0_f64; g];
                    let mut gg_out = vec![0.0_f64; g];
                    accumulate_transfer_grads(
                        &self.net,
                        &g_in,
                        &g_out,
                        &cot,
                        &mut gb,
                        &mut gc,
                        &mut ga,
                        &mut gg_in,
                        &mut gg_out,
                    )?;
                    if let (Some(mlp), Some(cache)) = (&self.input_mlp, &cin) {
                        mlp.backward(cache, &gg_in, &mut gmlp_in)?;
                    }
                    self.output_mlp.backward(&cout, &gg_out, &mut gmlp_out)?;
                }

                let inv_batch = 1.0 / batch.len() as f64;
                let (spectral, gb_s, gc_s, gw_s) = spectral_loss_and_grad(&self.net, nbins)?;
                let (sparsity, gw_p) = sparsity_loss_and_grad(&self.net);
                let gw_main = w_grad_from_a_grad(&self.net, &ga);

                for k in 0..g {
                    for i in 0..np {
                        gb[k][i] = gb[k][i] * inv_batch + cfg.lambda_spectral * gb_s[k][i];
                        gc[k][i] = gc[k][i] * inv_batch + cfg.lambda_spectral * gc_s[k][i];
                    }
                }
                let mut gw = vec![vec![0.0_f64; np * np]; g];
                for k in 0..g {
                    for idx in 0..np * np {
                        gw[k][idx] = gw_main[k][idx] * inv_batch
                            + cfg.lambda_spectral * gw_s[k][idx]
                            + cfg.lambda_sparsity * gw_p[k][idx];
                    }
                }
                for v in &mut gmlp_in {
                    *v *= inv_batch;
                }
                for v in &mut gmlp_out {
                    *v *= inv_batch;
                }

                let spectral_sum: f64 = spectral.iter().sum();
                let sparsity_sum: f64 = sparsity.iter().sum();
                let total = cfg.lambda_edc * edc_sum * inv_batch
                    + cfg.lambda_edr * edr_sum * inv_batch
                    + cfg.lambda_spectral * spectral_sum
                    + cfg.lambda_sparsity * sparsity_sum;

                steps += 1;
                let t = steps as u32;
                let mut b_flat = flatten(&b);
                let mut c_flat = flatten(&c);
                let mut w_flat = flatten(&w);
                adam_b.step(&mut b_flat, &flatten(&gb), lr_io, t);
                adam_c.step(&mut c_flat, &flatten(&gc), lr_io, t);
                adam_w.step(&mut w_flat, &flatten(&gw), lr_coupling, t);
                b = unflatten(&b_flat, g, np);
                c = unflatten(&c_flat, g, np);
                w = unflatten(&w_flat, g, np * np);
                mask_strict_upper(&mut w, np);
                if let Some(mlp) = &mut self.input_mlp {
                    adam_mlp_in.step(mlp.params_mut(), &gmlp_in, lr_mlp, t);
                }
                adam_mlp_out.step(self.output_mlp.params_mut(), &gmlp_out, lr_mlp, t);

                epoch_total += total;
                epoch_batches += 1;
                final_terms = LossTerms {
                    total,
                    edc: edc_sum * inv_batch,
                    edr: edr_sum * inv_batch,
                    spectral: spectral_sum,
                    sparsity: sparsity_sum,
                };
            }
            epoch_losses.push(epoch_total / epoch_batches.max(1) as f64);
        }

        self.net.set_input_gains(&b)?;
        self.net.set_output_gains(&c)?;
        self.net.set_skew_params(&w)?;

        Ok(TrainReport {
            epoch_losses,
            final_terms,
            steps,
        })
    }
}

// ---------------------------------------------------------------------------
// Validation.
// ---------------------------------------------------------------------------

fn validate_training(
    dg: &DiffGfdn,
    pairs: &[TargetPair],
    cfg: &TrainConfig,
    n_ir: usize,
) -> Result<(), GfdnError> {
    if pairs.is_empty()
        || cfg.epochs == 0
        || cfg.batch_size == 0
        || !cfg.learning_rate.is_finite()
        || cfg.learning_rate <= 0.0
        || !cfg.io_learning_rate.is_finite()
        || cfg.io_learning_rate <= 0.0
        || !cfg.coupling_learning_rate.is_finite()
        || cfg.coupling_learning_rate <= 0.0
        || !cfg.lr_gamma.is_finite()
        || cfg.lr_gamma <= 0.0
        || !cfg.lambda_edc.is_finite()
        || cfg.lambda_edc < 0.0
        || !cfg.lambda_edr.is_finite()
        || cfg.lambda_edr < 0.0
        || !cfg.lambda_spectral.is_finite()
        || cfg.lambda_spectral < 0.0
        || !cfg.lambda_sparsity.is_finite()
        || cfg.lambda_sparsity < 0.0
    {
        return Err(GfdnError::InvalidConfig);
    }
    let frame = cfg.edr_frame;
    if frame < 8 || !frame.is_power_of_two() || frame > n_ir || !n_ir.is_multiple_of(frame / 2) {
        return Err(GfdnError::InvalidConfig);
    }
    for p in pairs {
        if p.ir.len() != n_ir
            || p.source.iter().any(|v| !v.is_finite())
            || p.receiver.iter().any(|v| !v.is_finite())
            || p.ir.iter().any(|v| !v.is_finite())
        {
            return Err(GfdnError::LengthMismatch);
        }
    }
    if let Some(mlp) = &dg.input_mlp
        && mlp.n_out != dg.net.groups()
    {
        return Err(GfdnError::InvalidConfig);
    }
    if dg.output_mlp.n_out != dg.net.groups() {
        return Err(GfdnError::InvalidConfig);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// dB and losses.
// ---------------------------------------------------------------------------

/// The reference implementation's `db(x, is_squared=True)`:
/// `max(10 log10(x + ε_f32), −200)`.
#[must_use]
pub fn db_power(x: f64) -> f64 {
    (10.0 * (x + DB_EPS).log10()).max(DB_MIN)
}

/// Derivative of [`db_power`], zero inside the clip.
fn db_power_grad(x: f64) -> f64 {
    let v = 10.0 * (x + DB_EPS).log10();
    if v <= DB_MIN {
        0.0
    } else {
        10.0 / ((x + DB_EPS) * LN10)
    }
}

/// Backward cumulative energy `T(n) = Σ_{l≥n} x(l)²`, Eq. (18).
fn backward_energy(x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; x.len()];
    let mut acc = 0.0_f64;
    for n in (0..x.len()).rev() {
        acc += x[n] * x[n];
        out[n] = acc;
    }
    out
}

/// EDC loss and its gradient with respect to `pred`, Eqs. (18) and (24).
///
/// `keep` is the Bernoulli mask over time indices; the loss is the mean
/// absolute dB difference over the kept indices. Returns `(loss, ∂L/∂pred)`.
pub fn edc_loss_and_grad(
    target: &[f64],
    pred: &[f64],
    keep: &[bool],
) -> Result<(f64, Vec<f64>), GfdnError> {
    if target.len() != pred.len() || keep.len() != target.len() {
        return Err(GfdnError::LengthMismatch);
    }
    let n = pred.len();
    let t_pred = backward_energy(pred);
    let t_tgt = backward_energy(target);
    let mut count = 0usize;
    let mut loss = 0.0_f64;
    let mut dldt = vec![0.0_f64; n];
    for i in 0..n {
        if !keep[i] {
            continue;
        }
        count += 1;
        let e_t = db_power(t_tgt[i]);
        let e_p = db_power(t_pred[i]);
        loss += (e_t - e_p).abs();
        let sign = if e_t > e_p {
            1.0
        } else if e_t < e_p {
            -1.0
        } else {
            0.0
        };
        dldt[i] = -sign * db_power_grad(t_pred[i]);
    }
    if count == 0 {
        return Ok((0.0, vec![0.0; n]));
    }
    // The mean's `1/Q`; the sabotage reports the sum and scales the gradient
    // with it, so the finite-difference identity still holds under the leg.
    let norm = if sabotage_edc_sum() {
        1.0
    } else {
        1.0 / count as f64
    };
    let drop_tail = sabotage_edc_grad();
    loss *= norm;
    let mut dh = vec![0.0_f64; n];
    let mut acc = 0.0_f64;
    for i in 0..n {
        acc += dldt[i] * norm;
        dh[i] = if drop_tail {
            2.0 * pred[i] * dldt[i] * norm
        } else {
            2.0 * pred[i] * acc
        };
    }
    Ok((loss, dh))
}

/// Complex STFT with the reference implementation's window and hop. The
/// signal is zero-padded to a multiple of the hop, as `get_stft_torch` in the
/// reference code does before `torch.stft(..., center=False)`; [`stft_layout`]
/// is the shared frame policy.
fn stft_complex_power(ir: &[f64], frame: usize) -> Result<StftPower, GfdnError> {
    let (hop, frames) = stft_layout(ir.len(), frame)?;
    let window: Vec<f64> = (0..frame)
        .map(|n| {
            let x = 2.0 * core::f64::consts::PI * n as f64 / frame as f64;
            0.5 - 0.5 * x.cos()
        })
        .collect();
    let plan = FftPlan::new(frame);
    let mut scratch = vec![Complex::ZERO; frame];
    let mut buf = vec![0.0_f64; frame];
    let mut spec = vec![Complex::ZERO; frame / 2 + 1];
    let mut s_out = Vec::with_capacity(frames);
    let mut p_out = Vec::with_capacity(frames);
    for f in 0..frames {
        for n in 0..frame {
            let idx = f * hop + n;
            buf[n] = if idx < ir.len() { ir[idx] } else { 0.0 } * window[n];
        }
        plan.rfft(&buf, &mut scratch, &mut spec);
        p_out.push(spec.iter().map(|v| v.norm_sq()).collect());
        s_out.push(spec.clone());
    }
    Ok((s_out, p_out))
}

/// EDR loss and its gradient with respect to `pred`, Eqs. (17) and (24).
///
/// The numerator is `Σ_{k,j} |EDR_tgt(k,j) − EDR_pred(k,j)|`, the denominator
/// `Σ_{k,j} |EDR_tgt(k,j)|`, as in the reference implementation. Returns
/// `(loss, ∂L/∂pred)`.
pub fn edr_loss_and_grad(
    target: &[f64],
    pred: &[f64],
    frame: usize,
) -> Result<(f64, Vec<f64>), GfdnError> {
    if target.len() != pred.len() {
        return Err(GfdnError::LengthMismatch);
    }
    let (s_pred, p_pred) = stft_complex_power(pred, frame)?;
    let (_, p_tgt) = stft_complex_power(target, frame)?;
    let frames = p_pred.len();
    let bins = p_pred[0].len();
    let n = pred.len();
    let hop = frame / 2;

    let mut t_pred = vec![vec![0.0_f64; frames]; bins];
    let mut t_tgt = vec![vec![0.0_f64; frames]; bins];
    for k in 0..bins {
        let mut acc_p = 0.0_f64;
        let mut acc_t = 0.0_f64;
        for j in (0..frames).rev() {
            acc_p += p_pred[j][k];
            acc_t += p_tgt[j][k];
            t_pred[k][j] = acc_p;
            t_tgt[k][j] = acc_t;
        }
    }
    let mut den = 0.0_f64;
    for row in &t_tgt {
        for value in row {
            den += db_power(*value).abs();
        }
    }
    if den <= 0.0 {
        return Ok((0.0, vec![0.0; n]));
    }
    let mut loss = 0.0_f64;
    let mut dldt = vec![vec![0.0_f64; frames]; bins];
    for k in 0..bins {
        for j in 0..frames {
            let e_t = db_power(t_tgt[k][j]);
            let e_p = db_power(t_pred[k][j]);
            loss += (e_t - e_p).abs();
            let sign = if e_t > e_p {
                1.0
            } else if e_t < e_p {
                -1.0
            } else {
                0.0
            };
            dldt[k][j] = -sign * db_power_grad(t_pred[k][j]) / den;
        }
    }
    loss /= den;

    //dL/dP[k][τ] = Σ_{j≤τ} dL/dT[k][j]
    let mut dp = vec![vec![0.0_f64; bins]; frames];
    for k in 0..bins {
        let mut acc = 0.0_f64;
        for j in 0..frames {
            acc += dldt[k][j];
            dp[j][k] = acc;
        }
    }

    let window: Vec<f64> = (0..frame)
        .map(|i| {
            let x = 2.0 * core::f64::consts::PI * i as f64 / frame as f64;
            0.5 - 0.5 * x.cos()
        })
        .collect();
    let dp_ds = if sabotage_edr_grad() { 1.0 } else { 2.0 };
    let mut dh = vec![0.0_f64; n];
    for f in 0..frames {
        let mut cot = vec![Complex::ZERO; bins];
        for k in 0..bins {
            // P = |S|², so dP/dS = 2 S.
            cot[k] = s_pred[f][k].scale(dp_ds * dp[f][k]);
        }
        let dbuf = adjoint_rfft(&cot, frame);
        for i in 0..frame {
            let idx = f * hop + i;
            if idx < n {
                dh[idx] += dbuf[i] * window[i];
            }
        }
    }
    Ok((loss, dh))
}

// ---------------------------------------------------------------------------
// FFT adjoints (verified against finite differences in the tests).
// ---------------------------------------------------------------------------

/// Cotangent of the half-spectrum `H` for `h = irfft(H)` and a real
/// cotangent `dh = ∂L/∂h`, i.e. the complex `g` with
/// `δL = Re Σ_k conj(g_k) δH_k`.
fn cotangent_irfft(dh: &[f64], n: usize) -> Vec<Complex> {
    debug_assert_eq!(dh.len(), n);
    let spec = rfft(dh);
    let nb = n / 2 + 1;
    debug_assert_eq!(spec.len(), nb);
    let mut out = vec![Complex::ZERO; nb];
    let interior = if sabotage_fft_adjoint() {
        1.0 / n as f64
    } else {
        2.0 / n as f64
    };
    out[0] = Complex::new(spec[0].re / n as f64, 0.0);
    out[nb - 1] = Complex::new(spec[nb - 1].re / n as f64, 0.0);
    for (o, s) in out.iter_mut().zip(&spec).take(nb - 1).skip(1) {
        *o = s.scale(interior);
    }
    out
}

/// Adjoint of the real FFT: maps a half-spectrum cotangent `g` to the real
/// vector `x` with `δL = Σ_n x_n δx_n` for `δL = Re Σ_k conj(g_k) rfft(δx)_k`.
fn adjoint_rfft(cot: &[Complex], n: usize) -> Vec<f64> {
    let nb = n / 2 + 1;
    debug_assert_eq!(cot.len(), nb);
    let mut spec = cot.to_vec();
    spec[0] = Complex::new(spec[0].re, 0.0);
    spec[nb - 1] = Complex::new(spec[nb - 1].re, 0.0);
    for v in spec.iter_mut().take(nb - 1).skip(1) {
        *v = v.scale(0.5);
    }
    let mut out = irfft(&spec);
    let scale = n as f64;
    for v in &mut out {
        *v *= scale;
    }
    out
}

// ---------------------------------------------------------------------------
// Transfer-function gradients.
// ---------------------------------------------------------------------------

/// Accumulate the gradients of `b`, `c`, `A`, `g_in` and `g_out` from one
/// position pair, given the cotangent of the full transfer function.
#[allow(clippy::too_many_arguments)]
fn accumulate_transfer_grads(
    net: &Gfdn,
    g_in: &[f64],
    g_out: &[f64],
    cot: &[Complex],
    gb: &mut [Vec<f64>],
    gc: &mut [Vec<f64>],
    ga: &mut [f64],
    gg_in: &mut [f64],
    gg_out: &mut [f64],
) -> Result<(), GfdnError> {
    let g = net.groups();
    let np = net.lines_per_group();
    let n = g * np;
    let nbins = net.n_bins();
    if cot.len() != nbins {
        return Err(GfdnError::LengthMismatch);
    }
    let transposed = sabotage_transfer_grad();
    let a = net.feedback_matrix();
    for band in 0..net.n_bands() {
        let gamma = net.gamma(band);
        for (q, &cot_q) in cot.iter().enumerate() {
            let z = net.z_at(q);
            let mut sys = vec![Complex::ZERO; n * n];
            for (k, gamma_k) in gamma.iter().enumerate() {
                for (i, &gamma_ki) in gamma_k.iter().enumerate() {
                    let idx = k * np + i;
                    sys[idx * n + idx] = cpow(z, net.config().delays[k][i]).scale(1.0 / gamma_ki);
                }
            }
            for (s, &ai) in sys.iter_mut().zip(&a) {
                *s = s.sub(Complex::new(ai, 0.0));
            }
            let inv = cmat_inverse(&sys, n).ok_or(GfdnError::SingularAtBin(q))?;

            let mut u = vec![Complex::ZERO; n];
            let mut v = vec![Complex::ZERO; n];
            for i in 0..n {
                let bx = net.input_gains()[i / np][i % np] * g_in[i / np];
                if bx != 0.0 {
                    for j in 0..n {
                        u[j] = u[j].add(inv[j * n + i].scale(bx));
                    }
                }
            }
            for j in 0..n {
                let cx = net.output_gains()[j / np][j % np] * g_out[j / np];
                if cx != 0.0 {
                    for i in 0..n {
                        v[i] = v[i].add(inv[j * n + i].scale(cx));
                    }
                }
            }

            let gqc = cot_q.conj();
            let mut sum_b = vec![Complex::ZERO; g];
            let mut sum_c = vec![Complex::ZERO; g];
            for k in 0..g {
                for i in 0..np {
                    let idx = k * np + i;
                    gb[k][i] += gqc.mul(v[idx]).scale(g_in[k]).re;
                    gc[k][i] += gqc.mul(u[idx]).scale(g_out[k]).re;
                    sum_b[k] = sum_b[k].add(v[idx].scale(net.input_gains()[k][i]));
                    sum_c[k] = sum_c[k].add(u[idx].scale(net.output_gains()[k][i]));
                }
                gg_in[k] += gqc.mul(sum_b[k]).re;
                gg_out[k] += gqc.mul(sum_c[k]).re;
            }
            for i in 0..n {
                for j in 0..n {
                    let (row, col) = if transposed {
                        (u[i], v[j])
                    } else {
                        (v[i], u[j])
                    };
                    ga[i * n + j] += gqc.mul(row.mul(col)).re;
                }
            }
        }
    }
    Ok(())
}

/// Chain `∂L/∂A` (full `N × N`) through `A_kl = Φ_kl M_k M_l` to `∂L/∂M_k`,
/// then through `M_k = exp(W_k,Tr − W_k,Trᵀ)` to `∂L/∂W_k`.
fn w_grad_from_a_grad(net: &Gfdn, ga: &[f64]) -> Vec<Vec<f64>> {
    let g = net.groups();
    let np = net.lines_per_group();
    let n = g * np;
    let mut out = vec![vec![0.0_f64; np * np]; g];
    for k in 0..g {
        let mut gm = vec![0.0_f64; np * np];
        for l in 0..g {
            let c_kl = net.coupling_matrix()[k * g + l];
            let c_lk = net.coupling_matrix()[l * g + k];
            let ml = net.mixing_matrix(l);
            if c_kl != 0.0 {
                // c_kl · G_kl · M_lᵀ
                for i in 0..np {
                    for j in 0..np {
                        let mut acc = 0.0_f64;
                        for a2 in 0..np {
                            acc += ga[(k * np + i) * n + (l * np + a2)] * ml[j * np + a2];
                        }
                        gm[i * np + j] += c_kl * acc;
                    }
                }
            }
            if c_lk != 0.0 {
                // c_lk · M_lᵀ · G_lk
                for i in 0..np {
                    for j in 0..np {
                        let mut acc = 0.0_f64;
                        for a2 in 0..np {
                            acc += ml[a2 * np + i] * ga[(l * np + a2) * n + (k * np + j)];
                        }
                        gm[i * np + j] += c_lk * acc;
                    }
                }
            }
        }
        out[k] = expm_param_grad_paper(&net.skew_params()[k], &gm, np);
    }
    out
}

/// Gradient of a loss that depends on `M = exp(W − Wᵀ)` with respect to the
/// strictly-upper entries of `W`.
///
/// [`expm_skew_param_grad`] differentiates `exp(Wᵀ − W)`; since that is
/// `Mᵀ`, passing the transposed cotangent differentiates the same loss.
fn expm_param_grad_paper(w: &[f64], grad_m: &[f64], n: usize) -> Vec<f64> {
    let mut gm_t = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            gm_t[i * n + j] = grad_m[j * n + i];
        }
    }
    expm_skew_param_grad(w, &gm_t, n)
}

/// Spectral colouration losses (Eq. 19) and their gradients.
///
/// Returns `(losses, ∂L/∂b, ∂L/∂c, ∂L/∂W)` with one entry per group. The
/// loss is evaluated on the lossless prototype `(D_mk⁻¹ − Φ_kk M_k²)⁻¹`,
/// i.e. the same diagonal block the synthesis uses (see the `gfdn` module
/// note on Eq. 19's printed `M_k`).
fn spectral_loss_and_grad(net: &Gfdn, nbins: usize) -> Result<SpectralGrad, GfdnError> {
    let g = net.groups();
    let np = net.lines_per_group();
    let n = g * np;
    let a = net.feedback_matrix();
    let mut losses = vec![0.0_f64; g];
    let mut gb = vec![vec![0.0_f64; np]; g];
    let mut gc = vec![vec![0.0_f64; np]; g];
    let mut gw = vec![vec![0.0_f64; np * np]; g];
    for k in 0..g {
        let mut ga = vec![0.0_f64; np * np];
        let mut loss = 0.0_f64;
        let b = &net.input_gains()[k];
        let c = &net.output_gains()[k];
        for q in 0..nbins {
            let z = net.z_at(q);
            let mut sys = vec![Complex::ZERO; np * np];
            for i in 0..np {
                sys[i * np + i] = cpow(z, net.config().delays[k][i]);
                for j in 0..np {
                    sys[i * np + j] =
                        sys[i * np + j].sub(Complex::new(a[(k * np + i) * n + (k * np + j)], 0.0));
                }
            }
            let inv = cmat_inverse(&sys, np).ok_or(GfdnError::SingularAtBin(q))?;
            let mut u = vec![Complex::ZERO; np];
            let mut v = vec![Complex::ZERO; np];
            for i in 0..np {
                if b[i] != 0.0 {
                    for j in 0..np {
                        u[j] = u[j].add(inv[j * np + i].scale(b[i]));
                    }
                }
            }
            for j in 0..np {
                if c[j] != 0.0 {
                    for i in 0..np {
                        v[i] = v[i].add(inv[j * np + i].scale(c[j]));
                    }
                }
            }
            let mut h = Complex::ZERO;
            for i in 0..np {
                h = h.add(u[i].scale(c[i]));
            }
            let mag = h.norm();
            let d = mag - 1.0;
            loss += d * d / nbins as f64;
            let gq = if mag > 0.0 {
                h.scale(2.0 * d / (nbins as f64 * mag))
            } else {
                Complex::ZERO
            };
            let gqc = gq.conj();
            for i in 0..np {
                gb[k][i] += gqc.mul(v[i]).re;
                gc[k][i] += gqc.mul(u[i]).re;
                for j in 0..np {
                    ga[i * np + j] += gqc.mul(v[i].mul(u[j])).re;
                }
            }
        }
        let phi_kk = net.coupling_matrix()[k * g + k];
        let mk = net.mixing_matrix(k);
        let mut gm = vec![0.0_f64; np * np];
        // A_kk = Φ_kk M_k², so dL/dM_k = Φ_kk (G_A M_kᵀ + M_kᵀ G_A).
        for i in 0..np {
            for j in 0..np {
                let mut left = 0.0_f64;
                for a2 in 0..np {
                    left += ga[i * np + a2] * mk[j * np + a2];
                }
                let mut right = 0.0_f64;
                for a2 in 0..np {
                    right += mk[a2 * np + i] * ga[a2 * np + j];
                }
                gm[i * np + j] = phi_kk * (left + right);
            }
        }
        gw[k] = expm_param_grad_paper(&net.skew_params()[k], &gm, np);
        losses[k] = loss;
    }
    Ok((losses, gb, gc, gw))
}

/// Sparsity losses and their gradients with respect to `W`.
///
/// The denominator is `N(√N − 1)` — the form both reference implementations
/// use, not the `N√N − 1` printed in the paper's Eq. (20); see
/// [`Gfdn::sparsity_losses`](super::gfdn::Gfdn::sparsity_losses).
fn sparsity_loss_and_grad(net: &Gfdn) -> (Vec<f64>, Vec<Vec<f64>>) {
    let g = net.groups();
    let np = net.lines_per_group();
    let losses = net.sparsity_losses();
    let mut gw = vec![vec![0.0_f64; np * np]; g];
    if np < 2 {
        return (losses, gw);
    }
    let denom = sparsity_denominator(np);
    let sign = if sabotage_sparsity_grad() { 1.0 } else { -1.0 };
    for (k, slot) in gw.iter_mut().enumerate() {
        let mut gm = vec![0.0_f64; np * np];
        for (idx, &v) in net.mixing_matrix(k).iter().enumerate() {
            gm[idx] = sign * v.signum() / denom;
        }
        *slot = expm_param_grad_paper(&net.skew_params()[k], &gm, np);
    }
    (losses, gw)
}

/// The paper's per-step unit-energy normalisation of `b` and `c`
/// (reference `Trainer::normalize`): each group's lossless prototype
/// response is scaled so that its mean `|H_k|²` over the frequency grid is
/// one, by dividing both `b_k` and `c_k` by `E_k^{1/4}`.
fn normalize_gains(b: &mut [Vec<f64>], c: &mut [Vec<f64>], net: &Gfdn) {
    let g = net.groups();
    let np = net.lines_per_group();
    let n = g * np;
    let nbins = net.n_bins();
    let normalize_output = !sabotage_normalize_gains();
    let a = net.feedback_matrix();
    for k in 0..g {
        let mut energy = 0.0_f64;
        for q in 0..nbins {
            let z = net.z_at(q);
            let mut sys = vec![Complex::ZERO; np * np];
            for i in 0..np {
                sys[i * np + i] = cpow(z, net.config().delays[k][i]);
                for j in 0..np {
                    sys[i * np + j] =
                        sys[i * np + j].sub(Complex::new(a[(k * np + i) * n + (k * np + j)], 0.0));
                }
            }
            let Some(inv) = cmat_inverse(&sys, np) else {
                return;
            };
            let mut u = vec![Complex::ZERO; np];
            for i in 0..np {
                if b[k][i] != 0.0 {
                    for j in 0..np {
                        u[j] = u[j].add(inv[j * np + i].scale(b[k][i]));
                    }
                }
            }
            let mut h = Complex::ZERO;
            for i in 0..np {
                h = h.add(u[i].scale(c[k][i]));
            }
            energy += h.norm_sq();
        }
        energy /= nbins as f64;
        if energy > 0.0 && energy.is_finite() {
            let scale = energy.powf(-0.25);
            for v in &mut b[k] {
                *v *= scale;
            }
            if normalize_output {
                for v in &mut c[k] {
                    *v *= scale;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Optimiser and small helpers.
// ---------------------------------------------------------------------------

/// Adam with the reference implementation's defaults
/// (`β1 = 0.9`, `β2 = 0.999`, `ε = 1e-8`).
struct AdamSlot {
    m: Vec<f64>,
    v: Vec<f64>,
}

impl AdamSlot {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    fn step(&mut self, params: &mut [f64], grads: &[f64], lr: f64, t: u32) {
        debug_assert_eq!(params.len(), self.m.len());
        debug_assert_eq!(grads.len(), self.m.len());
        const B1: f64 = 0.9;
        const B2: f64 = 0.999;
        const EPS: f64 = 1e-8;
        let bc1 = 1.0 - B1.powi(t as i32);
        let bc2 = 1.0 - B2.powi(t as i32);
        let direction = if sabotage_adam_ascent() { 1.0 } else { -1.0 };
        for i in 0..params.len() {
            let g = grads[i];
            self.m[i] = B1 * self.m[i] + (1.0 - B1) * g;
            self.v[i] = B2 * self.v[i] + (1.0 - B2) * g * g;
            let mhat = self.m[i] / bc1;
            let vhat = self.v[i] / bc2;
            params[i] += direction * lr * mhat / (vhat.sqrt() + EPS);
        }
    }
}

fn flatten(v: &[Vec<f64>]) -> Vec<f64> {
    v.iter().flat_map(|r| r.iter().copied()).collect()
}

fn unflatten(flat: &[f64], rows: usize, cols: usize) -> Vec<Vec<f64>> {
    (0..rows)
        .map(|i| flat[i * cols..(i + 1) * cols].to_vec())
        .collect()
}

/// Zero every entry of `W_k` that is not strictly upper triangular.
fn mask_strict_upper(w: &mut [Vec<f64>], n: usize) {
    for wk in w {
        for i in 0..n {
            for j in 0..=i {
                wk[i * n + j] = 0.0;
            }
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::room::fdn::gfdn::{GfdnConfig, T60_CONSTANT};

    // Red/green matrix for the invariants in this module. Each row names the
    // sabotage leg that reds the test: the `ABRAS_SABOTAGE_*` legs defined at
    // the top of this file, or (for the last three rows) the
    // `ABRAS_SABOTAGE_GFDN_*` legs in `gfdn.rs`.
    //
    //   fourier_features_match_the_paper_formula          <- MLP_ENCODE
    //   mlp_gradient_matches_finite_difference            <- MLP_GRAD
    //   fft_adjoint_pair_matches_finite_difference        <- FFT_ADJOINT
    //   edc_gradient_matches_finite_difference            <- EDC_GRAD
    //   stft_frame_policy_zero_pads_a_non_hop_...         <- GFDN_STFT_TRUNCATE
    //   edr_gradient_matches_finite_difference            <- EDR_GRAD
    //   transfer_gradient_matches_finite_difference       <- TRANSFER_GRAD
    //   spectral_loss_matches_the_model_and_its_gradient  <- GFDN_SPECTRAL
    //   sparsity_gradient_matches_finite_difference       <- SPARSITY_GRAD
    //   normalisation_gives_unit_group_energy             <- NORMALIZE_GAINS
    //   training_reduces_the_loss_on_a_synthetic_target   <- ADAM_ASCENT
    //   training_is_deterministic_for_a_fixed_seed        <- TRAIN_NONDETERMINISM
    //   k_window_extension_has_a_measured_effect          <- EDC_SUM
    //   cpu_transfer_matches_the_public_transfer_exactly  <- GFDN_TRANSFER_BAND

    fn tiny_net(g: usize, np: usize, n_ir: usize, bands: usize, seed: u64) -> Gfdn {
        let base = [[29usize, 43, 59, 71], [37, 53, 67, 79]];
        let delays: Vec<Vec<usize>> = (0..g)
            .map(|k| (0..np).map(|i| base[k % 2][i % 4]).collect())
            .collect();
        let t60 = vec![vec![0.25_f64; bands]; g];
        Gfdn::new(GfdnConfig {
            delays,
            t60,
            sample_rate: 48_000.0,
            n_ir,
            phi: Vec::new(),
            direct_path: Vec::new(),
            seed,
        })
        .unwrap()
    }

    fn vec_rand(n: usize, rng: &mut Pcg64) -> Vec<f64> {
        (0..n).map(|_| 2.0 * rng.next_f64() - 1.0).collect()
    }

    fn max_abs(v: &[f64]) -> f64 {
        v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
    }

    /// Linear functional `Σ dh[n] h[n]` of the impulse response.
    fn linear_loss(dg: &DiffGfdn, s: [f64; 3], r: [f64; 3], dh: &[f64]) -> f64 {
        dg.ir(s, r)
            .unwrap()
            .iter()
            .zip(dh)
            .map(|(a, b)| a * b)
            .sum()
    }

    #[test]
    fn fourier_features_match_the_paper_formula() {
        let cfg = MlpConfig {
            n_freq: 4,
            f_min: 1.0,
            f_max: 8.0,
            ..MlpConfig::default()
        };
        let mlp = PositionMlp::new(2, cfg).unwrap();
        let x = [0.25_f64, -0.5, 1.0];
        let f = mlp.encode(&x);
        assert_eq!(f.len(), 3 * 2 * 4);
        for k in 0..4 {
            // `sin(π·4·1)` sits at a zero of sine, where a 1-ulp difference in
            // the constant-folded `8^(2/3)` moves the value by ~2e-15; the
            // tolerance is set for the O(1) feature scale, not that zero.
            let ell = 1.0 * 8.0_f64.powf(k as f64 / 3.0);
            for c in 0..3 {
                let a = (core::f64::consts::PI * ell * x[c]).sin();
                let b = (core::f64::consts::PI * ell * x[c]).cos();
                assert!(
                    (f[k * 6 + c] - a).abs() < 1e-12,
                    "sin k={k} c={c} got {} want {a}",
                    f[k * 6 + c]
                );
                assert!((f[k * 6 + 3 + c] - b).abs() < 1e-12, "cos k={k} c={c}");
            }
        }
    }

    #[test]
    fn mlp_gradient_matches_finite_difference() {
        let mlp = PositionMlp::new(
            2,
            MlpConfig {
                hidden_layers: 1,
                neurons: 4,
                n_freq: 2,
                seed: 3,
                ..MlpConfig::default()
            },
        )
        .unwrap();
        let x = [0.3_f64, -0.2, 0.7];
        let w = [0.5_f64, -1.0];
        let base = mlp.params().to_vec();
        let loss = |p: &[f64]| {
            let mut m = mlp.clone();
            m.params_mut().copy_from_slice(p);
            let g = m.output(&x).unwrap();
            w[0] * g[0] + w[1] * g[1]
        };
        let (_, cache) = mlp.forward_cached(&x).unwrap();
        let mut grads = vec![0.0_f64; mlp.n_params()];
        mlp.backward(&cache, &w, &mut grads).unwrap();
        let h = 1e-6;
        let scale = max_abs(&grads).max(1.0);
        for i in 0..base.len() {
            let mut p = base.clone();
            p[i] += h;
            let mut q = base.clone();
            q[i] -= h;
            let num = (loss(&p) - loss(&q)) / (2.0 * h);
            assert!(
                (grads[i] - num).abs() < 1e-7 * scale,
                "param {i}: analytic {} numeric {num}",
                grads[i]
            );
        }
    }

    #[test]
    fn fft_adjoint_pair_matches_finite_difference() {
        let n = 64usize;
        let nb = n / 2 + 1;
        let mut rng = Pcg64::new(11, 0xAD);
        let dh = vec_rand(n, &mut rng);
        let cot = cotangent_irfft(&dh, n);

        // δL = Σ dh δh = Re Σ conj(cot) δH for every complex perturbation.
        let mut rng = Pcg64::new(12, 0xAD);
        let mut dspec = vec![Complex::ZERO; nb];
        for value in &mut dspec {
            *value = Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5);
        }
        dspec[0] = Complex::new(dspec[0].re, 0.0);
        dspec[nb - 1] = Complex::new(dspec[nb - 1].re, 0.0);
        let h = irfft(&dspec);
        let lhs: f64 = dh.iter().zip(&h).map(|(a, b)| a * b).sum();
        let rhs = {
            let mut acc = 0.0_f64;
            for k in 0..nb {
                acc += (cot[k].conj().mul(dspec[k])).re;
            }
            acc
        };
        assert!((lhs - rhs).abs() < 1e-10, "cotangent: {lhs} vs {rhs}");

        // Gradient of Re Σ conj(cot) rfft(x) with respect to x.
        let g = adjoint_rfft(&cot, n);
        let h = 1e-7;
        let mut scale = 0.0_f64;
        for i in 0..n {
            let mut xp = vec![0.0_f64; n];
            let mut xm = vec![0.0_f64; n];
            xp[i] = h;
            xm[i] = -h;
            let lp: f64 = rfft(&xp)
                .iter()
                .zip(&cot)
                .map(|(s, c)| (c.conj().mul(*s)).re)
                .sum();
            let lm: f64 = rfft(&xm)
                .iter()
                .zip(&cot)
                .map(|(s, c)| (c.conj().mul(*s)).re)
                .sum();
            let num = (lp - lm) / (2.0 * h);
            scale = scale.max(num.abs());
            assert!(
                (g[i] - num).abs() < 1e-8 * scale.max(1.0),
                "x{i}: {} vs {num}",
                g[i]
            );
        }
    }

    #[test]
    fn edc_gradient_matches_finite_difference() {
        let n = 4096usize;
        let mut rng = Pcg64::new(21, 0xEDC);
        let target = vec_rand(n, &mut rng);
        let pred = vec_rand(n, &mut rng);
        let keep: Vec<bool> = (0..n).map(|i| i % 3 != 0).collect();
        let (loss, grad) = edc_loss_and_grad(&target, &pred, &keep).unwrap();
        let h = 1e-6;
        let scale = max_abs(&grad).max(1.0);
        for i in (0..n).step_by(37) {
            let mut p = pred.clone();
            p[i] += h;
            let lp = edc_loss_and_grad(&target, &p, &keep).unwrap().0;
            let mut m = pred.clone();
            m[i] -= h;
            let lm = edc_loss_and_grad(&target, &m, &keep).unwrap().0;
            let num = (lp - lm) / (2.0 * h);
            assert!(
                (grad[i] - num).abs() < 2e-6 * scale,
                "sample {i}: analytic {} numeric {num} (loss {loss})",
                grad[i]
            );
        }
    }

    #[test]
    fn stft_frame_policy_zero_pads_a_non_hop_aligned_ir_in_both_stfts() {
        // frame = 256 -> hop = 128; len = 1000 ends 104 samples into the
        // final hop. The reference `get_stft_torch` zero-pads to the next hop
        // multiple before `torch.stft(..., center=False)`, so the trainer's
        // complex STFT and the public power STFT must agree on the frame
        // count and on every bin; a truncating frame count drops the final
        // partial hop (and the marker below with it).
        let frame = 256usize;
        let hop = frame / 2;
        let len = 7 * hop + 104;
        assert!(!len.is_multiple_of(hop));
        let mut rng = Pcg64::new(17, 0x57F7);
        let mut ir = vec_rand(len, &mut rng);
        ir[len - 1] = 1.0;
        let (_, complex_power) = stft_complex_power(&ir, frame).expect("complex stft");
        let power = crate::room::fdn::gfdn::stft_power(&ir, frame).expect("power stft");
        let frames = len.div_ceil(hop) - 1;
        assert_eq!(complex_power.len(), frames);
        assert_eq!(power.len(), frames);
        for (f, (a, b)) in complex_power.iter().zip(&power).enumerate() {
            assert_eq!(a.len(), b.len());
            for (bin, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "frame {f} bin {bin}: {x} vs {y}");
            }
        }
        assert!(
            power[frames - 1].iter().sum::<f64>() > 0.0,
            "the final partial hop did not reach the last frame"
        );
    }

    #[test]
    fn edr_gradient_matches_finite_difference() {
        let n = 1024usize;
        let frame = 128usize;
        let mut rng = Pcg64::new(31, 0xED2);
        let target = vec_rand(n, &mut rng);
        let pred = vec_rand(n, &mut rng);
        let (loss, grad) = edr_loss_and_grad(&target, &pred, frame).unwrap();
        let h = 1e-6;
        let scale = max_abs(&grad).max(1.0);
        for i in (0..n).step_by(19) {
            let mut p = pred.clone();
            p[i] += h;
            let lp = edr_loss_and_grad(&target, &p, frame).unwrap().0;
            let mut m = pred.clone();
            m[i] -= h;
            let lm = edr_loss_and_grad(&target, &m, frame).unwrap().0;
            let num = (lp - lm) / (2.0 * h);
            assert!(
                (grad[i] - num).abs() < 2e-6 * scale,
                "sample {i}: analytic {} numeric {num} (loss {loss})",
                grad[i]
            );
        }
    }

    #[test]
    fn transfer_gradient_matches_finite_difference() {
        let net = tiny_net(1, 2, 256, 2, 7);
        let mut dg = DiffGfdn::new(
            net,
            Some(MlpConfig {
                hidden_layers: 1,
                neurons: 3,
                n_freq: 2,
                seed: 5,
                ..MlpConfig::default()
            }),
            MlpConfig {
                hidden_layers: 1,
                neurons: 3,
                n_freq: 2,
                seed: 6,
                ..MlpConfig::default()
            },
        )
        .unwrap();
        let s = [0.25_f64, 0.5, 0.1];
        let r = [0.75_f64, 0.2, 0.4];
        let mut rng = Pcg64::new(41, 0x6A);
        let dh = vec_rand(256, &mut rng);

        let (g_in, g_out, cin, cout) = dg.gains_cached(s, r).unwrap();
        let cot = cotangent_irfft(&dh, 256);

        let mut gb = vec![vec![0.0_f64; 2]; 1];
        let mut gc = vec![vec![0.0_f64; 2]; 1];
        let mut ga = vec![0.0_f64; 4];
        let mut gg_in = vec![0.0_f64; 1];
        let mut gg_out = vec![0.0_f64; 1];
        accumulate_transfer_grads(
            &dg.net,
            &g_in,
            &g_out,
            &cot,
            &mut gb,
            &mut gc,
            &mut ga,
            &mut gg_in,
            &mut gg_out,
        )
        .unwrap();
        let gw = w_grad_from_a_grad(&dg.net, &ga);
        let mut gmlp_out = vec![0.0_f64; dg.output_mlp.n_params()];
        dg.output_mlp
            .backward(&cout, &gg_out, &mut gmlp_out)
            .unwrap();
        let mut gmlp_in = vec![0.0_f64; dg.input_mlp.as_ref().unwrap().n_params()];
        dg.input_mlp
            .as_ref()
            .unwrap()
            .backward(cin.as_ref().unwrap(), &gg_in, &mut gmlp_in)
            .unwrap();

        let eps = 1e-6;
        let mut scale = 1.0_f64;
        let b0 = dg.net.input_gains().to_vec();
        let c0 = dg.net.output_gains().to_vec();
        let w0 = dg.net.skew_params().to_vec();
        let m0 = dg.output_mlp.params().to_vec();
        let mi0 = dg.input_mlp.as_ref().unwrap().params().to_vec();

        let mut check = |analytic: f64, numeric: f64, what: &str| {
            assert!(
                (analytic - numeric).abs() < 1e-5 * scale,
                "{what}: analytic {analytic} numeric {numeric}"
            );
            scale = scale.max(numeric.abs());
        };

        for k in 0..1 {
            for i in 0..2 {
                let mut p = b0.clone();
                p[k][i] += eps;
                dg.net.set_input_gains(&p).unwrap();
                let lp = linear_loss(&dg, s, r, &dh);
                let mut m = b0.clone();
                m[k][i] -= eps;
                dg.net.set_input_gains(&m).unwrap();
                let lm = linear_loss(&dg, s, r, &dh);
                dg.net.set_input_gains(&b0).unwrap();
                check(gb[k][i], (lp - lm) / (2.0 * eps), "b");
            }
            for i in 0..2 {
                let mut p = c0.clone();
                p[k][i] += eps;
                dg.net.set_output_gains(&p).unwrap();
                let lp = linear_loss(&dg, s, r, &dh);
                let mut m = c0.clone();
                m[k][i] -= eps;
                dg.net.set_output_gains(&m).unwrap();
                let lm = linear_loss(&dg, s, r, &dh);
                dg.net.set_output_gains(&c0).unwrap();
                check(gc[k][i], (lp - lm) / (2.0 * eps), "c");
            }
            for i in 0..2 {
                for j in 0..2 {
                    let mut p = w0.clone();
                    p[k][i * 2 + j] += eps;
                    dg.net.set_skew_params(&p).unwrap();
                    let lp = linear_loss(&dg, s, r, &dh);
                    let mut m = w0.clone();
                    m[k][i * 2 + j] -= eps;
                    dg.net.set_skew_params(&m).unwrap();
                    let lm = linear_loss(&dg, s, r, &dh);
                    dg.net.set_skew_params(&w0).unwrap();
                    check(gw[k][i * 2 + j], (lp - lm) / (2.0 * eps), "w");
                }
            }
        }
        for i in 0..m0.len() {
            let mut p = m0.clone();
            p[i] += eps;
            dg.output_mlp.params_mut().copy_from_slice(&p);
            let lp = linear_loss(&dg, s, r, &dh);
            let mut m = m0.clone();
            m[i] -= eps;
            dg.output_mlp.params_mut().copy_from_slice(&m);
            let lm = linear_loss(&dg, s, r, &dh);
            dg.output_mlp.params_mut().copy_from_slice(&m0);
            check(gmlp_out[i], (lp - lm) / (2.0 * eps), "mlp_out");
        }
        for i in 0..mi0.len() {
            let mut p = mi0.clone();
            p[i] += eps;
            dg.input_mlp
                .as_mut()
                .unwrap()
                .params_mut()
                .copy_from_slice(&p);
            let lp = linear_loss(&dg, s, r, &dh);
            let mut m = mi0.clone();
            m[i] -= eps;
            dg.input_mlp
                .as_mut()
                .unwrap()
                .params_mut()
                .copy_from_slice(&m);
            let lm = linear_loss(&dg, s, r, &dh);
            dg.input_mlp
                .as_mut()
                .unwrap()
                .params_mut()
                .copy_from_slice(&mi0);
            check(gmlp_in[i], (lp - lm) / (2.0 * eps), "mlp_in");
        }
    }

    #[test]
    fn spectral_loss_matches_the_model_and_its_gradient() {
        let net = tiny_net(2, 2, 128, 1, 9);
        let nb = net.n_bins();
        let (losses, gb, gc, gw) = spectral_loss_and_grad(&net, nb).unwrap();
        let reference = net.spectral_losses().unwrap();
        for k in 0..2 {
            assert!(
                (losses[k] - reference[k]).abs() < 1e-12,
                "group {k}: {} vs {}",
                losses[k],
                reference[k]
            );
        }
        // Finite differences of Σ_k L_k with respect to b, c and W.
        let b0 = net.input_gains().to_vec();
        let c0 = net.output_gains().to_vec();
        let w0 = net.skew_params().to_vec();
        let total = |n: &Gfdn| n.spectral_losses().unwrap().iter().sum::<f64>();
        let eps = 1e-6;
        let mut scale = 1.0_f64;
        for k in 0..2 {
            for i in 0..2 {
                let mut p = b0.clone();
                p[k][i] += eps;
                let mut n = net.clone();
                n.set_input_gains(&p).unwrap();
                let lp = total(&n);
                let mut m = b0.clone();
                m[k][i] -= eps;
                let mut n = net.clone();
                n.set_input_gains(&m).unwrap();
                let lm = total(&n);
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (gb[k][i] - num).abs() < 1e-6 * scale.max(num.abs()),
                    "b {k},{i}: {} vs {num}",
                    gb[k][i]
                );
                scale = scale.max(num.abs());
                let mut p = c0.clone();
                p[k][i] += eps;
                let mut n = net.clone();
                n.set_output_gains(&p).unwrap();
                let lp = total(&n);
                let mut m = c0.clone();
                m[k][i] -= eps;
                let mut n = net.clone();
                n.set_output_gains(&m).unwrap();
                let lm = total(&n);
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (gc[k][i] - num).abs() < 1e-6 * scale.max(num.abs()),
                    "c {k},{i}: {} vs {num}",
                    gc[k][i]
                );
                scale = scale.max(num.abs());
            }
            for idx in 0..w0[k].len() {
                let mut p = w0.clone();
                p[k][idx] += eps;
                let mut n = net.clone();
                n.set_skew_params(&p).unwrap();
                let lp = total(&n);
                let mut m = w0.clone();
                m[k][idx] -= eps;
                let mut n = net.clone();
                n.set_skew_params(&m).unwrap();
                let lm = total(&n);
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (gw[k][idx] - num).abs() < 1e-6 * scale.max(num.abs()),
                    "w {k},{idx}: {} vs {num}",
                    gw[k][idx]
                );
                scale = scale.max(num.abs());
            }
        }
    }

    #[test]
    fn sparsity_gradient_matches_finite_difference() {
        let net = tiny_net(2, 2, 128, 1, 13);
        let (losses, gw) = sparsity_loss_and_grad(&net);
        assert_eq!(losses, net.sparsity_losses());
        let w0 = net.skew_params().to_vec();
        let eps = 1e-6;
        for k in 0..2 {
            for idx in 0..w0[k].len() {
                let mut p = w0.clone();
                p[k][idx] += eps;
                let mut n = net.clone();
                n.set_skew_params(&p).unwrap();
                let lp: f64 = n.sparsity_losses().iter().sum();
                let mut m = w0.clone();
                m[k][idx] -= eps;
                let mut n = net.clone();
                n.set_skew_params(&m).unwrap();
                let lm: f64 = n.sparsity_losses().iter().sum();
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (gw[k][idx] - num).abs() < 1e-7,
                    "w {k},{idx}: {} vs {num}",
                    gw[k][idx]
                );
            }
        }
    }

    #[test]
    fn normalisation_gives_unit_group_energy() {
        let net = tiny_net(2, 2, 256, 2, 17);
        let mut b = net.input_gains().to_vec();
        let mut c = net.output_gains().to_vec();
        for v in &mut b[0] {
            *v *= 3.0;
        }
        normalize_gains(&mut b, &mut c, &net);
        let mut net2 = net.clone();
        net2.set_input_gains(&b).unwrap();
        net2.set_output_gains(&c).unwrap();
        let a = net2.feedback_matrix();
        let np = 2usize;
        for k in 0..2 {
            let mut energy = 0.0_f64;
            for q in 0..net2.n_bins() {
                let z = net2.z_at(q);
                let mut sys = vec![Complex::ZERO; 4];
                for i in 0..np {
                    sys[i * np + i] = cpow(z, net2.config().delays[k][i]);
                    for j in 0..np {
                        sys[i * np + j] = sys[i * np + j]
                            .sub(Complex::new(a[(k * np + i) * 4 + (k * np + j)], 0.0));
                    }
                }
                let inv = cmat_inverse(&sys, np).unwrap();
                let mut u = vec![Complex::ZERO; np];
                for i in 0..np {
                    for j in 0..np {
                        u[j] = u[j].add(inv[j * np + i].scale(b[k][i]));
                    }
                }
                let mut h = Complex::ZERO;
                for i in 0..np {
                    h = h.add(u[i].scale(c[k][i]));
                }
                energy += h.norm_sq();
            }
            energy /= net2.n_bins() as f64;
            assert!((energy - 1.0).abs() < 1e-12, "group {k} energy {energy}");
        }
    }

    #[test]
    fn training_reduces_the_loss_on_a_synthetic_target() {
        let net = tiny_net(1, 2, 1024, 1, 23);
        let mut dg = DiffGfdn::new(
            net,
            None,
            MlpConfig {
                hidden_layers: 2,
                neurons: 16,
                n_freq: 3,
                seed: 29,
                ..MlpConfig::default()
            },
        )
        .unwrap();
        // Put b, c on the unit-energy footing the trainer enforces, then build
        // the target from the model's own tail scaled by a position-dependent
        // level that only the output MLP can produce (b, c are normalised back
        // to unit group energy every step). The level pattern is rescaled so
        // that every required gain `level · g_out0` lies inside the MLP's
        // (−1, 1) output range: the target is then exactly reachable and the
        // residual loss is the regularisers, not saturation.
        let mut b = dg.net.input_gains().to_vec();
        let mut c = dg.net.output_gains().to_vec();
        normalize_gains(&mut b, &mut c, &dg.net);
        dg.net.set_input_gains(&b).unwrap();
        dg.net.set_output_gains(&c).unwrap();
        let source = [0.5, 0.5, 0.5];
        let desired = [0.5_f64, 1.0, 2.0, 1.0, 0.5, 1.5, 0.75, 1.25];
        let receivers: Vec<[f64; 3]> = (0..desired.len())
            .map(|i| [0.2 + 0.1 * i as f64, 0.5, 1.0])
            .collect();
        let gains0: Vec<f64> = receivers
            .iter()
            .map(|&r| dg.gains(source, r).unwrap().1[0])
            .collect();
        let max_prod = desired
            .iter()
            .zip(&gains0)
            .fold(0.0_f64, |m, (d, g)| m.max((d * g).abs()));
        assert!(max_prod > 0.0, "degenerate output gains");
        let scale = 0.9 / max_prod;
        let mut pairs = Vec::new();
        for (i, &level) in desired.iter().enumerate() {
            let level = scale * level;
            let base = dg.ir(source, receivers[i]).unwrap();
            pairs.push(TargetPair {
                source,
                receiver: receivers[i],
                ir: base.iter().map(|v| level * v).collect(),
            });
        }
        let cfg = TrainConfig {
            epochs: 40,
            batch_size: 4,
            edr_frame: 256,
            learning_rate: 3e-3,
            io_learning_rate: 3e-3,
            coupling_learning_rate: 3e-3,
            ..TrainConfig::default()
        };
        let report = dg.train(&pairs, &cfg).unwrap();
        println!("final terms: {:?}", report.final_terms);
        println!("epochs: {:?}", report.epoch_losses);
        assert!(report.steps > 0);
        assert_eq!(report.epoch_losses.len(), cfg.epochs);
        let first = report.epoch_losses[0];
        let last = *report.epoch_losses.last().unwrap();
        assert!(
            last < 0.8 * first,
            "loss did not decrease: first {first}, last {last}, epochs {:?}",
            report.epoch_losses
        );
    }

    #[test]
    fn training_is_deterministic_for_a_fixed_seed() {
        let net = tiny_net(1, 2, 512, 1, 31);
        let make = |seed: u64| {
            DiffGfdn::new(
                net.clone(),
                None,
                MlpConfig {
                    hidden_layers: 0,
                    neurons: 4,
                    n_freq: 2,
                    seed,
                    ..MlpConfig::default()
                },
            )
            .unwrap()
        };
        let pairs = vec![
            TargetPair {
                source: [0.5, 0.5, 0.5],
                receiver: [0.2, 0.3, 0.4],
                ir: vec![0.1; 512],
            },
            TargetPair {
                source: [0.5, 0.5, 0.5],
                receiver: [0.8, 0.7, 0.6],
                ir: vec![0.05; 512],
            },
        ];
        let cfg = TrainConfig {
            epochs: 2,
            batch_size: 2,
            edr_frame: 128,
            ..TrainConfig::default()
        };
        let mut a = make(37);
        let mut b = make(37);
        let ra = a.train(&pairs, &cfg).unwrap();
        let rb = b.train(&pairs, &cfg).unwrap();
        assert_eq!(ra.epoch_losses, rb.epoch_losses);
        assert_eq!(a.net.input_gains(), b.net.input_gains());
        assert_eq!(a.net.output_gains(), b.net.output_gains());
        assert_eq!(a.output_mlp.params(), b.output_mlp.params());
    }

    #[test]
    fn k_window_extension_has_a_measured_effect() {
        let fs = 48_000.0_f64;
        let k_paper = 480_000usize;
        let k_impl = 524_288usize;
        for &t60 in &[2.0_f64, 10.0] {
            let mut ir = vec![0.0_f64; k_impl];
            let a = (-T60_CONSTANT / (fs * t60)).exp();
            let mut amp = 1.0_f64;
            for v in &mut ir {
                *v = amp;
                amp *= a;
            }
            let pred: Vec<f64> = ir.iter().map(|v| 1.05 * v).collect();
            let keep = vec![true; k_impl];
            let full = edc_loss_and_grad(&ir, &pred, &keep).unwrap().0;
            let short = edc_loss_and_grad(&ir[..k_paper], &pred[..k_paper], &keep[..k_paper])
                .unwrap()
                .0;
            let edr_full = edr_loss_and_grad(&ir, &pred, 4096).unwrap().0;
            let edr_short = edr_loss_and_grad(&ir[..k_paper], &pred[..k_paper], 4096)
                .unwrap()
                .0;
            println!(
                "T60 {t60}: EDC short {short:.9} full {full:.9} delta {:.9}; EDR short {edr_short:.9} full {edr_full:.9} delta {:.9}",
                full - short,
                edr_full - edr_short
            );
            assert!(full.is_finite() && edr_full.is_finite());
            // The longer window adds the tail beyond 480,000 samples. For a
            // 2 s decay that tail is below the dB floor; for a 10 s decay it
            // is still measurable. The bounds are deliberately loose; the
            // printed values are the measurement.
            assert!((full - short).abs() < 1.0, "T60 {t60} EDC delta");
            assert!((edr_full - edr_short).abs() < 1.0, "T60 {t60} EDR delta");
        }
    }

    #[test]
    #[cfg(not(feature = "cuda"))]
    fn cpu_transfer_matches_the_public_transfer_exactly() {
        let net = tiny_net(2, 2, 256, 2, 41);
        assert_eq!(net.transfer_cpu().unwrap(), net.transfer().unwrap());
        assert_eq!(net.ir_cpu().unwrap(), net.ir().unwrap());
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
}
