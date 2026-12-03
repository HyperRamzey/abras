//! Parametric-EQ synthesis and export: Vicanek matched peaking biquads, a
//! greedy/coordinate-descent PEQ cascade fitter, and the Bank fixed-pole
//! parallel second-order structure — the editable representation of an HpTF
//! correction, alongside the FIR path in `eq_ir`/`sofa`.
//!
//! Clean-room reimplementation of the behaviour of `HyprEQ/src/synth_alt.rs`
//! (HyprEQ v1.0.1, commit `4bc0ceae`), which this crate's HpTF stack was ported
//! from. The algorithms are:
//!
//! * **Vicanek (2016), *Matched Second Order Digital Filters*,** §4.4
//!   (Eqs. 12, 26–29, 44–45): the decramped peaking biquad. Positive gains use
//!   the matched boost solver; negative gains use its exact reciprocal, which
//!   gives perfect gain symmetry, 0 dB DC gain and minimum-phase roots.
//! * **Bank (2008/2010), fixed-pole parallel second-order filter:**
//!   `H(z) = d0 + Σ_k (b0_k + b1_k z⁻¹) / (1 + a1_k z⁻¹ + a2_k z⁻²)`, with
//!   `freqpoles` pole placement and a weighted complex least-squares fit solved
//!   by Cholesky.
//! * **Equalizer APO export:** exact `IIR Order 2 Coefficients` blocks guarded
//!   by `If: sampleRate == …`. Equalizer APO's `PK` filters are RBJ cookbook
//!   biquads and do not reproduce a Vicanek fit near Nyquist (measured up to
//!   3.471 dB for a 19.5 kHz, Q 1.8, −6 dB band at 48 kHz), so exporting
//!   `Fc/Gain/Q` would silently substitute a different filter.
//!
//! This module is declared from [`crate::hptf_target`] rather than `lib.rs` so
//! the lane owns exactly its two files; see that module's header.
//!
//! # Sabotage
//!
//! Test-only, compiled to `false` in the shipped library:
//!
//! * `ABRAS_SABOTAGE_PEQ_NEG_RECIPROCAL=1|true` uses the positive-gain boost
//!   solver for negative gains, so the gain-symmetry tests go red.
//! * `ABRAS_SABOTAGE_PEQ_BANK_IDENTITY=1|true` makes the parallel-IIR fit
//!   return the unity filter, so the Bank curve-fit test goes red.

use crate::fft::{Complex, FftPlan};
use crate::pchip::{Pchip, searchsorted_right};
use std::f64::consts::PI;

/// One parametric peaking band.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeqBand {
    pub f0_hz: f64,
    pub q: f64,
    pub gain_db: f64,
}

impl PeqBand {
    /// Vicanek matched boost solver for `gain_db >= 0.0`.
    fn vicanek_boost(f0_hz: f64, gain_db: f64, q: f64, fs: f64) -> [f64; 5] {
        let g = 10f64.powf(gain_db / 20.0);
        let w0 = 2.0 * PI * f0_hz / fs;
        let q_pole = 1.0 / (2.0 * g.sqrt() * q);
        let e = (-q_pole * w0).exp();
        let a1 = if q_pole <= 1.0 {
            -2.0 * e * ((1.0 - q_pole * q_pole).sqrt() * w0).cos()
        } else {
            -2.0 * e * ((q_pole * q_pole - 1.0).sqrt() * w0).cosh()
        };
        let a2 = e * e;

        let s_half = (0.5 * w0).sin();
        let phi1 = s_half * s_half;
        let phi0 = 1.0 - phi1;
        let phi2 = 4.0 * phi0 * phi1;

        let a0_sq = (1.0 + a1 + a2).powi(2);
        let a1_sq = (1.0 - a1 + a2).powi(2);
        let a2_sq = -4.0 * a2;

        let g2 = g * g;
        let b0_sq = a0_sq;
        let r1 = (a0_sq * phi0 + a1_sq * phi1 + a2_sq * phi2) * g2;
        let r2 = (-a0_sq + a1_sq + 4.0 * (phi0 - phi1) * a2_sq) * g2;
        let b2_sq = (r1 - r2 * phi1 - b0_sq) / (4.0 * phi1 * phi1);
        let b1_sq = r2 + b0_sq + 4.0 * (phi1 - phi0) * b2_sq;

        let w = 0.5 * (b0_sq.max(0.0).sqrt() + b1_sq.max(0.0).sqrt());
        let b0 = 0.5 * (w + (w * w + b2_sq).max(0.0).sqrt());
        let b1 = 0.5 * (b0_sq.max(0.0).sqrt() - b1_sq.max(0.0).sqrt());
        let b2 = if b0 > 0.0 { -b2_sq / (4.0 * b0) } else { 0.0 };
        [b0, b1, b2, a1, a2]
    }

    /// Vicanek (2016) matched peaking biquad: `[b0, b1, b2, a1, a2]` for
    /// `y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2] - a1 y[n-1] - a2 y[n-2]`.
    ///
    /// Non-finite parameters, a non-positive or Nyquist-or-above centre, a
    /// non-positive Q, or `|gain_db| < 1e-12` return the identity biquad.
    #[must_use]
    pub fn vicanek_coeffs(&self, fs: f64) -> [f64; 5] {
        if !self.f0_hz.is_finite()
            || !self.gain_db.is_finite()
            || !self.q.is_finite()
            || !fs.is_finite()
            || self.gain_db.abs() < 1e-12
            || self.f0_hz <= 0.0
            || self.f0_hz >= 0.5 * fs
            || self.q <= 0.0
        {
            return [1.0, 0.0, 0.0, 0.0, 0.0];
        }
        if self.gain_db >= 0.0 || neg_reciprocal_sabotage() {
            Self::vicanek_boost(self.f0_hz, self.gain_db.abs(), self.q, fs)
        } else {
            let [b0, b1, b2, a1, a2] = Self::vicanek_boost(self.f0_hz, -self.gain_db, self.q, fs);
            if b0.abs() < 1e-18 {
                return [1.0, 0.0, 0.0, 0.0, 0.0];
            }
            [1.0 / b0, a1 / b0, a2 / b0, b1 / b0, b2 / b0]
        }
    }
}

/// `ABRAS_SABOTAGE_PEQ_NEG_RECIPROCAL=1|true` substitutes the boost solver for
/// negative gains, so the gain-symmetry tests can be shown red. Test-only.
#[cfg(test)]
fn neg_reciprocal_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PEQ_NEG_RECIPROCAL")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// See the `cfg(test)` definition; the shipped library has no such path.
#[cfg(not(test))]
#[inline]
fn neg_reciprocal_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PEQ_BANK_IDENTITY=1|true` returns the unity filter from the
/// parallel-IIR fit. Test-only.
#[cfg(test)]
fn bank_identity_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PEQ_BANK_IDENTITY")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// See the `cfg(test)` definition; the shipped library has no such path.
#[cfg(not(test))]
#[inline]
fn bank_identity_sabotage() -> bool {
    false
}

/// Evaluate the magnitude response in dB of a biquad cascade across `f_hz`.
#[must_use]
pub fn cascade_mag_db(bands: &[PeqBand], f_hz: &[f64], fs: f64) -> Vec<f64> {
    let coeffs: Vec<[f64; 5]> = bands.iter().map(|b| b.vicanek_coeffs(fs)).collect();
    f_hz.iter()
        .map(|&f| {
            let w = 2.0 * PI * f / fs;
            let z1 = Complex::from_polar(1.0, -w);
            let z2 = z1.mul(z1);
            let mut db = 0.0;
            for &[b0, b1, b2, a1, a2] in &coeffs {
                let num = Complex::new(b0, 0.0).add(z1.scale(b1)).add(z2.scale(b2));
                let den = Complex::new(1.0, 0.0).add(z1.scale(a1)).add(z2.scale(a2));
                db += 20.0 * num.div(den).norm().max(1e-18).log10();
            }
            db
        })
        .collect()
}

/// ERB log density `(f / ERB(f)) / (1000 / ERB(1000))`, relative to 1 kHz.
/// Ported from `HyprEQ/src/psycho.rs::erb_log_density`; the ERB formula is
/// Glasberg & Moore (1990), already in [`crate::fft::erb_hz`].
fn erb_log_density(f_hz: f64) -> f64 {
    if !f_hz.is_finite() || f_hz <= 0.0 {
        return 1.0;
    }
    let erb = crate::fft::erb_hz(f_hz);
    let erb_1k = crate::fft::erb_hz(1_000.0);
    (f_hz / erb) / (1_000.0 / erb_1k)
}

/// Fit an `n_bands` Vicanek PEQ cascade via greedy peak initialization +
/// coordinate search over centre frequency, Q and gain, minimising the
/// ERB-weighted mean-square dB error plus `q_penalty·(Q/10)²`.
///
/// Bands are initialised one at a time at the worst-fitting bin (clamped to
/// 20 Hz .. `min(0.42 fs, 18 kHz)`, Q 1.4, gain ±12 dB). The coordinate search
/// is 25 sweeps of ±0.15 decade (frequency), ×e^±0.25 (Q) and ±1.5 dB (gain),
/// halving every step after a sweep with no improvement and stopping when the
/// gain step drops below 0.02 dB.
///
/// Returns an empty vector when the inputs cannot describe a fit. Unlike the
/// HyprEQ original this guards `fs` such that the 20 Hz lower clamp cannot
/// exceed the upper one (which would panic inside `f64::clamp`).
#[must_use]
pub fn fit_peq_cascade(
    f_hz: &[f64],
    target_db: &[f64],
    n_bands: usize,
    fs: f64,
    q_penalty: f64,
) -> Vec<PeqBand> {
    let k = f_hz.len().min(target_db.len());
    if k < 2 || n_bands == 0 || !fs.is_finite() || fs <= 0.0 {
        return Vec::new();
    }
    let f_hi_lim = (0.42 * fs).min(18_000.0);
    if f_hi_lim <= 20.0 {
        return Vec::new();
    }
    let f_grid = &f_hz[..k];
    let target = &target_db[..k];

    let mut bands = Vec::with_capacity(n_bands);
    let mut cur = vec![0.0; k];
    for _ in 0..n_bands {
        let (mut best_i, mut best_abs) = (0usize, -1.0f64);
        for (i, (&t, &c)) in target.iter().zip(&cur).enumerate() {
            let d = (t - c).abs();
            if d > best_abs {
                best_abs = d;
                best_i = i;
            }
        }
        bands.push(PeqBand {
            f0_hz: f_grid[best_i].clamp(20.0, f_hi_lim),
            q: 1.4,
            gain_db: (target[best_i] - cur[best_i]).clamp(-12.0, 12.0),
        });
        cur = cascade_mag_db(&bands, f_grid, fs);
    }

    let weights: Vec<f64> = f_grid.iter().map(|&f| erb_log_density(f)).collect();
    let total_w = weights.iter().sum::<f64>().max(1e-12);

    let loss = |bs: &[PeqBand]| -> f64 {
        let pred = cascade_mag_db(bs, f_grid, fs);
        let w_mse = pred
            .iter()
            .zip(target)
            .zip(&weights)
            .map(|((&p, &t), &w)| w * (p - t) * (p - t))
            .sum::<f64>()
            / total_w;
        let qp: f64 = bs.iter().map(|b| (b.q / 10.0).powi(2)).sum();
        w_mse + q_penalty * qp
    };

    let mut step = [0.15, 0.25, 1.5];
    let mut best_l = loss(&bands);
    for _ in 0..25 {
        let mut improved = false;
        for b_idx in 0..n_bands {
            for &sgn in &[-1.0, 1.0] {
                let mut cand = bands.clone();
                cand[b_idx].f0_hz =
                    (cand[b_idx].f0_hz * 10f64.powf(sgn * step[0])).clamp(20.0, f_hi_lim);
                let l = loss(&cand);
                if l < best_l {
                    bands = cand;
                    best_l = l;
                    improved = true;
                }
            }
            for &sgn in &[-1.0, 1.0] {
                let mut cand = bands.clone();
                cand[b_idx].q = (cand[b_idx].q * (sgn * step[1]).exp()).clamp(0.3, 10.0);
                let l = loss(&cand);
                if l < best_l {
                    bands = cand;
                    best_l = l;
                    improved = true;
                }
            }
            for &sgn in &[-1.0, 1.0] {
                let mut cand = bands.clone();
                cand[b_idx].gain_db = (cand[b_idx].gain_db + sgn * step[2]).clamp(-12.0, 12.0);
                let l = loss(&cand);
                if l < best_l {
                    bands = cand;
                    best_l = l;
                    improved = true;
                }
            }
        }
        if !improved {
            step = [step[0] * 0.5, step[1] * 0.5, step[2] * 0.5];
            if step[2] < 0.02 {
                break;
            }
        }
    }
    bands
}

/// A fitted PEQ preset: the bands, the preamp that keeps the loudest band at
/// the caller's headroom, and the dense-grid maximum boost that set it.
#[derive(Clone, Debug, PartialEq)]
pub struct PeqPreset {
    pub bands: Vec<PeqBand>,
    /// `headroom_db - max_boost_db` (never positive when `headroom_db <= 0`).
    pub preamp_db: f64,
    pub max_boost_db: f64,
    pub sample_rate_hz: f64,
}

/// Fit `target_db` on `f_hz` and derive a playback preamp.
///
/// The maximum boost is measured on a dense grid spanning DC to Nyquist, plus
/// the curve's own frequencies and every fitted centre, so an inter-knot
/// resonance is not missed. `preamp_db = headroom_db - max_boost_db`.
///
/// Returns `None` when the fit produced no bands or `fs` cannot carry one.
#[must_use]
pub fn design_peq_preset(
    f_hz: &[f64],
    target_db: &[f64],
    n_bands: usize,
    fs: f64,
    headroom_db: f64,
    q_penalty: f64,
) -> Option<PeqPreset> {
    if !fs.is_finite() || fs <= 0.0 || !headroom_db.is_finite() {
        return None;
    }
    let bands = fit_peq_cascade(f_hz, target_db, n_bands, fs, q_penalty);
    if bands.is_empty() {
        return None;
    }
    let nyq = 0.5 * fs;
    let mut eval_grid = geomspace(20.0_f64.min(nyq * 0.5).max(1.0), nyq, 512);
    if eval_grid.is_empty() {
        return None;
    }
    eval_grid.push(0.0);
    eval_grid.push(nyq);
    eval_grid.extend(f_hz.iter().copied().filter(|f| f.is_finite()));
    eval_grid.extend(bands.iter().map(|b| b.f0_hz));
    eval_grid.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    eval_grid.dedup();
    let dense_mag = cascade_mag_db(&bands, &eval_grid, fs);
    let max_boost = dense_mag
        .into_iter()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);
    Some(PeqPreset {
        bands,
        preamp_db: headroom_db - max_boost,
        max_boost_db: max_boost,
        sample_rate_hz: fs,
    })
}

/// Format fitted bands as an Equalizer APO preset block.
///
/// `PK` parameters are interpreted by Equalizer APO as RBJ Audio EQ Cookbook
/// biquads, whereas the fitted bands use Vicanek matched biquad coefficients.
/// The generic `IIR` command accepts the exact coefficients (Equalizer APO
/// ≥ 0.9; coefficient order `b0 b1 b2 a0 a1 a2`, normalised by `a0`), and the
/// whole block is guarded by `If: sampleRate == …` because the coefficients
/// are rate-specific. The preamp sits inside the guard, so a different device
/// rate makes the preset a no-op rather than a silent attenuation.
#[must_use]
pub fn to_equalizer_apo_text(bands: &[PeqBand], preamp_db: f64, sample_rate_hz: f64) -> String {
    let mut out = String::from(
        "# Benchmark / preset generated by ABRAS\n\
         # Synthesized with Vicanek matched biquads and exported as exact IIR coefficients.\n\
         # Equalizer APO PK filters use RBJ cookbook biquads and do NOT reproduce these fits.\n\
         # Coefficients are rate-specific: re-export the preset for a different device rate.\n\
         # On a different device rate this guarded block is deliberately a no-op.\n",
    );
    out.push_str(&format!("If: sampleRate == {sample_rate_hz:.0}\n"));
    out.push_str(&format!("Preamp: {preamp_db:.2} dB\n"));
    for (i, b) in bands.iter().enumerate() {
        let [b0, b1, b2, a1, a2] = b.vicanek_coeffs(sample_rate_hz);
        out.push_str(&format!(
            "Filter {}: ON IIR Order 2 Coefficients {b0:.17} {b1:.17} {b2:.17} 1.00000000000000000 {a1:.17} {a2:.17}\n",
            i + 1
        ));
    }
    out.push_str("EndIf:\n");
    out
}

/// Balázs Bank (2008/2010) fixed-pole parallel second-order filter:
/// `H(z) = d0 + Σ_k (b0_k + b1_k z⁻¹) / (1 + a1_k z⁻¹ + a2_k z⁻²)`.
#[derive(Clone, Debug, PartialEq)]
pub struct BankParallelIir {
    pub d0: f64,
    /// Each section holds `[b0, b1, a1, a2]`.
    pub sections: Vec<[f64; 4]>,
    pub fs: f64,
}

impl BankParallelIir {
    /// Bank `freqpoles` pole placement: `p_k = exp(-Δw_p/2) · exp(j·w_p)`,
    /// with `Δw_p` the mean angular spacing of the neighbouring poles.
    #[must_use]
    pub fn freqpoles(pole_freqs_hz: &[f64], fs: f64) -> Vec<Complex> {
        let n = pole_freqs_hz.len();
        if n == 0 || !fs.is_finite() || fs <= 0.0 {
            return Vec::new();
        }
        let wp: Vec<f64> = pole_freqs_hz
            .iter()
            .map(|&f| 2.0 * PI * f.clamp(1.0, 0.49 * fs) / fs)
            .collect();
        let mut dwp = vec![0.0; n];
        if n == 1 {
            dwp[0] = 0.1 * wp[0];
        } else {
            dwp[0] = (wp[1] - wp[0]).abs();
            for k in 1..(n - 1) {
                dwp[k] = 0.5 * (wp[k + 1] - wp[k - 1]).abs();
            }
            dwp[n - 1] = (wp[n - 1] - wp[n - 2]).abs();
        }
        wp.iter()
            .zip(dwp)
            .map(|(&w, dw)| Complex::from_polar((-0.5 * dw).exp(), w))
            .collect()
    }

    /// Fit a minimum-phase magnitude curve `ctrl_pts` (`(freq_hz, gain_db)`) with
    /// `n_sections` log-spaced parallel second-order sections via weighted least
    /// squares and Cholesky.
    ///
    /// The target complex response is built from the curve by Hilbert-cepstral
    /// minimum-phase reconstruction ([`crate::fft::minimum_phase_spectrum`]) on a
    /// 16k-or-larger FFT grid, then linearly interpolated onto 240 log-spaced
    /// evaluation frequencies in 20 Hz .. `min(0.47 fs, 20 kHz)`. Pole
    /// frequencies span 25 Hz .. `min(0.45 fs, 19 kHz)`.
    ///
    /// Returns `None` for degenerate input or a non-positive-definite normal
    /// matrix.
    #[must_use]
    pub fn fit_from_ctrl(
        ctrl_pts: &[(f64, f64)],
        fs: f64,
        n_sections: usize,
        reg: f64,
    ) -> Option<Self> {
        if ctrl_pts.len() < 2 || n_sections == 0 || !fs.is_finite() || fs <= 0.0 {
            return None;
        }
        if ctrl_pts
            .iter()
            .any(|&(f, g)| !f.is_finite() || f <= 0.0 || !g.is_finite())
        {
            return None;
        }
        let (cf, cg): (Vec<f64>, Vec<f64>) = ctrl_pts.iter().copied().unzip();
        let curve = Pchip::new(&cf, &cg);
        if curve.len() < 2 {
            return None;
        }
        let n_fft = ((16_384.0 * fs / 48_000.0) as usize)
            .next_power_of_two()
            .max(16_384);
        let plan = FftPlan::new(n_fft);
        let n_bins = n_fft / 2 + 1;
        let mag_bins: Vec<f64> = (0..n_bins)
            .map(|k| {
                let f = k as f64 * fs / n_fft as f64;
                10f64.powf(curve.eval(f) / 20.0)
            })
            .collect();
        let spec = crate::fft::minimum_phase_spectrum(&mag_bins, &plan);
        if spec.len() != n_bins {
            return None;
        }
        let spec_freqs: Vec<f64> = (0..n_bins).map(|k| k as f64 * fs / n_fft as f64).collect();

        let eval_hi = (0.47 * fs).min(20_000.0);
        let f_eval = geomspace(20.0, eval_hi, 240);
        if f_eval.len() < 2 {
            return None;
        }
        let h_eval: Vec<Complex> = f_eval
            .iter()
            .map(|&f| interp_complex(f, &spec_freqs, &spec))
            .collect();

        let pole_hi = (0.45 * fs).min(19_000.0);
        let pole_freqs = geomspace(25.0, pole_hi, n_sections);
        if pole_freqs.len() != n_sections {
            return None;
        }
        let poles = Self::freqpoles(&pole_freqs, fs);
        let a1s: Vec<f64> = poles.iter().map(|p| -2.0 * p.re).collect();
        let a2s: Vec<f64> = poles.iter().map(|p| p.norm_sq()).collect();

        let cols = 1 + 2 * n_sections;
        let mut ata = vec![0.0; cols * cols];
        let mut aty = vec![0.0; cols];
        let mut row = vec![Complex::ZERO; cols];

        for (&f, &h) in f_eval.iter().zip(&h_eval) {
            let wt = 1.0 / h.norm_sq().max(1e-6);
            let w = 2.0 * PI * f / fs;
            let z1 = Complex::from_polar(1.0, -w);
            let z2 = z1.mul(z1);
            row[0] = Complex::new(1.0, 0.0);
            for k in 0..n_sections {
                let den = Complex::new(1.0, 0.0)
                    .add(z1.scale(a1s[k]))
                    .add(z2.scale(a2s[k]));
                let b0 = Complex::new(1.0, 0.0).div(den);
                row[1 + 2 * k] = b0;
                row[1 + 2 * k + 1] = z1.mul(b0);
            }
            for i in 0..cols {
                aty[i] += wt * (row[i].re * h.re + row[i].im * h.im);
                for j in 0..=i {
                    let v = wt * (row[i].re * row[j].re + row[i].im * row[j].im);
                    ata[i * cols + j] += v;
                }
            }
        }
        for i in 0..cols {
            ata[i * cols + i] += reg.max(1e-12);
            for j in 0..i {
                ata[j * cols + i] = ata[i * cols + j];
            }
        }

        let x = cholesky_solve(cols, &ata, &aty)?;
        if bank_identity_sabotage() {
            return Some(Self {
                d0: 1.0,
                sections: Vec::new(),
                fs,
            });
        }
        let d0 = x[0];
        let sections = (0..n_sections)
            .map(|k| [x[1 + 2 * k], x[1 + 2 * k + 1], a1s[k], a2s[k]])
            .collect();
        Some(Self { d0, sections, fs })
    }

    /// Magnitude response in dB at `f_hz`.
    #[must_use]
    pub fn eval_mag_db(&self, f_hz: &[f64]) -> Vec<f64> {
        f_hz.iter()
            .map(|&f| {
                let w = 2.0 * PI * f / self.fs;
                let z1 = Complex::from_polar(1.0, -w);
                let z2 = z1.mul(z1);
                let mut acc = Complex::new(self.d0, 0.0);
                for &[b0, b1, a1, a2] in &self.sections {
                    let num = Complex::new(b0, 0.0).add(z1.scale(b1));
                    let den = Complex::new(1.0, 0.0).add(z1.scale(a1)).add(z2.scale(a2));
                    acc = acc.add(num.div(den));
                }
                20.0 * acc.norm().max(1e-18).log10()
            })
            .collect()
    }

    /// Scale the filter's linear gain by `factor` (multiplying `d0` and every
    /// section's `b0, b1` numerators).
    pub fn scale_gain(&mut self, factor: f64) {
        if factor.is_finite() {
            self.d0 *= factor;
            for s in &mut self.sections {
                s[0] *= factor;
                s[1] *= factor;
            }
        }
    }

    /// Format the parallel IIR sections with a documented preamp.
    #[must_use]
    pub fn to_text_with_preamp(&self, preamp_db: f64) -> String {
        let mut out = String::from(
            "# Balázs Bank Fixed-Pole Parallel IIR Filter generated by ABRAS\n\
             # H(z) = d0 + sum_k (b0_k + b1_k * z^-1) / (1 + a1_k * z^-1 + a2_k * z^-2)\n",
        );
        if preamp_db != 0.0 {
            out.push_str(&format!(
                "# baked_preamp_db: {preamp_db:+.2} dB (applied to d0 and section b0, b1 numerators; do not apply twice)\n"
            ));
        }
        out.push_str(&format!("d0: {:.10}\n", self.d0));
        out.push_str(&format!("fs: {:.1}\n", self.fs));
        for (i, s) in self.sections.iter().enumerate() {
            out.push_str(&format!(
                "Section {}: b0={:.10} b1={:.10} a1={:.10} a2={:.10}\n",
                i + 1,
                s[0],
                s[1],
                s[2],
                s[3]
            ));
        }
        out
    }

    /// Format the parallel IIR filter with no preamp note.
    #[must_use]
    pub fn to_text(&self) -> String {
        self.to_text_with_preamp(0.0)
    }
}

/// Geometric (log-spaced) grid from `lo` to `hi` with `n` points, endpoints
/// exact. Empty if the span or count cannot be a grid.
fn geomspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    if n == 0 || !lo.is_finite() || !hi.is_finite() || lo <= 0.0 || hi <= lo {
        return Vec::new();
    }
    if n == 1 {
        return vec![lo];
    }
    let ratio = hi / lo;
    let mut out: Vec<f64> = (0..n)
        .map(|i| lo * ratio.powf(i as f64 / (n - 1) as f64))
        .collect();
    out[0] = lo;
    if let Some(last) = out.last_mut() {
        *last = hi;
    }
    out
}

/// Linear interpolation of a complex spectrum on a (uniform) bin grid, clamped
/// at both ends — the same reading as HyprEQ's `fft::interp`.
fn interp_complex(f: f64, freqs: &[f64], values: &[Complex]) -> Complex {
    if freqs.is_empty() || values.is_empty() {
        return Complex::ZERO;
    }
    if f <= freqs[0] || freqs.len() == 1 {
        return values[0];
    }
    let last = freqs.len() - 1;
    if f >= freqs[last] {
        return values[last];
    }
    let i = searchsorted_right(freqs, f).clamp(1, last);
    let f0 = freqs[i - 1];
    let f1 = freqs[i];
    let t = if f1 > f0 { (f - f0) / (f1 - f0) } else { 0.0 };
    values[i - 1].add(values[i].sub(values[i - 1]).scale(t))
}

/// Cholesky solve for a symmetric positive-definite `n × n` system stored
/// row-major in `a`. `None` if the matrix is not positive definite.
fn cholesky_solve(n: usize, a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !s.is_finite() || s <= 0.0 {
                    return None;
                }
                l[i * n + j] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * y[k];
        }
        y[i] = s / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms_db(a: &[f64], b: &[f64]) -> f64 {
        let k = a.len().min(b.len());
        (a[..k]
            .iter()
            .zip(&b[..k])
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            / k as f64)
            .sqrt()
    }

    /// The matched solver must hit the requested gain exactly at the centre for
    /// both signs, and the reciprocal branch is what makes the negative side
    /// exact rather than merely close.
    #[test]
    fn vicanek_gain_is_exact_at_the_centre_for_both_signs() {
        let fs = 48_000.0;
        for &f0 in &[100.0, 1_000.0, 8_000.0, 19_500.0] {
            for &q in &[0.5, 1.0, 2.0, 5.0] {
                for &gain in &[-12.0, -6.0, -1.0, 0.5, 1.0, 3.0, 6.0, 12.0] {
                    let band = PeqBand {
                        f0_hz: f0,
                        q,
                        gain_db: gain,
                    };
                    let mag = cascade_mag_db(&[band], &[f0], fs)[0];
                    assert!(
                        (mag - gain).abs() < 1e-6,
                        "band {f0} Hz Q{q} {gain:+} dB: response at centre {mag} dB"
                    );
                }
            }
        }
    }

    /// The matched design is exact at DC (0 Hz) and leaves only the Vicanek
    /// endpoint residual at Nyquist — 0.0077 dB at 9 dB gain, the same trade
    /// HyprEQ's implementation makes. Bounded at 0.01 dB so a coefficient
    /// mix-up cannot hide inside the residual.
    #[test]
    fn vicanek_gain_is_unity_at_dc_and_near_unity_at_nyquist() {
        let fs = 48_000.0;
        for &gain in &[-9.0, -3.0, 3.0, 9.0] {
            let band = PeqBand {
                f0_hz: 1_000.0,
                q: 2.0,
                gain_db: gain,
            };
            let mag = cascade_mag_db(&[band], &[0.0, 24_000.0], fs);
            assert!(
                mag[0].abs() < 1e-9,
                "gain {gain:+}: DC response {} dB must be 0",
                mag[0]
            );
            assert!(
                mag[1].abs() < 0.01,
                "gain {gain:+}: Nyquist response {} dB outside the 0.01 dB endpoint residual",
                mag[1]
            );
        }
    }

    /// A zero gain, a non-positive or Nyquist-or-above centre, a non-positive Q
    /// and every non-finite parameter return the identity biquad — an invalid
    /// band must not poison the cascade.
    #[test]
    fn vicanek_guards_degenerate_parameters() {
        let identity = [1.0, 0.0, 0.0, 0.0, 0.0];
        for band in [
            PeqBand {
                f0_hz: 1_000.0,
                q: 2.0,
                gain_db: 0.0,
            },
            PeqBand {
                f0_hz: 24_000.0,
                q: 2.0,
                gain_db: 3.0,
            },
            PeqBand {
                f0_hz: 0.0,
                q: 2.0,
                gain_db: 3.0,
            },
            PeqBand {
                f0_hz: 1_000.0,
                q: 0.0,
                gain_db: 3.0,
            },
            PeqBand {
                f0_hz: f64::NAN,
                q: 2.0,
                gain_db: 3.0,
            },
            PeqBand {
                f0_hz: 1_000.0,
                q: f64::NAN,
                gain_db: 3.0,
            },
            PeqBand {
                f0_hz: 1_000.0,
                q: 2.0,
                gain_db: f64::INFINITY,
            },
        ] {
            assert_eq!(band.vicanek_coeffs(48_000.0), identity, "{band:?}");
        }
        let good = PeqBand {
            f0_hz: 1_000.0,
            q: 2.0,
            gain_db: 3.0,
        };
        assert_eq!(good.vicanek_coeffs(f64::NAN), identity);
        assert_eq!(good.vicanek_coeffs(f64::INFINITY), identity);
        assert_eq!(good.vicanek_coeffs(1_000.0), identity, "f0 at Nyquist");
    }

    /// The exported block must carry the exact Vicanek coefficients (not PK
    /// parameters), inside the sample-rate guard, with the preamp guarded too.
    #[test]
    fn apo_export_uses_exact_iir_coefficients_inside_the_rate_guard() {
        let fs = 48_000.0;
        let band = PeqBand {
            f0_hz: 1_000.0,
            q: 2.0,
            gain_db: -3.5,
        };
        let text = to_equalizer_apo_text(&[band], -1.5, fs);
        let if_line = text
            .lines()
            .position(|l| l == format!("If: sampleRate == {fs:.0}"))
            .expect("sample-rate guard");
        let preamp_line = text
            .lines()
            .position(|l| l == "Preamp: -1.50 dB")
            .expect("preamp");
        let endif_line = text
            .lines()
            .position(|l| l == "EndIf:")
            .expect("guard terminator");
        assert!(if_line < preamp_line && preamp_line < endif_line);
        assert!(text.contains("Vicanek matched biquads"));
        assert!(
            !text.contains(" ON PK "),
            "PK would substitute RBJ biquads for the matched fit"
        );
        let line = text
            .lines()
            .find(|l| l.starts_with("Filter 1: ON IIR Order 2 Coefficients "))
            .expect("IIR coefficient line");
        let got: Vec<f64> = line
            .split_whitespace()
            .skip(7)
            .map(|v| v.parse().expect("numeric coefficient"))
            .collect();
        let [b0, b1, b2, a1, a2] = band.vicanek_coeffs(fs);
        let want = [b0, b1, b2, 1.0, a1, a2];
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() < 1e-12,
                "coefficient {i}: exported {g}, expected {w}"
            );
        }
    }

    /// One band's target must be recovered by a one-band fit (a coarse check:
    /// the coordinate search may land on an equivalent centre/Q pair).
    #[test]
    fn fit_recovers_a_single_peaking_band() {
        let fs = 48_000.0;
        let want = PeqBand {
            f0_hz: 2_000.0,
            q: 1.0,
            gain_db: 6.0,
        };
        let grid = geomspace(20.0, 18_000.0, 240);
        assert_eq!(grid.len(), 240, "test grid");
        let target = cascade_mag_db(&[want], &grid, fs);
        let bands = fit_peq_cascade(&grid, &target, 1, fs, 1e-4);
        assert_eq!(bands.len(), 1);
        let got = cascade_mag_db(&bands, &grid, fs);
        let rms = rms_db(&got, &target);
        assert!(rms < 1.0, "one-band fit RMS {rms:.3} dB is too high");
        assert!(
            (bands[0].gain_db - 6.0).abs() < 1.5,
            "fitted gain {} dB",
            bands[0].gain_db
        );
        assert!(
            bands[0].f0_hz > 1_000.0 && bands[0].f0_hz < 4_000.0,
            "fitted centre {} Hz",
            bands[0].f0_hz
        );
    }

    /// Degenerate inputs return an empty fit rather than panicking: an fs whose
    /// 20 Hz lower clamp would exceed the upper band limit previously hit
    /// `f64::clamp`'s min > max panic.
    #[test]
    fn fit_guards_degenerate_inputs() {
        let grid = [20.0, 100.0, 1_000.0, 10_000.0];
        let target = [0.0; 4];
        assert!(fit_peq_cascade(&[], &[], 8, 48_000.0, 1e-4).is_empty());
        assert!(fit_peq_cascade(&grid, &target, 0, 48_000.0, 1e-4).is_empty());
        assert!(fit_peq_cascade(&grid, &target, 8, f64::NAN, 1e-4).is_empty());
        assert!(fit_peq_cascade(&grid, &target, 8, 0.0, 1e-4).is_empty());
        assert!(
            fit_peq_cascade(&grid, &target, 8, 40.0, 1e-4).is_empty(),
            "a rate below the 20 Hz clamp must return empty, not panic"
        );
    }

    /// A flat correction must fit to unity with a non-positive preamp: the
    /// preamp is `headroom - max_boost` and `max_boost` starts at 0 dB.
    #[test]
    fn design_peq_preset_caps_the_preamp_at_headroom() {
        let fs = 48_000.0;
        let grid = geomspace(20.0, 20_000.0, 240);
        let target = vec![0.0; grid.len()];
        let design = design_peq_preset(&grid, &target, 4, fs, 0.0, 1e-4).expect("flat fit");
        assert!(
            design.preamp_db <= 0.0,
            "preamp {} dB must never be positive at 0 dB headroom",
            design.preamp_db
        );
        assert!(design.max_boost_db >= 0.0);
    }

    /// Parity with HyprEQ's `bank_parallel_iir_fits_headphone_curve_accurately`:
    /// the same control curve, 32 sections at 48 kHz, RMS < 0.25 dB against the
    /// PCHIP-interpolated target.
    #[test]
    fn bank_parallel_iir_fits_a_headphone_curve() {
        let ctrl = vec![
            (20.0, 3.5),
            (60.0, 4.0),
            (250.0, 0.0),
            (1_800.0, 2.5),
            (8_200.0, -5.0),
            (20_000.0, 0.0),
        ];
        let bank = BankParallelIir::fit_from_ctrl(&ctrl, 48_000.0, 32, 1e-8).expect("fits");
        let f_eval = geomspace(25.0, 18_000.0, 64);
        let got = bank.eval_mag_db(&f_eval);
        let (fs, gs): (Vec<f64>, Vec<f64>) = ctrl.into_iter().unzip();
        let want = Pchip::new(&fs, &gs).eval_grid(&f_eval);
        let rms = rms_db(&got, &want);
        assert!(rms < 0.25, "parallel IIR RMS too high: {rms:.4} dB");
    }

    /// `scale_gain` moves the whole response by exactly the requested dB, and
    /// the text export carries that preamp exactly once.
    #[test]
    fn bank_parallel_iir_scale_gain_and_text() {
        let ctrl = vec![(20.0, 0.0), (1_000.0, 6.0), (20_000.0, 0.0)];
        let mut bank = BankParallelIir::fit_from_ctrl(&ctrl, 48_000.0, 16, 1e-8).expect("fits");
        let before = bank.eval_mag_db(&[1_000.0])[0];
        bank.scale_gain(10f64.powf(-3.0 / 20.0));
        let after = bank.eval_mag_db(&[1_000.0])[0];
        assert!(
            (after - (before - 3.0)).abs() < 1e-6,
            "scaling by -3 dB changed the response by {} dB",
            after - before
        );
        let text = bank.to_text_with_preamp(-3.0);
        assert!(text.contains("# baked_preamp_db: -3.00 dB"));
        assert!(text.contains("Section 1:"));
    }
}
