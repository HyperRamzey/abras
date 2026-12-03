//! DiffGFDN subband pipeline (Das, Dal Santo, Schlecht, Välimäki & Cvetkovic,
//! "DiffGFDN", arXiv:2508.06686).
//!
//! The published model splits the audible range into octave bands, renders each
//! band with its own GFDN whose absorption is a single frequency-independent
//! `T60` value, applies per-band source and receiver gain networks, and sums the
//! filtered band outputs. This module implements that pipeline:
//!
//! * [`OctaveBank`] is a port of pyfar's
//!   `reconstructing_fractional_octave_bands` (Antoni 2010 with squared
//!   sine/cosine ramps, `overlap = 1`, `slope = 0`): `n_samples`-tap linear
//!   phase FIR filters with `n_samples/2` delay, a Hann window, and `−6 dB`
//!   cut-off frequencies. Bands add coherently, so the bank is amplitude
//!   preserving rather than energy preserving. The band grid is the base-2
//!   one (`1000 · 2^{i / b}`); pyfar's bank takes the IEC 61260-1
//!   `G = 10^{3/10}` grid instead (`G^{x / b}` for odd `b`, with a
//!   half-index offset for even `b`), which is at most 0.96 % away for
//!   octave bands (63.1 Hz vs 62.5 Hz in the lowest octave) and gives the
//!   same 8 bands at 63–8000 Hz and the 32 kHz paper rate.
//! * [`SubbandGfdn`] holds one [`Gfdn`] per band. Each network carries the
//!   paper's per-band scalar absorption in every group (`t60[k][0] = T60_b`)
//!   and an orthogonal group coupling `Φ_b`, Eq. (3).
//! * [`SubbandGfdn::ir_at`] evaluates the per-band position MLPs, Eq. (21), and
//!   synthesises the summed, filtered response.
//!
//! The paper's reference configuration is `fs = 32 kHz`, `B = 8` octave bands
//! over 63–8000 Hz, `N = 12` delay lines in `G = 3` groups of `N′ = 4`, and a
//! 4096-tap filter bank ([`SubbandConfig::paper`]). The parameter and multiply
//! counts of Eqs. (24), (25), (28), (29) and (30) are provided by
//! [`gfdn_multiply_count`], [`mlp_parameter_count`], [`gfdn_parameter_count`]
//! and [`subband_parameter_count`].

use crate::fft::{Complex, FftPlan, irfft};
use crate::room::Pcg64;
use std::f64::consts::PI;

use super::gfdn::{Gfdn, GfdnConfig, GfdnError};
use super::linalg::expm_skew;
use super::train::{MlpConfig, PositionMlp};

/// Test-only sabotage predicate: only the exact strings `1` and `true` enable
/// a leg, so a gate or profiling matrix that exports every flag as `0` cannot
/// perturb a green run.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Round half to even, matching `numpy.round`.
fn round_ties_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && (r / 2.0).fract() != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// Linear convolution by FFT, zero-padded to the next power of two.
fn fft_convolve(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let len = a.len() + b.len() - 1;
    let n = len.next_power_of_two();
    let plan = FftPlan::new(n);
    let mut scratch = vec![Complex::ZERO; n];
    let mut pa = vec![0.0_f64; n];
    let mut pb = vec![0.0_f64; n];
    pa[..a.len()].copy_from_slice(a);
    pb[..b.len()].copy_from_slice(b);
    let mut sa = vec![Complex::ZERO; n / 2 + 1];
    let mut sb = vec![Complex::ZERO; n / 2 + 1];
    plan.rfft(&pa, &mut scratch, &mut sa);
    plan.rfft(&pb, &mut scratch, &mut sb);
    for (x, y) in sa.iter_mut().zip(&sb) {
        *x = x.mul(*y);
    }
    let mut out = vec![0.0_f64; n];
    plan.irfft(&sa, &mut scratch, &mut out);
    out.truncate(len);
    out
}

/// Amplitude-preserving fractional-octave filter bank.
#[derive(Debug, Clone, PartialEq)]
pub struct OctaveBank {
    sample_rate: f64,
    n_samples: usize,
    center_hz: Vec<f64>,
    /// One `n_samples`-tap FIR per band.
    filters: Vec<Vec<f64>>,
}

impl OctaveBank {
    /// Design the bank with pyfar's defaults `overlap = 1`, `slope = 0`.
    ///
    /// Centres are the base-2 octave grid `1000 · 2^{i / num_fractions}` for
    /// the band indices of the range endpoints (the layout of pyfar's
    /// deprecated `_exact_center_frequencies_fractional_octaves`), cut-offs
    /// `f_c · (10^{3/10})^{±1/(2·num_fractions)}`. pyfar's
    /// `reconstructing_fractional_octave_bands` instead takes its centres from
    /// `fractional_octave_frequencies_exact`, the IEC 61260-1
    /// `1000 · (10^{3/10})^{x / num_fractions}` grid for odd `num_fractions`
    /// (even fractions shift the centres by half an index). For octave bands
    /// that is at most 0.96 % above the base-2 value (63.1 Hz vs 62.5 Hz in
    /// the lowest octave), with the same 8 bands at 63–8000 Hz and the 32 kHz
    /// paper rate. Rounding the base-2 indices puts an edge centre just
    /// outside the requested range (the default 63 Hz lower edge yields a
    /// 62.5 Hz lowest centre). Bands whose centre is at or above Nyquist are
    /// dropped.
    ///
    /// `n_samples` must be a power of two (and at least 16): each band filter
    /// is the inverse DFT of its `n_samples/2 + 1` desired bins, and the
    /// radix-2 plan behind [`irfft`] only accepts power-of-two lengths. Any
    /// other length returns [`GfdnError::InvalidConfig`].
    pub fn new(
        num_fractions: usize,
        frequency_range: [f64; 2],
        sample_rate: f64,
        n_samples: usize,
    ) -> Result<Self, GfdnError> {
        #[cfg(test)]
        let even_length_only =
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_SUBBAND_POW2").ok().as_deref());
        #[cfg(not(test))]
        let even_length_only = false;
        // Test-only lever for the crossfade-alignment regression: shifting the
        // ramp phase by `+0.5` moves the −6 dB crossing off the cut-off and
        // tilts both transition edges, which
        // `crossfade_crosses_at_minus_six_db_on_every_cutoff` turns red
        // (sabotage policy S4).
        #[cfg(test)]
        let xfade_shift = if sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_SUBBAND_XFADE_SHIFT")
                .ok()
                .as_deref(),
        ) {
            0.5
        } else {
            0.0
        };
        #[cfg(not(test))]
        let xfade_shift = 0.0_f64;
        let length_ok = if even_length_only {
            n_samples.is_multiple_of(2)
        } else {
            n_samples.is_power_of_two()
        };
        if num_fractions == 0
            || !sample_rate.is_finite()
            || sample_rate <= 0.0
            || n_samples < 16
            || !length_ok
            || !(frequency_range[0].is_finite() && frequency_range[0] > 0.0)
            || !(frequency_range[1].is_finite() && frequency_range[1] >= frequency_range[0])
        {
            return Err(GfdnError::InvalidConfig);
        }
        let reference = 1e3_f64;
        let n_max =
            round_ties_even(num_fractions as f64 * (frequency_range[1] / reference).log2()) as i64;
        let n_min =
            round_ties_even(num_fractions as f64 * (reference / frequency_range[0]).log2()) as i64;
        let octave_ratio = 10f64.powf(0.3);
        let mut center_hz = Vec::new();
        let mut lower_hz = Vec::new();
        let mut upper_hz = Vec::new();
        for index in -n_min..=n_max {
            let fc = reference * 2f64.powf(index as f64 / num_fractions as f64);
            if fc < sample_rate / 2.0 {
                center_hz.push(fc);
                lower_hz.push(fc * octave_ratio.powf(-1.0 / (2.0 * num_fractions as f64)));
                upper_hz.push(fc * octave_ratio.powf(1.0 / (2.0 * num_fractions as f64)));
            }
        }
        if center_hz.is_empty() {
            return Err(GfdnError::InvalidConfig);
        }
        let bands = center_hz.len();
        let n_bins = n_samples / 2 + 1;
        let k1: Vec<usize> = lower_hz
            .iter()
            .map(|f| round_ties_even(n_samples as f64 * f / sample_rate) as usize)
            .collect();
        let km: Vec<usize> = center_hz
            .iter()
            .map(|f| round_ties_even(n_samples as f64 * f / sample_rate) as usize)
            .collect();
        let k2: Vec<usize> = upper_hz
            .iter()
            .map(|f| round_ties_even(n_samples as f64 * f / sample_rate) as usize)
            .collect();
        // Overlap in DFT lines, symmetrical around the cut-off (overlap = 1).
        let p: Vec<usize> = (0..bands)
            .map(|b| round_ties_even(0.5 * (k2[b] as f64 - km[b] as f64)) as usize)
            .collect();

        let mut gain = vec![vec![1.0_f64; n_bins]; bands];
        for b in 1..bands {
            let pb = p[b];
            if pb > 0 {
                let lo = k1[b].saturating_sub(pb);
                for (step, k) in (lo..=k1[b] + pb).enumerate() {
                    if k >= n_bins {
                        break;
                    }
                    let pv = step as f64 - (k1[b] - lo) as f64;
                    let phi = 0.5 * (pv / pb as f64 + 1.0) + xfade_shift;
                    gain[b - 1][k] = (PI / 2.0 * phi).cos();
                    gain[b][k] = (PI / 2.0 * phi).sin();
                }
            }
            for slot in gain[b - 1].iter_mut().skip(k1[b] + pb) {
                *slot = 0.0;
            }
            let stop = k1[b].saturating_sub(pb);
            for slot in gain[b].iter_mut().take(stop) {
                *slot = 0.0;
            }
        }
        // −6 dB at the cut-off frequencies.
        for row in &mut gain {
            for value in row.iter_mut() {
                *value *= *value;
            }
        }

        let delay = n_samples as f64 / 2.0 / sample_rate;
        let mut filters = Vec::with_capacity(bands);
        for row in &gain {
            let mut bins = Vec::with_capacity(n_bins);
            for (k, &magnitude) in row.iter().enumerate() {
                let f = k as f64 * sample_rate / n_samples as f64;
                let phase = -2.0 * PI * f * delay;
                bins.push(Complex::from_polar(magnitude, phase));
            }
            let mut ir = irfft(&bins);
            let denom = (n_samples - 1) as f64;
            for (n, value) in ir.iter_mut().enumerate() {
                *value *= 0.5 - 0.5 * (2.0 * PI * n as f64 / denom).cos();
            }
            filters.push(ir);
        }
        Ok(Self {
            sample_rate,
            n_samples,
            center_hz,
            filters,
        })
    }

    /// Number of bands.
    #[must_use]
    pub fn bands(&self) -> usize {
        self.center_hz.len()
    }

    /// Exact centre frequencies in Hz.
    #[must_use]
    pub fn center_hz(&self) -> &[f64] {
        &self.center_hz
    }

    /// Filter length in samples.
    #[must_use]
    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// Sample rate in Hz.
    #[must_use]
    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    /// The `n_samples`-tap FIR of one band.
    #[must_use]
    pub fn filter(&self, band: usize) -> &[f64] {
        &self.filters[band]
    }

    /// Full-band analysis: convolve `x` with every band filter.
    #[must_use]
    pub fn analyze(&self, x: &[f64]) -> Vec<Vec<f64>> {
        self.filters.iter().map(|h| fft_convolve(x, h)).collect()
    }

    /// Sum the band signals; all must have the same length.
    pub fn synthesize(&self, bands: &[Vec<f64>]) -> Result<Vec<f64>, GfdnError> {
        if bands.len() != self.bands() {
            return Err(GfdnError::LengthMismatch);
        }
        let len = bands[0].len();
        if bands.iter().any(|b| b.len() != len) {
            return Err(GfdnError::LengthMismatch);
        }
        let mut out = vec![0.0_f64; len];
        for band in bands {
            for (o, &v) in out.iter_mut().zip(band) {
                *o += v;
            }
        }
        Ok(out)
    }
}

/// Subband GFDN configuration. [`Self::paper`] holds the reference values of
/// the DiffGFDN paper.
#[derive(Debug, Clone, PartialEq)]
pub struct SubbandConfig {
    pub sample_rate: f64,
    pub frequency_range: [f64; 2],
    pub num_fractions: usize,
    /// Total delay lines `N`, a multiple of [`Self::groups`].
    pub n_lines: usize,
    /// Group count `G`.
    pub groups: usize,
    /// Delay-line lengths in samples, `groups × (n_lines/groups)`.
    pub delays: Vec<Vec<usize>>,
    /// Synthesis length of each band network; power of two.
    pub n_ir: usize,
    /// Filter-bank length in samples.
    pub filter_samples: usize,
    pub seed: u64,
}

impl SubbandConfig {
    /// The paper's reference configuration: 32 kHz, octave bands from
    /// 63 Hz to 8 kHz, `N = 12` lines in `G = 3` groups, a 4096-tap bank.
    /// `n_ir` is 16384 samples (0.5 s at 32 kHz), which is shorter than the
    /// paper's offline training grid but keeps single-band evaluation cheap.
    #[must_use]
    pub fn paper() -> Self {
        // Twelve primes near 600 samples (18.8 ms at 32 kHz), so every pair of
        // delay lines is coprime.
        let primes = [
            557usize, 563, 569, 571, 577, 587, 593, 599, 601, 607, 613, 617,
        ];
        let groups = 3;
        let per_group = primes.len() / groups;
        let delays = (0..groups)
            .map(|g| primes[g * per_group..(g + 1) * per_group].to_vec())
            .collect();
        Self {
            sample_rate: 32_000.0,
            frequency_range: [63.0, 8_000.0],
            num_fractions: 1,
            n_lines: primes.len(),
            groups,
            delays,
            n_ir: 1 << 14,
            filter_samples: 1 << 12,
            seed: 0x00D1_FF6D,
        }
    }
}

/// One GFDN per octave band with per-band scalar absorption, plus the
/// filter bank that analyses and resynthesises the bands.
#[derive(Debug, Clone)]
pub struct SubbandGfdn {
    cfg: SubbandConfig,
    bank: OctaveBank,
    t60: Vec<f64>,
    bands: Vec<Gfdn>,
    input_mlps: Vec<PositionMlp>,
    output_mlps: Vec<PositionMlp>,
}

impl SubbandGfdn {
    /// Build the bank from one `T60` value per band. Every group of a band's
    /// network receives that band's single scalar absorption, Eq. (2), and an
    /// orthogonal group coupling drawn from `cfg.seed + band`.
    pub fn new(cfg: SubbandConfig, t60: &[f64]) -> Result<Self, GfdnError> {
        if cfg.n_lines == 0
            || cfg.groups == 0
            || !cfg.n_lines.is_multiple_of(cfg.groups)
            || cfg.delays.len() != cfg.groups
            || cfg
                .delays
                .iter()
                .any(|d| d.len() != cfg.n_lines / cfg.groups)
        {
            return Err(GfdnError::InvalidConfig);
        }
        if t60.iter().any(|&t| !t.is_finite() || t <= 0.0) {
            return Err(GfdnError::InvalidConfig);
        }
        let bank = OctaveBank::new(
            cfg.num_fractions,
            cfg.frequency_range,
            cfg.sample_rate,
            cfg.filter_samples,
        )?;
        if t60.len() != bank.bands() {
            return Err(GfdnError::LengthMismatch);
        }
        let mut bands = Vec::with_capacity(bank.bands());
        for (b, &decay) in t60.iter().enumerate() {
            let phi = random_orthogonal(cfg.groups, cfg.seed.wrapping_add(b as u64));
            let net = Gfdn::new(GfdnConfig {
                delays: cfg.delays.clone(),
                t60: vec![vec![decay]; cfg.groups],
                sample_rate: cfg.sample_rate,
                n_ir: cfg.n_ir,
                phi,
                direct_path: Vec::new(),
                seed: cfg.seed.wrapping_add(b as u64),
            })?;
            bands.push(net);
        }
        let mut input_mlps = Vec::with_capacity(bank.bands());
        let mut output_mlps = Vec::with_capacity(bank.bands());
        for b in 0..bank.bands() {
            let input_cfg = MlpConfig {
                seed: cfg.seed ^ b as u64,
                ..MlpConfig::default()
            };
            input_mlps.push(PositionMlp::new(cfg.groups, input_cfg)?);
            let output_cfg = MlpConfig {
                seed: cfg.seed ^ ((b as u64) << 32),
                ..MlpConfig::default()
            };
            output_mlps.push(PositionMlp::new(cfg.groups, output_cfg)?);
        }
        Ok(Self {
            cfg,
            bank,
            t60: t60.to_vec(),
            bands,
            input_mlps,
            output_mlps,
        })
    }

    /// Configuration.
    #[must_use]
    pub fn config(&self) -> &SubbandConfig {
        &self.cfg
    }

    /// The filter bank.
    #[must_use]
    pub fn bank(&self) -> &OctaveBank {
        &self.bank
    }

    /// The network of one band.
    #[must_use]
    pub fn band_network(&self, band: usize) -> &Gfdn {
        &self.bands[band]
    }

    /// Configured `T60` of every band.
    #[must_use]
    pub fn t60(&self) -> &[f64] {
        &self.t60
    }

    /// Number of bands `B`.
    #[must_use]
    pub fn bands(&self) -> usize {
        self.bands.len()
    }

    /// Unfiltered impulse response of one band network.
    pub fn band_ir(&self, band: usize) -> Result<Vec<f64>, GfdnError> {
        self.bands[band].band_ir(0)
    }

    /// Band response after the analysis filter, i.e. the contribution of this
    /// band to the summed output for a unit impulse input.
    pub fn band_ir_filtered(&self, band: usize) -> Result<Vec<f64>, GfdnError> {
        Ok(fft_convolve(&self.band_ir(band)?, self.bank.filter(band)))
    }

    /// Summed, filtered response for unit source and receiver gains,
    /// Eq. (23) with the filter bank applied.
    pub fn ir(&self) -> Result<Vec<f64>, GfdnError> {
        let mut out: Vec<f64> = Vec::new();
        for band in 0..self.bands() {
            let filtered = self.band_ir_filtered(band)?;
            if out.is_empty() {
                out = filtered;
            } else {
                for (o, &v) in out.iter_mut().zip(&filtered) {
                    *o += v;
                }
            }
        }
        Ok(out)
    }

    /// Response with explicit per-band, per-group gains, Eq. (21).
    pub fn ir_with_gains(
        &self,
        gains_in: &[Vec<f64>],
        gains_out: &[Vec<f64>],
    ) -> Result<Vec<f64>, GfdnError> {
        if gains_in.len() != self.bands() || gains_out.len() != self.bands() {
            return Err(GfdnError::LengthMismatch);
        }
        let mut out: Vec<f64> = Vec::new();
        for band in 0..self.bands() {
            let bins =
                self.bands[band].band_transfer_with_gains(0, &gains_in[band], &gains_out[band])?;
            let ir = irfft(&bins);
            let filtered = fft_convolve(&ir, self.bank.filter(band));
            if out.is_empty() {
                out = filtered;
            } else {
                for (o, &v) in out.iter_mut().zip(&filtered) {
                    *o += v;
                }
            }
        }
        Ok(out)
    }

    /// Response at a source and receiver position through the per-band MLPs,
    /// Eq. (21). Positions are normalised over `[0, 1]` per axis by the
    /// caller-supplied `source_range` / `receiver_range` (use
    /// [`PositionRanges`](super::train::PositionRanges)).
    pub fn ir_at(&self, source: [f64; 3], receiver: [f64; 3]) -> Result<Vec<f64>, GfdnError> {
        let mut gains_in = Vec::with_capacity(self.bands());
        let mut gains_out = Vec::with_capacity(self.bands());
        for band in 0..self.bands() {
            gains_in.push(self.input_mlps[band].output(&source)?);
            gains_out.push(self.output_mlps[band].output(&receiver)?);
        }
        self.ir_with_gains(&gains_in, &gains_out)
    }

    /// Multiply count of the parallel bank, Eq. (25):
    /// `2 B N² + 4 N B + B`.
    #[must_use]
    pub fn multiply_count(&self) -> usize {
        gfdn_multiply_count(self.bands(), self.cfg.n_lines)
    }
}

/// Orthogonal `G × G` matrix `expm(W − Wᵀ)` from `U[−1/√G, 1/√G]` entries.
fn random_orthogonal(g: usize, seed: u64) -> Vec<f64> {
    let mut rng = Pcg64::new(seed, 0x00B1_A5ED);
    let bound = 1.0 / (g as f64).sqrt();
    let mut w = vec![0.0_f64; g * g];
    for i in 0..g {
        for j in i + 1..g {
            w[i * g + j] = (2.0 * rng.next_f64() - 1.0) * bound;
        }
    }
    let mut skew = vec![0.0_f64; g * g];
    for i in 0..g {
        for j in i + 1..g {
            skew[i * g + j] = w[i * g + j];
            skew[j * g + i] = -w[i * g + j];
        }
    }
    expm_skew(&skew, g)
}

/// Multiply count of the parallel subband bank, Eq. (25):
/// `O_∥GFDN = 2 B N² + 4 N B + B`.
#[must_use]
pub fn gfdn_multiply_count(bands: usize, n: usize) -> usize {
    2 * bands * n * n + 4 * n * bands + bands
}

/// Parameter count of one position MLP, Eq. (28):
/// `NP_MLP = N_layer (A² + A) + 2 G (A + 1)` with `A` features and `G` outputs.
#[must_use]
pub fn mlp_parameter_count(n_layers: usize, features: usize, outputs: usize) -> usize {
    n_layers * (features * features + features) + 2 * outputs * (features + 1)
}

/// Parameter count of one GFDN, Eq. (29):
/// `NP_GFDN = N (τ + 2) + 3 G + N′²`, with `τ` the MLP parameter count of the
/// position network and `N′` the lines per group.
#[must_use]
pub fn gfdn_parameter_count(n: usize, tau: usize, groups: usize, n_prime: usize) -> usize {
    n * (tau + 2) + 3 * groups + n_prime * n_prime
}

/// Total parameter count of the subband model, Eq. (30):
/// `NP_total = B (NP_MLP + NP_GFDN)`.
#[must_use]
pub fn subband_parameter_count(bands: usize, mlp: usize, gfdn: usize) -> usize {
    bands * (mlp + gfdn)
}

#[cfg(test)]
mod tests {
    use super::super::gfdn::edc_db;
    use super::*;

    /// T60 by least squares between two dB levels **relative to `EDC(0)`**.
    /// Mirrors the helper in `gfdn`'s tests: the EDC is not normalized, so the
    /// levels must be offsets, or a quiet impulse response puts every sample
    /// below both thresholds and the slope is undefined.
    fn t60_from_edc(ir: &[f64], fs: f64, lo_db: f64, hi_db: f64) -> f64 {
        let e = edc_db(ir);
        let start = e[0];
        let lo = start + lo_db;
        let hi = start + hi_db;
        let n0 = e.iter().position(|&v| v <= lo).expect("EDC reaches lo");
        let n1 = e.iter().rposition(|&v| v >= hi).expect("EDC reaches hi");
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
        -60.0 / (fs * slope)
    }

    /// The bank is amplitude preserving: an impulse comes back as a single
    /// delayed pulse at `n_samples/2`.
    #[test]
    fn filterbank_reconstructs_a_delayed_impulse() {
        let bank = OctaveBank::new(1, [63.0, 8_000.0], 32_000.0, 1 << 12).unwrap();
        assert_eq!(bank.bands(), 8);
        assert!((bank.center_hz()[0] - 62.5).abs() < 1e-12);
        let mut impulse = vec![0.0_f64; 1 << 12];
        impulse[0] = 1.0;
        let bands = bank.analyze(&impulse);
        let sum = bank.synthesize(&bands).unwrap();
        let peak = sum
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(peak, 1 << 11, "reconstruction delay");
        assert!((sum[peak] - 1.0).abs() < 1e-4, "peak {}", sum[peak]);
        for (n, &v) in sum.iter().enumerate() {
            if n.abs_diff(1 << 11) > 8 {
                assert!(v.abs() < 1e-6, "residual {v} at {n}");
            }
        }
    }

    /// The crossfade is aligned with the cut-offs: at every internal lower
    /// cut-off the adjacent bands sit at −6 dB (amplitude 0.5), the band below
    /// passes unity one transition half-width lower, and the band above passes
    /// unity one half-width higher (each is null on the other side). The
    /// per-bin amplitude sum is 1 for any ramp shift, so the crossover value
    /// is the discriminating observable. `ABRAS_SABOTAGE_SUBBAND_XFADE_SHIFT=1`
    /// applies the `+0.5` phase shift this test exists to reject — the switch's
    /// bound red leg (sabotage policy S4).
    #[test]
    fn crossfade_crosses_at_minus_six_db_on_every_cutoff() {
        let bank = OctaveBank::new(1, [63.0, 8_000.0], 32_000.0, 1 << 12).unwrap();
        assert_eq!(bank.bands(), 8);
        let n = bank.n_samples();
        let fs = bank.sample_rate();
        let octave_ratio = 10f64.powf(0.3);
        // DFT lines of the lower cut-offs and transition half-widths of the
        // paper configuration, pinned independently of the design loop.
        let k1: Vec<usize> = bank
            .center_hz()
            .iter()
            .map(|fc| round_ties_even(n as f64 * fc * octave_ratio.powf(-0.5) / fs) as usize)
            .collect();
        let p: Vec<usize> = bank
            .center_hz()
            .iter()
            .map(|fc| {
                let km = round_ties_even(n as f64 * fc / fs) as usize;
                let k2 = round_ties_even(n as f64 * fc * octave_ratio.powf(0.5) / fs) as usize;
                round_ties_even(0.5 * (k2 as f64 - km as f64)) as usize
            })
            .collect();
        assert_eq!(k1, vec![6, 11, 23, 45, 91, 181, 362, 725]);
        assert_eq!(p, vec![2, 4, 6, 13, 26, 53, 106, 211]);
        let plan = FftPlan::new(n);
        let mut scratch = vec![Complex::ZERO; n];
        let mut bins = vec![Complex::ZERO; n / 2 + 1];
        let mut spectra = Vec::with_capacity(bank.bands());
        for band in 0..bank.bands() {
            plan.rfft(bank.filter(band), &mut scratch, &mut bins);
            spectra.push(bins.clone());
        }
        let amp = |band: usize, k: usize| {
            let c = spectra[band][k];
            (c.re * c.re + c.im * c.im).sqrt()
        };
        for band in 1..bank.bands() {
            let (cutoff, half) = (k1[band], p[band]);
            for (side, value) in [
                ("lower", amp(band - 1, cutoff)),
                ("upper", amp(band, cutoff)),
            ] {
                assert!(
                    (value - 0.5).abs() < 1e-3,
                    "band {band} {side} at cut-off {cutoff}: amplitude {value:.6}"
                );
            }
            assert!(
                amp(band - 1, cutoff - half) > 0.98,
                "band {band} pass-band at {}: {:.6}",
                cutoff - half,
                amp(band - 1, cutoff - half)
            );
            assert!(
                amp(band, cutoff - half) < 0.02,
                "band {band} stop-band at {}: {:.6}",
                cutoff - half,
                amp(band, cutoff - half)
            );
            assert!(
                amp(band - 1, cutoff + half) < 0.02,
                "band {band} stop-band at {}: {:.6}",
                cutoff + half,
                amp(band - 1, cutoff + half)
            );
            assert!(
                amp(band, cutoff + half) > 0.98,
                "band {band} pass-band at {}: {:.6}",
                cutoff + half,
                amp(band, cutoff + half)
            );
        }
    }

    /// Every band's network decays at its own configured `T60`, independent of
    /// the other bands.
    #[test]
    fn per_band_decay_matches_the_scalar_absorption() {
        let mut cfg = SubbandConfig::paper();
        // 1.024 s at 32 kHz: the slowest band (1.6 s T60) reaches −25 dB
        // relative at 0.53 s, well inside the window, and the truncated tail
        // is 38 dB down, so the fit is not biased by the window end.
        cfg.n_ir = 1 << 15;
        let t60 = vec![0.25, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6];
        let net = SubbandGfdn::new(cfg, &t60).unwrap();
        for (band, &target) in t60.iter().enumerate() {
            let ir = net.band_ir(band).unwrap();
            let measured = t60_from_edc(&ir, net.config().sample_rate, -5.0, -25.0);
            let rel = (measured - target).abs() / target;
            assert!(
                rel < 0.1,
                "band {band}: measured {measured:.3} s, target {target} s"
            );
        }
    }

    /// With one band the bank is a delayed identity, so the subband response is
    /// the plain GFDN response delayed by `n_samples/2`; the measured decay of
    /// the summed output equals the underlying network's decay.
    #[test]
    fn single_band_matches_the_plain_gfdn() {
        let mut cfg = SubbandConfig::paper();
        cfg.n_ir = 1 << 13;
        cfg.frequency_range = [500.0, 500.0];
        let net = SubbandGfdn::new(cfg, &[0.8]).unwrap();
        assert_eq!(net.bands(), 1);
        let raw = net.band_ir(0).unwrap();
        let filtered = net.band_ir_filtered(0).unwrap();
        let peak = filtered
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        let raw_peak = raw
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert!(
            (peak as i64 - raw_peak as i64 - (1 << 11) as i64).abs() <= 2,
            "peak {peak} vs {raw_peak} + 2048"
        );
        let a = t60_from_edc(&raw, net.config().sample_rate, -5.0, -20.0);
        let b = t60_from_edc(&filtered, net.config().sample_rate, -5.0, -20.0);
        assert!((a - b).abs() / a < 0.05, "decay {a} vs {b}");
    }

    /// The summed response is exactly the sum of the filtered band responses.
    #[test]
    fn synthesis_is_the_sum_of_filtered_bands() {
        let mut cfg = SubbandConfig::paper();
        cfg.n_ir = 1 << 12;
        let net = SubbandGfdn::new(cfg, &[0.5; 8]).unwrap();
        let ir = net.ir().unwrap();
        let mut manual = vec![0.0_f64; ir.len()];
        for band in 0..net.bands() {
            let b = net.band_ir_filtered(band).unwrap();
            for (m, &v) in manual.iter_mut().zip(&b) {
                *m += v;
            }
        }
        for (a, b) in ir.iter().zip(&manual) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    /// Eqs. (25) and (29) at the paper's reference values.
    #[test]
    fn complexity_counts_match_the_paper() {
        assert_eq!(gfdn_multiply_count(8, 12), 2696);
        assert_eq!(gfdn_parameter_count(12, 882, 3, 4), 10_633);
        assert_eq!(mlp_parameter_count(3, 10, 3), 3 * 110 + 2 * 3 * 11);
        assert_eq!(subband_parameter_count(8, 100, 10_633), 8 * 10_733);
    }

    /// Eq. (15): band `b`'s coupling is `Φ_b = expm(W_b − W_bᵀ)` from the
    /// band seed's `U[−1/√G, 1/√G]` draw on the crate's PCG stream. A negated
    /// or transposed skew is a different orthogonal matrix, so this pins the
    /// sign convention and the per-band seed; orthogonality alone would not.
    #[test]
    fn band_coupling_is_the_eq15_orthogonal_matrix() {
        let cfg = SubbandConfig::paper();
        let net = SubbandGfdn::new(cfg.clone(), &[0.5; 8]).unwrap();
        let g = cfg.groups;
        let bound = 1.0 / (g as f64).sqrt();
        for b in 0..net.bands() {
            let mut rng = crate::room::Pcg64::new(cfg.seed.wrapping_add(b as u64), 0x00B1_A5ED);
            let mut w = vec![0.0_f64; g * g];
            for i in 0..g {
                for j in i + 1..g {
                    w[i * g + j] = (2.0 * rng.next_f64() - 1.0) * bound;
                }
            }
            let mut skew = vec![0.0_f64; g * g];
            for i in 0..g {
                for j in i + 1..g {
                    skew[i * g + j] = w[i * g + j];
                    skew[j * g + i] = -w[i * g + j];
                }
            }
            let expected = super::super::linalg::expm_skew(&skew, g);
            let got = net.band_network(b).coupling_matrix();
            for (x, y) in expected.iter().zip(got) {
                assert!((x - y).abs() < 1e-12, "band {b}: {x} vs {y}");
            }
            // And the result is unitary, Eq. (3)'s requirement.
            for i in 0..g {
                for j in 0..g {
                    let mut dot = 0.0_f64;
                    for k in 0..g {
                        dot += got[k * g + i] * got[k * g + j];
                    }
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((dot - want).abs() < 1e-12, "band {b} gram ({i},{j})");
                }
            }
        }
    }

    /// An MLP gain of the same sign as the plain gains leaves the decay
    /// unchanged; the per-band MLPs produce finite, per-band gains.
    #[test]
    fn mlp_positions_produce_per_band_gains() {
        let mut cfg = SubbandConfig::paper();
        cfg.n_ir = 1 << 12;
        let net = SubbandGfdn::new(cfg, &[0.5; 8]).unwrap();
        let ir = net.ir_at([0.2, 0.3, 0.4], [0.8, 0.7, 0.6]).unwrap();
        assert_eq!(ir.len(), (1 << 12) + (1 << 12) - 1);
        assert!(ir.iter().all(|v| v.is_finite()));
        assert!(ir.iter().any(|v| v.abs() > 0.0));
    }

    /// `n_samples` is the inverse-DFT size, so a non-power-of-two length must
    /// be rejected by the validator instead of reaching `FftPlan::new`'s
    /// power-of-two assertion and panicking out of a `Result` API.
    /// `ABRAS_SABOTAGE_SUBBAND_POW2=1` restores the old even-only check and
    /// reds this test; `0` or any other value leaves it green.
    #[test]
    fn non_power_of_two_filter_lengths_are_rejected() {
        for n_samples in [24usize, 48, 1000] {
            assert_eq!(
                OctaveBank::new(1, [63.0, 8_000.0], 32_000.0, n_samples).unwrap_err(),
                GfdnError::InvalidConfig,
                "n_samples = {n_samples}"
            );
        }
        // The paper's 4096-tap bank still builds.
        let bank = OctaveBank::new(1, [63.0, 8_000.0], 32_000.0, 1 << 12).expect("4096 taps");
        assert_eq!(bank.n_samples(), 1 << 12);
        assert_eq!(bank.bands(), 8);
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
