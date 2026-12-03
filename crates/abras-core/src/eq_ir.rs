//! IR-based equalisation: build a minimum-phase FIR from the final fitted
//! correction and apply it by zero-latency partitioned convolution.
//!
//! HyprEQ's EQ is an **impulse response**, not a biquad cascade
//! (`HyprEQ/src/ir.rs:1-25`). Its chain is:
//!
//! 1. the correction is a control curve `(freq_hz, gain_dB)`, PCHIP-interpolated
//!    on the `rfftfreq(n_fft, fs)` grid (`HyprEQ/src/ir.rs:271-295`);
//! 2. [`synthesize_minimum_phase_ir`] folds the log-magnitude into a full
//!    Hermitian spectrum, keeps and doubles the causal cepstral half, transforms
//!    back and exponentiates (`HyprEQ/src/ir.rs:144-207,297-345`) — a
//!    **minimum-phase** IR with the smallest achievable phase lag;
//! 3. the preamp is `headroom_db - max_boost_db`, so the filter can never exceed
//!    the requested steady-state headroom (`HyprEQ/src/ir.rs:161-166`);
//! 4. the IR is truncated to `n_taps` and the last `n_tail` samples are faded
//!    with a half-Kaiser window (`HyprEQ/src/ir.rs:172-175`);
//! 5. playback is exact **linear convolution by overlap-add** — no IIR
//!    approximation (`HyprEQ/src/convolve.rs:1-36,42-66`). The real-time pair
//!    uses 16 384 taps at 48 kHz with `n_fft = 32 768`, `n_tail = taps/8` and
//!    `kaiser_beta = 16` (`HyprEQ/src/main.rs:1474-1487`).
//!
//! The magnitude the GUI shows is the synthesized target on a log frequency
//! axis (`HyprEQ/src/main.rs:1572-1575`, `HyprEQ/src/plot.rs:1814`). This module
//! goes one step further for the preview: [`EqIrChain::response_db`] is computed
//! from the *combined IR that is actually convolved*, so a stale or truncated
//! filter cannot be drawn as if it were applied.
//!
//! ABRAS already bakes a minimum-phase correction FIR in the Regime-2 path
//! (`crate::sofa::Regime2Report::correction_ir`). The remaining PEQ application
//! (`crate::plus::HptfStage`) now runs through [`EqConvolver`] as well: the
//! parsed AutoEq profile stays the editable representation, while the audio path
//! is the IR built here.
//!
//! Test-only sabotage: `ABRAS_SABOTAGE_EQ_IR=1` disables the stage — the build
//! returns a unit impulse and [`EqConvolver::process`] is a bypass. Tests that
//! assert the EQ moved the response then go red.

use crate::fft::{Complex, FftPlan, half_kaiser_tail_apply, minimum_phase_spectrum};
use crate::hptf::autoeq::ParametricEq;

/// Block/partition length of the streaming convolver, in samples.
///
/// 128 samples is 2.67 ms at 48 kHz. Partition 0 is convolved in the time
/// domain (zero latency); the remaining partitions are FFT-based. This mirrors
/// the role of `NUPOLA_BASE` for the room convolver without touching it.
pub const EQ_CONVOLVER_BLOCK: usize = 128;

/// Default synthesis settings: HyprEQ's real-time pair at 48 kHz
/// (`HyprEQ/src/main.rs:1474-1487`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EqIrConfig {
    /// Complex FFT length used for the cepstral fold; power of two, `>= 4`.
    pub n_fft: usize,
    /// Delivered FIR length in samples; `1..=n_fft`.
    pub n_taps: usize,
    /// Half-Kaiser fade applied to the last `n_tail` samples; `0` disables it.
    pub n_tail: usize,
    /// `Some(headroom_db)` applies HyprEQ's preamp policy (the largest boost is
    /// normalized to `headroom_db`, so the IR cannot exceed it). `None` keeps the
    /// profile's own `Preamp:` line and applies no further normalization, which
    /// is what a plug-in replacement for the old biquad stage needs.
    pub headroom_db: Option<f64>,
    /// Kaiser shape parameter for the tail fade (HyprEQ real-time: `16.0`).
    pub kaiser_beta: f64,
}

impl Default for EqIrConfig {
    fn default() -> Self {
        Self {
            n_fft: 32_768,
            n_taps: 16_384,
            n_tail: 2_048,
            headroom_db: Some(0.0),
            kaiser_beta: 16.0,
        }
    }
}

impl EqIrConfig {
    /// The configuration the render seam installs (`HptfStage::from_profile`):
    /// the profile's own `Preamp:` line is the only gain, so the preview built
    /// with this config is the response the engine actually convolves.
    #[must_use]
    pub fn render() -> Self {
        Self {
            headroom_db: None,
            ..Self::default()
        }
    }
}

/// A typed EQ-IR failure. The crate's other HpTF errors keep their own type;
/// this one names the synthesis request that was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EqIrError(pub String);

impl std::fmt::Display for EqIrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EqIrError {}

impl From<crate::hptf::HptfError> for EqIrError {
    fn from(error: crate::hptf::HptfError) -> Self {
        Self(error.to_string())
    }
}

/// Test hook: `ABRAS_SABOTAGE_EQ_IR=1` disables the IR-based stage (the build
/// returns a unit impulse, the convolver bypasses), so the magnitude and
/// zero-latency tests go red. Read once per process, only in test builds; only
/// `1`/`true` enable it.
pub(crate) fn eq_ir_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_EQ_IR").ok().as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// The FIR built from one parametric profile, plus the numbers the report and
/// the preview need.
#[derive(Clone, Debug, PartialEq)]
pub struct EqIr {
    /// The truncated, tail-faded minimum-phase FIR (`config.n_taps` samples).
    pub ir: Vec<f64>,
    pub sample_rate_hz: f64,
    /// Largest boost in the profile before normalization, dB.
    pub max_boost_db: f64,
    /// Gain folded into the IR: `headroom_db - max_boost_db` for the HyprEQ
    /// policy, `0.0` when `headroom_db` is `None`.
    pub preamp_db: f64,
    /// One-sided FFT-bin frequencies (`0 ..= fs/2`).
    pub target_freqs_hz: Vec<f64>,
    /// The intended magnitude at those bins, **after** the preamp, dB.
    pub target_db: Vec<f64>,
}

/// Synthesize the minimum-phase correction FIR from an AutoEq / Oratory1990
/// parametric profile.
///
/// The profile's own biquad magnitudes (including its `Preamp:` line) are
/// evaluated on the `rfftfreq(n_fft, fs)` grid, then folded by
/// [`minimum_phase_spectrum`] exactly as HyprEQ does. Every enabled filter is
/// validated by designing its RBJ biquad first, so an out-of-band `Fc` or a
/// non-positive `Q` is refused here rather than surfacing as a silent gap in the
/// spectrum.
pub fn build_eq_ir(
    profile: &ParametricEq,
    sample_rate_hz: f64,
    config: &EqIrConfig,
) -> Result<EqIr, EqIrError> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(EqIrError(format!(
            "sample rate must be finite and > 0, got {sample_rate_hz}"
        )));
    }
    if config.n_fft < 4 || !config.n_fft.is_power_of_two() {
        return Err(EqIrError(format!(
            "n_fft must be a power of two and >= 4, got {}",
            config.n_fft
        )));
    }
    if config.n_taps == 0 || config.n_taps > config.n_fft {
        return Err(EqIrError(format!(
            "n_taps must be in 1..=n_fft, got {} taps for {} FFT",
            config.n_taps, config.n_fft
        )));
    }
    if config.n_tail > config.n_taps {
        return Err(EqIrError(format!(
            "n_tail must be <= n_taps, got {} > {}",
            config.n_tail, config.n_taps
        )));
    }
    if let Some(headroom) = config.headroom_db
        && !headroom.is_finite()
    {
        return Err(EqIrError("headroom_db must be finite".to_string()));
    }
    if !config.kaiser_beta.is_finite() {
        return Err(EqIrError("kaiser_beta must be finite".to_string()));
    }
    // Design every enabled biquad at the render rate: this is the same
    // validation the old PEQ path performed (`Fc < Nyquist`, `Q > 0`, finite
    // gain), and it keeps a malformed profile a hard error.
    for filter in profile.filters.iter().filter(|filter| filter.enabled) {
        filter.biquad(sample_rate_hz)?;
    }

    let plan = FftPlan::new(config.n_fft);
    let n_bins = config.n_fft / 2 + 1;
    let bin_hz = sample_rate_hz / config.n_fft as f64;
    let target_freqs_hz: Vec<f64> = (0..n_bins).map(|k| k as f64 * bin_hz).collect();
    let mut target_db = profile.magnitude_db(&target_freqs_hz, sample_rate_hz)?;
    let max_boost_db = target_db.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut preamp_db = config
        .headroom_db
        .map_or(0.0, |headroom| headroom - max_boost_db);

    // SABOTAGE: a unit impulse, so no test can claim the EQ moved anything.
    if eq_ir_sabotage() {
        target_db.fill(0.0);
        preamp_db = 0.0;
    }

    let mag_lin: Vec<f64> = target_db
        .iter()
        .map(|db| 10.0_f64.powf((db + preamp_db) / 20.0))
        .collect();
    let spectrum: Vec<Complex> = if eq_ir_sabotage() {
        mag_lin
            .iter()
            .map(|&magnitude| Complex::new(magnitude, 0.0))
            .collect()
    } else {
        minimum_phase_spectrum(&mag_lin, &plan)
    };
    let mut scratch = vec![Complex::ZERO; config.n_fft];
    let mut full = vec![0.0_f64; config.n_fft];
    plan.irfft(&spectrum, &mut scratch, &mut full);
    let mut ir = full[..config.n_taps].to_vec();
    half_kaiser_tail_apply(&mut ir, config.n_tail, config.kaiser_beta);

    // The stored target is what the IR is meant to deliver, preamp included.
    for value in &mut target_db {
        *value += preamp_db;
    }
    Ok(EqIr {
        ir,
        sample_rate_hz,
        max_boost_db,
        preamp_db,
        target_freqs_hz,
        target_db,
    })
}

/// Magnitude in dB of a FIR at arbitrary frequencies, by direct DFT.
///
/// This is the measurement the preview must equal: the response of the IR that
/// is actually convolved, evaluated on any frequency grid (the GUI uses the same
/// log grid as the measurement plot). `-600 dB` floor, matching
/// [`ParametricEq::magnitude_db`].
pub fn ir_response_db(ir: &[f64], sample_rate_hz: f64, freqs_hz: &[f64]) -> Vec<f64> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 || ir.is_empty() {
        return vec![f64::NEG_INFINITY; freqs_hz.len()];
    }
    freqs_hz
        .iter()
        .map(|&freq_hz| {
            let w = 2.0 * std::f64::consts::PI * freq_hz / sample_rate_hz;
            // `e^{-jwn}` by recurrence: one complex multiply per tap instead of
            // two trig calls. Over `n_taps` the accumulated argument error is
            // ~1e-12 rad, far below the dB tolerance this is read at.
            let step = Complex::from_polar(1.0, -w);
            let mut z = Complex::new(1.0, 0.0);
            let mut acc = Complex::ZERO;
            for &tap in ir {
                acc = acc.add(z.scale(tap));
                z = z.mul(step);
            }
            20.0 * acc.norm().max(1e-30).log10()
        })
        .collect()
}

/// Exact linear convolution of two FIRs by FFT (no circular wrap).
pub fn convolve_linear(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let out_len = a.len() + b.len() - 1;
    let n = out_len.next_power_of_two().max(2);
    let plan = FftPlan::new(n);
    let mut padded = vec![0.0_f64; n];
    let mut scratch = vec![Complex::ZERO; n];
    let mut sa = vec![Complex::ZERO; n / 2 + 1];
    let mut sb = vec![Complex::ZERO; n / 2 + 1];
    padded[..a.len()].copy_from_slice(a);
    plan.rfft(&padded, &mut scratch, &mut sa);
    padded.fill(0.0);
    padded[..b.len()].copy_from_slice(b);
    plan.rfft(&padded, &mut scratch, &mut sb);
    for (x, y) in sa.iter_mut().zip(&sb) {
        *x = x.mul(*y);
    }
    let mut out = vec![0.0_f64; n];
    plan.irfft(&sa, &mut scratch, &mut out);
    out.truncate(out_len);
    out
}

/// Streaming zero-latency partitioned convolution of one mono FIR against a
/// stereo pair.
///
/// `HptfStage`'s contract is in-place, same-length output with no added
/// latency, so the first `block` taps are convolved directly in the time domain
/// and the remaining partitions use a frequency-domain delay line. The result is
/// the exact linear convolution (HyprEQ's overlap-add result), computed
/// block-schedule-invariantly: feeding the same signal in different chunk sizes
/// produces bit-identical samples because the internal partition boundary is
/// derived from the sample index, not from the call length.
#[derive(Clone, Debug)]
pub struct EqConvolver {
    block: usize,
    mask: usize,
    n_bins: usize,
    /// Partition 0, time domain (`block` taps, zero padded).
    h0: Vec<f64>,
    /// Combined partition spectra `G_q = H_q + (-1)^k H_{q-1}` for `q = 1..=P`
    /// (`H_0` and `H_P` are zero; partition 0 is handled by `h0`).
    g_specs: Vec<Vec<Complex>>,
    fdl_cap: usize,
    fdl_l: Vec<Vec<Complex>>,
    fdl_r: Vec<Vec<Complex>>,
    fdl_head: usize,
    fdl_len: usize,
    hist_l: Vec<f64>,
    hist_r: Vec<f64>,
    hist_pos: usize,
    block_l: Vec<f64>,
    block_r: Vec<f64>,
    block_pos: usize,
    tail_l: Vec<f64>,
    tail_r: Vec<f64>,
    acc_l: Vec<Complex>,
    acc_r: Vec<Complex>,
    full_l: Vec<f64>,
    full_r: Vec<f64>,
    scratch: Vec<Complex>,
    plan: FftPlan,
    inert: bool,
}

impl EqConvolver {
    /// Build a convolver for `ir`. `block` must be a power of two; it is raised
    /// to at least 8 samples.
    #[must_use]
    pub fn new(ir: &[f64], block: usize) -> Self {
        let block = block.max(8).next_power_of_two();
        let n_fft = 2 * block;
        let n_bins = n_fft / 2 + 1;
        let plan = FftPlan::new(n_fft);
        let inert = ir.is_empty();
        let n_parts = ir.len().div_ceil(block).max(1);
        let h0_len = ir.len().min(block);
        let mut h0 = vec![0.0_f64; block];
        h0[..h0_len].copy_from_slice(&ir[..h0_len]);

        // Partition spectra H_q for q = 1..=P-1 (H_0 is `h0`, H_P is zero).
        let mut padded = vec![0.0_f64; n_fft];
        let mut scratch = vec![Complex::ZERO; n_fft];
        let mut h_specs: Vec<Vec<Complex>> = Vec::with_capacity(n_parts.saturating_sub(1));
        for q in 1..n_parts {
            padded.fill(0.0);
            let start = q * block;
            let end = (start + block).min(ir.len());
            padded[..end - start].copy_from_slice(&ir[start..end]);
            let mut spec = vec![Complex::ZERO; n_bins];
            plan.rfft(&padded, &mut scratch, &mut spec);
            h_specs.push(spec);
        }

        // G_q = H_q + (-1)^k H_{q-1}, H_0 = H_P = 0.
        let mut g_specs = Vec::with_capacity(n_parts);
        for q in 1..=n_parts {
            let mut g = vec![Complex::ZERO; n_bins];
            for (k, slot) in g.iter_mut().enumerate() {
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                let hq = if q < n_parts {
                    h_specs[q - 1][k]
                } else {
                    Complex::ZERO
                };
                let hm = if q >= 2 {
                    h_specs[q - 2][k]
                } else {
                    Complex::ZERO
                };
                *slot = hq.add(hm.scale(sign));
            }
            g_specs.push(g);
        }

        let fdl_cap = if n_parts > 1 { n_parts } else { 0 };
        let fdl = vec![vec![Complex::ZERO; n_bins]; fdl_cap];
        Self {
            block,
            mask: block - 1,
            n_bins,
            h0,
            g_specs,
            fdl_cap,
            fdl_l: fdl.clone(),
            fdl_r: fdl,
            fdl_head: 0,
            fdl_len: 0,
            hist_l: vec![0.0; block],
            hist_r: vec![0.0; block],
            hist_pos: 0,
            block_l: vec![0.0; block],
            block_r: vec![0.0; block],
            block_pos: 0,
            tail_l: vec![0.0; block],
            tail_r: vec![0.0; block],
            acc_l: vec![Complex::ZERO; n_bins],
            acc_r: vec![Complex::ZERO; n_bins],
            full_l: vec![0.0; n_fft],
            full_r: vec![0.0; n_fft],
            scratch,
            plan,
            inert,
        }
    }

    /// `true` when the filter is empty and [`Self::process`] is a bypass.
    #[must_use]
    pub fn is_inert(&self) -> bool {
        self.inert
    }

    /// Zero the input history and the partition delay line.
    pub fn reset(&mut self) {
        self.hist_l.fill(0.0);
        self.hist_r.fill(0.0);
        self.hist_pos = 0;
        self.block_l.fill(0.0);
        self.block_r.fill(0.0);
        self.block_pos = 0;
        self.tail_l.fill(0.0);
        self.tail_r.fill(0.0);
        for spec in &mut self.fdl_l {
            spec.fill(Complex::ZERO);
        }
        for spec in &mut self.fdl_r {
            spec.fill(Complex::ZERO);
        }
        self.fdl_head = 0;
        self.fdl_len = 0;
    }

    /// Accumulate the partition contributions for the block that starts now.
    fn prepare_tail(&mut self) {
        self.tail_l.fill(0.0);
        self.tail_r.fill(0.0);
        if self.fdl_len == 0 {
            return;
        }
        self.acc_l.fill(Complex::ZERO);
        self.acc_r.fill(Complex::ZERO);
        let cap = self.fdl_cap;
        for q in 1..=self.fdl_len.min(self.g_specs.len()) {
            let index = (self.fdl_head + cap - q) % cap;
            let g = &self.g_specs[q - 1];
            let xl = &self.fdl_l[index];
            let xr = &self.fdl_r[index];
            for k in 0..self.n_bins {
                self.acc_l[k] = self.acc_l[k].add(xl[k].mul(g[k]));
                self.acc_r[k] = self.acc_r[k].add(xr[k].mul(g[k]));
            }
        }
        self.plan
            .irfft(&self.acc_l, &mut self.scratch, &mut self.full_l);
        self.plan
            .irfft(&self.acc_r, &mut self.scratch, &mut self.full_r);
        // The first half of the combined spectrum is the partition tail that
        // lands at the start of this block.
        self.tail_l.copy_from_slice(&self.full_l[..self.block]);
        self.tail_r.copy_from_slice(&self.full_r[..self.block]);
    }

    /// Push the completed input block into the frequency-domain delay line.
    fn finish_block(&mut self) {
        if self.fdl_cap == 0 {
            return;
        }
        // A `block`-long input must be zero-padded to `2 * block` before the
        // real FFT, or the transform is a circular convolution of the wrong
        // length. `full_l`/`full_r` are free here: `prepare_tail` copied the
        // block's tail out of them before the first sample was written.
        self.full_l.fill(0.0);
        self.full_l[..self.block].copy_from_slice(&self.block_l);
        self.full_r.fill(0.0);
        self.full_r[..self.block].copy_from_slice(&self.block_r);
        self.plan.rfft(
            &self.full_l,
            &mut self.scratch,
            &mut self.fdl_l[self.fdl_head],
        );
        self.plan.rfft(
            &self.full_r,
            &mut self.scratch,
            &mut self.fdl_r[self.fdl_head],
        );
        self.fdl_head = (self.fdl_head + 1) % self.fdl_cap;
        if self.fdl_len < self.fdl_cap {
            self.fdl_len += 1;
        }
    }

    /// Convolve `l` and `r` in place. Zero latency: the first output sample uses
    /// only the first FIR tap and the current input sample. `l` and `r` must be
    /// the same length; the shorter one bounds the work.
    pub fn process(&mut self, l: &mut [f64], r: &mut [f64]) {
        if self.inert || eq_ir_sabotage() {
            return;
        }
        let frames = l.len().min(r.len());
        for i in 0..frames {
            if self.block_pos == 0 {
                self.prepare_tail();
            }
            let xl = l[i];
            let xr = r[i];
            self.block_l[self.block_pos] = xl;
            self.block_r[self.block_pos] = xr;
            self.hist_l[self.hist_pos] = xl;
            self.hist_r[self.hist_pos] = xr;
            let mut yl = 0.0_f64;
            let mut yr = 0.0_f64;
            for (tap_index, &tap) in self.h0.iter().enumerate() {
                let index = (self.hist_pos + self.block - tap_index) & self.mask;
                yl += tap * self.hist_l[index];
                yr += tap * self.hist_r[index];
            }
            l[i] = yl + self.tail_l[self.block_pos];
            r[i] = yr + self.tail_r[self.block_pos];
            self.hist_pos = (self.hist_pos + 1) & self.mask;
            self.block_pos += 1;
            if self.block_pos == self.block {
                self.finish_block();
                self.block_pos = 0;
            }
        }
    }
}

/// The full chain that the preview must describe: the profile IR convolved with
/// the optional Regime-2 bake IR (and, in future, any other residual filter).
#[derive(Clone, Debug, PartialEq)]
pub struct EqIrChain {
    pub profile: EqIr,
    pub bake_ir: Option<Vec<f64>>,
}

impl EqIrChain {
    #[must_use]
    pub fn new(profile: EqIr) -> Self {
        Self {
            profile,
            bake_ir: None,
        }
    }

    /// Attach the Regime-2 `correction_ir` (or any residual correction FIR).
    #[must_use]
    pub fn with_bake_ir(mut self, bake_ir: Vec<f64>) -> Self {
        self.bake_ir = (!bake_ir.is_empty()).then_some(bake_ir);
        self
    }

    /// The IR that is actually convolved: `profile.ir` when no bake is present,
    /// otherwise the exact linear convolution of the two filters.
    #[must_use]
    pub fn combined_ir(&self) -> Vec<f64> {
        match &self.bake_ir {
            Some(bake) => convolve_linear(&self.profile.ir, bake),
            None => self.profile.ir.clone(),
        }
    }

    /// Response of the combined IR, in dB, at `freqs_hz`.
    #[must_use]
    pub fn response_db(&self, freqs_hz: &[f64]) -> Vec<f64> {
        ir_response_db(&self.combined_ir(), self.profile.sample_rate_hz, freqs_hz)
    }

    /// Response of the editable profile alone (no bake), in dB.
    #[must_use]
    pub fn profile_response_db(&self, freqs_hz: &[f64]) -> Vec<f64> {
        ir_response_db(&self.profile.ir, self.profile.sample_rate_hz, freqs_hz)
    }

    /// A streaming convolver for the combined IR.
    #[must_use]
    pub fn convolver(&self) -> EqConvolver {
        EqConvolver::new(&self.combined_ir(), EQ_CONVOLVER_BLOCK)
    }

    /// Apply the combined IR to a stereo pair in place.
    pub fn apply(&self, l: &mut [f64], r: &mut [f64]) {
        self.convolver().process(l, r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_PROFILE: &str = "\
Preamp: -3.0 dB
Filter 1: ON LSC Fc 80 Hz Gain 4.0 dB Q 0.70
Filter 2: ON PK Fc 1200 Hz Gain -5.0 dB Q 1.40
Filter 3: ON HSC Fc 6000 Hz Gain 3.0 dB Q 0.70
";

    const FLAT_PROFILE: &str = "Preamp: 0.0 dB\n";

    fn test_config() -> EqIrConfig {
        EqIrConfig {
            n_fft: 16_384,
            n_taps: 8_192,
            n_tail: 1_024,
            headroom_db: None,
            kaiser_beta: 16.0,
        }
    }

    fn probe_freqs() -> Vec<f64> {
        (0..160)
            .map(|i| 20.0 * (16_000.0_f64 / 20.0).powf(i as f64 / 159.0))
            .collect()
    }

    fn peak_to_peak(db: &[f64]) -> f64 {
        let max = db.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min = db.iter().copied().fold(f64::INFINITY, f64::min);
        max - min
    }

    #[test]
    fn ir_magnitude_matches_the_profile_target() {
        let profile = ParametricEq::parse(TEST_PROFILE).expect("profile parses");
        let config = test_config();
        let eq_ir = build_eq_ir(&profile, 48_000.0, &config).expect("IR builds");
        let freqs = probe_freqs();
        let expected = profile.magnitude_db(&freqs, 48_000.0).expect("analytic");
        let measured = ir_response_db(&eq_ir.ir, 48_000.0, &freqs);
        let worst = expected
            .iter()
            .zip(&measured)
            .map(|(want, got)| (want - got).abs())
            .fold(0.0_f64, f64::max);
        // Stated tolerance for a 16 384-FFT / 8 192-tap minimum-phase fold over
        // 20 Hz–16 kHz. The profile itself spans far more than this, so a flat
        // IR could not pass the second assertion.
        assert!(
            worst < 0.05,
            "IR magnitude differs from the profile target by {worst:.4} dB"
        );
        assert!(
            peak_to_peak(&expected) > 6.0,
            "the probe band must exercise a real correction, got {:.2} dB span",
            peak_to_peak(&expected)
        );
    }

    #[test]
    fn ir_is_causal_and_front_loaded() {
        let profile = ParametricEq::parse(TEST_PROFILE).expect("profile parses");
        let eq_ir = build_eq_ir(&profile, 48_000.0, &test_config()).expect("IR builds");
        let head = eq_ir.ir.len() / 8;
        let front: f64 = eq_ir.ir[..head].iter().map(|x| x * x).sum();
        let total: f64 = eq_ir.ir.iter().map(|x| x * x).sum();
        let fraction = front / total;
        assert!(
            fraction > 0.90,
            "minimum-phase IR must be front-loaded, got {fraction:.4} of the energy in the first \
             {} taps",
            head
        );
    }

    #[test]
    fn convolver_applies_the_ir_with_zero_latency() {
        let profile = ParametricEq::parse(TEST_PROFILE).expect("profile parses");
        let eq_ir = build_eq_ir(&profile, 48_000.0, &test_config()).expect("IR builds");
        let mut impulse = vec![0.0_f64; eq_ir.ir.len() + 1];
        impulse[0] = 1.0;
        let mut right = impulse.clone();
        EqConvolver::new(&eq_ir.ir, EQ_CONVOLVER_BLOCK).process(&mut impulse, &mut right);
        let worst = impulse
            .iter()
            .zip(&eq_ir.ir)
            .map(|(got, want)| (got - want).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            worst < 1e-10,
            "impulse response differs from the applied IR by {worst:e}"
        );
        assert_eq!(
            impulse[0].to_bits(),
            eq_ir.ir[0].to_bits(),
            "the first output sample must be the first tap (zero latency)"
        );
        assert!(
            eq_ir.ir[0].abs() > 1e-6,
            "the test profile must move the impulse"
        );
        assert_eq!(
            impulse, right,
            "both channels must receive the same mono IR"
        );
    }

    #[test]
    fn convolver_is_chunk_schedule_invariant() {
        let profile = ParametricEq::parse(TEST_PROFILE).expect("profile parses");
        let eq_ir = build_eq_ir(&profile, 48_000.0, &test_config()).expect("IR builds");
        let signal_l: Vec<f64> = (0..2_000)
            .map(|i| ((i * 37) % 211) as f64 / 211.0 - 0.5)
            .collect();
        let signal_r: Vec<f64> = (0..2_000)
            .map(|i| ((i * 53 + 7) % 197) as f64 / 197.0 - 0.5)
            .collect();

        let mut whole_l = signal_l.clone();
        let mut whole_r = signal_r.clone();
        EqConvolver::new(&eq_ir.ir, EQ_CONVOLVER_BLOCK).process(&mut whole_l, &mut whole_r);

        let mut chunk_l = signal_l.clone();
        let mut chunk_r = signal_r.clone();
        let mut engine = EqConvolver::new(&eq_ir.ir, EQ_CONVOLVER_BLOCK);
        for start in (0..signal_l.len()).step_by(37) {
            let end = (start + 37).min(signal_l.len());
            engine.process(&mut chunk_l[start..end], &mut chunk_r[start..end]);
        }
        for index in 0..signal_l.len() {
            assert_eq!(
                whole_l[index].to_bits(),
                chunk_l[index].to_bits(),
                "left sample {index} depends on the call schedule"
            );
            assert_eq!(
                whole_r[index].to_bits(),
                chunk_r[index].to_bits(),
                "right sample {index} depends on the call schedule"
            );
        }
    }

    #[test]
    fn preview_equals_the_applied_ir_response() {
        let profile = ParametricEq::parse(TEST_PROFILE).expect("profile parses");
        let eq_ir = build_eq_ir(&profile, 48_000.0, &test_config()).expect("IR builds");
        let bake: Vec<f64> = (0..96)
            .map(|n| 0.9_f64.powi(n) * if n % 2 == 0 { 1.0 } else { -0.4 })
            .collect();
        let chain = EqIrChain::new(eq_ir).with_bake_ir(bake);
        let freqs = probe_freqs();
        let preview = chain.response_db(&freqs);

        let combined = chain.combined_ir();
        let mut impulse = vec![0.0_f64; combined.len() + 1];
        impulse[0] = 1.0;
        let mut right = impulse.clone();
        chain.convolver().process(&mut impulse, &mut right);
        let applied = ir_response_db(&impulse, 48_000.0, &freqs);
        let worst = preview
            .iter()
            .zip(&applied)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            worst < 1e-9,
            "preview differs from the applied IR response by {worst:e} dB"
        );
        assert_eq!(
            impulse, right,
            "the chain must apply the same IR to both ears"
        );
    }

    #[test]
    fn bake_combines_by_convolution() {
        let profile = ParametricEq::parse(TEST_PROFILE).expect("profile parses");
        let eq_ir = build_eq_ir(&profile, 48_000.0, &test_config()).expect("IR builds");
        let bake: Vec<f64> = (0..64).map(|n| 0.8_f64.powi(n) * 0.5).collect();
        let profile_db = ir_response_db(&eq_ir.ir, 48_000.0, &probe_freqs());
        let bake_db = ir_response_db(&bake, 48_000.0, &probe_freqs());
        let chain = EqIrChain::new(eq_ir).with_bake_ir(bake);
        let combined_db = chain.response_db(&probe_freqs());
        let worst = combined_db
            .iter()
            .zip(&profile_db)
            .zip(&bake_db)
            .map(|((combined, a), b)| (combined - (a + b)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            worst < 1e-9,
            "the combined response is not the product of its factors: {worst:e} dB"
        );
    }

    #[test]
    fn identity_profile_round_trips_bit_for_bit() {
        let profile = ParametricEq::parse(FLAT_PROFILE).expect("flat profile parses");
        let config = test_config();
        let eq_ir = build_eq_ir(&profile, 48_000.0, &config).expect("IR builds");
        let delta: Vec<f64> = eq_ir.ir.iter().copied().take(8).collect();
        let off_delta = eq_ir.ir[8..].iter().map(|x| x.abs()).fold(
            delta.iter().skip(1).map(|x| x.abs()).fold(0.0, f64::max),
            f64::max,
        );
        assert!(
            off_delta < 1e-12,
            "a flat profile must synthesize a unit impulse, off-delta {off_delta:e}"
        );
        assert!((eq_ir.ir[0] - 1.0).abs() < 1e-12, "unit gain at t=0");

        let signal: Vec<f64> = (0..512)
            .map(|i| ((i * 29 + 3) % 127) as f64 / 127.0 - 0.5)
            .collect();
        let mut left = signal.clone();
        let mut right = signal.clone();
        EqConvolver::new(&eq_ir.ir, EQ_CONVOLVER_BLOCK).process(&mut left, &mut right);
        for index in 0..signal.len() {
            assert!(
                (left[index] - signal[index]).abs() < 1e-12,
                "flat-profile round trip changed sample {index}"
            );
            assert_eq!(left[index].to_bits(), right[index].to_bits());
        }
    }

    #[test]
    fn identity_filter_has_no_preamp_penalty() {
        let profile = ParametricEq::parse(FLAT_PROFILE).expect("flat profile parses");
        let eq_ir = build_eq_ir(&profile, 48_000.0, &test_config()).expect("IR builds");
        assert_eq!(eq_ir.preamp_db, 0.0);
        assert_eq!(eq_ir.max_boost_db, 0.0);
    }

    #[test]
    fn out_of_band_filter_is_refused_before_synthesis() {
        let profile =
            ParametricEq::parse("Preamp: 0.0 dB\nFilter 1: ON PK Fc 30000 Hz Gain 1.0 dB Q 1.0\n")
                .expect("parse accepts the line");
        assert!(
            build_eq_ir(&profile, 48_000.0, &test_config()).is_err(),
            "a filter above Nyquist must be refused by the IR builder"
        );
    }

    #[test]
    fn headroom_policy_normalizes_the_largest_boost() {
        let profile = ParametricEq::parse(TEST_PROFILE).expect("profile parses");
        let config = EqIrConfig {
            headroom_db: Some(-1.0),
            ..test_config()
        };
        let eq_ir = build_eq_ir(&profile, 48_000.0, &config).expect("IR builds");
        assert!(
            (eq_ir.preamp_db - (-1.0 - eq_ir.max_boost_db)).abs() < 1e-12,
            "preamp must be headroom minus max boost"
        );
        let freqs = probe_freqs();
        let applied = ir_response_db(&eq_ir.ir, 48_000.0, &freqs);
        let peak = applied.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (peak - (-1.0)).abs() < 0.05,
            "the largest boost must land at the headroom, got {peak:.3} dB"
        );
    }
}
