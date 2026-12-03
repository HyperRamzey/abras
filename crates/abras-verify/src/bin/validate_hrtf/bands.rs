//! Octave-band magnitude analysis shared by the measured-HRTF comparison and
//! the analytic self-test.
//!
//! Measured HRIRs are band-limited by integrating the one-sided FFT power over
//! the octave (`fc/√2 … fc·√2`). BEM HRTFs are evaluated at a small number of
//! log-spaced frequencies inside the same band and averaged in power. Both
//! therefore report a band power level in dB with the same definition; the only
//! difference is the sampling of the frequency axis, reported as `subfreqs`.
//!
//! No IEC 61260 filter is applied here: this is an HRTF magnitude comparison,
//! not the room ISO 3382 path (`validate_room` uses the shared filterbank for
//! that).

use abras_core::fft::{Complex, FftPlan};

/// ISO 266 octave centres that the HRTF comparison can report. The measured
/// SOFA responses are 256 taps at 44.1 kHz, so bands below 125 Hz have very
/// few FFT bins; the harness still reports them and prints the bin count.
pub const OCTAVE_CENTERS_HZ: [f64; 10] = [
    31.5, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0,
];

/// Analysis FFT size for 256-tap 44.1 kHz HRIRs: 4096 gives 10.8 Hz bins,
/// enough to integrate the 125 Hz octave with ~8 bins.
pub const ANALYSIS_FFT: usize = 4096;

pub fn band_edges(fc: f64) -> (f64, f64) {
    (fc / std::f64::consts::SQRT_2, fc * std::f64::consts::SQRT_2)
}

/// `n` frequencies log-spaced inside the octave, centred on `fc`.
pub fn band_subfreqs(fc: f64, n: usize) -> Vec<f64> {
    let n = n.max(1);
    (0..n)
        .map(|k| fc * 2.0_f64.powf((k as f64 + 0.5) / n as f64 - 0.5))
        .collect()
}

pub struct BandLevel {
    pub level_db: Option<f64>,
    /// FFT bins that fell inside the band (measured path) or `n` subfrequencies
    /// (BEM path).
    pub support: usize,
}

fn power_to_db(power: f64) -> f64 {
    10.0 * power.max(1e-300).log10()
}

/// Octave-band power level of a measured impulse response.
///
/// `ir` is zero-padded to `plan.len()`. The returned dB level is
/// `10 log10(mean |H(f)|²)` over the bins in the band; the absolute level is
/// arbitrary until the caller removes a calibration offset.
pub fn ir_band_level(ir: &[f64], fs: f64, fc: f64, plan: &FftPlan) -> BandLevel {
    let n = plan.len();
    let mut input = vec![0.0_f64; n];
    let m = ir.len().min(n);
    input[..m].copy_from_slice(&ir[..m]);
    let mut scratch = vec![Complex::ZERO; n];
    let mut out = vec![Complex::ZERO; n / 2 + 1];
    plan.rfft(&input, &mut scratch, &mut out);
    let (lo, hi) = band_edges(fc);
    let bin_hz = fs / n as f64;
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for (k, bin) in out.iter().enumerate() {
        let f = k as f64 * bin_hz;
        if f >= lo && f < hi {
            sum += bin.norm_sq();
            count += 1;
        }
    }
    BandLevel {
        level_db: (count > 0).then(|| power_to_db(sum / count as f64)),
        support: count,
    }
}

/// Absolute-deviation summary, the measured quantity reported per band.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub n: usize,
    pub mean_db: f64,
    pub rms_db: f64,
    pub median_abs_db: f64,
    pub p95_abs_db: f64,
    pub max_abs_db: f64,
}

impl Stats {
    pub fn from_deltas(deltas: &[f64]) -> Self {
        let n = deltas.len();
        if n == 0 {
            return Self::default();
        }
        let mean = deltas.iter().sum::<f64>() / n as f64;
        let rms = (deltas.iter().map(|d| d * d).sum::<f64>() / n as f64).sqrt();
        let mut abs: Vec<f64> = deltas.iter().map(|d| d.abs()).collect();
        abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = abs[n / 2];
        let p95 = abs[((0.95 * (n - 1) as f64).round() as usize).min(n - 1)];
        Self {
            n,
            mean_db: mean,
            rms_db: rms,
            median_abs_db: median,
            p95_abs_db: p95,
            max_abs_db: *abs.last().unwrap(),
        }
    }

    /// Remove the mean (a constant per-ear calibration offset) and summarize
    /// the residual spectral-shape deviation.
    pub fn after_offset(deltas: &[f64]) -> (f64, Self) {
        let mean = if deltas.is_empty() {
            0.0
        } else {
            deltas.iter().sum::<f64>() / deltas.len() as f64
        };
        let residual: Vec<f64> = deltas.iter().map(|d| d - mean).collect();
        (mean, Self::from_deltas(&residual))
    }
}
