//! Noise-compensated reverberation-time analysis after Lundeby et al. (1995).
//!
//! This module implements the iterative cross-point method of
//!
//! > A. Lundeby, T. E. Vigran, H. Bietz, and M. Vorländer, "Uncertainties of
//! > Measurements in Room Acoustics," Acustica **81**(4), 344–355 (1995),
//!
//! combined with Chu's prior subtraction of the average noise power
//!
//! > W. T. Chu, "Comparison of reverberation measurements using Schroeder's
//! > impulse method and decay-curve averaging method," J. Acoust. Soc. Am.
//! > **63**(5), 1444–1450 (1978),
//!
//! and the truncation correction for the Schroeder integral
//!
//! ```text
//! E(t) = ∫_t^{t_i} (h²(τ) − N) dτ + C,   C = p_i² · T_late / (6 ln 10) · f_s,
//! ```
//!
//! where `t_i` is the intersection of the late-decay regression line with the
//! estimated noise floor and `p_i² = N` is the noise power at that
//! intersection. The control flow and constants follow the two published
//! reference implementations by the paper's authors' institute and by the
//! pyrato project:
//!
//! * ITA-Toolbox `ita_roomacoustics_reverberation_time_lundeby`
//!   (M. Guski, RWTH Aachen, 2011),
//! * pyrato `intersection_time_lundeby` / `energy_decay_curve_chu_lundeby`
//!   (pyfar/pyrato).
//!
//! Constants (both references agree): 5 time intervals per 10 dB of decay
//! (paper: 3–10), regression end 10 dB above the noise floor (paper: 5–10),
//! 20 dB regression dynamic range (paper: 10–20), convergence at 0.01 s,
//! at most 30 iterations. The smoothing window is 30 ms broadband, or
//! `(800 / f + 10) ms` for an octave-band centre frequency `f`.
//!
//! # Scope
//!
//! This module does **not** filter. Feed it broadband impulse responses or
//! band signals produced by a class-1 IEC 61260 filter bank (for example the
//! octave bank in the `iso3382` verifier); the band centre only selects the
//! Lundeby smoothing window through [`LundebyConfig::for_band_center`].
//!
//! The analysis is deterministic and uses only strict IEEE-754 `f64`
//! operations (no FMA, no reassociation); the Schroeder integral uses
//! Neumaier-compensated summation, so the result does not depend on the order
//! in which a vectorising optimiser might otherwise reassociate it.

use std::f64::consts::LN_10;

/// Energy floor for the dB conversion (well above the smallest normal `f64`,
/// so that a digital-silence block is 30 dB below a `MIN_POSITIVE` floor and
/// cannot be mistaken for signal by the `noise + 30 dB` search).
const DB_FLOOR: f64 = 1e-300;

/// The ITA/pyrato step "index 10 dB below the crossing point" is a fixed
/// 10 dB in both reference implementations, independent of the regression's
/// `db_above_noise` end point.
const CORRESPONDING_DECAY_DB: f64 = 10.0;

/// Tuning of the Lundeby iteration.
///
/// [`LundebyConfig::BROADBAND`] is the published broadband configuration;
/// [`LundebyConfig::for_band_center`] applies the band-dependent smoothing
/// window from the ITA/pyrato implementations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LundebyConfig {
    /// Smoothing block length in seconds. 30 ms broadband; `(800 / f + 10) ms`
    /// per octave band.
    pub window_s: f64,
    /// Mean time intervals per 10 dB of decay used to pick the block length
    /// after the preliminary fit (paper: 3–10, references: 5).
    pub intervals_per_10db: f64,
    /// The late-decay regression ends this many dB above the noise floor
    /// (paper: 5–10 dB, references: 10 dB).
    pub db_above_noise: f64,
    /// The late-decay regression starts this many dB above its end, i.e. the
    /// regression spans this dynamic range (paper: 10–20 dB, references: 20).
    pub regression_dyn_range_db: f64,
    /// Cross-point convergence tolerance in seconds (references: 0.01 s).
    pub tolerance_s: f64,
    /// Iteration cap (references: 30; the paper states 5 are sufficient).
    pub max_iterations: usize,
    /// Start of the initial tail-noise window as a fraction of the record;
    /// the estimate averages from here to the end (0.9 = the last 10 %, the
    /// pyrato `_estimate_noise_energy` default interval `[0.9, 1.0]`).
    pub tail_fraction: f64,
    /// Subtract the estimated noise power from every energy sample before the
    /// Schroeder integral (Chu). When `false`, the integral runs over the raw
    /// energy and only the truncation correction is applied (Lundeby without
    /// Chu). `true` is the combined method required for an unbiased T30.
    pub apply_noise_subtraction: bool,
}

impl LundebyConfig {
    /// Broadband defaults: 30 ms blocks, 5 intervals/10 dB, 10 dB above
    /// noise, 20 dB regression range, 0.01 s tolerance, 30 iterations.
    pub const BROADBAND: Self = Self {
        window_s: 0.030,
        intervals_per_10db: 5.0,
        db_above_noise: 10.0,
        regression_dyn_range_db: 20.0,
        tolerance_s: 0.01,
        max_iterations: 30,
        tail_fraction: 0.9,
        apply_noise_subtraction: true,
    };

    /// Octave-band configuration for centre frequency `center_hz`, using the
    /// ITA window `(800 / f + 10) ms`.
    #[must_use]
    pub fn for_band_center(center_hz: f64) -> Self {
        let mut cfg = Self::BROADBAND;
        cfg.window_s = (800.0 / center_hz + 10.0) / 1000.0;
        cfg
    }

    fn validate(&self) -> Result<(), LundebyError> {
        let finite_positive = |v: f64| v.is_finite() && v > 0.0;
        if !finite_positive(self.window_s)
            || !finite_positive(self.intervals_per_10db)
            || !finite_positive(self.db_above_noise)
            || !finite_positive(self.regression_dyn_range_db)
            || !finite_positive(self.tolerance_s)
            || self.max_iterations == 0
            || !(0.0..1.0).contains(&self.tail_fraction)
        {
            return Err(LundebyError::InvalidConfig);
        }
        Ok(())
    }
}

impl Default for LundebyConfig {
    fn default() -> Self {
        Self::BROADBAND
    }
}

/// Why a decay analysis could not produce a result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LundebyError {
    /// A configuration field is zero, negative, non-finite, or out of range.
    InvalidConfig,
    /// The record is too short for the requested smoothing window.
    TooShort,
    /// The impulse response has no non-zero sample.
    NoSignal,
    /// No decay of at least 5 dB above the noise floor was found (low SNR).
    LowSnr,
    /// The regression slope was zero, positive, or non-finite.
    DegenerateSlope,
    /// The decay line does not intersect the noise floor inside the record.
    NoIntersection,
    /// The corrected Schroeder integral is not positive at its first sample.
    NonPositiveEdc,
    /// The energy record contains a negative or non-finite sample.
    InvalidEnergy,
}

impl std::fmt::Display for LundebyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig => f.write_str("invalid Lundeby configuration"),
            Self::TooShort => f.write_str("record too short for the smoothing window"),
            Self::NoSignal => f.write_str("impulse response is all zero"),
            Self::LowSnr => f.write_str("no decay of at least 5 dB above the noise floor"),
            Self::DegenerateSlope => f.write_str("decay regression slope is not negative"),
            Self::NoIntersection => f.write_str("decay line does not intersect the noise floor"),
            Self::NonPositiveEdc => f.write_str("corrected Schroeder integral is not positive"),
            Self::InvalidEnergy => {
                f.write_str("energy record contains a negative or non-finite sample")
            }
        }
    }
}

impl std::error::Error for LundebyError {}

/// Result of a Lundeby analysis.
///
/// Times are relative to the leading edge of the analysed record: for
/// [`analyze_ir`] that is the first sample within 20 dB of the peak (the ITA
/// `'20dB'` time shift), whose offset is reported in [`Self::lead_shift_s`];
/// for [`analyze_energy`] the record origin is time zero.
#[derive(Debug, Clone)]
pub struct LundebyResult {
    /// Sampling rate of the analysed record in Hz.
    pub sample_rate_hz: f64,
    /// Smoothing block length used by the final iteration, in seconds.
    pub window_s: f64,
    /// Time shift applied to the impulse response before analysis, in
    /// seconds (zero for [`analyze_energy`]).
    pub lead_shift_s: f64,
    /// Intersection time of the late-decay line with the noise floor, in
    /// seconds relative to the leading edge.
    pub intersection_s: f64,
    /// Late reverberation time `T_late = -60 / slope` from the final
    /// regression, in seconds.
    pub late_rt60_s: f64,
    /// Estimated additive noise power (mean squared pressure per sample).
    pub noise_power: f64,
    /// Number of cross-point iterations performed (1 when the preliminary
    /// estimate already converged).
    pub iterations: usize,
    /// Start of the final late-decay regression window, in seconds.
    pub regression_start_s: f64,
    /// End of the final late-decay regression window, in seconds.
    pub regression_end_s: f64,
    /// Sample spacing of [`Self::edc_db`] in seconds.
    pub edc_dt_s: f64,
    /// Corrected, normalized energy decay curve in dB, from the leading edge
    /// to the intersection sample (inclusive).
    pub edc_db: Vec<f64>,
    /// Early decay time over 0 to −10 dB (ISO 3382-1), in seconds.
    pub edt_s: Option<f64>,
    /// T20 over −5 to −25 dB (ISO 3382-1), in seconds.
    pub t20_s: Option<f64>,
    /// T30 over −5 to −35 dB (ISO 3382-1), in seconds.
    pub t30_s: Option<f64>,
}

/// Analyse a room impulse response (sound pressure samples).
///
/// The response is shifted to its 20 dB leading edge before the energy is
/// formed, matching the ITA-Toolbox reference; the removed offset is reported
/// as [`LundebyResult::lead_shift_s`].
pub fn analyze_ir(
    ir: &[f64],
    sample_rate_hz: f64,
    cfg: LundebyConfig,
) -> Result<LundebyResult, LundebyError> {
    cfg.validate()?;
    if sample_rate_hz <= 0.0 || !sample_rate_hz.is_finite() {
        return Err(LundebyError::InvalidConfig);
    }
    let peak_idx = ir
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .map(|(i, _)| i)
        .ok_or(LundebyError::NoSignal)?;
    let peak = ir[peak_idx].abs();
    if peak <= 0.0 || !peak.is_finite() {
        return Err(LundebyError::NoSignal);
    }
    let threshold = peak * 0.1;
    let start = ir[..=peak_idx]
        .iter()
        .position(|x| x.abs() >= threshold)
        .unwrap_or(peak_idx);
    let energy: Vec<f64> = ir[start..].iter().map(|x| x * x).collect();
    analyze_energy_shifted(&energy, sample_rate_hz, cfg, start as f64 / sample_rate_hz)
}

/// Analyse an energy record (squared pressure per sample).
///
/// Use this entry point when the caller already holds band energies (for
/// example a ray-tracing histogram or the output of a filter bank's power
/// envelope). No time shift is applied.
pub fn analyze_energy(
    energy: &[f64],
    sample_rate_hz: f64,
    cfg: LundebyConfig,
) -> Result<LundebyResult, LundebyError> {
    cfg.validate()?;
    if sample_rate_hz <= 0.0 || !sample_rate_hz.is_finite() {
        return Err(LundebyError::InvalidConfig);
    }
    analyze_energy_shifted(energy, sample_rate_hz, cfg, 0.0)
}

/// Analyse one octave-band impulse response using the band smoothing window.
pub fn analyze_band_ir(
    ir: &[f64],
    sample_rate_hz: f64,
    center_hz: f64,
) -> Result<LundebyResult, LundebyError> {
    if center_hz <= 0.0 || !center_hz.is_finite() {
        return Err(LundebyError::InvalidConfig);
    }
    analyze_ir(
        ir,
        sample_rate_hz,
        LundebyConfig::for_band_center(center_hz),
    )
}

/// Fit a decay time to an already-normalized level curve in dB.
///
/// The fit runs from the first sample at or below `upper_db` to the first
/// sample at or below `lower_db`, searching forward from the decay maximum, and
/// returns `-60 / slope`. This is the ISO 3382 regression used for EDT/T20/T30;
/// it is exposed so callers with their own EDC (for example a ray-tracing
/// envelope, whose pre-arrival bins are digital silence) share the same
/// estimator.
#[must_use]
pub fn decay_time_between_levels(
    level_db: &[f64],
    dt_s: f64,
    upper_db: f64,
    lower_db: f64,
) -> Option<f64> {
    if dt_s <= 0.0 || !dt_s.is_finite() || lower_db >= upper_db {
        return None;
    }
    let peak_idx = level_db
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let upper_idx = peak_idx + level_db[peak_idx..].iter().position(|&v| v <= upper_db)?;
    let lower_idx = upper_idx + level_db[upper_idx..].iter().position(|&v| v <= lower_db)?;
    if lower_idx <= upper_idx + 1 {
        return None;
    }
    let times: Vec<f64> = (0..level_db.len()).map(|i| i as f64 * dt_s).collect();
    let line = fit_line(level_db, &times, upper_idx, lower_idx + 1)?;
    if line.slope < 0.0 && line.slope.is_finite() {
        Some(-60.0 / line.slope)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy)]
struct Line {
    /// Level at `t = 0`.
    intercept: f64,
    slope: f64,
}

fn db(value: f64) -> f64 {
    10.0 * value.max(DB_FLOOR).log10()
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

/// Least-squares fit of `db[i]` against `t[i]` over the half-open index range
/// `start..stop`, with the level expressed at absolute time zero.
fn fit_line(level_db: &[f64], t: &[f64], start: usize, stop: usize) -> Option<Line> {
    if stop <= start + 1 || stop > level_db.len() || stop > t.len() {
        return None;
    }
    let t0 = t[start];
    let mean_x = mean(&t[start..stop].iter().map(|&v| v - t0).collect::<Vec<_>>());
    let mean_y = mean(&level_db[start..stop]);
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for i in start..stop {
        let dx = (t[i] - t0) - mean_x;
        let dy = level_db[i] - mean_y;
        sxx += dx * dx;
        sxy += dx * dy;
    }
    if sxx <= 0.0 || !sxx.is_finite() {
        return None;
    }
    let slope = sxy / sxx;
    let intercept = mean_y - slope * (t0 + mean_x);
    Some(Line { intercept, slope })
}

/// Start of the Lundeby late-decay regression: the first block from the peak
/// onward whose level has decayed to `db_above_noise + regression_dyn_range_db`
/// above the noise floor (i.e. the top of the configured regression dynamic
/// range).
///
/// When the record never falls that far — the SNR is below the configured
/// dynamic range, e.g. a response truncated while still well above the noise —
/// the regression starts at the peak. Falling back to index 0 instead would
/// fit the attack (or the pre-onset silence) along with the decay and bias the
/// slope.
fn regression_start(levels: &[f64], idx_max: usize, floor: f64, cfg: &LundebyConfig) -> usize {
    (idx_max..levels.len())
        .find(|&i| levels[i] < floor + cfg.db_above_noise + cfg.regression_dyn_range_db)
        .unwrap_or(idx_max)
}

struct Smoothed {
    mean: Vec<f64>,
    block: usize,
}

fn smooth(energy: &[f64], block: usize) -> Smoothed {
    let n_blocks = energy.len() / block;
    let mut mean = Vec::with_capacity(n_blocks);
    for i in 0..n_blocks {
        let slice = &energy[i * block..(i + 1) * block];
        mean.push(slice.iter().sum::<f64>() / block as f64);
    }
    Smoothed { mean, block }
}

impl Smoothed {
    fn dt(&self, fs: f64) -> f64 {
        self.block as f64 / fs
    }

    fn time(&self, i: usize, fs: f64) -> f64 {
        i as f64 * self.block as f64 / fs
    }
}

fn tail_mean(values: &[f64], tail_fraction: f64) -> f64 {
    let len = values.len();
    if len == 0 {
        return DB_FLOOR;
    }
    // `tail_fraction` is the start of the noise-only tail (0.9 = the last
    // 10 %), matching pyrato's `_estimate_noise_energy` interval `[0.9, 1.0]`
    // and the iterative estimator, which treats the same field as its start
    // index.
    let start = ((len as f64 * tail_fraction).round() as usize).min(len - 1);
    mean(&values[start..]).max(DB_FLOOR)
}

/// Test-only sabotage predicate: `ABRAS_SABOTAGE_DECAY_NAN_GUARD=1|true`
/// skips the finite/non-negative energy validation, restoring the old
/// all-non-positive check so `non_finite_or_negative_energy_is_rejected` goes
/// red. Any other value leaves the guard active.
fn decay_energy_guard_sabotage() -> bool {
    #[cfg(test)]
    {
        matches!(
            std::env::var("ABRAS_SABOTAGE_DECAY_NAN_GUARD")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    }
    #[cfg(not(test))]
    {
        false
    }
}

fn analyze_energy_shifted(
    energy: &[f64],
    fs: f64,
    cfg: LundebyConfig,
    lead_shift_s: f64,
) -> Result<LundebyResult, LundebyError> {
    if energy.is_empty() {
        return Err(LundebyError::NoSignal);
    }
    if !decay_energy_guard_sabotage() && energy.iter().any(|&e| !e.is_finite() || e < 0.0) {
        return Err(LundebyError::InvalidEnergy);
    }
    if energy.iter().all(|&e| e <= 0.0 || e.is_nan()) {
        return Err(LundebyError::NoSignal);
    }
    let block = ((cfg.window_s * fs).round() as usize).max(1);
    if energy.len() / block < 4 {
        return Err(LundebyError::TooShort);
    }

    // (1) smooth with the nominal window and (2) estimate the noise power from
    // the tail; (3) preliminary regression ending 10 dB above that floor.
    let first = smooth(energy, block);
    // Initial floor from the raw record tail, as in the pyrato reference.
    let mut noise = tail_mean(energy, cfg.tail_fraction);
    let idx_max = argmax(&first.mean);
    let prelim_stop = (idx_max + 1..first.mean.len().saturating_sub(1))
        .rev()
        .find(|&i| db(first.mean[i]) > db(noise) + cfg.db_above_noise)
        .ok_or(LundebyError::LowSnr)?;
    let dyn_range = db(first.mean[prelim_stop]) - db(first.mean[idx_max]);
    if prelim_stop == idx_max || dyn_range > -5.0 {
        return Err(LundebyError::LowSnr);
    }
    let prelim = fit_line(
        &first.mean.iter().map(|&v| db(v)).collect::<Vec<_>>(),
        &(0..first.mean.len())
            .map(|i| first.time(i, fs))
            .collect::<Vec<_>>(),
        idx_max,
        prelim_stop,
    )
    .ok_or(LundebyError::LowSnr)?;
    if prelim.slope >= 0.0 || !prelim.slope.is_finite() {
        return Err(LundebyError::DegenerateSlope);
    }
    let mut crossing = (db(noise) - prelim.intercept) / prelim.slope;
    if !crossing.is_finite() {
        return Err(LundebyError::NoIntersection);
    }

    // (5) block length that gives `intervals_per_10db` blocks per 10 dB over
    // the preliminary decay range, then re-smooth at that length.
    let blocks_in_decay = dyn_range / -10.0 * cfg.intervals_per_10db;
    if blocks_in_decay <= 0.0 || !blocks_in_decay.is_finite() {
        return Err(LundebyError::LowSnr);
    }
    let new_block = (((first.time(prelim_stop, fs) - first.time(idx_max, fs)) / blocks_in_decay
        * fs)
        .round() as usize)
        .max(1);
    if energy.len() / new_block < 4 {
        return Err(LundebyError::TooShort);
    }
    let smoothed = smooth(energy, new_block);
    let levels: Vec<f64> = smoothed.mean.iter().map(|&v| db(v)).collect();
    let times: Vec<f64> = (0..smoothed.mean.len())
        .map(|i| smoothed.time(i, fs))
        .collect();
    let idx_max = argmax(&smoothed.mean);

    // (7)–(9) iterate the noise floor, the late-decay window and the
    // cross-point until the cross-point moves less than the tolerance.
    let mut line = prelim;
    let mut iterations = 0usize;
    let mut prev = crossing + 11.0;
    let tolerance = cfg.tolerance_s;
    let mut reg_start = idx_max;
    let mut reg_stop = prelim_stop;
    while (prev - crossing).abs() >= tolerance {
        if iterations >= cfg.max_iterations {
            break;
        }
        let idx_last = ((levels.len() as f64) * cfg.tail_fraction).round() as usize;
        let t_block = smoothed.dt(fs);
        let rel_decay = CORRESPONDING_DECAY_DB / line.slope;
        let idx_below = ((crossing - rel_decay) / t_block).round().max(1.0) as usize;
        let from = idx_last.min(idx_below).min(levels.len() - 1);
        noise = mean(&smoothed.mean[from..]).max(DB_FLOOR);

        let floor = db(noise);
        let start = regression_start(&levels, idx_max, floor, &cfg);
        let stop = (start + 1..levels.len())
            .find(|&i| levels[i] < floor + cfg.db_above_noise)
            .ok_or(LundebyError::LowSnr)?;
        line = fit_line(&levels, &times, start, stop).ok_or(LundebyError::LowSnr)?;
        if line.slope >= 0.0 || !line.slope.is_finite() {
            return Err(LundebyError::DegenerateSlope);
        }
        reg_start = start;
        reg_stop = stop;
        prev = crossing;
        crossing = (floor - line.intercept) / line.slope;
        iterations += 1;
        if !crossing.is_finite() {
            return Err(LundebyError::NoIntersection);
        }
    }
    let late_rt60 = -60.0 / line.slope;
    if late_rt60 <= 0.0 || !late_rt60.is_finite() {
        return Err(LundebyError::DegenerateSlope);
    }

    // Truncated, noise-subtracted Schroeder integral with the Lundeby
    // truncation correction C = p_i^2 T_late f_s / (6 ln 10).
    let cross_samples = crossing * fs;
    if cross_samples < 1.0 || !cross_samples.is_finite() {
        return Err(LundebyError::NoIntersection);
    }
    let n_cross = (cross_samples.round() as usize).min(energy.len());
    let mut edc = vec![0.0_f64; n_cross];
    let mut sum = 0.0_f64;
    let mut compensation = 0.0_f64;
    for i in (0..n_cross).rev() {
        let sample = if cfg.apply_noise_subtraction {
            energy[i] - noise
        } else {
            energy[i]
        };
        // Neumaier compensated accumulation: order-independent to first order.
        let total = sum + sample;
        if sum.abs() >= sample.abs() {
            compensation += (sum - total) + sample;
        } else {
            compensation += (sample - total) + sum;
        }
        sum = total;
        edc[i] = sum + compensation;
    }
    let correction = noise * late_rt60 * fs / (6.0 * LN_10);
    let e0 = edc[0] + correction;
    if e0 <= 0.0 || !e0.is_finite() {
        return Err(LundebyError::NonPositiveEdc);
    }
    for value in &mut edc {
        *value = db((*value + correction) / e0);
    }
    let edc_dt_s = 1.0 / fs;
    let edt_s = decay_time_between_levels(&edc, edc_dt_s, 0.0, -10.0);
    let t20_s = decay_time_between_levels(&edc, edc_dt_s, -5.0, -25.0);
    let t30_s = decay_time_between_levels(&edc, edc_dt_s, -5.0, -35.0);

    Ok(LundebyResult {
        sample_rate_hz: fs,
        window_s: smoothed.dt(fs),
        lead_shift_s,
        intersection_s: crossing,
        late_rt60_s: late_rt60,
        noise_power: noise,
        iterations,
        regression_start_s: times.get(reg_start).copied().unwrap_or(0.0),
        regression_end_s: times
            .get(reg_stop.saturating_sub(1))
            .copied()
            .unwrap_or(0.0),
        edc_dt_s,
        edc_db: edc,
        edt_s,
        t20_s,
        t30_s,
    })
}

fn argmax(values: &[f64]) -> usize {
    let mut best = 0usize;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::room::Pcg64;

    const FS: f64 = 48_000.0;

    /// Deterministic synthetic RIR: exponentially decaying white sequence of
    /// known RT60 plus additive white noise of known power.
    fn synthetic_ir(rt60: f64, noise_rms: f64, duration_s: f64, delay: usize) -> Vec<f64> {
        let n = (duration_s * FS) as usize;
        let mut rng = Pcg64::new(0x5eed_1234_abcd_ef01, 0x0f0f_0f0f);
        let mut ir = vec![0.0; n + delay];
        for (i, sample) in ir.iter_mut().enumerate().skip(delay) {
            let t = (i - delay) as f64 / FS;
            let envelope = 10.0_f64.powf(-3.0 * t / rt60);
            let sign = if rng.next_u64() & 1 == 0 { -1.0 } else { 1.0 };
            let noise_sign = if rng.next_u64() & 1 == 0 { -1.0 } else { 1.0 };
            *sample = envelope * sign + noise_rms * noise_sign;
        }
        ir
    }

    #[test]
    fn synthetic_decay_recovers_known_rt60_and_noise_power() {
        let rt60 = 0.8;
        let noise_rms = 10.0_f64.powf(-40.0 / 20.0);
        let ir = synthetic_ir(rt60, noise_rms, 3.0, 300);
        let result = analyze_ir(&ir, FS, LundebyConfig::BROADBAND).expect("analysis");
        let t30 = result.t30_s.expect("T30 must be measurable at 40 dB SNR");
        assert!(
            (t30 - rt60).abs() / rt60 < 0.02,
            "T30 {t30:.4} s differs from {rt60} s by more than 2%"
        );
        assert!(
            (result.noise_power - noise_rms * noise_rms).abs() / (noise_rms * noise_rms) < 0.05,
            "noise power {} vs {}",
            result.noise_power,
            noise_rms * noise_rms
        );
        assert!(
            (result.lead_shift_s - 300.0 / FS).abs() < 1e-12,
            "lead shift {} s",
            result.lead_shift_s
        );
        assert!(
            (0.4..0.7).contains(&result.intersection_s),
            "intersection {} s outside the expected 0.4-0.7 s",
            result.intersection_s
        );
        assert!(result.iterations <= 30);
        assert!(result.edt_s.is_some() && result.t20_s.is_some() && result.t30_s.is_some());
        assert!((result.edt_s.unwrap() - rt60).abs() / rt60 < 0.03);
        assert!((result.t20_s.unwrap() - rt60).abs() / rt60 < 0.03);
    }

    /// Both branches of the late-decay regression start. The fallback is the
    /// peak: a record whose decay never gets within the 30 dB regression
    /// dynamic range of the floor must not fall back to index 0, which fits
    /// the attack into the decay slope (audit 1.8a).
    #[test]
    fn lundeby_regression_start_falls_back_to_the_peak_not_the_record_start() {
        let cfg = LundebyConfig::BROADBAND;
        // Attack to a peak at index 4, then a decay that crosses
        // floor + 10 + 20 = -30 dB only at index 10.
        let levels = [
            -40.0, -30.0, -20.0, -10.0, 0.0, -5.0, -10.0, -15.0, -20.0, -25.0, -35.0,
        ];
        assert_eq!(
            regression_start(&levels, 4, -60.0, &cfg),
            10,
            "normal branch: first block below floor + 30 dB"
        );
        // Floor at -70 dB: the record ends 35 dB above it, so no block after
        // the peak falls below floor + 30 dB and the start stays at the peak.
        assert_eq!(
            regression_start(&levels, 4, -70.0, &cfg),
            4,
            "low-SNR branch must fall back to idx_max, not 0"
        );
    }

    #[test]
    fn chu_subtraction_removes_the_t30_bias_of_the_raw_integral() {
        let rt60 = 0.8;
        let noise_rms = 10.0_f64.powf(-40.0 / 20.0);
        let ir = synthetic_ir(rt60, noise_rms, 3.0, 0);
        let with = analyze_ir(&ir, FS, LundebyConfig::BROADBAND).expect("with Chu");
        let without = analyze_ir(
            &ir,
            FS,
            LundebyConfig {
                apply_noise_subtraction: false,
                ..LundebyConfig::BROADBAND
            },
        )
        .expect("without Chu");
        let with_err = (with.t30_s.expect("T30 with Chu") - rt60).abs();
        let without_err = (without.t30_s.expect("T30 without Chu") - rt60).abs();
        assert!(
            with_err < 0.02 * rt60,
            "Chu T30 error {with_err:.4} s exceeds 2%"
        );
        assert!(
            without_err > 0.02 * rt60,
            "raw integral T30 error {without_err:.4} s is not biased (test does not discriminate)"
        );
        assert!(
            without_err > 2.0 * with_err,
            "raw integral error {without_err:.4} s vs Chu error {with_err:.4} s"
        );
    }

    #[test]
    fn truncation_correction_restores_the_missing_tail() {
        let rt60 = 0.8;
        let noise_rms = 10.0_f64.powf(-40.0 / 20.0);
        let ir = synthetic_ir(rt60, noise_rms, 3.0, 0);
        let result = analyze_ir(&ir, FS, LundebyConfig::BROADBAND).expect("analysis");
        // Without C the integral reaches zero (and the dB floor) exactly at the
        // intersection; C restores the exponential tail, so the last corrected
        // EDC sample must sit near the peak-signal-to-noise ratio of 40 dB.
        let last = *result.edc_db.last().expect("EDC");
        assert!(
            (-45.0..=-35.0).contains(&last),
            "corrected EDC ends at {last:.2} dB, expected about -40 dB"
        );
        assert!(
            result.t30_s.is_some(),
            "T30 needs the correction to reach -35 dB"
        );
    }

    #[test]
    fn exponential_edc_fit_recovers_the_decay_time_exactly() {
        let rt60 = 1.37;
        let dt = 1.0 / FS;
        let edc: Vec<f64> = (0..(2.0 * FS) as usize)
            .map(|i| -60.0 * (i as f64 * dt) / rt60)
            .collect();
        let fitted = decay_time_between_levels(&edc, dt, -5.0, -35.0).expect("fit");
        assert!((fitted - rt60).abs() < 1e-9, "fitted {fitted}");
    }

    #[test]
    fn initial_tail_noise_averages_only_the_last_tenth_of_the_record() {
        // 90 % loud decay, last 10 % at the true noise power. pyrato's
        // `_estimate_noise_energy` averages the interval [0.9, 1.0] = the
        // last 10 %, and the iterative estimator below uses the same field as
        // the start of that window; averaging the last 90 % here would fold
        // the decay into the initial floor estimate.
        let mut values = vec![1.0_f64; 900];
        values.extend(std::iter::repeat_n(1e-6, 100));
        let noise = tail_mean(&values, 0.9);
        assert!(
            (noise - 1e-6).abs() < 1e-12,
            "initial noise estimate {noise} must be the last-10 % mean"
        );
    }

    #[test]
    fn band_window_follows_the_ita_formula() {
        assert!((LundebyConfig::for_band_center(1000.0).window_s - 0.0108).abs() < 1e-12);
        assert!((LundebyConfig::for_band_center(125.0).window_s - 0.0164).abs() < 1e-12);
        assert_eq!(LundebyConfig::BROADBAND.window_s, 0.030);
    }

    #[test]
    fn silence_and_short_records_are_rejected() {
        assert_eq!(
            analyze_ir(&[0.0; 4800], FS, LundebyConfig::BROADBAND).unwrap_err(),
            LundebyError::NoSignal
        );
        assert_eq!(
            analyze_ir(&[1.0, -1.0, 0.5], FS, LundebyConfig::BROADBAND).unwrap_err(),
            LundebyError::TooShort
        );
        assert_eq!(
            analyze_ir(
                &vec![1.0; (2.0 * FS) as usize],
                FS,
                LundebyConfig::BROADBAND
            )
            .unwrap_err(),
            LundebyError::LowSnr,
        );
    }

    /// Non-finite or negative energy would otherwise be absorbed by the dB
    /// floor (`f64::max` maps NaN onto it), so a mixed record could return a
    /// finite decay with a bogus noise estimate instead of failing. The guard
    /// rejects any such sample; `ABRAS_SABOTAGE_DECAY_NAN_GUARD=1` restores
    /// the old mixed-record tolerance and reds this test.
    #[test]
    fn non_finite_or_negative_energy_is_rejected() {
        let n = 3 * FS as usize;
        let mixed = |value: f64| {
            let mut energy = vec![1e-3_f64; n];
            energy[n / 2] = value;
            energy
        };
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1e-3] {
            assert_eq!(
                analyze_energy(&mixed(value), FS, LundebyConfig::BROADBAND).unwrap_err(),
                LundebyError::InvalidEnergy,
                "sample {value}"
            );
        }
        assert_eq!(
            analyze_energy(&vec![0.0_f64; n], FS, LundebyConfig::BROADBAND).unwrap_err(),
            LundebyError::NoSignal,
            "digital silence stays NoSignal"
        );
    }
}
