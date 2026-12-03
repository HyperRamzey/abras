//! Boren et al. (ICAD 2015) headphone-coloration metrics.
//!
//! Primary source: B. Boren, M. Geronazzo, F. Brinkmann, E. Choueiri,
//! "Coloration Metrics for Headphone Equalization", *Proc. 21st International
//! Conference on Auditory Display (ICAD 2015)*, Graz, pp. 29-34.
//!
//! Citation note: the metric is often filed under "Boren 2014" after the PHOnA
//! dataset paper (Boren, Geronazzo, Majdak & Choueiri, "PHOnA: A Public Dataset
//! of Measured Headphone Transfer Functions", AES 137th Convention, 2014). The
//! metric itself is defined in the ICAD 2015 paper; equation numbers below are
//! that paper's.
//!
//! # The metric
//!
//! Given a measured magnitude spectrum in dB and a target spectrum in dB, the
//! deviation `D = measured - target` is first normalised to the mean level in
//! **200-400 Hz** (paper §3: this band is the most invariant to measurement
//! error). Overall gain is therefore not coloration.
//!
//! Two smoothed copies of the normalised deviation are formed by averaging
//! **power** over fractional-octave windows: a coarse copy `D_c` (full octave)
//! and a fine copy `D_f` (1/48 octave). Their difference
//!
//! ```text
//! D_d = D_f - D_c
//! ```
//!
//! is the *difference spectrum*. Narrow peaks in `D_d` are found as sign changes
//! of its gradient, floored at **1 dB**, sorted by descending height, and any
//! peak within **±1/6 octave** of a taller peak is discarded (this stops a
//! doublet or triplet from being counted as three ringing peaks). With `P` the
//! surviving locations, the paper's Eq. (1) is
//!
//! ```text
//! E_pk = sum_{p in P} D_d(p) / (3 * log2(f_high / f_low)),   f_low = 50 Hz, f_high = 21 kHz
//! ```
//!
//! so the denominator is the number of third-octave bands in the metric range,
//! `3 * log2(420) = 26.142736...`. The notch error `E_n` applies the same
//! detector to `-D_d` (the paper notes no separate notch algorithm is needed)
//! and is strictly non-negative: the mean notch depth per third-octave band.
//!
//! `E_ERB` is the paper's auditory-filter-bank term: the deviation is averaged
//! inside each of **40 ERB filters** spanning 50 Hz-21 kHz, and the error is the
//! mean of the modulus of the 40 band errors. The bands are uniform on the
//! Glasberg-Moore ERB-rate scale `21.4 * log10(4.37 f / 1000 + 1)`; that scale
//! puts exactly 40.266 ERBs between the two edges, which is the paper's 40-band
//! filter bank.
//!
//! The broadband error is the paper's Eq. (2):
//!
//! ```text
//! E_br = E_ERB - (E_pk + E_n) / 2
//! ```
//!
//! `E_br` may be negative when narrow peaks and notches cancel inside an ERB
//! filter; that is useful information (coloration is narrowband, not broadband).
//!
//! # Scope and units
//!
//! * All levels are dB; frequencies are Hz and strictly increasing.
//! * The input grid must cover 50 Hz-21 kHz. Data outside that range is used for
//!   the smoothing windows (which need context) but not for peak detection or
//!   the ERB bands.
//! * The metric is defined in the paper as a *2-D* pair `(E_pk, E_br)` for
//!   comparing equalisation schemes. [`PEAK_ERROR_LIMIT_DB`] and
//!   [`BROADBAND_ERROR_LIMIT_DB`] are this crate's absolute transparency gate
//!   (see their docs); the paper publishes no absolute pass/fail threshold.

use std::fmt;

/// Lower edge of the metric band (paper §3: `f_low = 50 Hz`).
pub const F_LOW_HZ: f64 = 50.0;
/// Upper edge of the metric band (paper §3: `f_high = 21000 Hz`).
pub const F_HIGH_HZ: f64 = 21_000.0;
/// ERB filters in the auditory filter bank (paper §2.2, Fig. 1: 40 bands).
pub const N_ERB_BANDS: usize = 40;
/// Coarse smoothing of the difference spectrum (paper §3: full octave).
pub const COARSE_SMOOTHING_OCTAVES: f64 = 1.0;
/// Fine smoothing of the difference spectrum (paper §3: 1/48 octave).
pub const FINE_SMOOTHING_OCTAVES: f64 = 1.0 / 48.0;
/// Perceptually significant peak floor (paper §3: 1 dB).
pub const PEAK_THRESHOLD_DB: f64 = 1.0;
/// Doublet/triplet suppression radius (paper §3: 1/6 octave).
pub const PEAK_SEPARATION_OCTAVES: f64 = 1.0 / 6.0;
/// Lower edge of the level-normalisation band (paper §3).
pub const NORMALIZATION_LO_HZ: f64 = 200.0;
/// Upper edge of the level-normalisation band (paper §3).
pub const NORMALIZATION_HI_HZ: f64 = 400.0;

/// Absolute peak-error gate for a "transparent" correction, in dB.
///
/// `E_pk` is a sum over third-octave bands, so one isolated narrow peak of
/// height `h` contributes `h / 26.1427`. At this limit a single narrow peak may
/// not exceed **3.92 dB**; the paper's post-EQ values span 0-2 dB across whole
/// spectra, and its discussion treats 1 dB as the floor of perceptual
/// significance. This is an engineering threshold chosen by this crate, not a
/// number from the paper.
pub const PEAK_ERROR_LIMIT_DB: f64 = 0.15;

/// Absolute broadband-error gate for a "transparent" correction, in dB.
///
/// `E_br` is the ERB error left after removing narrowband contributions. The
/// paper's post-EQ spectra occupy roughly -0.3 to 1.0 dB (Figs. 3b and 4). This
/// gate admits the lower half of that range: a smooth 2 dB shelf confined below
/// 1 kHz gives `E_br` around 0.66 dB and is rejected, while a correction that
/// flattens the target leaves `E_br` near zero. Engineering threshold chosen by
/// this crate, not a number from the paper.
pub const BROADBAND_ERROR_LIMIT_DB: f64 = 0.5;

/// Number of third-octave bands between [`F_LOW_HZ`] and [`F_HIGH_HZ`], the
/// denominator of the paper's Eq. (1): `3 * log2(21000 / 50) = 26.142736...`.
pub fn third_octave_band_count() -> f64 {
    3.0 * (F_HIGH_HZ / F_LOW_HZ).log2()
}

/// Glasberg-Moore ERB-rate of `freq_hz` (unit: ERB number).
///
/// `ERB(f) = 24.7 * (4.37 f / 1000 + 1)`; the rate is its integral,
/// `21.4 * log10(4.37 f / 1000 + 1)` (Glasberg & Moore, 1990).
pub fn erb_rate(freq_hz: f64) -> f64 {
    21.4 * (4.37 * freq_hz / 1000.0 + 1.0).log10()
}

/// Inverse of [`erb_rate`].
pub fn frequency_at_erb_rate(rate: f64) -> f64 {
    (10f64.powf(rate / 21.4) - 1.0) * 1000.0 / 4.37
}

/// The 41 edges of the 40 contiguous ERB bands spanning [`F_LOW_HZ`] to
/// [`F_HIGH_HZ`], uniform on the ERB-rate scale.
///
/// The endpoints are returned exactly (not through the log/exp round trip), so
/// a grid point at 50 Hz or 21 kHz is inside the first/last band.
pub fn erb_band_edges_hz() -> [f64; N_ERB_BANDS + 1] {
    let lo = erb_rate(F_LOW_HZ);
    let hi = erb_rate(F_HIGH_HZ);
    let step = (hi - lo) / N_ERB_BANDS as f64;
    let mut edges = [0.0; N_ERB_BANDS + 1];
    for (index, edge) in edges.iter_mut().enumerate() {
        *edge = if index == 0 {
            F_LOW_HZ
        } else if index == N_ERB_BANDS {
            F_HIGH_HZ
        } else {
            frequency_at_erb_rate(lo + step * index as f64)
        };
    }
    edges
}

/// One detected narrow peak of the difference spectrum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpectralPeak {
    /// Frequency of the local maximum, Hz.
    pub freq_hz: f64,
    /// Height of the difference spectrum at that maximum, dB.
    pub height_db: f64,
}

/// The four numbers of the Boren et al. (ICAD 2015) coloration metric.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ColorationMetrics {
    /// `E_pk`, Eq. (1): mean narrow-peak height per third-octave band, dB.
    pub peak_error_db: f64,
    /// `E_n`: mean narrow-notch depth per third-octave band, dB (>= 0).
    pub notch_error_db: f64,
    /// `E_ERB`: mean modulus of the 40 ERB-band errors, dB.
    pub erb_error_db: f64,
    /// `E_br`, Eq. (2): `E_ERB - (E_pk + E_n) / 2`, dB (may be negative).
    pub broadband_error_db: f64,
}

impl ColorationMetrics {
    /// Does the correction pass this crate's named transparency gate?
    ///
    /// Both the peak-error and the broadband-error limits must hold. `E_br` may
    /// be negative (narrowband-dominated error); that passes, because the gate
    /// rejects *broadband* coloration and the narrowband part is already
    /// bounded by [`PEAK_ERROR_LIMIT_DB`].
    pub fn passes_transparency_gate(&self) -> bool {
        self.peak_error_db <= PEAK_ERROR_LIMIT_DB
            && self.broadband_error_db <= BROADBAND_ERROR_LIMIT_DB
    }
}

/// Why a coloration measurement could not be computed.
#[derive(Clone, Debug, PartialEq)]
pub enum ColorationError {
    /// Frequency and level arrays differ in length.
    LengthMismatch {
        /// Number of frequencies.
        freqs: usize,
        /// Number of levels.
        values: usize,
    },
    /// A spectrum needs at least three points to have an interior maximum.
    TooShort {
        /// Number of points supplied.
        len: usize,
    },
    /// A frequency or level was `NaN` or infinite.
    NonFinite,
    /// Frequencies were not strictly increasing.
    NotIncreasing {
        /// Index of the first out-of-order pair.
        index: usize,
    },
    /// A frequency was zero or negative.
    NonPositiveFrequency {
        /// Index of the offending point.
        index: usize,
        /// The offending value.
        value: f64,
    },
    /// The grid does not cover the metric band 50 Hz-21 kHz.
    RangeTooNarrow {
        /// First frequency supplied.
        first_hz: f64,
        /// Last frequency supplied.
        last_hz: f64,
    },
    /// No grid point fell inside the 200-400 Hz normalisation band.
    EmptyNormalizationBand,
    /// No grid point fell inside one of the 40 ERB bands.
    EmptyErbBand {
        /// Band index (0-based, low to high).
        index: usize,
    },
    /// The shared HpTF smoothing helper rejected the input.
    Smoothing(String),
}

impl fmt::Display for ColorationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { freqs, values } => {
                write!(f, "frequency/level length mismatch: {freqs} vs {values}")
            }
            Self::TooShort { len } => {
                write!(
                    f,
                    "a coloration spectrum needs at least 3 points, got {len}"
                )
            }
            Self::NonFinite => write!(f, "spectrum contains a non-finite value"),
            Self::NotIncreasing { index } => {
                write!(f, "frequencies not strictly increasing at index {index}")
            }
            Self::NonPositiveFrequency { index, value } => {
                write!(f, "frequency at index {index} is {value} Hz")
            }
            Self::RangeTooNarrow { first_hz, last_hz } => write!(
                f,
                "grid {first_hz}-{last_hz} Hz does not cover the metric band {F_LOW_HZ}-{F_HIGH_HZ} Hz"
            ),
            Self::EmptyNormalizationBand => write!(
                f,
                "no grid point in the {NORMALIZATION_LO_HZ}-{NORMALIZATION_HI_HZ} Hz normalisation band"
            ),
            Self::EmptyErbBand { index } => {
                write!(f, "no grid point in ERB band {index} of {N_ERB_BANDS}")
            }
            Self::Smoothing(message) => write!(f, "smoothing failed: {message}"),
        }
    }
}

impl std::error::Error for ColorationError {}

/// Validate a strictly increasing, finite, positive frequency grid and a
/// same-length finite level array.
fn validate_spectrum(freqs_hz: &[f64], levels_db: &[f64]) -> Result<(), ColorationError> {
    if freqs_hz.len() != levels_db.len() {
        return Err(ColorationError::LengthMismatch {
            freqs: freqs_hz.len(),
            values: levels_db.len(),
        });
    }
    if freqs_hz.len() < 3 {
        return Err(ColorationError::TooShort {
            len: freqs_hz.len(),
        });
    }
    if freqs_hz.iter().any(|f| !f.is_finite()) || levels_db.iter().any(|v| !v.is_finite()) {
        return Err(ColorationError::NonFinite);
    }
    for (index, pair) in freqs_hz.windows(2).enumerate() {
        if pair[1] <= pair[0] {
            return Err(ColorationError::NotIncreasing { index: index + 1 });
        }
    }
    if let Some(index) = freqs_hz.iter().position(|&f| f <= 0.0) {
        return Err(ColorationError::NonPositiveFrequency {
            index,
            value: freqs_hz[index],
        });
    }
    Ok(())
}

/// Detect the narrow peaks of a difference spectrum, per the paper's §3 rules:
/// local maxima (gradient sign change), height at least [`PEAK_THRESHOLD_DB`],
/// sorted by descending height, with any peak within
/// [`PEAK_SEPARATION_OCTAVES`] of a taller peak discarded.
///
/// Only local maxima strictly inside the 50 Hz-21 kHz metric band are returned;
/// a peak on the band edge has no two-sided gradient and is not a narrow
/// ringing artifact. The input need not cover the metric band.
pub fn detect_peaks(
    freqs_hz: &[f64],
    diff_db: &[f64],
) -> Result<Vec<SpectralPeak>, ColorationError> {
    validate_spectrum(freqs_hz, diff_db)?;
    let start = freqs_hz.partition_point(|&f| f < F_LOW_HZ);
    let end = freqs_hz.partition_point(|&f| f <= F_HIGH_HZ);
    let freqs = &freqs_hz[start..end];
    let diff = &diff_db[start..end];
    let mut candidates = Vec::new();
    for index in 1..freqs.len().saturating_sub(1) {
        let height = diff[index];
        if height > diff[index - 1] && height >= diff[index + 1] && height >= PEAK_THRESHOLD_DB {
            candidates.push(SpectralPeak {
                freq_hz: freqs[index],
                height_db: height,
            });
        }
    }
    // Stable sort: equal-height peaks keep ascending-frequency order, so the
    // suppression below is deterministic.
    candidates.sort_by(|a, b| b.height_db.total_cmp(&a.height_db));
    let mut kept: Vec<SpectralPeak> = Vec::with_capacity(candidates.len());
    for peak in candidates {
        let redundant = kept
            .iter()
            .any(|higher| (peak.freq_hz / higher.freq_hz).log2().abs() < PEAK_SEPARATION_OCTAVES);
        if !redundant {
            kept.push(peak);
        }
    }
    Ok(kept)
}

/// `E_pk` of the paper's Eq. (1): sum of detected peak heights divided by the
/// number of third-octave bands in 50 Hz-21 kHz.
pub fn peak_error_db(freqs_hz: &[f64], diff_db: &[f64]) -> Result<f64, ColorationError> {
    let sum: f64 = detect_peaks(freqs_hz, diff_db)?
        .iter()
        .map(|peak| peak.height_db)
        .sum();
    Ok(sum / third_octave_band_count())
}

/// `E_n`: the same detector applied to `-D_d`, per the paper's §4.
pub fn notch_error_db(freqs_hz: &[f64], diff_db: &[f64]) -> Result<f64, ColorationError> {
    let inverted: Vec<f64> = diff_db.iter().map(|value| -value).collect();
    peak_error_db(freqs_hz, &inverted)
}

/// The paper's Eq. (2): `E_br = E_ERB - (E_pk + E_n) / 2`.
pub fn broadband_error_db(erb_error_db: f64, peak_error_db: f64, notch_error_db: f64) -> f64 {
    erb_error_db - (peak_error_db + notch_error_db) / 2.0
}

/// `E_ERB`: mean over the 40 ERB bands of the modulus of each band's mean
/// deviation from the target.
fn erb_error_db(freqs_hz: &[f64], deviation_db: &[f64]) -> Result<f64, ColorationError> {
    let edges = erb_band_edges_hz();
    let mut total = 0.0;
    for band in 0..N_ERB_BANDS {
        let low = edges[band];
        let high = edges[band + 1];
        let start = freqs_hz.partition_point(|&f| f < low);
        let end = if band + 1 == N_ERB_BANDS {
            freqs_hz.partition_point(|&f| f <= high)
        } else {
            freqs_hz.partition_point(|&f| f < high)
        };
        if start >= end {
            return Err(ColorationError::EmptyErbBand { index: band });
        }
        let mean = deviation_db[start..end].iter().sum::<f64>() / (end - start) as f64;
        total += mean.abs();
    }
    Ok(total / N_ERB_BANDS as f64)
}

/// Fractional-octave power smoothing through the shared HpTF helper.
fn smooth_db(
    freqs_hz: &[f64],
    values_db: &[f64],
    window_octaves: f64,
) -> Result<Vec<f64>, ColorationError> {
    crate::hptf::measurement::fractional_octave_smooth_power(freqs_hz, values_db, window_octaves)
        .map_err(|error| ColorationError::Smoothing(error.to_string()))
}

/// Compute the full Boren et al. (ICAD 2015) coloration metric for a measured
/// magnitude spectrum against a target spectrum.
///
/// Both spectra are dB on the same strictly increasing frequency grid, which
/// must cover 50 Hz-21 kHz. The deviation is normalised to the 200-400 Hz mean
/// level before any metric is formed, so overall gain and overall tilt within
/// that band are not coloration.
pub fn coloration_metrics(
    freqs_hz: &[f64],
    measured_db: &[f64],
    target_db: &[f64],
) -> Result<ColorationMetrics, ColorationError> {
    validate_spectrum(freqs_hz, measured_db)?;
    if target_db.len() != measured_db.len() {
        return Err(ColorationError::LengthMismatch {
            freqs: measured_db.len(),
            values: target_db.len(),
        });
    }
    if target_db.iter().any(|value| !value.is_finite()) {
        return Err(ColorationError::NonFinite);
    }
    let first_hz = freqs_hz[0];
    let last_hz = *freqs_hz.last().expect("validated non-empty");
    if first_hz > F_LOW_HZ || last_hz < F_HIGH_HZ {
        return Err(ColorationError::RangeTooNarrow { first_hz, last_hz });
    }

    let mut deviation: Vec<f64> = measured_db
        .iter()
        .zip(target_db)
        .map(|(measured, target)| measured - target)
        .collect();

    let norm_start = freqs_hz.partition_point(|&f| f < NORMALIZATION_LO_HZ);
    let norm_end = freqs_hz.partition_point(|&f| f <= NORMALIZATION_HI_HZ);
    if norm_start >= norm_end {
        return Err(ColorationError::EmptyNormalizationBand);
    }
    let norm_mean =
        deviation[norm_start..norm_end].iter().sum::<f64>() / (norm_end - norm_start) as f64;
    for value in &mut deviation {
        *value -= norm_mean;
    }

    let coarse = smooth_db(freqs_hz, &deviation, COARSE_SMOOTHING_OCTAVES)?;
    let fine = smooth_db(freqs_hz, &deviation, FINE_SMOOTHING_OCTAVES)?;
    let difference: Vec<f64> = fine
        .iter()
        .zip(&coarse)
        .map(|(fine, coarse)| fine - coarse)
        .collect();

    let peak_error_db = peak_error_db(freqs_hz, &difference)?;
    let notch_error_db = notch_error_db(freqs_hz, &difference)?;
    let erb_error_db = erb_error_db(freqs_hz, &deviation)?;

    Ok(ColorationMetrics {
        peak_error_db,
        notch_error_db,
        erb_error_db,
        broadband_error_db: broadband_error_db(erb_error_db, peak_error_db, notch_error_db),
    })
}

/// [`coloration_metrics`] against a flat 0 dB target.
pub fn coloration_metrics_flat(
    freqs_hz: &[f64],
    measured_db: &[f64],
) -> Result<ColorationMetrics, ColorationError> {
    let target = vec![0.0; measured_db.len()];
    coloration_metrics(freqs_hz, measured_db, &target)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Uniform log grid over exactly `[f_lo, f_hi]`.
    fn log_grid(f_lo: f64, f_hi: f64, points: usize) -> Vec<f64> {
        (0..points)
            .map(|index| f_lo * (f_hi / f_lo).powf(index as f64 / (points - 1) as f64))
            .collect()
    }

    fn analytic_grid() -> Vec<f64> {
        log_grid(F_LOW_HZ, F_HIGH_HZ, 1025)
    }

    #[test]
    fn third_octave_count_is_the_paper_denominator() {
        // 3 log2(21000/50) = 3 log2(420) = 26.14273655299837 (ICAD 2015 §3).
        assert!((third_octave_band_count() - 26.142_736_552_998_37).abs() < 1e-12);
        // A single 6 dB narrow peak contributes 6/26.1427 = 0.2295 dB.
        assert!((6.0 / third_octave_band_count() - 0.229_509_255_384_813_43).abs() < 1e-12);
        // And the 0.15 dB gate admits at most 3.92 dB from one isolated peak.
        assert!(
            (PEAK_ERROR_LIMIT_DB * third_octave_band_count() - 3.921_410_482_949_756).abs() < 1e-12
        );
    }

    #[test]
    fn erb_bands_span_fifty_to_twenty_one_thousand_exactly() {
        let edges = erb_band_edges_hz();
        assert_eq!(edges.len(), N_ERB_BANDS + 1);
        assert_eq!(edges[0], F_LOW_HZ);
        assert_eq!(edges[N_ERB_BANDS], F_HIGH_HZ);
        assert!(edges.windows(2).all(|pair| pair[1] > pair[0]));
    }

    #[test]
    fn erb_bands_are_uniform_on_the_glasberg_moore_rate_scale() {
        // 40.265855293842016 ERBs between 50 Hz and 21 kHz; 40 uniform bands
        // are therefore 1.0066463823460503 ERB wide each.
        let edges = erb_band_edges_hz();
        let low = erb_rate(edges[0]);
        let high = erb_rate(edges[N_ERB_BANDS]);
        assert!((high - low - 40.265_855_293_842_016).abs() < 1e-9);
        let expected_width = (high - low) / N_ERB_BANDS as f64;
        for pair in edges.windows(2) {
            let width = erb_rate(pair[1]) - erb_rate(pair[0]);
            assert!(
                (width - expected_width).abs() < 1e-12,
                "band width {width} != {expected_width}"
            );
        }
        assert!((expected_width - 1.006_646_382_346_050_3).abs() < 1e-12);
    }

    #[test]
    fn peaks_are_local_maxima_above_one_db_sorted_by_height() {
        // Maxima at 1250 (2.5), 2000 (6.0), 3150 (0.4, below floor),
        // 4000 (6.5) and 6300 (3.0). All survivors are more than 1/6 octave apart.
        let freqs = [
            1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0,
        ];
        let diff = [0.0, 2.5, 0.0, 6.0, 0.0, 0.4, 6.5, 0.0, 3.0, 0.0];
        let peaks = detect_peaks(&freqs, &diff).expect("valid spectrum");
        let expected = [
            SpectralPeak {
                freq_hz: 4000.0,
                height_db: 6.5,
            },
            SpectralPeak {
                freq_hz: 2000.0,
                height_db: 6.0,
            },
            SpectralPeak {
                freq_hz: 6300.0,
                height_db: 3.0,
            },
            SpectralPeak {
                freq_hz: 1250.0,
                height_db: 2.5,
            },
        ];
        assert_eq!(peaks, expected);
    }

    #[test]
    fn a_peak_exactly_at_the_one_db_floor_is_kept_and_below_is_dropped() {
        let freqs = [1000.0, 1250.0, 1600.0];
        let at_floor = detect_peaks(&freqs, &[0.0, 1.0, 0.0]).expect("valid");
        assert_eq!(at_floor.len(), 1);
        assert_eq!(at_floor[0].height_db, 1.0);
        let below = detect_peaks(&freqs, &[0.0, 0.999, 0.0]).expect("valid");
        assert!(below.is_empty());
    }

    #[test]
    fn a_smaller_peak_within_a_sixth_octave_of_a_taller_one_is_suppressed() {
        // 1000 and 1100 Hz are 0.1375 octave apart (< 1/6): the 4 dB peak is
        // dropped in favour of the 6 dB peak. 5000 Hz is far away and survives.
        let freqs = [900.0, 1000.0, 1050.0, 1100.0, 1200.0, 5000.0, 6000.0];
        let diff = [0.0, 6.0, 0.0, 4.0, 0.0, 3.0, 0.0];
        let peaks = detect_peaks(&freqs, &diff).expect("valid spectrum");
        assert_eq!(
            peaks,
            vec![
                SpectralPeak {
                    freq_hz: 1000.0,
                    height_db: 6.0
                },
                SpectralPeak {
                    freq_hz: 5000.0,
                    height_db: 3.0
                },
            ]
        );
    }

    #[test]
    fn peak_error_is_the_peak_sum_over_third_octave_bands() {
        // Heights 6.5 + 6.0 + 3.0 + 2.5 = 18 dB; 18 / 26.14273655299837.
        let freqs = [
            1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0,
        ];
        let diff = [0.0, 2.5, 0.0, 6.0, 0.0, 0.4, 6.5, 0.0, 3.0, 0.0];
        let error = peak_error_db(&freqs, &diff).expect("valid spectrum");
        assert!((error - 0.688_527_766_154_440_2).abs() < 1e-12);
    }

    #[test]
    fn notch_error_uses_the_inverted_difference_spectrum() {
        // No notches: the valleys of D are 0 dB deep, so -D has no maximum at
        // or above the 1 dB floor.
        let freqs = [900.0, 1000.0, 1050.0, 1100.0, 1200.0, 5000.0, 6000.0];
        let diff = [0.0, 6.0, 0.0, 4.0, 0.0, 3.0, 0.0];
        assert_eq!(notch_error_db(&freqs, &diff).expect("valid"), 0.0);

        // Two genuine notches: D = -4 dB at 1100 Hz and -3 dB at 5000 Hz are
        // maxima of -D. 4 + 3 = 7 dB; 7 / 26.14273655299837.
        let freqs = [
            900.0, 1000.0, 1050.0, 1100.0, 1200.0, 5000.0, 6000.0, 7000.0,
        ];
        let diff = [0.0, 6.0, 0.0, -4.0, 0.0, -3.0, 0.0, 0.0];
        let error = notch_error_db(&freqs, &diff).expect("valid");
        assert!((error - 7.0 / third_octave_band_count()).abs() < 1e-12);
    }

    #[test]
    fn broadband_error_is_erb_minus_mean_narrowband_error() {
        // Eq. (2): 1.0 - (0.4 + 0.2)/2 = 0.7 exactly.
        assert_eq!(broadband_error_db(1.0, 0.4, 0.2), 0.7);
        // Negative values are explicitly allowed by the paper (§4).
        assert!((broadband_error_db(0.1, 0.4, 0.2) + 0.2).abs() < 1e-15);
    }

    #[test]
    fn erb_error_is_the_mean_band_modulus() {
        let freqs = analytic_grid();
        let edges = erb_band_edges_hz();
        let mut deviation = vec![0.0; freqs.len()];
        for (index, &f) in freqs.iter().enumerate() {
            if f >= edges[3] && f < edges[4] {
                deviation[index] = 1.0;
            }
        }
        // One band contributes |1|, 39 contribute 0: mean = 1/40.
        assert_eq!(erb_error_db(&freqs, &deviation).expect("valid"), 0.025);

        let mut negative = vec![0.0; freqs.len()];
        for (index, &f) in freqs.iter().enumerate() {
            if f >= edges[0] && f < edges[1] {
                negative[index] = -2.0;
            }
        }
        // Modulus: one band contributes |-2|: mean = 2/40.
        assert_eq!(erb_error_db(&freqs, &negative).expect("valid"), 0.05);
    }

    #[test]
    fn a_flat_response_has_zero_coloration() {
        let freqs = analytic_grid();
        let measured = vec![0.0; freqs.len()];
        let metrics = coloration_metrics_flat(&freqs, &measured).expect("valid");
        assert_eq!(metrics, ColorationMetrics::default());
        assert!(metrics.passes_transparency_gate());
    }

    #[test]
    fn an_overall_gain_is_not_coloration() {
        let freqs = analytic_grid();
        let flat = vec![0.0; freqs.len()];
        let boosted = vec![6.0; freqs.len()];
        let reference = coloration_metrics_flat(&freqs, &flat).expect("valid");
        let shifted = coloration_metrics_flat(&freqs, &boosted).expect("valid");
        assert_eq!(shifted, reference);
        assert_eq!(shifted, ColorationMetrics::default());
    }

    #[test]
    fn a_narrow_peak_raises_peak_error_and_the_named_gate_rejects_it() {
        let freqs = analytic_grid();
        // 6 dB rectangular bump, 1/8 octave wide, centred at 3 kHz. The 1/48
        // octave fine smoothing keeps it; the full-octave coarse smoothing
        // leaves only ~1.4 dB, so D_d peaks near 4.6 dB -> E_pk ~ 0.18 dB.
        let low = 3000.0 * 2f64.powf(-0.0625);
        let high = 3000.0 * 2f64.powf(0.0625);
        let measured: Vec<f64> = freqs
            .iter()
            .map(|&f| if f >= low && f <= high { 6.0 } else { 0.0 })
            .collect();
        let metrics = coloration_metrics_flat(&freqs, &measured).expect("valid");
        assert!(
            metrics.peak_error_db > PEAK_ERROR_LIMIT_DB,
            "E_pk = {} should exceed the {} dB gate",
            metrics.peak_error_db,
            PEAK_ERROR_LIMIT_DB
        );
        assert!(
            metrics.broadband_error_db < 0.2,
            "a narrow peak must not masquerade as broadband: E_br = {}",
            metrics.broadband_error_db
        );
        assert!(!metrics.passes_transparency_gate());
    }

    #[test]
    fn a_broad_shelf_raises_broadband_error_without_a_narrow_peak() {
        let freqs = analytic_grid();
        // 3 dB low shelf below 1 kHz with a smooth two-octave transition. The
        // 200-400 Hz normalisation band sits on the shelf, so the deviation is
        // 0 below and -3 dB across most of the spectrum.
        let measured: Vec<f64> = freqs
            .iter()
            .map(|&f| {
                let t = (f / 1000.0).log2();
                if t <= -1.0 {
                    3.0
                } else if t >= 1.0 {
                    0.0
                } else {
                    3.0 * 0.5 * (1.0 - (t * std::f64::consts::FRAC_PI_2).sin())
                }
            })
            .collect();
        let metrics = coloration_metrics_flat(&freqs, &measured).expect("valid");
        assert!(
            metrics.broadband_error_db > BROADBAND_ERROR_LIMIT_DB,
            "E_br = {} should exceed the {} dB gate",
            metrics.broadband_error_db,
            BROADBAND_ERROR_LIMIT_DB
        );
        assert!(
            metrics.peak_error_db < PEAK_ERROR_LIMIT_DB,
            "a smooth shelf must not read as narrow ringing: E_pk = {}",
            metrics.peak_error_db
        );
        assert!(!metrics.passes_transparency_gate());
    }

    #[test]
    fn the_transparency_gate_uses_both_named_limits() {
        let at_limit = ColorationMetrics {
            peak_error_db: PEAK_ERROR_LIMIT_DB,
            notch_error_db: 0.0,
            erb_error_db: 0.3,
            broadband_error_db: BROADBAND_ERROR_LIMIT_DB,
        };
        assert!(at_limit.passes_transparency_gate());
        let peak_over = ColorationMetrics {
            peak_error_db: PEAK_ERROR_LIMIT_DB + 1e-9,
            ..at_limit
        };
        assert!(!peak_over.passes_transparency_gate());
        let broadband_over = ColorationMetrics {
            broadband_error_db: BROADBAND_ERROR_LIMIT_DB + 1e-9,
            ..at_limit
        };
        assert!(!broadband_over.passes_transparency_gate());
    }

    #[test]
    fn spectrum_validation_rejects_bad_inputs() {
        let freqs = analytic_grid();
        let levels = vec![0.0; freqs.len()];
        assert!(matches!(
            coloration_metrics_flat(&freqs, &levels[..levels.len() - 1]),
            Err(ColorationError::LengthMismatch { .. })
        ));
        assert!(matches!(
            coloration_metrics_flat(&freqs[..2], &levels[..2]),
            Err(ColorationError::TooShort { len: 2 })
        ));
        let mut disordered = freqs.clone();
        disordered.swap(10, 11);
        assert!(matches!(
            coloration_metrics_flat(&disordered, &levels),
            Err(ColorationError::NotIncreasing { .. })
        ));
        let mut nan = levels.clone();
        nan[5] = f64::NAN;
        assert!(matches!(
            coloration_metrics_flat(&freqs, &nan),
            Err(ColorationError::NonFinite)
        ));
        let narrow = log_grid(F_LOW_HZ, 20_000.0, 512);
        assert!(matches!(
            coloration_metrics_flat(&narrow, &vec![0.0; narrow.len()]),
            Err(ColorationError::RangeTooNarrow { .. })
        ));
    }
}
