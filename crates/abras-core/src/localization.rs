//! Full-sphere Bayesian model of human sound-source localisation.
//!
//! This is a self-contained, renderer-independent implementation of the
//! directional-localisation model of Barumerli et al. (2023) together with the
//! full-sphere template interpolation studied by Barumerli et al. (2026).
//!
//! # Sources
//!
//! * R. Barumerli, P. Majdak, R. Baumgartner, M. Geronazzo, F. Avanzini,
//!   "A Bayesian model for human directional localization of broadband static
//!   sound sources", Acta Acustica **7**, 12 (2023),
//!   doi:10.1051/aacus/2023006.  Equations, Table 1, Table 2, Fig. 6.
//! * R. Barumerli, F. Brinkmann, E. Zanoni, A. Hoyer, L. Picinali,
//!   M. Geronazzo, "Statistical validation and full-sphere extension of a
//!   Bayesian model for human static sound localisation", Acta Acustica **10**,
//!   89 (2026), doi:10.1051/aacus/2026084, arXiv:2606.24367.  Cue dimensions
//!   (28 bands / 27 gradients), von Mises-Fisher motor-noise relation, template
//!   interpolation comparison.
//! * The authors' reference implementation, `github.com/robaru/bayesian_listener`
//!   (`utils.py`, `bayesian_listener.py`, `metrics.py`, `fitting.py`,
//!   `resample.py`), retrieved 2026-11-28.  The extraction order and every
//!   numerical constant below are taken from these files or from the papers;
//!   nothing is from memory.
//!
//! # Model
//!
//! A binaural stimulus is reduced to a feature vector
//!
//! ```text
//! t = [x_itd, x_ild, x_L,mon, x_R,mon] + delta,   delta ~ N(0, Sigma)
//! ```
//!
//! (Eq. 1-2 of the 2023 paper) with a diagonal covariance: one variance for
//! the warped ITD, one for the ILD, and one shared variance for every monaural
//! spectral feature.  The noiseless templates `T(phi)` are the same features
//! extracted from the listener's HRIRs on a direction grid.  The posterior
//!
//! ```text
//! p(phi | t) ∝ N(t | T(phi), Sigma) · p(phi)
//! ```
//!
//! uses the elevation prior `p(phi) ∝ exp(-epsilon^2 / (2 sigma_prior^2))`
//! (Eq. 11), where `epsilon` is the elevation in standard spherical
//! coordinates.  The internal estimate is the MAP template direction (Eq. 12)
//! and the pointing response is that direction perturbed by isotropic von
//! Mises-Fisher motor noise (Eq. 13), with the concentration obtained from the
//! reported circular standard deviation `sigma_m` through
//! `I1(kappa)/I0(kappa) = exp(-sigma_m^2 / 2)` (2026 paper, Eq. 7 discussion).
//!
//! # Coordinates
//!
//! Right-handed listener frame: `+x` front, `+y` left, `+z` up (the SOFA
//! SimpleFreeFieldHRIR frame).  Interaural-polar coordinates are
//! `x = cos(lateral) cos(polar)`, `y = sin(lateral)`,
//! `z = cos(lateral) sin(polar)`, with lateral in `[-90, 90]` degrees (left
//! positive) and polar in `[-90, 270)` degrees (0 front, 90 top, 180 back,
//! 270 bottom).  Standard spherical coordinates use azimuth in `[-180, 180)`
//! and elevation in `[-90, 90]`.
//!
//! # Scope
//!
//! The model is static, anechoic, broadband and flat-spectrum, as in the
//! papers.  Both monaural cue variants are implemented: magnitude profiles
//! (`SpectralCue::MagnitudeProfiles`, Eq. 4) and positive spectral gradients
//! (`SpectralCue::PositiveGradients`, Eq. 5).  Templates can be taken directly
//! from the measured grid or interpolated onto a quasi-uniform full-sphere
//! grid with the order-15 regularised spherical-harmonic method of the 2023
//! paper (sourced from `resample.py::resample_barumerli2023`).
//!
//! The 2026 paper's two-step full-sphere interpolation (Sec. 2.5) is available
//! through [`SpatialFeatures::interpolate_with`] with its three stage-2
//! variants, [`TemplateInterpolation::Sh`], [`TemplateInterpolation::ShMax`]
//! and [`TemplateInterpolation::Barycentric`] (VBAP weights on the convex
//! hull).  Its two-stage maximum-likelihood fitting pipeline (Eq. 12-14) is
//! implemented by [`estimate_motor_noise`] (stage 1), [`fit_listener`] and
//! [`fit_listener_partial`] (stage 2) and [`bic`] (model comparison).
//!
//! # Verification-only
//!
//! The production paths use only two functions from this module:
//! [`BinauralHrirSet::from_sofa`] (the measured-HRTF decoder in `magls.rs` and the
//! SOFA head load in `plus.rs`) and [`estimate_itd_seconds`] (SOFA ITD measurement
//! in `sofa.rs`). The observer, template-interpolation and listener-fitting API is
//! consumed by the verification harness `abras-verify --group localization`
//! (`checks::localization()`); it does not drive DSP, because the model needs
//! listener-specific parameters and pointing trials that the product does not
//! collect — its personalizers record A/B preference clicks, not pointing
//! responses.

use crate::fft::{self, Complex};
use crate::sofa::SimpleFreeFieldHrir;
use std::cmp::Ordering;
use std::f64::consts::PI;
use std::fmt;

/// ITD warp parameter `a_itd` in seconds (2023 paper, Eq. 2).
pub const ITD_WARP_A_SECONDS: f64 = 32.5e-6;
/// ITD warp parameter `b_itd` (dimensionless; 2023 paper, Eq. 2).
pub const ITD_WARP_B: f64 = 0.095;
/// Low-pass cutoff of the ITD estimator in hertz (2023 paper, Sec. 2.1.1).
pub const ITD_LOWPASS_HZ: f64 = 3_000.0;
/// Order of the ITD estimator's Butterworth low-pass (2023 paper, Sec. 2.1.1).
pub const ITD_LOWPASS_ORDER: usize = 10;
/// Gammatone filter order (Lyon 1997 all-pole form, as in the reference code).
pub const GAMMATONE_ORDER: usize = 4;
/// Impulse-response truncation tolerance of the gammatone bands.
pub const GAMMATONE_DECAY_TOLERANCE: f64 = 5e-5;
/// Default gammatone range: 0.7-18 kHz (2023 paper, Sec. 2.1.1).
pub const DEFAULT_SPECTRAL_RANGE_HZ: (f64, f64) = (700.0, 18_000.0);
/// Default ERB spacing in ERBs (one band per ERB).
pub const DEFAULT_ERB_SPACING: f64 = 1.0;
/// Spherical-harmonic order of the 2023 template interpolation.
pub const TEMPLATE_SH_ORDER: usize = 15;
/// Tikhonov weight of the 2023 template interpolation (`resample.py`).
pub const TEMPLATE_SH_LAMBDA: f64 = 4.0;
/// Number of quasi-uniform template directions used by the 2023 paper.
pub const DEFAULT_TEMPLATE_POINTS: usize = 1_500;
/// Number of quasi-uniform template directions used by the 2026 paper
/// (Sec. 2.5: a spherical 64-design, 4 degree nominal spacing).
pub const DEFAULT_TEMPLATE_POINTS_2026: usize = 2_112;
/// Upper bound on the number of bands [`erb_space`] will generate.
///
/// The ERB rate spans roughly 42 ERBs from 20 Hz to 22 kHz, so no real request
/// approaches this. The bound exists because [`erb_space`] is public: a tiny
/// caller-supplied spacing must be refused, not turned into a multi-gigabyte
/// allocation.
pub const MAX_ERB_BANDS: usize = 1_000_000;

/// Errors returned by this module.
#[derive(Clone, Debug, PartialEq)]
pub enum LocalizationError {
    /// A direction grid, HRIR set or feature set was empty.
    Empty,
    /// Two arrays that must have matching lengths did not.
    LengthMismatch {
        /// What was being compared.
        what: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        got: usize,
    },
    /// The sampling rate was not finite and positive.
    InvalidSampleRate(f64),
    /// The gammatone range was invalid.
    InvalidSpectralRange {
        /// Lower edge in hertz.
        low_hz: f64,
        /// Upper edge in hertz.
        high_hz: f64,
    },
    /// A band centre frequency exceeded the Nyquist frequency.
    AboveNyquist {
        /// Band centre in hertz.
        fc_hz: f64,
        /// Nyquist frequency in hertz.
        nyquist_hz: f64,
    },
    /// A parameter was not finite or outside its domain.
    InvalidParameter(&'static str),
    /// The template and target feature dimensions differ.
    FeatureDimensionMismatch {
        /// Template dimension.
        expected: usize,
        /// Target dimension.
        got: usize,
    },
    /// Interpolation was requested for features that do not retain the
    /// magnitude profiles it operates on.
    InterpolationUnavailable,
    /// The SOFA file stores propagation delays separately; apply them first.
    SofaDelayNotApplied,
    /// The SOFA source-position metadata could not be interpreted.
    UnsupportedSofaPositions,
    /// A dense linear solve failed (singular normal equations).
    SingularSystem,
}

impl fmt::Display for LocalizationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "empty input"),
            Self::LengthMismatch {
                what,
                expected,
                got,
            } => write!(f, "{what}: expected {expected} entries, got {got}"),
            Self::InvalidSampleRate(fs) => {
                write!(f, "invalid sample rate {fs} Hz")
            }
            Self::InvalidSpectralRange { low_hz, high_hz } => {
                write!(f, "invalid spectral range [{low_hz}, {high_hz}] Hz")
            }
            Self::AboveNyquist { fc_hz, nyquist_hz } => {
                write!(f, "band centre {fc_hz} Hz exceeds Nyquist {nyquist_hz} Hz")
            }
            Self::InvalidParameter(name) => write!(f, "invalid parameter {name}"),
            Self::FeatureDimensionMismatch { expected, got } => write!(
                f,
                "feature dimension mismatch: template has {expected}, target has {got}"
            ),
            Self::InterpolationUnavailable => write!(
                f,
                "interpolation needs magnitude profiles, which these cues do not retain"
            ),
            Self::SofaDelayNotApplied => write!(
                f,
                "SOFA Data.Delay is non-zero; apply the delays before extracting cues"
            ),
            Self::UnsupportedSofaPositions => {
                write!(f, "unsupported SOFA SourcePosition type or units")
            }
            Self::SingularSystem => write!(f, "singular normal equations"),
        }
    }
}

impl std::error::Error for LocalizationError {}

/// Result alias for this module.
pub type LocalizationResult<T> = std::result::Result<T, LocalizationError>;

// ---------------------------------------------------------------------------
// Sabotage switches (release-review verification only)
// ---------------------------------------------------------------------------

/// `ABRAS_SABOTAGE_*` values are affirmative only: exactly `"1"` or `"true"`.
/// Anything else — unset, empty, `"0"`, `"false"`, `"no"`, whitespace — leaves
/// the invariant on.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Test-only: a shipped build compiles the read out, and the stub ignores the
/// name, so a stray variable cannot perturb a localization result.
#[cfg(test)]
fn sabotage_flag(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

#[cfg(not(test))]
#[inline]
fn sabotage_flag(_name: &str) -> bool {
    false
}

/// Report `min(left, right)` as the observed length, which can name an array
/// that already matches (e.g. "expected 3 entries, got 3").
fn sabotage_length_diagnostic() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_LENGTH_DIAGNOSTIC")
}

/// Skip the structural re-check of a directly built HRIR set.
fn sabotage_hrir_geometry_check() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_HRIR_GEOMETRY_CHECK")
}

/// Reject every non-empty ERB band request.
fn sabotage_erb_band_limit() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_ERB_BAND_LIMIT")
}

/// Substitute `+x` for a zero direction instead of reporting it.
fn sabotage_direction_fallback() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_DIRECTION_FALLBACK")
}

/// Test-only: give the analytic envelope the low-pass plan size — the
/// pre-refactor "one plan size for both stages" shape. That changes the
/// envelope's FFT length, so `itd_plan_reuse_is_bit_identical` must go red.
fn itd_envelope_plan_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_ITD_ENVELOPE_PLAN")
}

/// Test-only: nudge every low-pass gain by one ulp — the smallest representable
/// change. The regression being guarded against is silent rounding drift, so
/// the bitwise comparator in `itd_plan_reuse_is_bit_identical` must catch even
/// this, not merely a wrong-length transform.
fn itd_gain_ulp_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_ITD_GAIN_ULP")
}

/// Test-only: invert the AES69 left/right fallback used when the receiver
/// geometry carries no left/right information (absent or tied positions). The
/// regression test pins receiver 0 = left there, so this must turn it red.
fn sabotage_receiver_order() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_LOCALIZATION_ORDER")
}

/// Build the length-mismatch error for `expected` against the arrays whose
/// lengths are `lengths`.
///
/// In production `got` names the first offending array, because the historical
/// `min(left, right)` can report the length of an array that already matches.
/// The sabotage switch restores the historical diagnostic so the test that pins
/// this can be shown red.
fn length_mismatch(
    generic: &'static str,
    specific: &'static str,
    expected: usize,
    lengths: &[usize],
) -> LocalizationError {
    if sabotage_length_diagnostic() {
        return LocalizationError::LengthMismatch {
            what: generic,
            expected,
            got: lengths.iter().copied().min().unwrap_or(expected),
        };
    }
    LocalizationError::LengthMismatch {
        what: specific,
        expected,
        got: lengths
            .iter()
            .copied()
            .find(|&length| length != expected)
            .unwrap_or(expected),
    }
}

/// Normalise a model direction, rejecting a zero or non-finite vector.
///
/// A zero row is a malformed grid, not the `+x` direction; silently
/// substituting one would move a template or output point without telling the
/// caller. The sabotage switch restores the old substitution.
fn checked_unit(value: [f64; 3]) -> LocalizationResult<[f64; 3]> {
    if let Some(unit) = normalize_unit(value) {
        return Ok(unit);
    }
    if sabotage_direction_fallback() {
        return Ok([1.0, 0.0, 0.0]);
    }
    Err(LocalizationError::InvalidParameter("zero direction vector"))
}

// ---------------------------------------------------------------------------
// Deterministic RNG (SplitMix64)
// ---------------------------------------------------------------------------

/// Small deterministic RNG so that simulations are reproducible without an
/// external dependency.  SplitMix64 (Steele, Lea & Flood 2014).
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Create a generator from a seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Next 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform sample in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        // 53 random bits, exactly representable in f64.
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Standard normal sample (Box-Muller).
    pub fn next_normal(&mut self) -> f64 {
        let u1 = 1.0 - self.next_f64(); // (0, 1]
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

// ---------------------------------------------------------------------------
// Directions
// ---------------------------------------------------------------------------

/// Unit vector from interaural-polar angles in degrees.
pub fn unit_from_interaural_polar(lateral_deg: f64, polar_deg: f64) -> [f64; 3] {
    let lat = lateral_deg.to_radians();
    let pol = polar_deg.to_radians();
    [lat.cos() * pol.cos(), lat.sin(), lat.cos() * pol.sin()]
}

/// Unit vector from standard spherical angles in degrees (azimuth, elevation).
pub fn unit_from_spherical(azimuth_deg: f64, elevation_deg: f64) -> [f64; 3] {
    let az = azimuth_deg.to_radians();
    let el = elevation_deg.to_radians();
    [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
}

/// Normalise a vector, returning `None` for a zero or non-finite vector.
pub fn normalize_unit(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !n.is_finite() || n <= 0.0 {
        return None;
    }
    Some([v[0] / n, v[1] / n, v[2] / n])
}

/// Interaural-polar angles in degrees for a direction vector.
///
/// Lateral is returned in `[-90, 90]` (left positive) and polar in
/// `[-90, 270)` (0 front, 90 top, 180 back, 270 bottom).
pub fn interaural_polar_deg(v: [f64; 3]) -> (f64, f64) {
    let u = normalize_unit(v).unwrap_or([1.0, 0.0, 0.0]);
    let lateral = u[1].clamp(-1.0, 1.0).asin().to_degrees();
    let polar = wrap_polar_deg(u[2].atan2(u[0]).to_degrees());
    (lateral, polar)
}

/// Elevation in standard spherical coordinates, in degrees.
pub fn spherical_elevation_deg(v: [f64; 3]) -> f64 {
    let u = normalize_unit(v).unwrap_or([1.0, 0.0, 0.0]);
    u[2].clamp(-1.0, 1.0).asin().to_degrees()
}

/// Wrap an angle in degrees to `[-180, 180)`.
pub fn wrap_180_deg(angle_deg: f64) -> f64 {
    (angle_deg + 180.0).rem_euclid(360.0) - 180.0
}

/// Wrap a polar angle in degrees to `[-90, 270)`.
pub fn wrap_polar_deg(angle_deg: f64) -> f64 {
    (angle_deg + 90.0).rem_euclid(360.0) - 90.0
}

/// Great-circle angle between two directions, in degrees.
pub fn angular_distance_deg(a: [f64; 3], b: [f64; 3]) -> f64 {
    let (a, b) = match (normalize_unit(a), normalize_unit(b)) {
        (Some(a), Some(b)) => (a, b),
        _ => return f64::NAN,
    };
    let dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0);
    dot.acos().to_degrees()
}

// ---------------------------------------------------------------------------
// Binaural HRIR input
// ---------------------------------------------------------------------------

/// Binaural impulse responses on a direction grid.
///
/// `left` and `right` hold one impulse response per direction; all responses
/// must have the same length.  `directions` must be unit vectors in the
/// listener frame (`+x` front, `+y` left, `+z` up); non-unit vectors are
/// normalised by [`BinauralHrirSet::new`].
#[derive(Clone, Debug)]
pub struct BinauralHrirSet {
    /// Sampling rate in hertz.
    pub sample_rate_hz: f64,
    /// One unit direction per impulse response.
    pub directions: Vec<[f64; 3]>,
    /// Left-ear impulse responses.
    pub left: Vec<Vec<f64>>,
    /// Right-ear impulse responses.
    pub right: Vec<Vec<f64>>,
}

/// Largest `|Δy|` still treated as a tie between the two receiver positions.
///
/// Receiver coordinates are metres and a real binaural head separates the ears
/// by ~0.15 m, so a difference at the 1 µm level is numerical noise, not
/// geometry.
const RECEIVER_TIE_METERS: f64 = 1e-6;

/// Left/right receiver indices for a binaural SOFA set.
///
/// AES69 `SimpleFreeFieldHRIR` fixes the receiver order as left then right, so
/// receiver 0 is the left ear whenever `ReceiverPosition` carries no usable
/// left/right information — absent, or both `y` coordinates tied on the
/// interaural axis. Distinct finite `y` coordinates are decisive: the larger
/// listener-frame `+y` is the left ear. A non-finite coordinate is malformed
/// data and is reported rather than silently resolved.
fn binaural_receiver_order(positions: &[[f64; 3]]) -> LocalizationResult<(usize, usize)> {
    if let Some(first_two) = positions.get(..2) {
        let (first, second) = (first_two[0], first_two[1]);
        if !first.iter().chain(second.iter()).all(|v| v.is_finite()) {
            return Err(LocalizationError::InvalidParameter(
                "SOFA receiver position is not finite",
            ));
        }
        let dy = first[1] - second[1];
        if dy.abs() > RECEIVER_TIE_METERS {
            return Ok(if dy > 0.0 { (0, 1) } else { (1, 0) });
        }
    }
    // Tied or absent geometry: the convention decides. The test-only switch
    // inverts it so the regression test can be shown red.
    if sabotage_receiver_order() {
        return Ok((1, 0));
    }
    Ok((0, 1))
}

impl BinauralHrirSet {
    /// Validate and construct a set.
    pub fn new(
        sample_rate_hz: f64,
        directions: Vec<[f64; 3]>,
        left: Vec<Vec<f64>>,
        right: Vec<Vec<f64>>,
    ) -> LocalizationResult<Self> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err(LocalizationError::InvalidSampleRate(sample_rate_hz));
        }
        let mut dirs = Vec::with_capacity(directions.len());
        for d in directions {
            dirs.push(checked_unit(d)?);
        }
        let set = Self {
            sample_rate_hz,
            directions: dirs,
            left,
            right,
        };
        set.validate_geometry()?;
        Ok(set)
    }

    /// Number of directions.
    pub fn len(&self) -> usize {
        self.directions.len()
    }

    /// Whether the set is empty.
    pub fn is_empty(&self) -> bool {
        self.directions.is_empty()
    }

    /// Re-check the structural invariants that the public fields cannot
    /// enforce: one response per direction, one length for every response, and
    /// only finite samples.
    ///
    /// [`BinauralHrirSet::new`] runs this, but `directions`, `left` and `right`
    /// are public, so a directly built set can be ragged. The feature extractor
    /// sizes its scratch buffers from the first response and zips rows
    /// together, which would silently truncate a ragged set instead of
    /// reporting it.
    fn validate_geometry(&self) -> LocalizationResult<()> {
        if sabotage_hrir_geometry_check() {
            return Ok(());
        }
        let n = self.directions.len();
        if n == 0 {
            return Err(LocalizationError::Empty);
        }
        if self.left.len() != n || self.right.len() != n {
            let specific = if self.left.len() != n {
                "HRIR directions vs left responses"
            } else {
                "HRIR directions vs right responses"
            };
            return Err(length_mismatch(
                "HRIR directions vs responses",
                specific,
                n,
                &[self.left.len(), self.right.len()],
            ));
        }
        let taps = self.left[0].len();
        if taps == 0 {
            return Err(LocalizationError::Empty);
        }
        for (l, r) in self.left.iter().zip(self.right.iter()) {
            if l.len() != taps || r.len() != taps {
                let specific = if l.len() != taps {
                    "HRIR left length across directions"
                } else {
                    "HRIR right length across directions"
                };
                return Err(length_mismatch(
                    "HRIR length across directions",
                    specific,
                    taps,
                    &[l.len(), r.len()],
                ));
            }
            if l.iter().chain(r.iter()).any(|s| !s.is_finite()) {
                return Err(LocalizationError::InvalidParameter(
                    "HRIR sample is not finite",
                ));
            }
        }
        Ok(())
    }

    /// Build from a SOFA `SimpleFreeFieldHRIR` structure.
    ///
    /// `Data.Delay` must be zero (directional transfer functions) or already
    /// included in `Data.IR`; a non-zero delay is rejected rather than silently
    /// biasing the ITD.
    ///
    /// Receiver order is explicit, never inferred from a degenerate geometry:
    /// AES69 `SimpleFreeFieldHRIR` fixes receiver 0 as the left ear, which is
    /// what an absent or tied `ReceiverPosition` uses. Distinct finite `y`
    /// coordinates are decisive and override the convention — the receiver
    /// with the larger listener-frame `+y` is the left ear, so a file that
    /// stores the receivers right-first is still read correctly. A non-finite
    /// receiver coordinate is rejected as malformed data.
    pub fn from_sofa(sofa: &SimpleFreeFieldHrir) -> LocalizationResult<Self> {
        if sofa.r != 2 {
            return Err(LocalizationError::LengthMismatch {
                what: "SOFA receivers (only binaural sets are supported)",
                expected: 2,
                got: sofa.r,
            });
        }
        if sofa.delay_samples.iter().any(|d| *d != 0.0) {
            return Err(LocalizationError::SofaDelayNotApplied);
        }
        let pos_type = sofa.position_metadata.source_type.to_ascii_lowercase();
        let pos_units = sofa.position_metadata.source_units.to_ascii_lowercase();
        let spherical = pos_type.starts_with("spherical");
        let cartesian = pos_type.starts_with("cartesian");
        if !spherical && !cartesian {
            return Err(LocalizationError::UnsupportedSofaPositions);
        }
        let degrees = pos_units.contains("degree");
        let radians = pos_units.contains("radian");
        if spherical && !degrees && !radians {
            return Err(LocalizationError::UnsupportedSofaPositions);
        }
        let mut directions = Vec::with_capacity(sofa.m);
        for p in &sofa.source_position {
            let v = if spherical {
                let (az, el) = if degrees {
                    (p[0].to_radians(), p[1].to_radians())
                } else {
                    (p[0], p[1])
                };
                [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
            } else {
                [p[0], p[1], p[2]]
            };
            directions.push(normalize_unit(v).ok_or(LocalizationError::InvalidParameter(
                "zero SOFA source direction",
            ))?);
        }
        // Receiver order: AES69 puts the left ear first; a distinct measured
        // geometry overrides that. See `binaural_receiver_order`.
        let (left_receiver, right_receiver) = binaural_receiver_order(&sofa.receiver_position)?;
        let mut left = Vec::with_capacity(sofa.m);
        let mut right = Vec::with_capacity(sofa.m);
        for m in 0..sofa.m {
            let l = sofa
                .response(m, left_receiver)
                .ok_or(LocalizationError::Empty)?;
            let r = sofa
                .response(m, right_receiver)
                .ok_or(LocalizationError::Empty)?;
            left.push(l.to_vec());
            right.push(r.to_vec());
        }
        Self::new(sofa.sampling_rate_hz, directions, left, right)
    }
}

// ---------------------------------------------------------------------------
// Auditory feature extraction
// ---------------------------------------------------------------------------

/// Which monaural spectral cue the model uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpectralCue {
    /// Magnitude profiles: per-band level in dB (2023 paper, Eq. 4).
    MagnitudeProfiles,
    /// Positive spectral gradients: half-wave-rectified differences between
    /// adjacent bands in dB (2023 paper, Eq. 5; 2026 paper, Sec. 2.1).
    PositiveGradients,
}

impl SpectralCue {
    /// Number of monaural features per ear for `n_bands` gammatone bands.
    pub fn features_per_ear(self, n_bands: usize) -> usize {
        match self {
            Self::MagnitudeProfiles => n_bands,
            Self::PositiveGradients => n_bands.saturating_sub(1),
        }
    }
}

/// Level normalisation of the whole HRIR set before cue extraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelReference {
    /// Peak sample of the impulse response nearest to the frontal direction
    /// (the reference implementation's default).
    Frontal,
    /// Peak sample over the whole set.
    Global,
    /// No normalisation.
    None,
}

/// Feature-extraction settings.  [`Default`] reproduces the paper's pipeline
/// with the gradient cue variant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureConfig {
    /// Gammatone range in hertz (paper: 700-18 000 Hz).
    pub spectral_range_hz: (f64, f64),
    /// Half-wave rectification before the per-band mean (paper: yes).
    pub halfwave_rectifier: bool,
    /// Level normalisation of the HRIR set.
    pub level_reference: LevelReference,
    /// Monaural cue variant.
    pub spectral_cue: SpectralCue,
}

impl Default for FeatureConfig {
    fn default() -> Self {
        Self {
            spectral_range_hz: DEFAULT_SPECTRAL_RANGE_HZ,
            halfwave_rectifier: true,
            level_reference: LevelReference::Frontal,
            spectral_cue: SpectralCue::PositiveGradients,
        }
    }
}

/// ERB-spaced band centre frequencies.
///
/// Port of `erb_space` in the reference implementation, itself a port of AMT's
/// `audspacebw.m` (Glasberg & Moore 1990): convert both edges to the ERB-rate
/// scale `9.2645 * ln(1 + 0.00437 f)`, place points one ERB apart, centre the
/// remainder, and map back.  With the paper's 700-18 000 Hz range and one-ERB
/// spacing this yields 28 bands; the 2023 paper's "NB = 27" is superseded by
/// the 28 bands stated in the 2026 paper and produced by the reference code.
pub fn erb_space(low_hz: f64, high_hz: f64, spacing_erbs: f64) -> LocalizationResult<Vec<f64>> {
    if !(low_hz.is_finite() && high_hz.is_finite())
        || low_hz <= 0.0
        || high_hz <= low_hz
        || !(spacing_erbs.is_finite() && spacing_erbs > 0.0)
    {
        return Err(LocalizationError::InvalidSpectralRange { low_hz, high_hz });
    }
    let to_erb = |f: f64| 9.2645 * (1.0 + 0.00437 * f).ln();
    let from_erb = |e: f64| (1.0 / 0.00437) * ((e / 9.2645).exp() - 1.0);
    let lo = to_erb(low_hz);
    let hi = to_erb(high_hz);
    let range = hi - lo;
    let n = (range / spacing_erbs).floor();
    if !n.is_finite() || n < 0.0 {
        return Err(LocalizationError::InvalidSpectralRange { low_hz, high_hz });
    }
    let n = n as usize;
    let limit = if sabotage_erb_band_limit() {
        0
    } else {
        MAX_ERB_BANDS
    };
    if n > limit {
        return Err(LocalizationError::InvalidSpectralRange { low_hz, high_hz });
    }
    let remainder = range - n as f64 * spacing_erbs;
    let mut freqs = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let point = lo + k as f64 * spacing_erbs + 0.5 * remainder;
        freqs.push(from_erb(point));
    }
    Ok(freqs)
}

/// One all-pole gammatone band (Lyon 1997 form, as in the reference code).
#[derive(Clone, Debug)]
struct GammatoneBand {
    /// Numerator.
    b: f64,
    /// Denominator coefficients `a1..a4` (leading coefficient is one).
    a: [Complex; 4],
    /// Impulse-response length at [`GAMMATONE_DECAY_TOLERANCE`].
    ir_len: usize,
}

/// Design the gammatone filterbank for the given centre frequencies.
fn gammatone_bands(
    freqs_hz: &[f64],
    sample_rate_hz: f64,
) -> LocalizationResult<Vec<GammatoneBand>> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(LocalizationError::InvalidSampleRate(sample_rate_hz));
    }
    let nyquist = 0.5 * sample_rate_hz;
    // betamul = (n-1)!^2 / (pi (2n-2)! 2^-(2n-2)) for n = 4
    //         = 36 / (pi * 720 / 64) = 3.2 / pi.
    let betamul = 3.2 / PI;
    let mut bands = Vec::with_capacity(freqs_hz.len());
    for &fc in freqs_hz {
        if !fc.is_finite() || fc <= 0.0 {
            return Err(LocalizationError::InvalidSpectralRange {
                low_hz: fc,
                high_hz: fc,
            });
        }
        if fc > nyquist {
            return Err(LocalizationError::AboveNyquist {
                fc_hz: fc,
                nyquist_hz: nyquist,
            });
        }
        // Critical bandwidth of the auditory filter (Glasberg & Moore 1990).
        let bandwidth = 24.7 + fc / 9.265;
        let beta = betamul * bandwidth;
        let decay = (-2.0 * PI * beta / sample_rate_hz).exp();
        let pole = Complex::from_polar(decay, -2.0 * PI * fc / sample_rate_hz);
        let p2 = pole.mul(pole);
        let p3 = p2.mul(pole);
        let p4 = p3.mul(pole);
        let a = [pole.scale(-4.0), p2.scale(6.0), p3.scale(-4.0), p4];
        let b = (1.0 - decay).powi(GAMMATONE_ORDER as i32);
        let pole_mag = decay;
        let len = GAMMATONE_ORDER as f64 * GAMMATONE_DECAY_TOLERANCE.log10() / pole_mag.log10();
        let ir_len = (len.ceil() as usize).max(GAMMATONE_ORDER + 1);
        bands.push(GammatoneBand { b, a, ir_len });
    }
    Ok(bands)
}

/// Per-band level of one impulse response, in dB.
///
/// Runs the all-pole recursion for `ir.len() + ir_len - 1` samples (zero
/// padding, as in the reference kernel), takes `2 Re(y)`, optionally half-wave
/// rectifies, averages over the *original* impulse-response length and returns
/// `20 log10(sqrt(mean))`.  A silent band is floored at `f64::MIN_POSITIVE`
/// so the logarithm stays finite (a numerical guard, not a model constant).
fn gammatone_band_level_db(ir: &[f64], band: &GammatoneBand, halfwave_rectifier: bool) -> f64 {
    let total_len = ir.len() + band.ir_len - 1;
    let mut y1 = Complex::ZERO;
    let mut y2 = Complex::ZERO;
    let mut y3 = Complex::ZERO;
    let mut y4 = Complex::ZERO;
    let mut acc = 0.0;
    for n in 0..total_len {
        let x = ir.get(n).copied().unwrap_or(0.0);
        let mut y = Complex::new(band.b * x, 0.0);
        y = y.sub(band.a[0].mul(y1));
        y = y.sub(band.a[1].mul(y2));
        y = y.sub(band.a[2].mul(y3));
        y = y.sub(band.a[3].mul(y4));
        let value = 2.0 * y.re;
        if halfwave_rectifier {
            if value > 0.0 {
                acc += value;
            }
        } else {
            acc += value * value;
        }
        y4 = y3;
        y3 = y2;
        y2 = y1;
        y1 = y;
    }
    let rms = (acc / ir.len() as f64).sqrt().max(f64::MIN_POSITIVE);
    20.0 * rms.log10()
}

/// Next power of two greater than or equal to `n`.
fn next_pow2(n: usize) -> usize {
    let mut p = 1usize;
    while p < n {
        p <<= 1;
    }
    p.max(2)
}

/// Zero-phase Butterworth low-pass magnitude response, applied in the
/// frequency domain.
///
/// The 2023 paper low-passes each ear with a 10th-order causal Butterworth
/// filter before envelope extraction.  Both ears receive the same filter, so
/// the interaural envelope lag used by the ITD estimator is unaffected by the
/// filter's phase; applying the same magnitude response with zero phase is
/// therefore equivalent for this cue and avoids an IIR design.
fn butterworth_lowpass(
    x: &[f64],
    sample_rate_hz: f64,
    cutoff_hz: f64,
    order: usize,
    plan: &fft::FftPlan,
) -> Vec<f64> {
    let n = x.len();
    let nfft = plan.len();
    debug_assert_eq!(nfft, next_pow2(2 * n));
    let mut padded = vec![0.0; nfft];
    padded[..n].copy_from_slice(x);
    let mut scratch = vec![Complex::ZERO; nfft];
    let mut bins = vec![Complex::ZERO; nfft / 2 + 1];
    plan.rfft(&padded, &mut scratch, &mut bins);
    let nyquist = 0.5 * sample_rate_hz;
    let ulp_sabotage = itd_gain_ulp_sabotage();
    for (k, bin) in bins.iter_mut().enumerate() {
        let f = (k as f64 * sample_rate_hz / nfft as f64).min(nyquist);
        let ratio = f / cutoff_hz;
        let mut gain = 1.0 / (1.0 + ratio.powi(2 * order as i32)).sqrt();
        if ulp_sabotage {
            gain = f64::from_bits(gain.to_bits() ^ 1);
        }
        *bin = bin.scale(gain);
    }
    let mut filtered = vec![0.0; nfft];
    plan.irfft(&bins, &mut scratch, &mut filtered);
    filtered[..n].to_vec()
}

/// Analytic-signal envelope `|x + j H{x}|`.
fn analytic_envelope(x: &[f64], plan: &fft::FftPlan) -> Vec<f64> {
    let n = x.len();
    let nfft = plan.len();
    debug_assert_eq!(nfft, next_pow2(n));
    let mut padded = vec![0.0; nfft];
    padded[..n].copy_from_slice(x);
    let mut scratch = vec![Complex::ZERO; nfft];
    let mut bins = vec![Complex::ZERO; nfft / 2 + 1];
    plan.rfft(&padded, &mut scratch, &mut bins);
    let mut full = vec![Complex::ZERO; nfft];
    let half = nfft / 2;
    full[0] = bins[0];
    for k in 1..half {
        full[k] = bins[k].scale(2.0);
        full[nfft - k] = Complex::ZERO;
    }
    full[half] = bins[half];
    plan.inverse(&mut full);
    full[..n].iter().map(|c| c.norm()).collect()
}

/// The two plans one ITD estimate needs: the zero-phase low-pass transforms at
/// `next_pow2(2n)`, the analytic envelope at `next_pow2(n)`. Building each once
/// per estimate instead of once per `rfft`/`irfft` call is arithmetic-identical
/// — same twiddles, same butterflies, same operation order — and removes six
/// twiddle-table reconstructions per pair (each `cos`+`sin` per twiddle).
fn itd_plans(n: usize) -> (fft::FftPlan, fft::FftPlan) {
    if itd_envelope_plan_sabotage() {
        // Test-only: one plan size for both stages, which changes the
        // envelope's FFT length and therefore its rounding.
        let shared = fft::FftPlan::new(next_pow2(2 * n));
        return (shared.clone(), shared);
    }
    (
        fft::FftPlan::new(next_pow2(2 * n)),
        fft::FftPlan::new(next_pow2(n)),
    )
}

/// Lag in samples that maximises the cross-correlation of two envelopes.
///
/// Follows `scipy.signal.correlate(left, right, mode="full")`: a positive lag
/// means the left envelope is delayed with respect to the right one.
fn envelope_lag(left: &[f64], right: &[f64]) -> i64 {
    let n = left.len();
    let mut best_lag = 0i64;
    let mut best = f64::NEG_INFINITY;
    for lag in -(n as i64 - 1)..=(n as i64 - 1) {
        let mut acc = 0.0;
        if lag >= 0 {
            for i in lag as usize..n {
                acc += left[i] * right[i - lag as usize];
            }
        } else {
            let shift = (-lag) as usize;
            for i in 0..n - shift {
                acc += left[i] * right[i + shift];
            }
        }
        if acc.abs() > best {
            best = acc.abs();
            best_lag = lag;
        }
    }
    best_lag
}

/// ITD in seconds from a binaural impulse-response pair.
///
/// Low-pass at 3 kHz, Hilbert envelope per ear, then the lag of the envelope
/// cross-correlation peak (`MaxIACCe` in the reference code).
pub fn estimate_itd_seconds(
    left: &[f64],
    right: &[f64],
    sample_rate_hz: f64,
) -> LocalizationResult<f64> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(LocalizationError::InvalidSampleRate(sample_rate_hz));
    }
    if left.len() != right.len() || left.is_empty() {
        return Err(LocalizationError::LengthMismatch {
            what: "binaural impulse responses",
            expected: left.len(),
            got: right.len(),
        });
    }
    let (lowpass_plan, envelope_plan) = itd_plans(left.len());
    let left_lp = butterworth_lowpass(
        left,
        sample_rate_hz,
        ITD_LOWPASS_HZ,
        ITD_LOWPASS_ORDER,
        &lowpass_plan,
    );
    let right_lp = butterworth_lowpass(
        right,
        sample_rate_hz,
        ITD_LOWPASS_HZ,
        ITD_LOWPASS_ORDER,
        &lowpass_plan,
    );
    let left_env = analytic_envelope(&left_lp, &envelope_plan);
    let right_env = analytic_envelope(&right_lp, &envelope_plan);
    Ok(envelope_lag(&left_env, &right_env) as f64 / sample_rate_hz)
}

/// Perceptual ITD warp of Eq. 2 (2023 paper), in microseconds.
///
/// `x = sgn(itd) / b * ln(1 + b/a * |itd|)` with `a = 32.5 us`,
/// `b = 0.095`.  The argument is in seconds; the returned quantity is
/// dimensionless (the log term is dimensionless).
pub fn warped_itd(itd_seconds: f64) -> f64 {
    let a = ITD_WARP_A_SECONDS;
    let b = ITD_WARP_B;
    itd_seconds.signum() * ((a + b * itd_seconds.abs()).ln() - a.ln()) / b
}

/// Template-grid construction for a [`SpatialFeatures`] set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemplateGrid {
    /// Keep the measured directions.
    Measured,
    /// Interpolate onto `points` quasi-uniform Fibonacci-sphere directions.
    Fibonacci {
        /// Number of template directions.
        points: usize,
    },
}

impl TemplateGrid {
    /// The 2023 paper's template grid: 1500 quasi-uniform directions
    /// (4.5 degree nominal spacing), built here as a Fibonacci lattice.
    pub fn paper_2023() -> Self {
        Self::Fibonacci {
            points: DEFAULT_TEMPLATE_POINTS,
        }
    }

    /// The 2026 paper's template grid: 2,112 quasi-uniform directions at the
    /// paper's nominal 4 degree average spacing (Sec. 2.5).  The paper draws
    /// these from a spherical 64-design, whose point set is a data table
    /// rather than a closed-form construction; the same count is generated
    /// here as a Fibonacci lattice, as for [`Self::paper_2023`].
    pub fn paper_2026() -> Self {
        Self::Fibonacci {
            points: DEFAULT_TEMPLATE_POINTS_2026,
        }
    }
}

/// Cue set on a direction grid: the model's input or its template.
#[derive(Clone, Debug)]
pub struct SpatialFeatures {
    directions: Vec<[f64; 3]>,
    itd: Vec<f64>,
    ild_db: Vec<f64>,
    /// Magnitude profiles `[L bands..., R bands...]` per direction.  `None`
    /// when the cues were supplied directly in gradient form.
    monaural_mp_db: Option<Vec<f64>>,
    freqs_hz: Vec<f64>,
    cue: SpectralCue,
    features: Vec<f64>,
    n_features: usize,
}

impl SpatialFeatures {
    /// Extract the model's cues from binaural impulse responses.
    pub fn from_hrirs(hrirs: &BinauralHrirSet, config: &FeatureConfig) -> LocalizationResult<Self> {
        // The set's fields are public, so `new` is not the only way in.
        hrirs.validate_geometry()?;
        let (low_hz, high_hz) = config.spectral_range_hz;
        let freqs_hz = erb_space(low_hz, high_hz, DEFAULT_ERB_SPACING)?;
        let bands = gammatone_bands(&freqs_hz, hrirs.sample_rate_hz)?;
        let n_dirs = hrirs.len();
        let n_bands = bands.len();

        let reference = match config.level_reference {
            LevelReference::None => 1.0,
            LevelReference::Global => hrirs
                .left
                .iter()
                .chain(hrirs.right.iter())
                .flat_map(|ir| ir.iter())
                .fold(0.0f64, |acc, s| acc.max(s.abs())),
            LevelReference::Frontal => {
                let frontal = [1.0, 0.0, 0.0];
                let mut best = 0usize;
                let mut best_dot = f64::NEG_INFINITY;
                for (i, d) in hrirs.directions.iter().enumerate() {
                    let dot = d[0] * frontal[0] + d[1] * frontal[1] + d[2] * frontal[2];
                    if dot > best_dot {
                        best_dot = dot;
                        best = i;
                    }
                }
                hrirs.left[best]
                    .iter()
                    .chain(hrirs.right[best].iter())
                    .fold(0.0f64, |acc, s| acc.max(s.abs()))
            }
        };
        if !reference.is_finite() || reference <= 0.0 {
            return Err(LocalizationError::InvalidParameter(
                "level reference is zero",
            ));
        }

        let mut itd = Vec::with_capacity(n_dirs);
        let mut ild_db = Vec::with_capacity(n_dirs);
        let mut mp = Vec::with_capacity(n_dirs * 2 * n_bands);
        let mut left_norm = vec![0.0; hrirs.left[0].len()];
        let mut right_norm = vec![0.0; hrirs.left[0].len()];
        for (l, r) in hrirs.left.iter().zip(hrirs.right.iter()) {
            for (dst, src) in left_norm.iter_mut().zip(l.iter()) {
                *dst = src / reference;
            }
            for (dst, src) in right_norm.iter_mut().zip(r.iter()) {
                *dst = src / reference;
            }
            let raw = estimate_itd_seconds(&left_norm, &right_norm, hrirs.sample_rate_hz)?;
            itd.push(warped_itd(raw));
            let mean_l = left_norm.iter().map(|s| s * s).sum::<f64>() / l.len() as f64;
            let mean_r = right_norm.iter().map(|s| s * s).sum::<f64>() / r.len() as f64;
            ild_db.push(
                10.0 * (mean_l.max(f64::MIN_POSITIVE) / mean_r.max(f64::MIN_POSITIVE)).log10(),
            );
            for band in &bands {
                mp.push(gammatone_band_level_db(
                    &left_norm,
                    band,
                    config.halfwave_rectifier,
                ));
            }
            for band in &bands {
                mp.push(gammatone_band_level_db(
                    &right_norm,
                    band,
                    config.halfwave_rectifier,
                ));
            }
        }

        let features = build_feature_matrix(&itd, &ild_db, &mp, n_bands, config.spectral_cue);
        Ok(Self {
            directions: hrirs.directions.clone(),
            itd,
            ild_db,
            monaural_mp_db: Some(mp),
            freqs_hz,
            cue: config.spectral_cue,
            features,
            n_features: 2 + 2 * config.spectral_cue.features_per_ear(n_bands),
        })
    }

    /// Build a cue set directly from pre-computed model features.
    ///
    /// `monaural_db` holds the monaural cue vector for each direction
    /// (`[L..., R...]`), either magnitude profiles or gradients according to
    /// `cue`.
    pub fn from_cues(
        directions: Vec<[f64; 3]>,
        itd: Vec<f64>,
        ild_db: Vec<f64>,
        monaural_db: Vec<Vec<f64>>,
        cue: SpectralCue,
    ) -> LocalizationResult<Self> {
        if directions.is_empty() {
            return Err(LocalizationError::Empty);
        }
        let n = directions.len();
        if itd.len() != n || ild_db.len() != n || monaural_db.len() != n {
            return Err(length_mismatch(
                "cue rows",
                "cue rows",
                n,
                &[itd.len(), ild_db.len(), monaural_db.len()],
            ));
        }
        let width = monaural_db[0].len();
        if width == 0 {
            return Err(LocalizationError::Empty);
        }
        let mut dirs = Vec::with_capacity(n);
        let mut flat = Vec::with_capacity(n * width);
        let mut features = Vec::with_capacity(n * (2 + width));
        for (i, d) in directions.iter().enumerate() {
            dirs.push(
                normalize_unit(*d)
                    .ok_or(LocalizationError::InvalidParameter("zero direction vector"))?,
            );
            if monaural_db[i].len() != width {
                return Err(LocalizationError::LengthMismatch {
                    what: "monaural cue width",
                    expected: width,
                    got: monaural_db[i].len(),
                });
            }
            if itd[i].is_finite() && ild_db[i].is_finite() {
                features.push(itd[i]);
                features.push(ild_db[i]);
                features.extend_from_slice(&monaural_db[i]);
                flat.extend_from_slice(&monaural_db[i]);
            } else {
                return Err(LocalizationError::InvalidParameter("non-finite cue"));
            }
        }
        if flat.iter().any(|v| !v.is_finite()) {
            return Err(LocalizationError::InvalidParameter("non-finite cue"));
        }
        let mp = if cue == SpectralCue::MagnitudeProfiles {
            Some(flat)
        } else {
            None
        };
        Ok(Self {
            directions: dirs,
            itd,
            ild_db,
            monaural_mp_db: mp,
            freqs_hz: Vec::new(),
            cue,
            features,
            n_features: 2 + width,
        })
    }

    /// One unit direction per row.
    pub fn directions(&self) -> &[[f64; 3]] {
        &self.directions
    }

    /// Number of directions.
    pub fn n_directions(&self) -> usize {
        self.directions.len()
    }

    /// Feature dimension (2 interaural + monaural cues).
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Row-major `n_directions x n_features` feature matrix.
    pub fn features(&self) -> &[f64] {
        &self.features
    }

    /// One feature row.
    pub fn row(&self, index: usize) -> &[f64] {
        let f = self.n_features;
        &self.features[index * f..(index + 1) * f]
    }

    /// Warped ITD per direction.
    pub fn itd(&self) -> &[f64] {
        &self.itd
    }

    /// ILD in dB per direction.
    pub fn ild_db(&self) -> &[f64] {
        &self.ild_db
    }

    /// Magnitude profiles in dB, `[L bands..., R bands...]` per direction, if
    /// the cues retain them.
    pub fn monaural_mp_db(&self) -> Option<&[f64]> {
        self.monaural_mp_db.as_deref()
    }

    /// Gammatone centre frequencies, empty for [`Self::from_cues`].
    pub fn freqs_hz(&self) -> &[f64] {
        &self.freqs_hz
    }

    /// Monaural cue variant.
    pub fn cue(&self) -> SpectralCue {
        self.cue
    }

    /// Interpolate the cue fields onto a new direction grid.
    ///
    /// Follows `resample.py::resample_barumerli2023`: real spherical harmonics
    /// of order 15, Tikhonov weight 4 applied to orders three and above,
    /// solved as regularised normal equations on the measured directions.  The
    /// interpolated fields are the warped ITD, the ILD and the magnitude
    /// profiles in dB; gradients are recomputed after interpolation, as in the
    /// reference implementation.
    pub fn interpolate(&self, grid: TemplateGrid) -> LocalizationResult<Self> {
        let points = match grid {
            TemplateGrid::Measured => return Ok(self.clone()),
            TemplateGrid::Fibonacci { points } => points,
        };
        if points == 0 {
            return Err(LocalizationError::Empty);
        }
        self.interpolate_barumerli2023(&fibonacci_sphere(points))
    }

    /// The 2023 order-15 SH interpolation onto an explicit direction list.
    fn interpolate_barumerli2023(&self, out_dirs: &[[f64; 3]]) -> LocalizationResult<Self> {
        let points = out_dirs.len();
        let mp = self
            .monaural_mp_db
            .as_ref()
            .ok_or(LocalizationError::InterpolationUnavailable)?;
        let n = self.n_directions();
        let n_bands = mp.len() / (2 * n);
        let mut az_in = Vec::with_capacity(n);
        let mut el_in = Vec::with_capacity(n);
        for d in &self.directions {
            az_in.push(d[1].atan2(d[0]));
            el_in.push(d[2].clamp(-1.0, 1.0).asin());
        }
        let mut az_out = Vec::with_capacity(points);
        let mut el_out = Vec::with_capacity(points);
        for d in out_dirs {
            az_out.push(d[1].atan2(d[0]));
            el_out.push(d[2].clamp(-1.0, 1.0).asin());
        }
        let (y_in, orders) = real_sh_basis(&az_in, &el_in, TEMPLATE_SH_ORDER);
        let (y_out, _) = real_sh_basis(&az_out, &el_out, TEMPLATE_SH_ORDER);
        let n_coeff = (TEMPLATE_SH_ORDER + 1) * (TEMPLATE_SH_ORDER + 1);

        // Right-hand sides: ITD, ILD, left magnitude profiles, right ones.
        let width = 2 + 2 * n_bands;
        let mut rhs = vec![0.0; n_coeff * width];
        for d in 0..n {
            let row = &y_in[d * n_coeff..(d + 1) * n_coeff];
            let values: [f64; 2] = [self.itd[d], self.ild_db[d]];
            for (c, value) in values.iter().enumerate() {
                for (k, y) in row.iter().enumerate() {
                    rhs[k * width + c] += y * value;
                }
            }
            for c in 0..2 * n_bands {
                let value = mp[d * 2 * n_bands + c];
                for (k, y) in row.iter().enumerate() {
                    rhs[k * width + 2 + c] += y * value;
                }
            }
        }
        let mut gram = vec![0.0; n_coeff * n_coeff];
        for d in 0..n {
            let row = &y_in[d * n_coeff..(d + 1) * n_coeff];
            for i in 0..n_coeff {
                let yi = row[i];
                for j in i..n_coeff {
                    gram[i * n_coeff + j] += yi * row[j];
                }
            }
        }
        for i in 0..n_coeff {
            for j in 0..i {
                gram[i * n_coeff + j] = gram[j * n_coeff + i];
            }
        }
        // The reference builds `SIG = I` with `SIG[1:9, 1:9] = 0`, which damps
        // coefficient 0 (degree 0) and every degree >= 3 even though its own
        // comment says "ignoring the first three SH orders". This port follows
        // the stated intent — regularise degrees >= 3 only — because damping
        // the degree-0 term shrinks every constant magnitude-profile offset by
        // n / (n + lambda), a bias with no counterpart in the paper.
        for (k, &order) in orders.iter().enumerate() {
            if order >= 3 {
                gram[k * n_coeff + k] += TEMPLATE_SH_LAMBDA;
            }
        }
        solve_spd(&mut gram, n_coeff, &mut rhs, width)?;

        let mut itd_q = vec![0.0; points];
        let mut ild_q = vec![0.0; points];
        let mut mp_q = vec![0.0; points * 2 * n_bands];
        for q in 0..points {
            let row = &y_out[q * n_coeff..(q + 1) * n_coeff];
            let mut acc = vec![0.0; width];
            for (k, y) in row.iter().enumerate() {
                for (c, a) in acc.iter_mut().enumerate() {
                    *a += y * rhs[k * width + c];
                }
            }
            itd_q[q] = acc[0];
            ild_q[q] = acc[1];
            mp_q[q * 2 * n_bands..(q + 1) * 2 * n_bands].copy_from_slice(&acc[2..]);
        }
        let features = build_feature_matrix(&itd_q, &ild_q, &mp_q, n_bands, self.cue);
        Ok(Self {
            directions: out_dirs.to_vec(),
            itd: itd_q,
            ild_db: ild_q,
            monaural_mp_db: Some(mp_q),
            freqs_hz: self.freqs_hz.clone(),
            cue: self.cue,
            features,
            n_features: 2 + 2 * self.cue.features_per_ear(n_bands),
        })
    }

    /// Interpolate the cue fields onto a new direction grid with one of the
    /// 2026 paper's methods.
    ///
    /// [`TemplateInterpolation::Barumerli2023`] reproduces [`Self::interpolate`]
    /// exactly.  The other three methods are the two-step scheme of Barumerli
    /// et al. (2026), Sec. 2.5, sourced from `resample.py::resample_two_step`:
    ///
    /// 1. The sampling grid is completed below its minimum elevation by
    ///    mirroring every direction above `-elevation_min + 0.1 deg` across the
    ///    horizontal plane (`complement_sampling`).
    /// 2. The mirrored directions receive cues from a low-order SH expansion
    ///    (order chosen by the condition-number rule, at most 5) fitted on the
    ///    measured directions.
    /// 3. The completed grid is interpolated onto the template with either SH
    ///    at the largest admissible order, SH at fixed order 44, or
    ///    barycentric (VBAP) weights on the convex hull of the completed grid.
    pub fn interpolate_with(
        &self,
        grid: TemplateGrid,
        method: TemplateInterpolation,
        config: &TwoStepConfig,
    ) -> LocalizationResult<Self> {
        if method == TemplateInterpolation::Barumerli2023 {
            return self.interpolate(grid);
        }
        let points = match grid {
            TemplateGrid::Measured => return Ok(self.clone()),
            TemplateGrid::Fibonacci { points } => points,
        };
        if points == 0 {
            return Err(LocalizationError::Empty);
        }
        let out_dirs = fibonacci_sphere(points);
        self.interpolate_to(&out_dirs, method, config)
    }

    /// Interpolate onto an explicit direction list.
    ///
    /// Like [`Self::interpolate_with`] but the output grid is supplied
    /// directly, which is what a held-out reconstruction check needs.
    /// [`TemplateInterpolation::Barumerli2023`] interpolates to `out_dirs` with
    /// the 2023 order-15 method.  As in every other constructor, the grid is
    /// normalised to unit vectors; a zero direction is rejected.
    pub fn interpolate_to(
        &self,
        out_dirs: &[[f64; 3]],
        method: TemplateInterpolation,
        config: &TwoStepConfig,
    ) -> LocalizationResult<Self> {
        if out_dirs.is_empty() {
            return Err(LocalizationError::Empty);
        }
        let mut dirs = Vec::with_capacity(out_dirs.len());
        for direction in out_dirs {
            dirs.push(
                normalize_unit(*direction)
                    .ok_or(LocalizationError::InvalidParameter("zero direction vector"))?,
            );
        }
        if method == TemplateInterpolation::Barumerli2023 {
            return self.interpolate_barumerli2023(&dirs);
        }
        self.interpolate_two_step(&dirs, method, config)
    }

    /// The two-step interpolation of the 2026 paper onto `out_dirs`.
    fn interpolate_two_step(
        &self,
        out_dirs: &[[f64; 3]],
        method: TemplateInterpolation,
        config: &TwoStepConfig,
    ) -> LocalizationResult<Self> {
        let measured = CueMatrix::from_features(self)?;
        let (completed_dirs, mirrored_rows) = complement_sampling(&self.directions)?;
        let mut completed = measured;
        if !mirrored_rows.is_empty() {
            let order = find_max_order(
                &self.directions,
                config.stage1_max_order,
                config.condition_threshold,
                config.regularisation_coefficient,
            )?;
            let expansion = sh_transform(&self.directions, order, &completed, None)?;
            let mirrored_dirs: Vec<[f64; 3]> = mirrored_rows
                .iter()
                .map(|&row| completed_dirs[row])
                .collect();
            let low = expansion.evaluate(&mirrored_dirs)?;
            completed.append(&low)?;
        }
        let interpolated = match method {
            TemplateInterpolation::Sh => {
                let order = find_max_order(
                    &completed_dirs,
                    config.stage2_max_order,
                    config.condition_threshold,
                    config.regularisation_coefficient,
                )?;
                let expansion = sh_transform(
                    &completed_dirs,
                    order,
                    &completed,
                    Some(config.regularisation_coefficient),
                )?;
                expansion.evaluate(out_dirs)?
            }
            TemplateInterpolation::ShMax => {
                let expansion = sh_transform(
                    &completed_dirs,
                    config.shmax_order,
                    &completed,
                    Some(config.regularisation_coefficient),
                )?;
                expansion.evaluate(out_dirs)?
            }
            TemplateInterpolation::Barycentric => {
                let weights =
                    barycentric_weights(&completed_dirs, out_dirs, config.barycentric_norm)?;
                completed.apply_weights(out_dirs.len(), &weights)?
            }
            TemplateInterpolation::Barumerli2023 => {
                return Err(LocalizationError::InvalidParameter(
                    "barumerli2023 is a single-step method",
                ));
            }
        };
        Self::from_cue_matrix(
            out_dirs.to_vec(),
            &interpolated,
            self.freqs_hz.clone(),
            self.cue,
        )
    }

    /// Build a cue set from an interpolated [`CueMatrix`].
    fn from_cue_matrix(
        directions: Vec<[f64; 3]>,
        cues: &CueMatrix,
        freqs_hz: Vec<f64>,
        cue: SpectralCue,
    ) -> LocalizationResult<Self> {
        let n = cues.n_dirs;
        if n == 0 || cues.width < 3 || !(cues.width - 2).is_multiple_of(2) {
            return Err(LocalizationError::Empty);
        }
        let n_bands = (cues.width - 2) / 2;
        let mut itd = Vec::with_capacity(n);
        let mut ild_db = Vec::with_capacity(n);
        let mut mp = Vec::with_capacity(n * 2 * n_bands);
        for row in 0..n {
            let values = &cues.data[row * cues.width..(row + 1) * cues.width];
            itd.push(values[0]);
            ild_db.push(values[1]);
            mp.extend_from_slice(&values[2..]);
        }
        let features = build_feature_matrix(&itd, &ild_db, &mp, n_bands, cue);
        let n_features = features.len() / n;
        Ok(Self {
            directions,
            itd,
            ild_db,
            monaural_mp_db: Some(mp),
            freqs_hz,
            cue,
            features,
            n_features,
        })
    }

    /// One feature row per direction, as indices into this set.
    ///
    /// Useful for building the presented-target subset that the 2026 fitting
    /// pipeline ([`fit_listener`]) consumes.
    pub fn subset(&self, indices: &[usize]) -> LocalizationResult<Self> {
        if indices.is_empty() {
            return Err(LocalizationError::Empty);
        }
        let f = self.n_features;
        let mut directions = Vec::with_capacity(indices.len());
        let mut itd = Vec::with_capacity(indices.len());
        let mut ild_db = Vec::with_capacity(indices.len());
        let mut monaural = Vec::with_capacity(indices.len());
        for &index in indices {
            if index >= self.n_directions() {
                return Err(LocalizationError::LengthMismatch {
                    what: "subset index",
                    expected: self.n_directions(),
                    got: index,
                });
            }
            directions.push(self.directions[index]);
            itd.push(self.itd[index]);
            ild_db.push(self.ild_db[index]);
            monaural.push(self.row(index)[2..f].to_vec());
        }
        Self::from_cues(directions, itd, ild_db, monaural, self.cue)
    }
}

// ---------------------------------------------------------------------------
// Full-sphere template interpolation (Barumerli et al. 2026, Sec. 2.5)
// ---------------------------------------------------------------------------

/// Template interpolation method of Barumerli et al. (2026), Sec. 2.5.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemplateInterpolation {
    /// Single-step order-15 SH interpolation with Tikhonov weight 4 on orders
    /// three and above: the 2023 paper's method, kept unchanged for backward
    /// compatibility (`resample_barumerli2023`).
    Barumerli2023,
    /// Two-step interpolation; the second step uses SH at the largest order
    /// whose regularised Gram matrix has condition number at most
    /// [`TwoStepConfig::condition_threshold`].
    Sh,
    /// Two-step interpolation with the second step at fixed order 44.
    ShMax,
    /// Two-step interpolation with barycentric (VBAP) weights on the convex
    /// hull of the completed sampling grid.
    Barycentric,
}

impl TemplateInterpolation {
    /// Every method, in the order the 2026 paper introduces them.
    pub const ALL: [Self; 4] = [
        Self::Barumerli2023,
        Self::Sh,
        Self::ShMax,
        Self::Barycentric,
    ];

    /// The paper's name for the method.
    pub fn name(self) -> &'static str {
        match self {
            Self::Barumerli2023 => "barumerli2023",
            Self::Sh => "SH",
            Self::ShMax => "SHMAX",
            Self::Barycentric => "barycentric",
        }
    }
}

/// Settings of the 2026 two-step interpolation (Sec. 2.5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoStepConfig {
    /// Tikhonov weight on the Bau damping matrix `D_ii = 1 + n(n+1)`.
    pub regularisation_coefficient: f64,
    /// Upper bound on `cond(Y^T Y + lambda D)` used to select the SH order.
    pub condition_threshold: f64,
    /// Largest order tested on the measured grid for the mirror completion.
    pub stage1_max_order: usize,
    /// Largest order tested on the completed grid for
    /// [`TemplateInterpolation::Sh`].
    pub stage2_max_order: usize,
    /// Fixed order of [`TemplateInterpolation::ShMax`].
    pub shmax_order: usize,
    /// Gain normalisation of the barycentric weights: 1 sums the gains to one,
    /// 2 makes their Euclidean norm one.
    pub barycentric_norm: u8,
}

impl Default for TwoStepConfig {
    /// The 2026 paper's settings (Sec. 2.5 and `resample.py`).
    fn default() -> Self {
        Self {
            regularisation_coefficient: 1e-2,
            condition_threshold: 12.25,
            stage1_max_order: 5,
            stage2_max_order: 35,
            shmax_order: 44,
            barycentric_norm: 1,
        }
    }
}

/// Cue fields on a direction grid, as they are interpolated: warped ITD, ILD
/// and the `2 * n_bands` magnitude profiles.
#[derive(Clone, Debug)]
struct CueMatrix {
    n_dirs: usize,
    width: usize,
    data: Vec<f64>,
}

impl CueMatrix {
    fn from_features(features: &SpatialFeatures) -> LocalizationResult<Self> {
        let mp = features
            .monaural_mp_db
            .as_ref()
            .ok_or(LocalizationError::InterpolationUnavailable)?;
        let n_dirs = features.n_directions();
        if n_dirs == 0 {
            return Err(LocalizationError::Empty);
        }
        if mp.len() % (2 * n_dirs) != 0 {
            return Err(LocalizationError::LengthMismatch {
                what: "magnitude profiles (two ears)",
                expected: 2 * n_dirs,
                got: mp.len(),
            });
        }
        let n_bands = mp.len() / (2 * n_dirs);
        let width = 2 + 2 * n_bands;
        let mut data = vec![0.0; n_dirs * width];
        for row in 0..n_dirs {
            data[row * width] = features.itd[row];
            data[row * width + 1] = features.ild_db[row];
            data[row * width + 2..(row + 1) * width]
                .copy_from_slice(&mp[row * 2 * n_bands..(row + 1) * 2 * n_bands]);
        }
        Ok(Self {
            n_dirs,
            width,
            data,
        })
    }

    /// Append rows, which must have the same width.
    fn append(&mut self, other: &Self) -> LocalizationResult<()> {
        if other.width != self.width {
            return Err(LocalizationError::LengthMismatch {
                what: "cue-matrix width",
                expected: self.width,
                got: other.width,
            });
        }
        self.data.extend_from_slice(&other.data);
        self.n_dirs += other.n_dirs;
        Ok(())
    }

    /// Barycentric resampling: one row per output direction.
    fn apply_weights(
        &self,
        n_out: usize,
        weights: &[BarycentricWeights],
    ) -> LocalizationResult<Self> {
        if weights.len() != n_out {
            return Err(LocalizationError::LengthMismatch {
                what: "barycentric weights",
                expected: n_out,
                got: weights.len(),
            });
        }
        let mut data = vec![0.0; n_out * self.width];
        for (row, weight) in weights.iter().enumerate() {
            let out = &mut data[row * self.width..(row + 1) * self.width];
            for k in 0..3 {
                let source = weight.vertices[k];
                if source >= self.n_dirs {
                    return Err(LocalizationError::LengthMismatch {
                        what: "barycentric vertex",
                        expected: self.n_dirs,
                        got: source,
                    });
                }
                let gain = weight.gains[k];
                if gain == 0.0 {
                    continue;
                }
                let values = &self.data[source * self.width..(source + 1) * self.width];
                for (o, v) in out.iter_mut().zip(values.iter()) {
                    *o += gain * v;
                }
            }
        }
        Ok(Self {
            n_dirs: n_out,
            width: self.width,
            data,
        })
    }
}

/// Azimuth and elevation in radians for a direction grid.
fn sh_angles(directions: &[[f64; 3]]) -> LocalizationResult<(Vec<f64>, Vec<f64>)> {
    let mut azimuth = Vec::with_capacity(directions.len());
    let mut elevation = Vec::with_capacity(directions.len());
    for direction in directions {
        let u = checked_unit(*direction)?;
        azimuth.push(u[1].atan2(u[0]));
        elevation.push(u[2].clamp(-1.0, 1.0).asin());
    }
    Ok((azimuth, elevation))
}

/// Complete a sampling grid below its minimum elevation by mirroring.
///
/// Follows `resample.py::complement_sampling`: every direction whose elevation
/// exceeds `-min(elevation) + 0.1 deg` (0.0017 rad) is mirrored across the
/// horizontal plane, i.e. its `z` component is negated.  Returns the completed
/// grid (measured rows first, mirrored rows appended) and the row indices of
/// the mirrored points.
pub fn complement_sampling(
    directions: &[[f64; 3]],
) -> LocalizationResult<(Vec<[f64; 3]>, Vec<usize>)> {
    let mut completed: Vec<[f64; 3]> = Vec::with_capacity(directions.len());
    for d in directions {
        completed.push(checked_unit(*d)?);
    }
    let min_elevation = completed
        .iter()
        .map(|d| d[2].clamp(-1.0, 1.0).asin())
        .fold(f64::INFINITY, f64::min);
    let threshold = -min_elevation + 0.0017;
    let mut mirrored = Vec::new();
    for row in 0..completed.len() {
        let elevation = completed[row][2].clamp(-1.0, 1.0).asin();
        if elevation > threshold {
            let d = completed[row];
            mirrored.push(completed.len());
            completed.push([d[0], d[1], -d[2]]);
        }
    }
    Ok((completed, mirrored))
}

/// Eigenvalues of a symmetric matrix by Householder tridiagonalisation
/// (`tred2`) followed by the implicit QL algorithm (`tqli`).
fn symmetric_eigenvalues(matrix: &[f64], n: usize) -> LocalizationResult<Vec<f64>> {
    if matrix.len() != n * n || n == 0 {
        return Err(LocalizationError::LengthMismatch {
            what: "symmetric matrix",
            expected: n * n,
            got: matrix.len(),
        });
    }
    let mut a = matrix.to_vec();
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    tred2(&mut a, n, &mut d, &mut e);
    tqli(&mut d, &mut e, n, &mut a)?;
    Ok(d)
}

/// Householder reduction of a symmetric matrix to tridiagonal form.
///
/// Numerical Recipes `tred2`: on exit `d` holds the diagonal, `e` the
/// sub-diagonal (`e[0] = 0`) and `a` the accumulated orthogonal transform.
fn tred2(a: &mut [f64], n: usize, d: &mut [f64], e: &mut [f64]) {
    for i in 0..n {
        d[i] = a[(n - 1) * n + i];
    }
    for i in (1..n).rev() {
        let mut scale = 0.0;
        let mut h = 0.0;
        for value in d.iter().take(i) {
            scale += value.abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = a[(i - 1) * n + j];
                a[i * n + j] = 0.0;
                a[j * n + i] = 0.0;
            }
        } else {
            for value in d.iter_mut().take(i) {
                *value /= scale;
                h += *value * *value;
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            e[..i].fill(0.0);
            for j in 0..i {
                f = d[j];
                a[j * n + i] = f;
                g = e[j] + a[j * n + j] * f;
                for k in (j + 1)..i {
                    g += a[k * n + j] * d[k];
                    e[k] += a[k * n + j] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                f = d[j];
                g = e[j];
                for k in j..i {
                    a[k * n + j] -= f * e[k] + g * d[k];
                }
                d[j] = a[(i - 1) * n + j];
                a[i * n + j] = 0.0;
            }
        }
        d[i] = h;
    }
    for i in 0..(n - 1) {
        a[(n - 1) * n + i] = a[i * n + i];
        a[i * n + i] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = a[k * n + (i + 1)] / h;
            }
            for j in 0..=i {
                let mut g = 0.0;
                for k in 0..=i {
                    g += a[k * n + (i + 1)] * a[k * n + j];
                }
                for k in 0..=i {
                    a[k * n + j] -= g * d[k];
                }
            }
        }
        for k in 0..=i {
            a[k * n + (i + 1)] = 0.0;
        }
    }
    for j in 0..n {
        d[j] = a[(n - 1) * n + j];
        a[(n - 1) * n + j] = 0.0;
    }
    a[(n - 1) * n + (n - 1)] = 1.0;
    e[0] = 0.0;
}

/// Eigenvalues of a symmetric tridiagonal matrix by implicit QL iterations.
///
/// Numerical Recipes `tqli`; `z` must hold the transform from [`tred2`], whose
/// rows are rotated alongside the eigenvalues.
fn tqli(d: &mut [f64], e: &mut [f64], n: usize, z: &mut [f64]) -> LocalizationResult<()> {
    if n == 0 {
        return Err(LocalizationError::Empty);
    }
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() + dd == dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 50 {
                return Err(LocalizationError::SingularSystem);
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            let signed = if g >= 0.0 { r } else { -r };
            g = d[m] - d[l] + e[l] / (g + signed);
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            let mut early = false;
            let mut i = m;
            while i > l {
                i -= 1;
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    early = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for k in 0..n {
                    let f = z[k * n + (i + 1)];
                    z[k * n + (i + 1)] = s * z[k * n + i] + c * f;
                    z[k * n + i] = c * z[k * n + i] - s * f;
                }
            }
            if early {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    Ok(())
}

/// Condition number of a symmetric positive-definite matrix
/// (`lambda_max / lambda_min`, the 2-norm condition number `cond` in
/// `resample.py::find_max_order`).
fn condition_number(matrix: &[f64], n: usize) -> f64 {
    let Ok(values) = symmetric_eigenvalues(matrix, n) else {
        return f64::INFINITY;
    };
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for value in values {
        if value < low {
            low = value;
        }
        if value > high {
            high = value;
        }
    }
    if low.partial_cmp(&0.0) != Some(Ordering::Greater) || !high.is_finite() {
        f64::INFINITY
    } else {
        high / low
    }
}

/// Bau damping weight `1 + n(n+1)` for SH degree `n` (`build_bau_damping`).
fn bau_damping(order: usize) -> f64 {
    1.0 + (order * (order + 1)) as f64
}

/// Largest SH order at most `n_max` whose regularised Gram matrix has
/// condition number at most `condition_threshold`.
///
/// Follows `resample.py::find_max_order`: iterate `n = 1, 2, ...`; the Gram
/// matrix of the order-`n` basis is `Y_n^T Y_n + coefficient * D`, with
/// `D_ii = 1 + n_i(n_i+1)`; the first order whose condition number exceeds the
/// threshold ends the search and `n - 1` is returned (so 0 is possible).
pub fn find_max_order(
    directions: &[[f64; 3]],
    n_max: usize,
    condition_threshold: f64,
    regularisation_coefficient: f64,
) -> LocalizationResult<usize> {
    if directions.is_empty() {
        return Err(LocalizationError::Empty);
    }
    let (azimuth, elevation) = sh_angles(directions)?;
    let (y, orders) = real_sh_basis(&azimuth, &elevation, n_max);
    let n_dirs = directions.len();
    let n_coeff = (n_max + 1) * (n_max + 1);
    let mut gram = vec![0.0; n_coeff * n_coeff];
    let mut filled = 0usize;
    for n in 1..=n_max {
        let m = (n + 1) * (n + 1);
        for j in filled..m {
            for i in 0..=j {
                let mut sum = 0.0;
                for d in 0..n_dirs {
                    sum += y[d * n_coeff + i] * y[d * n_coeff + j];
                }
                gram[i * n_coeff + j] = sum;
                gram[j * n_coeff + i] = sum;
            }
        }
        filled = m;
        let mut block = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                block[i * m + j] = gram[i * n_coeff + j];
            }
            block[i * m + i] += regularisation_coefficient * bau_damping(orders[i]);
        }
        let condition = condition_number(&block, m);
        if condition.is_nan() || condition > condition_threshold {
            return Ok(n - 1);
        }
    }
    Ok(n_max)
}

/// A regularised SH expansion of a [`CueMatrix`].
struct ShExpansion {
    order: usize,
    width: usize,
    /// `(order+1)^2 x width`, row-major.
    coefficients: Vec<f64>,
}

/// Fit an SH expansion to cues on `directions`.
///
/// With `damping = None` this is the Moore-Penrose pseudo-inverse
/// (`solve_sh`); with `Some(lambda)` it solves
/// `(Y^T Y + lambda D) C = Y^T X` with the Bau damping
/// `D_ii = 1 + n_i(n_i+1)` (`resample_two_step`).  When the grid has fewer
/// directions than coefficients the equivalent dual system is solved instead,
/// which is the same minimum-norm (or Tikhonov) solution at lower cost.
fn sh_transform(
    directions: &[[f64; 3]],
    order: usize,
    cues: &CueMatrix,
    damping: Option<f64>,
) -> LocalizationResult<ShExpansion> {
    if directions.len() != cues.n_dirs {
        return Err(LocalizationError::LengthMismatch {
            what: "SH source directions",
            expected: cues.n_dirs,
            got: directions.len(),
        });
    }
    let (azimuth, elevation) = sh_angles(directions)?;
    let (y, orders) = real_sh_basis(&azimuth, &elevation, order);
    let n_dirs = directions.len();
    let n_coeff = (order + 1) * (order + 1);
    let width = cues.width;
    let weights: Vec<f64> = orders.iter().map(|&n| bau_damping(n)).collect();
    let mut coefficients = vec![0.0; n_coeff * width];
    // Solve the smaller side of the equivalent primal/dual pair: the normal
    // equations when over-determined, the dual system otherwise (the only
    // positive-definite form when there is no damping).
    let use_primal = n_dirs >= n_coeff;
    if use_primal {
        let mut gram = vec![0.0; n_coeff * n_coeff];
        for j in 0..n_coeff {
            for i in 0..=j {
                let mut sum = 0.0;
                for d in 0..n_dirs {
                    sum += y[d * n_coeff + i] * y[d * n_coeff + j];
                }
                gram[i * n_coeff + j] = sum;
                gram[j * n_coeff + i] = sum;
            }
        }
        if let Some(lambda) = damping {
            for i in 0..n_coeff {
                gram[i * n_coeff + i] += lambda * weights[i];
            }
        }
        let mut rhs = vec![0.0; n_coeff * width];
        for d in 0..n_dirs {
            let values = &cues.data[d * width..(d + 1) * width];
            for k in 0..n_coeff {
                let value = y[d * n_coeff + k];
                for c in 0..width {
                    rhs[k * width + c] += value * values[c];
                }
            }
        }
        solve_spd(&mut gram, n_coeff, &mut rhs, width)?;
        coefficients = rhs;
    } else {
        // Dual form: C = S^-1 A^T (A A^T + lambda I)^-1 X with A = Y S^-1.
        let mut system = vec![0.0; n_dirs * n_dirs];
        for j in 0..n_dirs {
            for i in 0..=j {
                let mut sum = 0.0;
                for k in 0..n_coeff {
                    let scale = if damping.is_some() { weights[k] } else { 1.0 };
                    sum += y[i * n_coeff + k] * y[j * n_coeff + k] / scale;
                }
                system[i * n_dirs + j] = sum;
                system[j * n_dirs + i] = sum;
            }
        }
        if let Some(lambda) = damping {
            for i in 0..n_dirs {
                system[i * n_dirs + i] += lambda;
            }
        }
        let mut beta = cues.data.clone();
        solve_spd(&mut system, n_dirs, &mut beta, width)?;
        for k in 0..n_coeff {
            let scale = if damping.is_some() { weights[k] } else { 1.0 };
            for c in 0..width {
                let mut sum = 0.0;
                for d in 0..n_dirs {
                    sum += y[d * n_coeff + k] * beta[d * width + c];
                }
                coefficients[k * width + c] = sum / scale;
            }
        }
    }
    Ok(ShExpansion {
        order,
        width,
        coefficients,
    })
}

impl ShExpansion {
    /// Evaluate the expansion at `directions`.
    fn evaluate(&self, directions: &[[f64; 3]]) -> LocalizationResult<CueMatrix> {
        let (azimuth, elevation) = sh_angles(directions)?;
        let (y, _) = real_sh_basis(&azimuth, &elevation, self.order);
        let n_coeff = (self.order + 1) * (self.order + 1);
        let width = self.width;
        let mut data = vec![0.0; directions.len() * width];
        for row in 0..directions.len() {
            let out = &mut data[row * width..(row + 1) * width];
            for k in 0..n_coeff {
                let value = y[row * n_coeff + k];
                if value == 0.0 {
                    continue;
                }
                let coefficients = &self.coefficients[k * width..(k + 1) * width];
                for (o, c) in out.iter_mut().zip(coefficients.iter()) {
                    *o += value * c;
                }
            }
        }
        Ok(CueMatrix {
            n_dirs: directions.len(),
            width,
            data,
        })
    }
}

/// Barycentric (VBAP) weights of one output direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarycentricWeights {
    /// Row indices of the three sampling directions that form the chosen hull
    /// facet.
    pub vertices: [usize; 3],
    /// Non-negative gains of the three vertices, normalised according to the
    /// requested norm.
    pub gains: [f64; 3],
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn subtract(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// One facet of the convex hull with its outside-point set.
struct HullFace {
    vertices: [usize; 3],
    normal: [f64; 3],
    point: [f64; 3],
    outside: Vec<usize>,
    dead: bool,
}

impl HullFace {
    /// Build an outward-oriented facet from three vertex indices.
    fn new(points: &[[f64; 3]], vertices: [usize; 3], interior: [f64; 3]) -> Option<Self> {
        let mut vertices = vertices;
        let mut normal = cross(
            subtract(points[vertices[1]], points[vertices[0]]),
            subtract(points[vertices[2]], points[vertices[0]]),
        );
        let length = norm(normal);
        if !length.is_finite() || length < 1e-14 {
            return None;
        }
        normal = [normal[0] / length, normal[1] / length, normal[2] / length];
        if dot(subtract(interior, points[vertices[0]]), normal) > 0.0 {
            normal = [-normal[0], -normal[1], -normal[2]];
            vertices.swap(1, 2);
        }
        Some(Self {
            vertices,
            normal,
            point: points[vertices[0]],
            outside: Vec::new(),
            dead: false,
        })
    }

    /// Signed distance of `p` from the facet plane, positive outside.
    fn distance(&self, p: [f64; 3]) -> f64 {
        dot(subtract(p, self.point), self.normal)
    }
}

/// An initial tetrahedron for the hull, or `None` if the points are coplanar.
fn initial_tetrahedron(points: &[[f64; 3]]) -> Option<[usize; 4]> {
    let mut extremes = [0usize; 6];
    for axis in 0..3 {
        let mut low = 0usize;
        let mut high = 0usize;
        for (i, p) in points.iter().enumerate() {
            if p[axis] < points[low][axis] {
                low = i;
            }
            if p[axis] > points[high][axis] {
                high = i;
            }
        }
        extremes[2 * axis] = low;
        extremes[2 * axis + 1] = high;
    }
    let mut pair = (0usize, 0usize);
    let mut best = 0.0;
    for a in 0..6 {
        for b in (a + 1)..6 {
            let d = subtract(points[extremes[a]], points[extremes[b]]);
            let d2 = dot(d, d);
            if d2 > best {
                best = d2;
                pair = (extremes[a], extremes[b]);
            }
        }
    }
    if best < 1e-24 {
        return None;
    }
    let (i0, i1) = pair;
    let mut i2 = usize::MAX;
    let mut best_area = 1e-12;
    for (i, p) in points.iter().enumerate() {
        let area = norm(cross(
            subtract(points[i1], points[i0]),
            subtract(*p, points[i0]),
        ));
        if area > best_area {
            best_area = area;
            i2 = i;
        }
    }
    if i2 == usize::MAX {
        return None;
    }
    let mut i3 = usize::MAX;
    let mut best_height = 1e-12;
    for (i, p) in points.iter().enumerate() {
        let plane = cross(
            subtract(points[i1], points[i0]),
            subtract(points[i2], points[i0]),
        );
        let length = norm(plane);
        if length == 0.0 {
            continue;
        }
        let height = dot(subtract(*p, points[i0]), plane).abs() / length;
        if height > best_height {
            best_height = height;
            i3 = i;
        }
    }
    if i3 == usize::MAX {
        return None;
    }
    Some([i0, i1, i2, i3])
}

/// Convex hull of a 3-D point set as outward-oriented triangles (QuickHull).
fn convex_hull_triangles(points: &[[f64; 3]]) -> LocalizationResult<Vec<[usize; 3]>> {
    if points.len() < 4 {
        return Err(LocalizationError::InterpolationUnavailable);
    }
    const EPS: f64 = 1e-10;
    let tetrahedron =
        initial_tetrahedron(points).ok_or(LocalizationError::InterpolationUnavailable)?;
    let interior = [
        (points[tetrahedron[0]][0]
            + points[tetrahedron[1]][0]
            + points[tetrahedron[2]][0]
            + points[tetrahedron[3]][0])
            / 4.0,
        (points[tetrahedron[0]][1]
            + points[tetrahedron[1]][1]
            + points[tetrahedron[2]][1]
            + points[tetrahedron[3]][1])
            / 4.0,
        (points[tetrahedron[0]][2]
            + points[tetrahedron[1]][2]
            + points[tetrahedron[2]][2]
            + points[tetrahedron[3]][2])
            / 4.0,
    ];
    let mut faces = Vec::with_capacity(points.len() * 2);
    for triangle in [[0usize, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]] {
        let vertices = [
            tetrahedron[triangle[0]],
            tetrahedron[triangle[1]],
            tetrahedron[triangle[2]],
        ];
        let face = HullFace::new(points, vertices, interior)
            .ok_or(LocalizationError::InterpolationUnavailable)?;
        faces.push(face);
    }
    for (i, p) in points.iter().enumerate() {
        if tetrahedron.contains(&i) {
            continue;
        }
        for face in faces.iter_mut() {
            if face.distance(*p) > EPS {
                face.outside.push(i);
                break;
            }
        }
    }
    let mut guard = 0usize;
    loop {
        guard += 1;
        if guard > 4 * points.len() + 64 {
            return Err(LocalizationError::InterpolationUnavailable);
        }
        let mut chosen_face = usize::MAX;
        let mut chosen_point = 0usize;
        let mut farthest = EPS;
        for (index, face) in faces.iter().enumerate() {
            if face.dead {
                continue;
            }
            for &row in &face.outside {
                let distance = face.distance(points[row]);
                if distance > farthest {
                    farthest = distance;
                    chosen_face = index;
                    chosen_point = row;
                }
            }
        }
        if chosen_face == usize::MAX {
            break;
        }
        let apex = points[chosen_point];
        let mut visible: Vec<usize> = faces
            .iter()
            .enumerate()
            .filter(|(_, face)| !face.dead && face.distance(apex) > EPS)
            .map(|(index, _)| index)
            .collect();
        if visible.is_empty() {
            visible.push(chosen_face);
        }
        let mut edges: Vec<(usize, usize)> = Vec::with_capacity(visible.len() * 3);
        for &index in &visible {
            let v = faces[index].vertices;
            edges.push((v[0], v[1]));
            edges.push((v[1], v[2]));
            edges.push((v[2], v[0]));
        }
        let mut horizon: Vec<(usize, usize)> = Vec::new();
        for &(a, b) in &edges {
            if !edges.iter().any(|&(c, d)| c == b && d == a) {
                horizon.push((a, b));
            }
        }
        let mut created = Vec::with_capacity(horizon.len());
        for &(a, b) in &horizon {
            let face = HullFace::new(points, [a, b, chosen_point], interior)
                .ok_or(LocalizationError::InterpolationUnavailable)?;
            created.push(face);
        }
        let mut orphans = Vec::new();
        for &index in &visible {
            orphans.append(&mut faces[index].outside);
            faces[index].dead = true;
        }
        for row in orphans {
            if row == chosen_point {
                continue;
            }
            for face in created.iter_mut() {
                if face.distance(points[row]) > EPS {
                    face.outside.push(row);
                    break;
                }
            }
        }
        faces.extend(created);
    }
    Ok(faces
        .iter()
        .filter(|face| !face.dead)
        .map(|face| face.vertices)
        .collect())
}

/// Invert the matrix whose **columns** are `a`, `b`, `c`, row-major.
fn invert_columns(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<[f64; 9]> {
    let determinant = dot(a, cross(b, c));
    if !determinant.is_finite() || determinant.abs() < 1e-14 {
        return None;
    }
    let inv = 1.0 / determinant;
    // Rows of the inverse are the cross products of the other two columns.
    let row0 = cross(b, c);
    let row1 = cross(c, a);
    let row2 = cross(a, b);
    Some([
        row0[0] * inv,
        row0[1] * inv,
        row0[2] * inv,
        row1[0] * inv,
        row1[1] * inv,
        row1[2] * inv,
        row2[0] * inv,
        row2[1] * inv,
        row2[2] * inv,
    ])
}

fn mat3_vec(m: &[f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

/// Barycentric (VBAP) weights of `out_directions` on the convex hull of
/// `grid`.
///
/// Follows `utils.py::vbap_interpolate`: for every output direction, every
/// hull facet is solved for its three gains, the facet with the largest
/// smallest gain is kept, negative gains are clamped to zero and the gains are
/// normalised (`norm = 1` sums them to one, `norm = 2` gives unit Euclidean
/// norm).  If clamping leaves all gains at zero, which the reference would turn
/// into `NaN` by dividing by zero, the largest gain is set to one instead.
pub fn barycentric_weights(
    grid: &[[f64; 3]],
    out_directions: &[[f64; 3]],
    norm: u8,
) -> LocalizationResult<Vec<BarycentricWeights>> {
    if norm != 1 && norm != 2 {
        return Err(LocalizationError::InvalidParameter(
            "barycentric norm must be 1 or 2",
        ));
    }
    let triangles = convex_hull_triangles(grid)?;
    let mut facets = Vec::with_capacity(triangles.len());
    for triangle in triangles {
        if let Some(inverse) =
            invert_columns(grid[triangle[0]], grid[triangle[1]], grid[triangle[2]])
        {
            facets.push((triangle, inverse));
        }
    }
    if facets.is_empty() {
        return Err(LocalizationError::InterpolationUnavailable);
    }
    let mut weights = Vec::with_capacity(out_directions.len());
    for &source in out_directions {
        let source = checked_unit(source)?;
        let mut best = 0usize;
        let mut best_minimum = f64::NEG_INFINITY;
        let mut best_gains = [0.0; 3];
        for (index, (_, inverse)) in facets.iter().enumerate() {
            let gains = mat3_vec(inverse, source);
            let minimum = gains[0].min(gains[1]).min(gains[2]);
            if minimum > best_minimum {
                best_minimum = minimum;
                best = index;
                best_gains = gains;
            }
        }
        let mut gains = [
            best_gains[0].max(0.0),
            best_gains[1].max(0.0),
            best_gains[2].max(0.0),
        ];
        let sum: f64 = gains.iter().sum();
        if sum.partial_cmp(&1e-12) != Some(Ordering::Greater) {
            let mut largest = 0usize;
            for k in 1..3 {
                if best_gains[k] > best_gains[largest] {
                    largest = k;
                }
            }
            gains = [0.0; 3];
            gains[largest] = 1.0;
        } else if norm == 1 {
            for gain in gains.iter_mut() {
                *gain /= sum;
            }
        } else {
            let length = (gains[0] * gains[0] + gains[1] * gains[1] + gains[2] * gains[2]).sqrt();
            for gain in gains.iter_mut() {
                *gain /= length;
            }
        }
        weights.push(BarycentricWeights {
            vertices: facets[best].0,
            gains,
        });
    }
    Ok(weights)
}

/// Build the row-major feature matrix from flat magnitude profiles.
fn build_feature_matrix(
    itd: &[f64],
    ild_db: &[f64],
    monaural_mp_db: &[f64],
    n_bands: usize,
    cue: SpectralCue,
) -> Vec<f64> {
    let n = itd.len();
    let per_ear = cue.features_per_ear(n_bands);
    debug_assert_eq!(monaural_mp_db.len(), n * 2 * n_bands);
    let mut out = Vec::with_capacity(n * (2 + 2 * per_ear));
    for d in 0..n {
        out.push(itd[d]);
        out.push(ild_db[d]);
        let row = &monaural_mp_db[d * 2 * n_bands..(d + 1) * 2 * n_bands];
        match cue {
            SpectralCue::MagnitudeProfiles => out.extend_from_slice(row),
            SpectralCue::PositiveGradients => {
                for ear in 0..2 {
                    let base = ear * n_bands;
                    for b in 0..per_ear {
                        out.push((row[base + b + 1] - row[base + b]).max(0.0));
                    }
                }
            }
        }
    }
    out
}

/// Quasi-uniform Fibonacci-sphere directions.
fn fibonacci_sphere(points: usize) -> Vec<[f64; 3]> {
    let golden_angle = PI * (1.0 + 5.0f64.sqrt());
    (0..points)
        .map(|i| {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / points as f64;
            let radius = (1.0 - z * z).max(0.0).sqrt();
            let azimuth = (i as f64 * golden_angle) % (2.0 * PI);
            [radius * azimuth.cos(), radius * azimuth.sin(), z]
        })
        .collect()
}

/// Real spherical-harmonic basis up to `order`, row-major.
///
/// Returns the `(n_dirs, (order+1)^2)` matrix and the SH order of each
/// column.  The basis is orthonormal over the sphere (`sqrt(2)` on the
/// non-zonal terms), matching the convention the Tikhonov weight in the
/// reference implementation was chosen for; per-column signs are irrelevant
/// to the regularised fit.
fn real_sh_basis(
    azimuth_rad: &[f64],
    elevation_rad: &[f64],
    order: usize,
) -> (Vec<f64>, Vec<usize>) {
    let n_coeff = (order + 1) * (order + 1);
    let mut orders = Vec::with_capacity(n_coeff);
    for n in 0..=order {
        for _ in -(n as i64)..=(n as i64) {
            orders.push(n);
        }
    }
    let mut factorial = vec![1.0f64; 2 * order + 1];
    for k in 1..factorial.len() {
        factorial[k] = factorial[k - 1] * k as f64;
    }
    let n_dirs = azimuth_rad.len();
    let mut out = vec![0.0; n_dirs * n_coeff];
    let mut p = vec![0.0f64; (order + 1) * (order + 1)];
    for d in 0..n_dirs {
        let az = azimuth_rad[d];
        let x = elevation_rad[d].sin().clamp(-1.0, 1.0);
        let sin_el = (1.0 - x * x).max(0.0).sqrt();
        // Associated Legendre functions P_n^m(x), row-major by n*(n+1)/2+m.
        let index = |n: usize, m: usize| n * (n + 1) / 2 + m;
        p[index(0, 0)] = 1.0;
        for m in 1..=order {
            // P_m^m = -(2m-1) sqrt(1-x^2) P_{m-1}^{m-1} (Condon-Shortley).
            p[index(m, m)] = -(2.0 * m as f64 - 1.0) * sin_el * p[index(m - 1, m - 1)];
        }
        for m in 0..order {
            // P_{m+1}^m = (2m+1) x P_m^m.
            p[index(m + 1, m)] = (2.0 * m as f64 + 1.0) * x * p[index(m, m)];
        }
        for m in 0..=order {
            for n in (m + 2)..=order {
                // P_n^m = ((2n-1) x P_{n-1}^m - (n+m-1) P_{n-2}^m)/(n-m).
                p[index(n, m)] = ((2.0 * n as f64 - 1.0) * x * p[index(n - 1, m)]
                    - (n as f64 + m as f64 - 1.0) * p[index(n - 2, m)])
                    / (n as f64 - m as f64);
            }
        }
        for n in 0..=order {
            let base = n * n;
            let norm0 = ((2.0 * n as f64 + 1.0) / (4.0 * PI)).sqrt();
            // m = 0 column.
            out[d * n_coeff + base + n] = norm0 * p[index(n, 0)];
            for m in 1..=n {
                let norm = ((2.0 * n as f64 + 1.0) / (4.0 * PI) * factorial[n - m]
                    / factorial[n + m])
                    .sqrt()
                    * 2.0f64.sqrt();
                let value = norm * p[index(n, m)];
                let m_az = m as f64 * az;
                out[d * n_coeff + base + n - m] = value * m_az.cos();
                out[d * n_coeff + base + n + m] = value * m_az.sin();
            }
        }
    }
    (out, orders)
}

/// Solve `A X = B` for symmetric positive-definite `A` (row-major `n x n`)
/// and `nrhs` right-hand sides stored row-major in `b` (`n x nrhs`).
fn solve_spd(a: &mut [f64], n: usize, b: &mut [f64], nrhs: usize) -> LocalizationResult<()> {
    // Cholesky decomposition in place (lower triangle).
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(LocalizationError::SingularSystem);
                }
                a[i * n + i] = sum.sqrt();
            } else {
                a[i * n + j] = sum / a[j * n + j];
            }
        }
    }
    // Forward/back substitution for each right-hand side.
    for rhs in 0..nrhs {
        for i in 0..n {
            let mut sum = b[i * nrhs + rhs];
            for k in 0..i {
                sum -= a[i * n + k] * b[k * nrhs + rhs];
            }
            b[i * nrhs + rhs] = sum / a[i * n + i];
        }
        for i in (0..n).rev() {
            let mut sum = b[i * nrhs + rhs];
            for k in (i + 1)..n {
                sum -= a[k * n + i] * b[k * nrhs + rhs];
            }
            b[i * nrhs + rhs] = sum / a[i * n + i];
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Model parameters
// ---------------------------------------------------------------------------

/// One fitted parameter set from Table 1 of the 2023 paper.
///
/// `sigma_mon_db` is the monaural spectral noise; the table header prints its
/// unit as "deg", but the paper text (Sec. 2.1.1) and the reference
/// implementation define it in dB.  `sigma_itd` is not part of Table 1: the
/// paper fixes it at 0.569 (Sec. 2.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Table1Row {
    /// Monaural cue variant the parameters were fitted with.
    pub cue: SpectralCue,
    /// Listener identifier.
    pub subject: &'static str,
    /// Elevation-prior width in degrees.
    pub sigma_prior_deg: f64,
    /// ILD noise in dB.
    pub sigma_ild_db: f64,
    /// Monaural spectral noise in dB.
    pub sigma_mon_db: f64,
    /// Motor-noise circular standard deviation in degrees.
    pub sigma_motor_deg: f64,
}

/// Table 1 of Barumerli et al. (2023), reproduced verbatim.
pub const TABLE1_2023: [Table1Row; 10] = [
    Table1Row {
        cue: SpectralCue::MagnitudeProfiles,
        subject: "NH12",
        sigma_prior_deg: 11.50,
        sigma_ild_db: 0.50,
        sigma_mon_db: 3.40,
        sigma_motor_deg: 8.50,
    },
    Table1Row {
        cue: SpectralCue::MagnitudeProfiles,
        subject: "NH15",
        sigma_prior_deg: 10.00,
        sigma_ild_db: 0.50,
        sigma_mon_db: 3.20,
        sigma_motor_deg: 14.27,
    },
    Table1Row {
        cue: SpectralCue::MagnitudeProfiles,
        subject: "NH16",
        sigma_prior_deg: 11.50,
        sigma_ild_db: 1.00,
        sigma_mon_db: 3.60,
        sigma_motor_deg: 11.00,
    },
    Table1Row {
        cue: SpectralCue::MagnitudeProfiles,
        subject: "NH17",
        sigma_prior_deg: 11.50,
        sigma_ild_db: 0.50,
        sigma_mon_db: 4.10,
        sigma_motor_deg: 14.30,
    },
    Table1Row {
        cue: SpectralCue::MagnitudeProfiles,
        subject: "NH18",
        sigma_prior_deg: 11.50,
        sigma_ild_db: 1.00,
        sigma_mon_db: 6.50,
        sigma_motor_deg: 14.00,
    },
    Table1Row {
        cue: SpectralCue::PositiveGradients,
        subject: "NH12",
        sigma_prior_deg: 11.50,
        sigma_ild_db: 0.50,
        sigma_mon_db: 1.10,
        sigma_motor_deg: 8.50,
    },
    Table1Row {
        cue: SpectralCue::PositiveGradients,
        subject: "NH15",
        sigma_prior_deg: 11.00,
        sigma_ild_db: 0.50,
        sigma_mon_db: 1.25,
        sigma_motor_deg: 14.30,
    },
    Table1Row {
        cue: SpectralCue::PositiveGradients,
        subject: "NH16",
        sigma_prior_deg: 11.50,
        sigma_ild_db: 1.00,
        sigma_mon_db: 1.25,
        sigma_motor_deg: 11.50,
    },
    Table1Row {
        cue: SpectralCue::PositiveGradients,
        subject: "NH17",
        sigma_prior_deg: 11.50,
        sigma_ild_db: 1.00,
        sigma_mon_db: 1.60,
        sigma_motor_deg: 14.00,
    },
    Table1Row {
        cue: SpectralCue::PositiveGradients,
        subject: "NH18",
        sigma_prior_deg: 11.50,
        sigma_ild_db: 1.00,
        sigma_mon_db: 2.10,
        sigma_motor_deg: 15.00,
    },
];

/// Sensory, prior and motor-noise parameters of the model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelParameters {
    /// Warped-ITD noise (dimensionless).  Fixed at 0.569 by the paper.
    pub sigma_itd: f64,
    /// ILD noise in dB.
    pub sigma_ild_db: f64,
    /// Monaural spectral noise in dB.
    pub sigma_mon_db: f64,
    /// Elevation-prior width in degrees.
    pub sigma_prior_deg: f64,
    /// Motor-noise circular standard deviation in degrees.
    pub sigma_motor_deg: f64,
}

impl ModelParameters {
    /// The ITD noise fixed by the 2023 paper (Sec. 2.2).
    pub const SIGMA_ITD: f64 = 0.569;

    /// The subject-NH16 GP parameter set of Table 1, used for the published
    /// polar-gain example.
    pub const fn barumerli2023_nh16_gp() -> Self {
        Self {
            sigma_itd: Self::SIGMA_ITD,
            sigma_ild_db: 1.00,
            sigma_mon_db: 1.25,
            sigma_prior_deg: 11.50,
            sigma_motor_deg: 11.50,
        }
    }

    /// Look up one of the ten Table 1 rows.
    pub fn from_table1(cue: SpectralCue, subject: &str) -> Option<Self> {
        TABLE1_2023
            .iter()
            .find(|row| row.cue == cue && row.subject == subject)
            .map(|row| Self {
                sigma_itd: Self::SIGMA_ITD,
                sigma_ild_db: row.sigma_ild_db,
                sigma_mon_db: row.sigma_mon_db,
                sigma_prior_deg: row.sigma_prior_deg,
                sigma_motor_deg: row.sigma_motor_deg,
            })
    }

    /// Check that every parameter is finite and positive.
    pub fn validate(&self) -> LocalizationResult<()> {
        let values = [
            self.sigma_itd,
            self.sigma_ild_db,
            self.sigma_mon_db,
            self.sigma_prior_deg,
            self.sigma_motor_deg,
        ];
        if values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(LocalizationError::InvalidParameter(
                "model sigmas must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Direction prior of Eq. 11 (2023 paper).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Prior {
    /// Flat prior over template directions.
    Uniform,
    /// `exp(-epsilon^2 / (2 sigma^2))` on the standard spherical elevation.
    Horizontal {
        /// Prior width in degrees.
        sigma_deg: f64,
    },
}

impl Prior {
    /// The paper's prior, with the width from a parameter set.
    pub fn from_parameters(parameters: &ModelParameters) -> Self {
        Self::Horizontal {
            sigma_deg: parameters.sigma_prior_deg,
        }
    }
}

// ---------------------------------------------------------------------------
// Modified Bessel functions and von Mises-Fisher motor noise
// ---------------------------------------------------------------------------

/// Modified Bessel functions `I0(x)` and `I1(x)` by their power series.
fn bessel_i0_i1(x: f64) -> (f64, f64) {
    let q = 0.25 * x * x;
    let mut term0 = 1.0;
    let mut term1 = 0.5 * x;
    let mut sum0 = 1.0;
    let mut sum1 = term1;
    for k in 1..600 {
        term0 *= q / (k as f64 * k as f64);
        term1 *= q / (k as f64 * (k as f64 + 1.0));
        sum0 += term0;
        sum1 += term1;
        if term0.abs() + term1.abs() < 1e-17 * (sum0 + sum1).abs() {
            break;
        }
    }
    (sum0, sum1)
}

/// `I1(kappa)/I0(kappa)`, the mean resultant length of a vMF.
fn bessel_ratio(kappa: f64) -> f64 {
    if kappa <= 0.0 {
        return 0.0;
    }
    if kappa <= 300.0 {
        let (i0, i1) = bessel_i0_i1(kappa);
        i1 / i0
    } else {
        // DLMF 10.40.1 ratio expansion through the kappa^-3 term:
        // I1/I0 = 1 - 1/(2k) - 1/(8k^2) - 1/(8k^3) + O(k^-4), free of overflow.
        let inv = 1.0 / kappa;
        1.0 - 0.5 * inv - 0.125 * inv * inv - 0.125 * inv * inv * inv
    }
}

/// Von Mises-Fisher concentration for a circular standard deviation in
/// degrees, from `I1(kappa)/I0(kappa) = exp(-sigma^2/2)`.
pub fn kappa_from_sigma_deg(sigma_deg: f64) -> f64 {
    if !sigma_deg.is_finite() || sigma_deg <= 0.0 {
        return f64::INFINITY;
    }
    if sigma_deg >= 180.0 {
        return 1e-6;
    }
    let sigma_rad = sigma_deg.to_radians();
    let target = (-0.5 * sigma_rad * sigma_rad).exp();
    if target > 0.9995 {
        // Newton iteration on the asymptotic ratio.
        let mut kappa = 1.0 / (2.0 * (1.0 - target));
        for _ in 0..50 {
            let r = bessel_ratio(kappa);
            let derivative = 1.0 - r * r - r / kappa;
            if derivative.abs() < 1e-12 {
                break;
            }
            let step = (r - target) / derivative;
            kappa = (kappa - step).max(1e-9);
            if step.abs() < 1e-12 * kappa {
                break;
            }
        }
        return kappa;
    }
    // I1/I0 increases from 0 at kappa = 0 towards 1.
    let mut lo = 1e-9f64;
    let mut hi = 1.0e4f64;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if bessel_ratio(mid) > target {
            hi = mid;
        } else {
            lo = mid;
        }
        if hi - lo < 1e-12 * mid {
            break;
        }
    }
    0.5 * (lo + hi)
}

/// Circular standard deviation in degrees for a vMF concentration.
pub fn sigma_deg_from_kappa(kappa: f64) -> f64 {
    if kappa <= 1e-6 {
        return 180.0;
    }
    let r = bessel_ratio(kappa).clamp(f64::MIN_POSITIVE, 1.0);
    (-2.0 * r.ln()).sqrt().to_degrees()
}

/// Draw one von Mises-Fisher sample around `mean` with concentration `kappa`.
///
/// Rubinstein (1981) / Fisher, Lewis & Embleton (1987) tangent-rotation
/// algorithm, as in `utils.py::scatter_von_mises`.
pub fn sample_von_mises_fisher(mean: [f64; 3], kappa: f64, rng: &mut SplitMix64) -> [f64; 3] {
    if !kappa.is_finite() || kappa <= 0.0 {
        return normalize_unit(mean).unwrap_or([1.0, 0.0, 0.0]);
    }
    let mu = normalize_unit(mean).unwrap_or([1.0, 0.0, 0.0]);
    let u = rng.next_f64().max(1e-300);
    let psi = 2.0 * PI * rng.next_f64();
    // x = 1 + ln(u + (1-u) exp(-2 kappa)) / kappa, stable for large kappa.
    let x = (1.0 + (u + (1.0 - u) * (-2.0 * kappa).exp()).ln() / kappa).clamp(-1.0, 1.0);
    let s = (1.0 - x * x).max(0.0).sqrt();
    let y = [psi.cos() * s, psi.sin() * s, x];
    // Rodrigues rotation of +z onto mu.
    let axis = [-mu[1], mu[0], 0.0];
    let sin_theta = (axis[0] * axis[0] + axis[1] * axis[1]).sqrt();
    if sin_theta <= f64::EPSILON {
        return if mu[2] >= 0.0 {
            y
        } else {
            [y[0], -y[1], -y[2]]
        };
    }
    let k = [axis[0] / sin_theta, axis[1] / sin_theta, 0.0];
    let cos_theta = mu[2];
    let k_dot_y = k[0] * y[0] + k[1] * y[1];
    let cross = [
        k[1] * y[2] - k[2] * y[1],
        k[2] * y[0] - k[0] * y[2],
        k[0] * y[1] - k[1] * y[0],
    ];
    [
        y[0] * cos_theta + cross[0] * sin_theta + k[0] * k_dot_y * (1.0 - cos_theta),
        y[1] * cos_theta + cross[1] * sin_theta + k[1] * k_dot_y * (1.0 - cos_theta),
        y[2] * cos_theta + cross[2] * sin_theta + k[2] * k_dot_y * (1.0 - cos_theta),
    ]
}

// ---------------------------------------------------------------------------
// Bayesian inference
// ---------------------------------------------------------------------------

/// One simulated localisation trial.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimulatedResponse {
    /// Row index of the target direction.
    pub target_index: usize,
    /// Repetition index.
    pub repetition: usize,
    /// MAP estimate before motor noise.
    pub internal: [f64; 3],
    /// Pointing response after motor noise.
    pub response: [f64; 3],
}

/// A template set with the pre-computed terms of the diagonal Gaussian
/// likelihood.
#[derive(Clone, Debug)]
pub struct LocalizationModel {
    templates: SpatialFeatures,
    parameters: ModelParameters,
    prior: Prior,
    inv_var: Vec<f64>,
    scaled: Vec<f64>,
    bias: Vec<f64>,
}

impl LocalizationModel {
    /// Build a model from templates, parameters and a prior.
    pub fn new(
        templates: SpatialFeatures,
        parameters: ModelParameters,
        prior: Prior,
    ) -> LocalizationResult<Self> {
        parameters.validate()?;
        if templates.n_directions() == 0 {
            return Err(LocalizationError::Empty);
        }
        let f = templates.n_features();
        let mut inv_var = Vec::with_capacity(f);
        inv_var.push(1.0 / (parameters.sigma_itd * parameters.sigma_itd));
        inv_var.push(1.0 / (parameters.sigma_ild_db * parameters.sigma_ild_db));
        for _ in 2..f {
            inv_var.push(1.0 / (parameters.sigma_mon_db * parameters.sigma_mon_db));
        }
        let n = templates.n_directions();
        let mut scaled = Vec::with_capacity(n * f);
        let mut bias = Vec::with_capacity(n);
        for t in 0..n {
            let row = templates.row(t);
            let mut half_norm = 0.0;
            for (k, value) in row.iter().enumerate() {
                scaled.push(value * inv_var[k]);
                half_norm += 0.5 * value * value * inv_var[k];
            }
            let log_prior = match prior {
                Prior::Uniform => 0.0,
                Prior::Horizontal { sigma_deg } => {
                    if !sigma_deg.is_finite() || sigma_deg <= 0.0 {
                        return Err(LocalizationError::InvalidParameter(
                            "prior sigma must be positive",
                        ));
                    }
                    let elevation = spherical_elevation_deg(templates.directions()[t]);
                    -0.5 * (elevation / sigma_deg).powi(2)
                }
            };
            bias.push(log_prior - half_norm);
        }
        Ok(Self {
            templates,
            parameters,
            prior,
            inv_var,
            scaled,
            bias,
        })
    }

    /// The template cue set.
    pub fn templates(&self) -> &SpatialFeatures {
        &self.templates
    }

    /// The parameters in use.
    pub fn parameters(&self) -> ModelParameters {
        self.parameters
    }

    /// The prior in use.
    pub fn prior(&self) -> Prior {
        self.prior
    }

    /// Normalised log-posterior over the templates for one noisy feature row.
    pub fn log_posterior(&self, noisy: &[f64], out: &mut [f64]) -> LocalizationResult<()> {
        let f = self.templates.n_features();
        if noisy.len() != f {
            return Err(LocalizationError::FeatureDimensionMismatch {
                expected: f,
                got: noisy.len(),
            });
        }
        let n = self.templates.n_directions();
        if out.len() != n {
            return Err(LocalizationError::LengthMismatch {
                what: "posterior output",
                expected: n,
                got: out.len(),
            });
        }
        let mut max = f64::NEG_INFINITY;
        for t in 0..n {
            let row = &self.scaled[t * f..(t + 1) * f];
            let mut score = self.bias[t];
            for k in 0..f {
                score += noisy[k] * row[k];
            }
            out[t] = score;
            if score > max {
                max = score;
            }
        }
        let mut sum = 0.0;
        for value in out.iter() {
            sum += (*value - max).exp();
        }
        let log_sum = max + sum.ln();
        for value in out.iter_mut() {
            // `value` still holds the raw score; subtracting the log
            // normaliser directly keeps every entry finite instead of
            // underflowing through `exp` and back (which would turn any
            // posterior below e^-745 into `-inf`).
            *value -= log_sum;
        }
        Ok(())
    }

    /// MAP template index for one noisy feature row.
    pub fn map_index(&self, noisy: &[f64]) -> LocalizationResult<usize> {
        let f = self.templates.n_features();
        if noisy.len() != f {
            return Err(LocalizationError::FeatureDimensionMismatch {
                expected: f,
                got: noisy.len(),
            });
        }
        let n = self.templates.n_directions();
        let mut best = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for t in 0..n {
            let row = &self.scaled[t * f..(t + 1) * f];
            let mut score = self.bias[t];
            for k in 0..f {
                score += noisy[k] * row[k];
            }
            if score > best_score {
                best_score = score;
                best = t;
            }
        }
        Ok(best)
    }

    /// Simulate localisation of every target direction.
    ///
    /// `repetitions` noisy percepts are drawn per target; each is mapped to the
    /// MAP template direction (Eq. 12) and optionally scattered by von
    /// Mises-Fisher motor noise (Eq. 13).
    pub fn simulate(
        &self,
        targets: &SpatialFeatures,
        repetitions: usize,
        motor_noise: bool,
        seed: u64,
    ) -> LocalizationResult<Vec<SimulatedResponse>> {
        let f = self.templates.n_features();
        if targets.n_features() != f {
            return Err(LocalizationError::FeatureDimensionMismatch {
                expected: f,
                got: targets.n_features(),
            });
        }
        if repetitions == 0 || targets.n_directions() == 0 {
            return Err(LocalizationError::Empty);
        }
        let kappa = if motor_noise {
            kappa_from_sigma_deg(self.parameters.sigma_motor_deg)
        } else {
            0.0
        };
        let mut rng = SplitMix64::new(seed);
        let mut noisy = vec![0.0; f];
        let mut out = Vec::with_capacity(targets.n_directions() * repetitions);
        for target in 0..targets.n_directions() {
            let row = targets.row(target);
            for repetition in 0..repetitions {
                for k in 0..f {
                    noisy[k] = row[k] + self.inv_var[k].sqrt().recip() * rng.next_normal();
                }
                let index = self.map_index(&noisy)?;
                let internal = self.templates.directions()[index];
                let response = if motor_noise {
                    normalize_unit(sample_von_mises_fisher(internal, kappa, &mut rng))
                        .unwrap_or(internal)
                } else {
                    internal
                };
                out.push(SimulatedResponse {
                    target_index: target,
                    repetition,
                    internal,
                    response,
                });
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Two-stage maximum-likelihood fitting (Barumerli et al. 2026, Sec. 2.2, 3.3)
// ---------------------------------------------------------------------------
//
// The reference implementation optimises Eq. 13 with pyBADS (Acerbi & Ma
// 2017), a MADS variant that interpolates the objective with a Gaussian
// process and uses the surrogate to propose search steps.  The paper names the
// optimiser and gives `tol_mesh = 1e-2`; the GP hyperpriors, the acquisition
// rule and the randomised poll ordering are internal to the `pybads` package
// and appear neither in the paper nor in the released fitting code, so they
// are not reproduced here.  What is implemented is the deterministic part of
// the same algorithm: a mesh-adaptive pattern search in log-parameter space
// with the paper's mesh tolerance.  Every other element of the procedure --
// the two stages, the likelihoods, the parameter bounds, the initialisation
// grid and the log/tau parametrisation -- follows the paper and the reference
// code exactly.

/// One observed localisation trial.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalizationTrial {
    /// Row index into the presented-target cue set.
    pub target_index: usize,
    /// Pointing response as a direction vector in the listener frame.
    pub response: [f64; 3],
}

/// Stage-1 motor-noise settings (2026 paper, Eq. 12).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorNoiseConfig {
    /// Monte Carlo repetitions per trial (reference: 200).
    pub repetitions: usize,
    /// Seed of the percept-noise draws (reference: 42).
    pub seed: u64,
    /// Warped-ITD noise, fixed at 0.569 by the 2023 and 2026 papers.
    pub sigma_itd: f64,
    /// ILD noise in dB, fixed at 1.0 by the reference fitting code.
    pub sigma_ild_db: f64,
    /// Trials whose target lateral angle exceeds this are discarded
    /// (reference: 30 degrees, for numerical stability).
    pub lateral_limit_deg: f64,
}

impl Default for MotorNoiseConfig {
    fn default() -> Self {
        Self {
            repetitions: 200,
            seed: 42,
            sigma_itd: ModelParameters::SIGMA_ITD,
            sigma_ild_db: 1.0,
            lateral_limit_deg: 30.0,
        }
    }
}

/// Result of the stage-1 motor-noise estimate (Eq. 12).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorNoiseEstimate {
    /// Fitted von Mises concentration (NaN when fewer than three trials
    /// survive the lateral filter, as in the reference).
    pub kappa_motor: f64,
    /// Circular standard deviation in degrees.
    pub sigma_motor_deg: f64,
    /// Trials retained after the lateral filter.
    pub n_trials: usize,
}

/// `log I0(kappa)` without overflow for large `kappa`.
fn log_bessel_i0(kappa: f64) -> f64 {
    if kappa <= 300.0 {
        bessel_i0_i1(kappa).0.ln()
    } else {
        // I0(k) ~ e^k / sqrt(2 pi k) (1 + 1/(8k) + 9/(128 k^2) + ...)
        let inv = 1.0 / kappa;
        kappa - 0.5 * (std::f64::consts::TAU * kappa).ln()
            + (1.0 + 0.125 * inv + (9.0 / 128.0) * inv * inv).ln()
    }
}

/// Brent's bounded scalar minimiser -- the algorithm behind
/// `scipy.optimize.minimize_scalar(method = "bounded")`, which the reference
/// `fit_kappa_ml` uses.  `xatol` matches SciPy's default absolute tolerance.
fn brent_min_bounded<F>(mut objective: F, mut a: f64, mut b: f64, xatol: f64) -> f64
where
    F: FnMut(f64) -> f64,
{
    const CGOLD: f64 = 0.381_966_011_250_105;
    let mut x = a + CGOLD * (b - a);
    let mut w = x;
    let mut v = x;
    let mut fx = objective(x);
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0f64;
    let mut e = 0.0f64;
    for _ in 0..500 {
        let xm = 0.5 * (a + b);
        let tol1 = 1e-12 * x.abs() + 1e-12;
        let tol2 = 2.0 * tol1;
        if (b - a).abs() <= xatol {
            break;
        }
        let mut golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let q0 = (x - v) * (fx - fw);
            let mut p = (x - v) * q0 - (x - w) * r;
            let mut q = 2.0 * (q0 - r);
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u = x + d;
                if (u - a) < tol2 || (b - u) < tol2 {
                    d = if xm >= x { tol1 } else { -tol1 };
                }
                golden = false;
            }
        }
        if golden {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else if d > 0.0 {
            x + tol1
        } else {
            x - tol1
        };
        let fu = objective(u);
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    x
}

/// Negative log-likelihood of a von Mises with Monte Carlo predictions
/// (Eq. 12), averaged over the repetitions with the log-sum-exp trick.
///
/// `responses` and `estimates` are lateral angles in degrees, as returned by
/// [`interaural_polar_deg`]; the von Mises kernel consumes their difference in
/// radians, like the reference `fitting.py::von_mises_loglik_mc`, whose
/// `pyfar` lateral angles are radians.
fn von_mises_negloglik_mc(
    kappa: f64,
    responses: &[f64],
    estimates: &[f64],
    repetitions: usize,
) -> f64 {
    let log_c = -std::f64::consts::TAU.ln() - log_bessel_i0(kappa);
    let mut total = 0.0;
    for (index, &response) in responses.iter().enumerate() {
        let row = &estimates[index * repetitions..(index + 1) * repetitions];
        let mut max = f64::NEG_INFINITY;
        for &estimate in row {
            let log_pdf = log_c + kappa * (response - estimate).to_radians().cos();
            if log_pdf > max {
                max = log_pdf;
            }
        }
        let mut sum = 0.0;
        for &estimate in row {
            sum += (log_c + kappa * (response - estimate).to_radians().cos() - max).exp();
        }
        total += max + (sum / repetitions as f64).ln();
    }
    -total
}

/// Stage-1 motor-noise estimation from ITD + ILD only (2026 paper, Eq. 12).
///
/// For every trial, `repetitions` noisy ITD/ILD percepts are drawn from the
/// target cues and mapped to the most likely template direction; the von Mises
/// concentration of the observed lateral angles around those predictions is
/// then fitted by bounded maximum likelihood over `kappa in [0.1, 1000]`.
/// Trials with `|target lateral| > lateral_limit_deg` are discarded, as in the
/// reference.
pub fn estimate_motor_noise(
    templates: &SpatialFeatures,
    targets: &SpatialFeatures,
    trials: &[LocalizationTrial],
    config: &MotorNoiseConfig,
) -> LocalizationResult<MotorNoiseEstimate> {
    if templates.n_directions() == 0 || targets.n_directions() == 0 || trials.is_empty() {
        return Err(LocalizationError::Empty);
    }
    if config.repetitions == 0 {
        return Err(LocalizationError::InvalidParameter(
            "motor-noise repetitions",
        ));
    }
    if !(config.sigma_itd.is_finite() && config.sigma_itd > 0.0)
        || !(config.sigma_ild_db.is_finite() && config.sigma_ild_db > 0.0)
        || !config.lateral_limit_deg.is_finite()
    {
        return Err(LocalizationError::InvalidParameter("motor-noise sigmas"));
    }
    let template_itd = templates.itd();
    let template_ild = templates.ild_db();
    let template_lateral: Vec<f64> = templates
        .directions()
        .iter()
        .map(|direction| interaural_polar_deg(*direction).0)
        .collect();
    let repetitions = config.repetitions;
    let mut rng = SplitMix64::new(config.seed);
    let mut responses = Vec::with_capacity(trials.len());
    let mut estimates = vec![0.0; trials.len() * repetitions];
    let mut keep = Vec::with_capacity(trials.len());
    for (trial_index, trial) in trials.iter().enumerate() {
        if trial.target_index >= targets.n_directions() {
            return Err(LocalizationError::LengthMismatch {
                what: "trial target index",
                expected: targets.n_directions(),
                got: trial.target_index,
            });
        }
        let target_itd = targets.itd()[trial.target_index];
        let target_ild = targets.ild_db()[trial.target_index];
        let response = normalize_unit(trial.response)
            .ok_or(LocalizationError::InvalidParameter("response direction"))?;
        let (response_lateral, _) = interaural_polar_deg(response);
        for repetition in 0..repetitions {
            let noisy_itd = target_itd + config.sigma_itd * rng.next_normal();
            let noisy_ild = target_ild + config.sigma_ild_db * rng.next_normal();
            let mut best = 0usize;
            let mut best_score = f64::NEG_INFINITY;
            for (template, (&itd, &ild)) in template_itd.iter().zip(template_ild).enumerate() {
                let itd_diff = (itd - noisy_itd) / config.sigma_itd;
                let ild_diff = (ild - noisy_ild) / config.sigma_ild_db;
                let score = -(itd_diff * itd_diff + ild_diff * ild_diff);
                if score > best_score {
                    best_score = score;
                    best = template;
                }
            }
            estimates[trial_index * repetitions + repetition] = template_lateral[best];
        }
        let (target_lateral, _) = interaural_polar_deg(targets.directions()[trial.target_index]);
        responses.push(response_lateral);
        keep.push(target_lateral.abs() <= config.lateral_limit_deg);
    }
    let mut kept_responses = Vec::new();
    let mut kept_estimates = Vec::new();
    for (trial_index, &kept) in keep.iter().enumerate() {
        if kept {
            kept_responses.push(responses[trial_index]);
            kept_estimates.extend_from_slice(
                &estimates[trial_index * repetitions..(trial_index + 1) * repetitions],
            );
        }
    }
    let n_trials = kept_responses.len();
    if n_trials < 3 {
        return Ok(MotorNoiseEstimate {
            kappa_motor: f64::NAN,
            sigma_motor_deg: f64::NAN,
            n_trials,
        });
    }
    let kappa = brent_min_bounded(
        |value| von_mises_negloglik_mc(value, &kept_responses, &kept_estimates, repetitions),
        0.1,
        1000.0,
        1e-5,
    );
    Ok(MotorNoiseEstimate {
        kappa_motor: kappa,
        sigma_motor_deg: sigma_deg_from_kappa(kappa),
        n_trials,
    })
}

/// One free parameter of the stage-2 likelihood (Eq. 13).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitParameter {
    /// ILD noise in dB.
    SigmaIld,
    /// Monaural spectral noise in dB.
    SigmaSpectral,
    /// Motor-noise von Mises-Fisher concentration.
    KappaMotor,
    /// Elevation-prior width, fitted as the precision
    /// `tau = 1 / sigma_prior^2` for a better optimisation landscape.
    SigmaPrior,
}

/// Lower / plausible-lower / plausible-upper / upper bounds, the reference's
/// `lb`, `plb`, `pub` and `ub`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParameterBounds {
    /// Hard lower bound.
    pub lower: f64,
    /// Plausible lower bound.
    pub plausible_lower: f64,
    /// Plausible upper bound.
    pub plausible_upper: f64,
    /// Hard upper bound.
    pub upper: f64,
}

/// Round to a fixed number of decimals, as Python's `round` does in
/// `DEFAULT_PARAM_BOUNDS`.
fn round_to(value: f64, decimals: i32) -> f64 {
    let scale = 10f64.powi(decimals);
    (value * scale).round() / scale
}

/// `numpy.linspace(low, high, points)`, including its `points == 1` behaviour
/// of returning the lower edge.
fn linspace(low: f64, high: f64, points: usize) -> Vec<f64> {
    if points <= 1 {
        return vec![low];
    }
    (0..points)
        .map(|index| low + (high - low) * index as f64 / (points - 1) as f64)
        .collect()
}

impl FitParameter {
    /// Parameter name used by the reference implementation.
    pub fn name(self) -> &'static str {
        match self {
            Self::SigmaIld => "sigma_ild",
            Self::SigmaSpectral => "sigma_spectral",
            Self::KappaMotor => "kappa_motor",
            Self::SigmaPrior => "sigma_prior",
        }
    }

    /// Bounds of the reference `DEFAULT_PARAM_BOUNDS`.  The optimiser works in
    /// log space; for [`Self::SigmaPrior`] the bounds are on the precision
    /// `tau`, not on the width.
    pub fn bounds(self) -> ParameterBounds {
        match self {
            Self::SigmaIld => ParameterBounds {
                lower: 0.1,
                plausible_lower: 0.5,
                plausible_upper: 3.0,
                upper: 50.0,
            },
            Self::SigmaSpectral => ParameterBounds {
                lower: 0.1,
                plausible_lower: 1.0,
                plausible_upper: 10.0,
                upper: 50.0,
            },
            Self::KappaMotor => ParameterBounds {
                lower: round_to(kappa_from_sigma_deg(80.0), 4),
                plausible_lower: round_to(kappa_from_sigma_deg(40.0), 4),
                plausible_upper: round_to(kappa_from_sigma_deg(5.0), 4),
                upper: round_to(kappa_from_sigma_deg(2.0), 4),
            },
            Self::SigmaPrior => ParameterBounds {
                lower: round_to(1.0 / (179.9 * 179.9), 6),
                plausible_lower: 0.0004,
                plausible_upper: 0.04,
                upper: 1.0,
            },
        }
    }

    /// Default value in the optimiser's parametrisation (`sigma_prior` as
    /// `tau`), from the reference `DEFAULT_PARAMS`.
    fn default_value(self) -> f64 {
        match self {
            Self::SigmaIld => DEFAULT_FIT_SIGMA_ILD_DB,
            Self::SigmaSpectral => DEFAULT_FIT_SIGMA_MON_DB,
            Self::KappaMotor => default_kappa_motor(),
            Self::SigmaPrior => 1.0 / (DEFAULT_FIT_SIGMA_PRIOR_DEG * DEFAULT_FIT_SIGMA_PRIOR_DEG),
        }
    }

    /// Initialisation grid in log space.  The reference builds
    /// `linspace(10, 15, n)` for the spectral noise and
    /// `linspace(1/50^2, 1/40^2, n)` for the prior precision; the other
    /// parameters are not gridded and start at their default value.
    fn log_grid(self, points: usize) -> Vec<f64> {
        let points = points.max(1);
        let values = match self {
            Self::SigmaSpectral => linspace(10.0, 15.0, points),
            Self::SigmaPrior => linspace(1.0 / 50.0f64.powi(2), 1.0 / 40.0f64.powi(2), points),
            _ => vec![self.default_value()],
        };
        values.into_iter().map(f64::ln).collect()
    }
}

/// Default ILD noise of the fitting pipeline in dB (reference `DEFAULT_PARAMS`).
pub const DEFAULT_FIT_SIGMA_ILD_DB: f64 = 1.0;
/// Default monaural spectral noise in dB.
pub const DEFAULT_FIT_SIGMA_MON_DB: f64 = 10.0;
/// Default elevation-prior width in degrees.
pub const DEFAULT_FIT_SIGMA_PRIOR_DEG: f64 = 40.0;

/// Default motor-noise concentration, `sigma_to_kappa(15 deg)`.
pub fn default_kappa_motor() -> f64 {
    kappa_from_sigma_deg(15.0)
}

/// Values held fixed during a stage-2 fit.  `None` falls back to the reference
/// defaults: `sigma_ild = 1 dB`, `sigma_spectral = 10 dB`,
/// `kappa_motor = sigma_to_kappa(15 deg)`, `sigma_prior = 40 deg`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FitOverrides {
    /// ILD noise in dB.
    pub sigma_ild_db: Option<f64>,
    /// Monaural spectral noise in dB.
    pub sigma_mon_db: Option<f64>,
    /// Motor-noise concentration.
    pub kappa_motor: Option<f64>,
    /// Elevation-prior width in degrees.
    pub sigma_prior_deg: Option<f64>,
}

impl FitOverrides {
    /// Resolved value in the optimiser's parametrisation; `SigmaPrior`
    /// resolves to the precision `tau`.
    fn resolve(&self, parameter: FitParameter) -> f64 {
        match parameter {
            FitParameter::SigmaIld => self.sigma_ild_db.unwrap_or(DEFAULT_FIT_SIGMA_ILD_DB),
            FitParameter::SigmaSpectral => self.sigma_mon_db.unwrap_or(DEFAULT_FIT_SIGMA_MON_DB),
            FitParameter::KappaMotor => self.kappa_motor.unwrap_or_else(default_kappa_motor),
            FitParameter::SigmaPrior => {
                1.0 / self
                    .sigma_prior_deg
                    .unwrap_or(DEFAULT_FIT_SIGMA_PRIOR_DEG)
                    .powi(2)
            }
        }
    }
}

/// Stage-2 settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitConfig {
    /// Monte Carlo repetitions per likelihood evaluation (reference: 200).
    pub repetitions: usize,
    /// Initialisation grid points per parameter (reference: 1).
    pub grid_points: usize,
    /// Fix `sigma_ild` at 1 dB and fit only the spectral and prior noise, the
    /// configuration the paper recommends.
    pub fix_sigma_ild: bool,
    /// Mesh tolerance of the pattern search (paper: `tol_mesh = 1e-2`).
    pub tol_mesh: f64,
    /// Evaluation cap of the pattern search.
    pub max_evaluations: usize,
    /// Seed of the percept noise inside the likelihood.
    pub seed: u64,
    /// Stage-1 settings used by [`fit_listener`].
    pub motor: MotorNoiseConfig,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            repetitions: 200,
            grid_points: 1,
            fix_sigma_ild: true,
            tol_mesh: 1e-2,
            max_evaluations: 400,
            seed: 0,
            motor: MotorNoiseConfig::default(),
        }
    }
}

/// Result of a stage-2 fit.
#[derive(Clone, Debug, PartialEq)]
pub struct FittedListener {
    /// Fitted parameters; `sigma_motor_deg` is `kappa_to_sigma(kappa_motor)`.
    pub parameters: ModelParameters,
    /// Fitted motor concentration (held fixed in [`fit_listener`]).
    pub kappa_motor: f64,
    /// Negative log-likelihood at the optimum.
    pub nll: f64,
    /// Best negative log-likelihood on the initialisation grid.
    pub nll_initial: f64,
    /// Number of trials used.
    pub n_trials: usize,
    /// Objective evaluations spent.
    pub n_evaluations: usize,
    /// Parameters that were free.
    pub params_fitted: Vec<FitParameter>,
}

/// Bayesian Information Criterion of Eq. 14:
/// `BIC = k ln(N) - 2 ln L`, with `k` free parameters, `N` trials and
/// `nll = -ln L` the negative log-likelihood at the estimate.
///
/// The 2026 paper (Sec. 2.2.3) uses BIC to compare model variants fitted to
/// the same data; [`FittedListener::bic`] evaluates it for a fit produced by
/// [`fit_listener`] or [`fit_listener_partial`].
pub fn bic(nll: f64, n_free_parameters: usize, n_trials: usize) -> f64 {
    n_free_parameters as f64 * (n_trials as f64).ln() + 2.0 * nll
}

impl FittedListener {
    /// Eq. 14 evaluated at this fit: every parameter in
    /// [`Self::params_fitted`] counts as free, the rest are held fixed.
    pub fn bic(&self) -> f64 {
        bic(self.nll, self.params_fitted.len(), self.n_trials)
    }
}

/// Log-normalisation constant of the 3-D von Mises-Fisher distribution,
/// written to avoid the `sinh` overflow (reference `negloglik`).
fn von_mises_fisher_log_constant(kappa: f64) -> f64 {
    if kappa < 1e-6 {
        -(4.0 * PI).ln()
    } else if kappa > 500.0 {
        kappa.ln() - (4.0 * PI).ln() - kappa + 2.0f64.ln()
    } else {
        kappa.ln() - (4.0 * PI).ln() - kappa.sinh().ln()
    }
}

/// Full-sphere negative log-likelihood of Eq. 13.
///
/// `sigmas_log` holds `[log sigma_ild, log sigma_spectral, log kappa_motor,
/// log tau_prior]`, exactly the vector the reference `negloglik` consumes;
/// `tau_prior = 1 / sigma_prior^2`.  For every observation the Monte Carlo
/// MAP predictions are wrapped in a von Mises-Fisher density and averaged with
/// the log-sum-exp trick.  The percept noise is seeded, so the objective is a
/// deterministic function of its arguments.
pub fn full_sphere_negloglik(
    templates: &SpatialFeatures,
    targets: &SpatialFeatures,
    trials: &[LocalizationTrial],
    sigmas_log: [f64; 4],
    repetitions: usize,
    seed: u64,
) -> LocalizationResult<f64> {
    if trials.is_empty() || repetitions == 0 {
        return Err(LocalizationError::Empty);
    }
    let sigma_ild = sigmas_log[0].exp();
    let sigma_mon = sigmas_log[1].exp();
    let kappa = sigmas_log[2].exp();
    let tau = sigmas_log[3].exp();
    if ![sigma_ild, sigma_mon, kappa, tau]
        .iter()
        .all(|value| value.is_finite() && *value > 0.0)
    {
        return Err(LocalizationError::InvalidParameter("stage-2 sigmas"));
    }
    let sigma_prior = 1.0 / tau.sqrt();
    let parameters = ModelParameters {
        sigma_itd: ModelParameters::SIGMA_ITD,
        sigma_ild_db: sigma_ild,
        sigma_mon_db: sigma_mon,
        sigma_prior_deg: sigma_prior,
        sigma_motor_deg: sigma_deg_from_kappa(kappa),
    };
    let model = LocalizationModel::new(
        templates.clone(),
        parameters,
        Prior::Horizontal {
            sigma_deg: sigma_prior,
        },
    )?;
    let simulations = model.simulate(targets, repetitions, false, seed)?;
    let log_c = von_mises_fisher_log_constant(kappa);
    let mut observations: Vec<Vec<[f64; 3]>> = vec![Vec::new(); targets.n_directions()];
    for trial in trials {
        if trial.target_index >= targets.n_directions() {
            return Err(LocalizationError::LengthMismatch {
                what: "trial target index",
                expected: targets.n_directions(),
                got: trial.target_index,
            });
        }
        let response = normalize_unit(trial.response)
            .ok_or(LocalizationError::InvalidParameter("response direction"))?;
        observations[trial.target_index].push(response);
    }
    let mut total = 0.0;
    for (target, responses) in observations.iter().enumerate() {
        if responses.is_empty() {
            continue;
        }
        let estimates = &simulations[target * repetitions..(target + 1) * repetitions];
        for response in responses {
            let mut max = f64::NEG_INFINITY;
            for estimate in estimates {
                let log_pdf = log_c + kappa * dot(*response, estimate.internal).clamp(-1.0, 1.0);
                if log_pdf > max {
                    max = log_pdf;
                }
            }
            let mut sum = 0.0;
            for estimate in estimates {
                sum += (log_c + kappa * dot(*response, estimate.internal).clamp(-1.0, 1.0) - max)
                    .exp();
            }
            total += max + (sum / repetitions as f64).ln();
        }
    }
    Ok(-total)
}

/// Deterministic mesh-adaptive pattern search standing in for pyBADS.
///
/// Polls both signs of every coordinate on a mesh whose width is a fraction of
/// each parameter's log-space range, takes the best point of the poll, expands
/// the mesh by two on success and halves it otherwise, and stops once the mesh
/// falls below `tol_mesh` or the evaluation cap is reached.  See the section
/// comment for which pyBADS components are not reproducible.
fn pattern_search<F>(
    mut objective: F,
    start: &[f64],
    lower: &[f64],
    upper: &[f64],
    tol_mesh: f64,
    max_evaluations: usize,
) -> (Vec<f64>, f64, usize)
where
    F: FnMut(&[f64]) -> Option<f64>,
{
    let n = start.len();
    let mut x: Vec<f64> = start
        .iter()
        .zip(lower)
        .zip(upper)
        .map(|((value, lo), hi)| value.clamp(*lo, *hi))
        .collect();
    let mut fx = objective(&x).unwrap_or(f64::INFINITY);
    let mut evaluations = 1usize;
    let span: Vec<f64> = (0..n).map(|index| upper[index] - lower[index]).collect();
    let mut mesh = 0.125f64;
    while mesh >= tol_mesh && evaluations < max_evaluations {
        let mut best_x = x.clone();
        let mut best_f = fx;
        for (index, span_i) in span.iter().enumerate() {
            for sign in [1.0f64, -1.0] {
                let mut candidate = x.clone();
                candidate[index] =
                    (candidate[index] + sign * mesh * span_i).clamp(lower[index], upper[index]);
                if candidate[index] == x[index] {
                    continue;
                }
                let value = objective(&candidate).unwrap_or(f64::INFINITY);
                evaluations += 1;
                if value < best_f {
                    best_f = value;
                    best_x = candidate;
                }
                if evaluations >= max_evaluations {
                    break;
                }
            }
            if evaluations >= max_evaluations {
                break;
            }
        }
        if best_f < fx {
            x = best_x;
            fx = best_f;
            mesh = (mesh * 2.0).min(0.5);
        } else {
            mesh *= 0.5;
        }
    }
    (x, fx, evaluations)
}

/// Fit an arbitrary subset of the model parameters (2026 paper, Sec. 2.2.2).
///
/// The free parameters are optimised in log space under the reference
/// `DEFAULT_PARAM_BOUNDS` after a grid search over the paper's initialisation
/// grid; anything not fitted is taken from `fixed` or the reference defaults.
pub fn fit_listener_partial(
    templates: &SpatialFeatures,
    targets: &SpatialFeatures,
    trials: &[LocalizationTrial],
    params_to_fit: &[FitParameter],
    fixed: &FitOverrides,
    config: &FitConfig,
) -> LocalizationResult<FittedListener> {
    if params_to_fit.is_empty() {
        return Err(LocalizationError::InvalidParameter("params_to_fit"));
    }
    if trials.is_empty() {
        return Err(LocalizationError::Empty);
    }
    if config.repetitions == 0 {
        return Err(LocalizationError::InvalidParameter("stage-2 repetitions"));
    }
    if !(config.tol_mesh.is_finite() && config.tol_mesh > 0.0) {
        return Err(LocalizationError::InvalidParameter("tol_mesh"));
    }
    let assemble = |x_log: &[f64]| -> [f64; 4] {
        let mut values = [
            fixed.resolve(FitParameter::SigmaIld).ln(),
            fixed.resolve(FitParameter::SigmaSpectral).ln(),
            fixed.resolve(FitParameter::KappaMotor).ln(),
            fixed.resolve(FitParameter::SigmaPrior).ln(),
        ];
        for (index, parameter) in params_to_fit.iter().enumerate() {
            let slot = match parameter {
                FitParameter::SigmaIld => 0,
                FitParameter::SigmaSpectral => 1,
                FitParameter::KappaMotor => 2,
                FitParameter::SigmaPrior => 3,
            };
            values[slot] = x_log[index];
        }
        values
    };
    let objective = |x_log: &[f64]| -> Option<f64> {
        full_sphere_negloglik(
            templates,
            targets,
            trials,
            assemble(x_log),
            config.repetitions,
            config.seed,
        )
        .ok()
    };
    let grids: Vec<Vec<f64>> = params_to_fit
        .iter()
        .map(|parameter| parameter.log_grid(config.grid_points))
        .collect();
    let mut combinations = 1usize;
    for grid in &grids {
        combinations *= grid.len();
    }
    let mut best_x = vec![0.0; grids.len()];
    let mut best_f = f64::INFINITY;
    for combination in 0..combinations {
        let mut remainder = combination;
        let mut x = Vec::with_capacity(grids.len());
        for grid in &grids {
            x.push(grid[remainder % grid.len()]);
            remainder /= grid.len();
        }
        let value = objective(&x).unwrap_or(f64::INFINITY);
        if value < best_f {
            best_f = value;
            best_x = x;
        }
    }
    let nll_initial = best_f;
    let lower: Vec<f64> = params_to_fit
        .iter()
        .map(|parameter| parameter.bounds().lower.ln())
        .collect();
    let upper: Vec<f64> = params_to_fit
        .iter()
        .map(|parameter| parameter.bounds().upper.ln())
        .collect();
    let (x, nll, n_evaluations) = pattern_search(
        objective,
        &best_x,
        &lower,
        &upper,
        config.tol_mesh,
        config.max_evaluations,
    );
    let values = assemble(&x);
    let kappa_motor = values[2].exp();
    Ok(FittedListener {
        parameters: ModelParameters {
            sigma_itd: ModelParameters::SIGMA_ITD,
            sigma_ild_db: values[0].exp(),
            sigma_mon_db: values[1].exp(),
            sigma_prior_deg: 1.0 / values[3].exp().sqrt(),
            sigma_motor_deg: sigma_deg_from_kappa(kappa_motor),
        },
        kappa_motor,
        nll,
        nll_initial,
        n_trials: trials.len(),
        n_evaluations,
        params_fitted: params_to_fit.to_vec(),
    })
}

/// Full two-stage fit: motor noise from ITD + ILD (Eq. 12), then the spectral
/// and prior noise from the full-sphere likelihood with the motor noise held
/// fixed (Eq. 13).
pub fn fit_listener(
    templates: &SpatialFeatures,
    targets: &SpatialFeatures,
    trials: &[LocalizationTrial],
    config: &FitConfig,
) -> LocalizationResult<FittedListener> {
    let motor = estimate_motor_noise(templates, targets, trials, &config.motor)?;
    if !motor.kappa_motor.is_finite() {
        return Err(LocalizationError::InvalidParameter(
            "motor-noise estimate (fewer than three usable trials)",
        ));
    }
    let fixed = FitOverrides {
        sigma_ild_db: Some(DEFAULT_FIT_SIGMA_ILD_DB),
        kappa_motor: Some(motor.kappa_motor),
        ..FitOverrides::default()
    };
    let params_to_fit = if config.fix_sigma_ild {
        vec![FitParameter::SigmaSpectral, FitParameter::SigmaPrior]
    } else {
        vec![
            FitParameter::SigmaIld,
            FitParameter::SigmaSpectral,
            FitParameter::SigmaPrior,
        ]
    };
    fit_listener_partial(templates, targets, trials, &params_to_fit, &fixed, config)
}

// ---------------------------------------------------------------------------
// Localisation metrics (Middlebrooks 1999; Macpherson & Middlebrooks 2003)
// ---------------------------------------------------------------------------

/// Polar-gain result of the selective iterative regression procedure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolarGain {
    /// Mean of the front and rear hemifield slopes (`NaN` if either failed).
    pub gain: f64,
    /// Front-hemifield slope.
    pub gain_front: f64,
    /// Rear-hemifield slope.
    pub gain_rear: f64,
    /// Front-hemifield intercept in degrees.
    pub bias_front_deg: f64,
    /// Rear-hemifield intercept in degrees.
    pub bias_rear_deg: f64,
    /// Number of converged front-hemifield inliers.
    pub n_front: usize,
    /// Number of converged rear-hemifield inliers.
    pub n_rear: usize,
    /// Whether the front-hemifield regression converged.
    pub converged_front: bool,
    /// Whether the rear-hemifield regression converged.
    pub converged_rear: bool,
}

fn wrap_to_pi(rad: f64) -> f64 {
    (rad + PI).rem_euclid(2.0 * PI) - PI
}

fn wrap_polar_rad(rad: f64) -> f64 {
    (rad + 0.5 * PI).rem_euclid(2.0 * PI) - 0.5 * PI
}

fn interaural_polar_rad(v: [f64; 3]) -> (f64, f64) {
    let u = normalize_unit(v).unwrap_or([1.0, 0.0, 0.0]);
    (
        u[1].clamp(-1.0, 1.0).asin(),
        wrap_polar_rad(u[2].atan2(u[0])),
    )
}

/// Lateral RMS error in degrees, over responses with `|lateral| <= 60 deg`.
pub fn lateral_rms_error_deg(targets: &[[f64; 3]], responses: &[[f64; 3]]) -> Option<f64> {
    if targets.len() != responses.len() || targets.is_empty() {
        return None;
    }
    let mut sum = 0.0;
    let mut count = 0usize;
    for (t, r) in targets.iter().zip(responses.iter()) {
        let (lat_t, _) = interaural_polar_rad(*t);
        let (lat_r, _) = interaural_polar_rad(*r);
        if lat_r.to_degrees().abs() <= 60.0 {
            let diff = wrap_to_pi(lat_r - lat_t);
            sum += diff * diff;
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some((sum / count as f64).sqrt().to_degrees())
    }
}

/// Local polar RMS error in degrees (quadrant errors excluded), over
/// responses with `|lateral| <= 30 deg` and `|polar error| < 90 deg`.
pub fn polar_rms_error_deg(targets: &[[f64; 3]], responses: &[[f64; 3]]) -> Option<f64> {
    if targets.len() != responses.len() || targets.is_empty() {
        return None;
    }
    let mut sum = 0.0;
    let mut count = 0usize;
    for (t, r) in targets.iter().zip(responses.iter()) {
        let (_, pol_t) = interaural_polar_rad(*t);
        let (lat_r, pol_r) = interaural_polar_rad(*r);
        if lat_r.to_degrees().abs() <= 30.0 {
            let diff = wrap_to_pi(pol_r - pol_t);
            if diff.abs() < 0.5 * PI {
                sum += diff * diff;
                count += 1;
            }
        }
    }
    if count == 0 {
        None
    } else {
        Some((sum / count as f64).sqrt().to_degrees())
    }
}

/// Quadrant-error rate in percent, over responses with `|lateral| <= 30 deg`.
pub fn quadrant_error_percent(targets: &[[f64; 3]], responses: &[[f64; 3]]) -> Option<f64> {
    if targets.len() != responses.len() || targets.is_empty() {
        return None;
    }
    let mut confusions = 0usize;
    let mut count = 0usize;
    for (t, r) in targets.iter().zip(responses.iter()) {
        let (_, pol_t) = interaural_polar_rad(*t);
        let (lat_r, pol_r) = interaural_polar_rad(*r);
        if lat_r.to_degrees().abs() <= 30.0 {
            let diff = wrap_to_pi(pol_r - pol_t);
            if diff.abs() >= 0.5 * PI {
                confusions += 1;
            }
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some(100.0 * confusions as f64 / count as f64)
    }
}

/// Mean great-circle angular error in degrees.
pub fn angular_error_deg(targets: &[[f64; 3]], responses: &[[f64; 3]]) -> Option<f64> {
    if targets.len() != responses.len() || targets.is_empty() {
        return None;
    }
    let sum: f64 = targets
        .iter()
        .zip(responses.iter())
        .map(|(t, r)| angular_distance_deg(*t, *r))
        .sum();
    Some(sum / targets.len() as f64)
}

struct SirpResult {
    slope: f64,
    intercept: f64,
    inliers: usize,
    converged: bool,
}

fn sirp(
    x: &[f64],
    y: &[f64],
    init: &[bool],
    delta: f64,
    n_min: usize,
    max_iter: usize,
) -> SirpResult {
    let failed = |inliers: &[bool]| SirpResult {
        slope: f64::NAN,
        intercept: f64::NAN,
        inliers: inliers.iter().filter(|v| **v).count(),
        converged: false,
    };
    let degenerate = |inliers: &[bool]| {
        let count = inliers.iter().filter(|v| **v).count();
        if count < n_min.max(2) {
            return true;
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for (i, keep) in inliers.iter().enumerate() {
            if *keep {
                lo = lo.min(x[i]);
                hi = hi.max(x[i]);
            }
        }
        hi - lo == 0.0
    };
    let mut inliers = init.to_vec();
    if degenerate(&inliers) {
        return failed(&inliers);
    }
    let mut seen: Vec<Vec<bool>> = vec![inliers.clone()];
    for _ in 0..max_iter {
        let mut count = 0usize;
        let mut mean_x = 0.0;
        let mut mean_y = 0.0;
        for i in 0..x.len() {
            if inliers[i] {
                mean_x += x[i];
                mean_y += y[i];
                count += 1;
            }
        }
        mean_x /= count as f64;
        mean_y /= count as f64;
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        for i in 0..x.len() {
            if inliers[i] {
                let dx = x[i] - mean_x;
                sxx += dx * dx;
                sxy += dx * (y[i] - mean_y);
            }
        }
        if sxx == 0.0 {
            return failed(&inliers);
        }
        let slope = sxy / sxx;
        let intercept = mean_y - slope * mean_x;
        let mut next = vec![false; x.len()];
        for i in 0..x.len() {
            let residual = wrap_to_pi(y[i] - (slope * x[i] + intercept));
            next[i] = residual.abs() < delta;
        }
        if next == inliers {
            return SirpResult {
                slope,
                intercept,
                inliers: count,
                converged: true,
            };
        }
        if degenerate(&next) {
            return failed(&next);
        }
        if seen.contains(&next) {
            return failed(&next);
        }
        seen.push(next.clone());
        inliers = next;
    }
    failed(&inliers)
}

/// Polar gain with the selective iterative regression procedure.
///
/// Targets within 30 degrees lateral are split into front (polar <= 90 deg)
/// and rear hemifields; within each, a line is fitted, inliers are those
/// within 40 degrees of it, and the fit is iterated to convergence.  The
/// reported gain is the mean of the two slopes.  `NaN` if either hemifield
/// fails.
pub fn polar_gain(targets: &[[f64; 3]], responses: &[[f64; 3]]) -> PolarGain {
    let mut out = PolarGain {
        gain: f64::NAN,
        gain_front: f64::NAN,
        gain_rear: f64::NAN,
        bias_front_deg: f64::NAN,
        bias_rear_deg: f64::NAN,
        n_front: 0,
        n_rear: 0,
        converged_front: false,
        converged_rear: false,
    };
    if targets.len() != responses.len() || targets.is_empty() {
        return out;
    }
    let cutoff = 30.0f64.to_radians();
    let delta = 40.0f64.to_radians();
    let mut pol_t = Vec::new();
    let mut pol_r = Vec::new();
    for (t, r) in targets.iter().zip(responses.iter()) {
        let (lat_t, pt) = interaural_polar_rad(*t);
        if lat_t.abs() <= cutoff {
            let (_, pr) = interaural_polar_rad(*r);
            pol_t.push(pt);
            pol_r.push(pr);
        }
    }
    if pol_t.is_empty() {
        return out;
    }
    let mut sides = [(f64::NAN, f64::NAN, 0usize, false); 2];
    for (side, slot) in sides.iter_mut().enumerate() {
        let front = side == 0;
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut init = Vec::new();
        for i in 0..pol_t.len() {
            let in_hemifield = if front {
                pol_t[i] <= 0.5 * PI
            } else {
                pol_t[i] >= 0.5 * PI
            };
            if in_hemifield {
                xs.push(pol_t[i]);
                ys.push(pol_r[i]);
                init.push(if front {
                    pol_r[i] <= 0.5 * PI
                } else {
                    pol_r[i] >= 0.5 * PI
                });
            }
        }
        let result = sirp(&xs, &ys, &init, delta, 5, 100);
        *slot = (
            result.slope,
            result.intercept,
            result.inliers,
            result.converged,
        );
    }
    out.gain_front = sides[0].0;
    out.gain_rear = sides[1].0;
    out.bias_front_deg = sides[0].1.to_degrees();
    out.bias_rear_deg = sides[1].1.to_degrees();
    out.n_front = sides[0].2;
    out.n_rear = sides[1].2;
    out.converged_front = sides[0].3;
    out.converged_rear = sides[1].3;
    out.gain = 0.5 * (out.gain_front + out.gain_rear);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{what}: got {actual:.9}, expected {expected:.9} +/- {tolerance:.9}"
        );
    }

    #[test]
    fn itd_warp_matches_equation_2() {
        // Values from Eq. 2 with a = 32.5 us, b = 0.095, evaluated
        // independently in Python.
        assert_close(warped_itd(100e-6), 2.699258199449236, 1e-12, "100 us");
        assert_close(warped_itd(700e-6), 11.725050113672614, 1e-12, "700 us");
        assert_close(warped_itd(-700e-6), -11.725050113672614, 1e-12, "-700 us");
        assert_close(warped_itd(1e-3), 14.388171318555683, 1e-12, "1 ms");
        assert_eq!(warped_itd(0.0), 0.0);
    }

    #[test]
    fn erb_band_layout_matches_reference() {
        let freqs = erb_space(700.0, 18_000.0, 1.0).expect("erb space");
        assert_eq!(freqs.len(), 28, "28 bands for 700-18000 Hz at 1 ERB");
        assert_close(freqs[0], 729.4749612644271, 1e-9, "first band");
        assert_close(
            *freqs.last().unwrap(),
            17_439.33036788266,
            1e-9,
            "last band",
        );
        for pair in freqs.windows(2) {
            assert!(pair[1] > pair[0], "band centres must increase");
        }
    }

    #[test]
    fn gammatone_unity_gain_at_centre() {
        let sample_rate = 48_000.0;
        let fc = 1_000.0;
        let bands = gammatone_bands(&[fc], sample_rate).expect("bands");
        let n = 5 * sample_rate as usize;
        let tone: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * fc * i as f64 / sample_rate).cos())
            .collect();
        // A unit-amplitude tone through a filter with unity gain at fc.  The
        // half-wave-rectified mean of a cosine is 1/pi, so the level is
        // 10 log10(1/pi) = -4.9715 dB; the full-wave RMS is 1/sqrt(2).
        let hwr = gammatone_band_level_db(&tone, &bands[0], true);
        assert_close(hwr, -4.9776, 0.15, "half-wave level at fc");
        let rms = gammatone_band_level_db(&tone, &bands[0], false);
        assert_close(rms, -3.0124, 0.02, "RMS level at fc");

        // One octave up must be strongly attenuated.
        let octave: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 2.0 * fc * i as f64 / sample_rate).cos())
            .collect();
        let up = gammatone_band_level_db(&octave, &bands[0], true);
        assert!(
            up < hwr - 20.0,
            "octave attenuation too weak: fc {hwr:.2} dB, 2fc {up:.2} dB"
        );
    }

    /// The pre-refactor chain, verbatim: a fresh `FftPlan` per `rfft`/`irfft`
    /// call through the module-level convenience wrappers.
    fn reference_butterworth_lowpass(
        x: &[f64],
        sample_rate_hz: f64,
        cutoff_hz: f64,
        order: usize,
    ) -> Vec<f64> {
        let n = x.len();
        let nfft = next_pow2(2 * n);
        let mut padded = vec![0.0; nfft];
        padded[..n].copy_from_slice(x);
        let mut bins = fft::rfft(&padded);
        let nyquist = 0.5 * sample_rate_hz;
        for (k, bin) in bins.iter_mut().enumerate() {
            let f = (k as f64 * sample_rate_hz / nfft as f64).min(nyquist);
            let ratio = f / cutoff_hz;
            let gain = 1.0 / (1.0 + ratio.powi(2 * order as i32)).sqrt();
            *bin = bin.scale(gain);
        }
        let filtered = fft::irfft(&bins);
        filtered[..n].to_vec()
    }

    fn reference_analytic_envelope(x: &[f64]) -> Vec<f64> {
        let n = x.len();
        let nfft = next_pow2(n);
        let mut padded = vec![0.0; nfft];
        padded[..n].copy_from_slice(x);
        let bins = fft::rfft(&padded);
        let mut full = vec![Complex::ZERO; nfft];
        let half = nfft / 2;
        full[0] = bins[0];
        for k in 1..half {
            full[k] = bins[k].scale(2.0);
            full[nfft - k] = Complex::ZERO;
        }
        full[half] = bins[half];
        let plan = fft::FftPlan::new(nfft);
        plan.inverse(&mut full);
        full[..n].iter().map(|c| c.norm()).collect()
    }

    fn reference_itd_seconds(left: &[f64], right: &[f64], sample_rate_hz: f64) -> f64 {
        let left_lp =
            reference_butterworth_lowpass(left, sample_rate_hz, ITD_LOWPASS_HZ, ITD_LOWPASS_ORDER);
        let right_lp =
            reference_butterworth_lowpass(right, sample_rate_hz, ITD_LOWPASS_HZ, ITD_LOWPASS_ORDER);
        let left_env = reference_analytic_envelope(&left_lp);
        let right_env = reference_analytic_envelope(&right_lp);
        envelope_lag(&left_env, &right_env) as f64 / sample_rate_hz
    }

    /// Sharing the two FFT plans across both ears must not move a single bit:
    /// the low-passed ears, the analytic envelopes, and the final estimate are
    /// compared against the pre-refactor chain, which rebuilt a plan per call.
    #[test]
    fn itd_plan_reuse_is_bit_identical() {
        let sample_rate = 48_000.0;
        for n in [256usize, 4_096] {
            let mut left = vec![0.0; n];
            let mut right = vec![0.0; n];
            left[n / 3] = 1.0;
            left[n / 3 + 1] = -0.4;
            right[n / 3 + 4] = 0.8;
            right[n / 5] = 0.3;
            let (lowpass_plan, envelope_plan) = itd_plans(n);

            let new_lp = butterworth_lowpass(
                &left,
                sample_rate,
                ITD_LOWPASS_HZ,
                ITD_LOWPASS_ORDER,
                &lowpass_plan,
            );
            let old_lp = reference_butterworth_lowpass(
                &left,
                sample_rate,
                ITD_LOWPASS_HZ,
                ITD_LOWPASS_ORDER,
            );
            assert_eq!(new_lp.len(), old_lp.len());
            for (i, (new, old)) in new_lp.iter().zip(old_lp.iter()).enumerate() {
                assert_eq!(
                    new.to_bits(),
                    old.to_bits(),
                    "low-passed sample {i} at n={n}"
                );
            }

            let new_env = analytic_envelope(&new_lp, &envelope_plan);
            let old_env = reference_analytic_envelope(&old_lp);
            for (i, (new, old)) in new_env.iter().zip(old_env.iter()).enumerate() {
                assert_eq!(new.to_bits(), old.to_bits(), "envelope sample {i} at n={n}");
            }

            let new_itd = estimate_itd_seconds(&left, &right, sample_rate).unwrap();
            let old_itd = reference_itd_seconds(&left, &right, sample_rate);
            assert_eq!(new_itd.to_bits(), old_itd.to_bits(), "ITD at n={n}");
        }
    }

    #[test]
    fn itd_estimator_recovers_envelope_delay() {
        let sample_rate = 48_000.0;
        let n = 256;
        let mut left = vec![0.0; n];
        let mut right = vec![0.0; n];
        // Left ear later by five samples: positive ITD by the reference
        // convention (utils.py::itdestimator returns lag / fs unchanged).
        // Keep the impulses away from the buffer edges: the zero-phase
        // low-pass wraps circularly and a truncated edge breaks the envelope
        // symmetry that the lag estimate relies on.
        left[105] = 1.0;
        right[100] = 1.0;
        let itd = estimate_itd_seconds(&left, &right, sample_rate).expect("itd");
        assert_close(
            itd,
            5.0 / sample_rate,
            1.0 / sample_rate,
            "left-delayed ITD",
        );
        let itd_swapped = estimate_itd_seconds(&right, &left, sample_rate).expect("itd");
        assert_close(
            itd_swapped,
            -5.0 / sample_rate,
            1.0 / sample_rate,
            "right-delayed ITD",
        );
        assert!(warped_itd(itd) > 0.0 && warped_itd(itd_swapped) < 0.0);
    }

    #[test]
    fn direction_conventions_round_trip() {
        for lateral in [-90.0, -60.0, -0.0, 15.0, 90.0] {
            for polar in [-89.0, -45.0, 0.0, 90.0, 180.0, 269.0] {
                let v = unit_from_interaural_polar(lateral, polar);
                let (lat, pol) = interaural_polar_deg(v);
                assert_close(lat, lateral, 1e-9, "lateral round trip");
                assert!(
                    wrap_polar_deg(pol - polar).abs() < 1e-9,
                    "polar round trip: got {pol}, expected {polar}"
                );
            }
        }
        for azimuth in [-180.0, -90.0, 0.0, 45.0, 90.0, 179.0] {
            for elevation in [-90.0, -30.0, 0.0, 30.0, 90.0] {
                let v = unit_from_spherical(azimuth, elevation);
                assert_close(spherical_elevation_deg(v), elevation, 1e-9, "elevation");
                let (lat, _) = interaural_polar_deg(v);
                assert!(
                    wrap_180_deg(
                        lat - interaural_polar_deg(unit_from_spherical(azimuth, elevation)).0
                    )
                    .abs()
                        < 1e-12
                );
            }
        }
        // +x front, +y left, +z up.
        assert_close(unit_from_spherical(0.0, 0.0)[0], 1.0, 1e-12, "front");
        assert_close(unit_from_spherical(90.0, 0.0)[1], 1.0, 1e-12, "left");
        assert_close(unit_from_spherical(0.0, 90.0)[2], 1.0, 1e-12, "up");
        let left = unit_from_interaural_polar(45.0, 0.0);
        assert!(left[1] > 0.0, "positive lateral is the left hemifield");
    }

    #[test]
    fn bessel_kappa_matches_reference() {
        // kappa for sigma = 11.5 deg, from scipy's brentq on i1/i0.
        assert_close(
            kappa_from_sigma_deg(11.5),
            25.331452997697944,
            1e-9,
            "kappa",
        );
        for sigma in [1.0, 3.0, 8.0, 11.5, 20.0, 45.0, 90.0] {
            let kappa = kappa_from_sigma_deg(sigma);
            assert_close(sigma_deg_from_kappa(kappa), sigma, 1e-9, "sigma round trip");
        }
        // Asymptotic branch (kappa > 300): mpmath i1(1000)/i0(1000) =
        // 0.9994998748748042801989182. The kappa^-3 coefficient is -1/8;
        // -1/16 is off by 6.3e-11 here and by 2.3e-9 at kappa = 300
        // (DLMF 10.40.3).
        assert_close(
            bessel_ratio(1000.0),
            0.999_499_874_874_804_3,
            1e-12,
            "asymptotic I1/I0 at kappa = 1000",
        );
    }

    #[test]
    fn von_mises_fisher_dispersion_matches_sigma() {
        let sigma_deg = 11.5;
        let kappa = kappa_from_sigma_deg(sigma_deg);
        let mean = unit_from_spherical(30.0, 20.0);
        let mut rng = SplitMix64::new(20261128);
        let n = 40_000;
        let mut resultant = [0.0; 3];
        for _ in 0..n {
            let s = sample_von_mises_fisher(mean, kappa, &mut rng);
            let norm = s.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert_close(norm, 1.0, 1e-12, "unit norm");
            for k in 0..3 {
                resultant[k] += s[k];
            }
        }
        let r =
            (resultant[0].powi(2) + resultant[1].powi(2) + resultant[2].powi(2)).sqrt() / n as f64;
        // The sampler draws from the 3-D vMF, whose mean resultant is
        // coth(kappa) - 1/kappa = I_{3/2}/I_{1/2} (Fisher et al. 1987).
        // The reference implementation derives kappa from the *circular*
        // (2-D) identity I1/I0 = exp(-sigma^2/2); the two differ, so the
        // realised dispersion is 0.9605 rather than 0.9801 for kappa =
        // 25.331.  We reproduce the reference exactly.
        let expected = 1.0 / kappa.tanh() - 1.0 / kappa;
        assert_close(expected, 0.960_52, 1e-4, "3-D vMF resultant at kappa");
        assert_close(r, expected, 0.01, "mean resultant length");
        let mean_direction = normalize_unit(resultant).expect("resultant");
        assert!(
            angular_distance_deg(mean_direction, mean) < 1.0,
            "vMF mean direction drifted"
        );
    }

    #[test]
    fn table1_rows_match_the_published_values() {
        let gp = ModelParameters::from_table1(SpectralCue::PositiveGradients, "NH16")
            .expect("NH16 GP row");
        assert_eq!(gp, ModelParameters::barumerli2023_nh16_gp());
        assert_close(gp.sigma_itd, 0.569, 0.0, "fixed ITD noise");
        assert_close(gp.sigma_ild_db, 1.00, 0.0, "ILD noise");
        assert_close(gp.sigma_mon_db, 1.25, 0.0, "monaural noise");
        assert_close(gp.sigma_prior_deg, 11.50, 0.0, "prior width");
        assert_close(gp.sigma_motor_deg, 11.50, 0.0, "motor noise");
        let mp = ModelParameters::from_table1(SpectralCue::MagnitudeProfiles, "NH18")
            .expect("NH18 MP row");
        assert_close(mp.sigma_mon_db, 6.50, 0.0, "NH18 MP monaural noise");
        assert!(ModelParameters::from_table1(SpectralCue::PositiveGradients, "NH99").is_none());
        for row in TABLE1_2023 {
            let parameters = ModelParameters::from_table1(row.cue, row.subject).expect("row");
            parameters.validate().expect("valid row");
            assert!(parameters.sigma_motor_deg > 0.0);
        }
    }

    /// Template set with distinct cues at four directions.
    fn toy_templates() -> SpatialFeatures {
        let directions = vec![
            unit_from_spherical(0.0, 0.0),
            unit_from_spherical(90.0, 0.0),
            unit_from_spherical(180.0, 0.0),
            unit_from_spherical(0.0, 45.0),
        ];
        let itd = vec![0.0, 2.0, 0.0, 0.4];
        let ild = vec![0.0, -6.0, 0.0, 0.2];
        let monaural = vec![
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![1.0, 2.0, 3.0, -1.0, -2.0, -3.0],
            vec![2.0, 4.0, 6.0, 2.0, 4.0, 6.0],
            vec![-1.0, 0.0, 1.0, -1.0, 0.0, 1.0],
        ];
        SpatialFeatures::from_cues(
            directions,
            itd,
            ild,
            monaural,
            SpectralCue::PositiveGradients,
        )
        .expect("toy features")
    }

    #[test]
    fn posterior_peaks_at_noiseless_template() {
        let templates = toy_templates();
        let parameters = ModelParameters::barumerli2023_nh16_gp();
        let model =
            LocalizationModel::new(templates.clone(), parameters, Prior::Uniform).expect("model");
        let mut posterior = vec![0.0; templates.n_directions()];
        let mut total;
        for t in 0..templates.n_directions() {
            let row = templates.row(t).to_vec();
            assert_eq!(model.map_index(&row).expect("map"), t, "MAP for row {t}");
            model
                .log_posterior(&row, &mut posterior)
                .expect("posterior");
            total = posterior.iter().map(|v| v.exp()).sum::<f64>();
            assert_close(total, 1.0, 1e-12, "posterior normalisation");
            let best = posterior
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).expect("finite"))
                .map(|(i, _)| i)
                .expect("non-empty");
            assert_eq!(best, t, "posterior mode for row {t}");
        }
        // Dimension validation.
        assert!(matches!(
            model.map_index(&[0.0, 0.0]),
            Err(LocalizationError::FeatureDimensionMismatch { .. })
        ));
        assert!(matches!(
            model.log_posterior(templates.row(0), &mut [0.0]),
            Err(LocalizationError::LengthMismatch { .. })
        ));
    }

    #[test]
    fn log_posterior_stays_finite_below_exp_underflow() {
        // Two templates 100 units apart in the warped-ITD feature: the
        // log-posterior difference is 0.5 * (100 / 0.569)^2 = 15_445, far
        // below exp(-745), the smallest positive double. Round-tripping the
        // normalisation through `exp` would report the tail as `-inf`; the
        // log-domain normalisation must keep it finite and exact.
        let features = SpatialFeatures::from_cues(
            vec![
                unit_from_spherical(0.0, 0.0),
                unit_from_spherical(90.0, 0.0),
            ],
            vec![0.0, 100.0],
            vec![0.0, 0.0],
            vec![vec![0.0], vec![0.0]],
            SpectralCue::MagnitudeProfiles,
        )
        .expect("features");
        let parameters = ModelParameters::barumerli2023_nh16_gp();
        let model =
            LocalizationModel::new(features.clone(), parameters, Prior::Uniform).expect("model");
        let mut posterior = vec![0.0; 2];
        model
            .log_posterior(features.row(0), &mut posterior)
            .expect("posterior");
        assert!(
            posterior.iter().all(|value| value.is_finite()),
            "log-posterior underflowed: {posterior:?}"
        );
        let expected = -0.5 * (100.0f64 / parameters.sigma_itd).powi(2);
        assert_close(
            posterior[1] - posterior[0],
            expected,
            1e-6,
            "underflowed tail value",
        );
    }

    #[test]
    fn prior_biases_toward_the_horizon() {
        // Eq. 11: p(phi) proportional to exp(-epsilon^2 / (2 sigma^2)).
        // Two directions with identical cues, at 60 and 15 degrees elevation.
        let directions = vec![
            unit_from_spherical(0.0, 60.0),
            unit_from_spherical(0.0, 15.0),
        ];
        let cues = vec![vec![0.0; 6], vec![0.0; 6]];
        let features = SpatialFeatures::from_cues(
            directions,
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            cues,
            SpectralCue::PositiveGradients,
        )
        .expect("features");
        let parameters = ModelParameters::barumerli2023_nh16_gp();
        let uniform =
            LocalizationModel::new(features.clone(), parameters, Prior::Uniform).expect("uniform");
        let biased = LocalizationModel::new(
            features.clone(),
            parameters,
            Prior::from_parameters(&parameters),
        )
        .expect("biased");
        let row = features.row(0).to_vec();
        let mut flat = vec![0.0; 2];
        let mut tilted = vec![0.0; 2];
        uniform.log_posterior(&row, &mut flat).expect("flat");
        biased.log_posterior(&row, &mut tilted).expect("tilted");
        // Identical cues: the flat posterior is a tie.
        assert_close(flat[0] - flat[1], 0.0, 1e-12, "flat prior tie");
        // The tilted posterior favours the lower elevation by exactly the
        // difference of the two prior exponents.
        let expected = 0.5
            * ((60.0f64 / parameters.sigma_prior_deg).powi(2)
                - (15.0f64 / parameters.sigma_prior_deg).powi(2));
        assert_close(tilted[1] - tilted[0], expected, 1e-12, "horizon bias");
        assert!(expected > 12.0, "the bias must be decisive");
    }

    /// Two directions on the same cone of confusion (equal lateral angle,
    /// mirrored front/back) with identical interaural cues.
    fn cone_pair(spectral: [f64; 6]) -> SpatialFeatures {
        SpatialFeatures::from_cues(
            vec![
                unit_from_interaural_polar(30.0, 0.0),
                unit_from_interaural_polar(30.0, 180.0),
            ],
            vec![1.5, 1.5],
            vec![3.0, 3.0],
            vec![vec![0.0; 6], spectral.to_vec()],
            SpectralCue::PositiveGradients,
        )
        .expect("cone pair")
    }

    #[test]
    fn cone_of_confusion_ties_without_spectral_cues() {
        // The 2023 paper, Sec. I: interaural differences "can only encode the
        // sound direction along a cone, resulting in the so-called cone of
        // confusion"; resolving front from back requires monaural spectral
        // features.  With the spectral noise made uninformative, the two
        // cone directions must be equally likely.
        let features = cone_pair([3.0, 3.0, 3.0, -3.0, -3.0, -3.0]);
        let mut parameters = ModelParameters::barumerli2023_nh16_gp();
        parameters.sigma_mon_db = 1.0e6;
        let model =
            LocalizationModel::new(features.clone(), parameters, Prior::Uniform).expect("model");
        let mut posterior = vec![0.0; 2];
        model
            .log_posterior(features.row(0), &mut posterior)
            .expect("posterior");
        assert_close(
            posterior[0] - posterior[1],
            0.0,
            1e-6,
            "cone pair must tie without spectral cues",
        );
        // The prior is front-back symmetric (2023 paper, Discussion), so the
        // tie survives the prior.
        let biased = LocalizationModel::new(
            features.clone(),
            parameters,
            Prior::from_parameters(&parameters),
        )
        .expect("biased");
        biased
            .log_posterior(features.row(0), &mut posterior)
            .expect("posterior");
        assert_close(
            posterior[0] - posterior[1],
            0.0,
            1e-6,
            "front-back symmetric prior",
        );
    }

    #[test]
    fn spectral_cues_resolve_front_from_back() {
        let features = cone_pair([3.0, 3.0, 3.0, -3.0, -3.0, -3.0]);
        let parameters = ModelParameters::barumerli2023_nh16_gp();
        let model =
            LocalizationModel::new(features.clone(), parameters, Prior::Uniform).expect("model");
        let mut posterior = vec![0.0; 2];
        for t in 0..2 {
            model
                .log_posterior(features.row(t), &mut posterior)
                .expect("posterior");
            assert_eq!(model.map_index(features.row(t)).expect("map"), t);
            let other = 1 - t;
            assert!(
                posterior[t] - posterior[other] > 10.0,
                "spectral cues must separate the cone pair: {posterior:?}"
            );
        }
        // Up/down on the median plane is resolved the same way: identical
        // interaural cues, distinct spectra.
        let up_down = SpatialFeatures::from_cues(
            vec![
                unit_from_spherical(0.0, 45.0),
                unit_from_spherical(0.0, -45.0),
            ],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![vec![0.0; 6], vec![4.0, 4.0, 4.0, 4.0, 4.0, 4.0]],
            SpectralCue::PositiveGradients,
        )
        .expect("up/down");
        let model =
            LocalizationModel::new(up_down.clone(), parameters, Prior::Uniform).expect("model");
        assert_eq!(model.map_index(up_down.row(0)).expect("map"), 0);
        assert_eq!(model.map_index(up_down.row(1)).expect("map"), 1);
    }

    #[test]
    fn simulation_is_deterministic_and_motor_noise_spreads() {
        let templates = toy_templates();
        let parameters = ModelParameters::barumerli2023_nh16_gp();
        let model =
            LocalizationModel::new(templates.clone(), parameters, Prior::Uniform).expect("model");
        let a = model.simulate(&templates, 8, false, 7).expect("sim");
        let b = model.simulate(&templates, 8, false, 7).expect("sim");
        assert_eq!(a, b, "same seed must reproduce");
        // Without motor noise the response is the internal estimate.
        for r in &a {
            assert_eq!(r.response, r.internal);
        }
        let noisy = model.simulate(&templates, 64, true, 7).expect("sim");
        let targets: Vec<[f64; 3]> = noisy
            .iter()
            .map(|r| templates.directions()[r.target_index])
            .collect();
        let responses: Vec<[f64; 3]> = noisy.iter().map(|r| r.response).collect();
        let plain: Vec<[f64; 3]> = a.iter().map(|r| r.response).collect();
        let plain_targets: Vec<[f64; 3]> = a
            .iter()
            .map(|r| templates.directions()[r.target_index])
            .collect();
        let spread = angular_error_deg(&targets, &responses).expect("spread");
        let baseline = angular_error_deg(&plain_targets, &plain).expect("baseline");
        assert!(
            spread > baseline + 5.0,
            "motor noise must spread responses: {baseline:.3} -> {spread:.3} deg"
        );
    }

    /// Path to the NH16 DTF SOFA named by `ABRAS_LOCALIZATION_DTF_SOFA`.
    ///
    /// The SOFA is not redistributed, so the tests that need it are `#[ignore]`d.
    /// A run that opts in (`cargo test -- --ignored`) must not silently skip when
    /// the fixture is absent: an unset name or a missing file fails here.
    fn dtf_sofa_path() -> PathBuf {
        let value = std::env::var_os("ABRAS_LOCALIZATION_DTF_SOFA").expect(
            "set ABRAS_LOCALIZATION_DTF_SOFA to the NH16 DTF SimpleFreeFieldHRIR \
             file; this test is #[ignore]d because the fixture is not redistributed",
        );
        let path = PathBuf::from(value);
        assert!(
            path.is_file(),
            "ABRAS_LOCALIZATION_DTF_SOFA={} does not name a file",
            path.display()
        );
        path
    }

    #[test]
    #[ignore = "requires ABRAS_LOCALIZATION_DTF_SOFA: NH16 DTF SOFA, not redistributed"]
    fn published_polar_gain_nh16() {
        // Barumerli et al. (2023), Sec. III A and Fig. 7: with the subject's
        // own HRTFs and the NH16 GP parameters of Table 1, the predicted
        // polar gain is 1.00 without the prior and 0.62 with it (behavioural
        // reference: 0.50).  The template grid is Fibonacci-1500 rather than
        // the paper's unspecified 4.5-degree, 1500-point grid; the NumPy
        // reference check gives 0.668 on this grid and 0.670 on the authors'
        // 2112-point t-design, so the grid is not the residual source.
        let path = dtf_sofa_path();
        let sofa = crate::sofa::read_sofa_file(&path).expect("read SOFA");
        let hrirs = BinauralHrirSet::from_sofa(&sofa).expect("binaural set");
        assert_eq!(hrirs.len(), 1550, "NH16 DTF directions");
        assert_close(hrirs.sample_rate_hz, 48_000.0, 0.0, "sample rate");

        let config = FeatureConfig {
            level_reference: LevelReference::Global,
            spectral_cue: SpectralCue::PositiveGradients,
            ..FeatureConfig::default()
        };
        let measured = SpatialFeatures::from_hrirs(&hrirs, &config).expect("features");
        assert_eq!(measured.freqs_hz().len(), 28, "28 gammatone bands");
        // NB = 28 bands, NB - 1 = 27 positive gradients per ear.
        assert_eq!(measured.n_features(), 56, "ITD + ILD + 27 GP per ear");

        let templates = measured
            .interpolate(TemplateGrid::paper_2023())
            .expect("interpolate");
        assert_eq!(templates.n_directions(), DEFAULT_TEMPLATE_POINTS);

        let parameters = ModelParameters::barumerli2023_nh16_gp();
        let repetitions = 2;
        let gain_for = |prior: Prior| {
            let model =
                LocalizationModel::new(templates.clone(), parameters, prior).expect("model");
            let responses = model
                .simulate(&measured, repetitions, false, 11)
                .expect("simulate");
            let targets: Vec<[f64; 3]> = responses
                .iter()
                .map(|r| measured.directions()[r.target_index])
                .collect();
            let estimates: Vec<[f64; 3]> = responses.iter().map(|r| r.response).collect();
            polar_gain(&targets, &estimates)
        };

        let flat = gain_for(Prior::Uniform);
        eprintln!(
            "no prior: gain={:.3} front={:.3} rear={:.3}",
            flat.gain, flat.gain_front, flat.gain_rear
        );
        assert!(
            flat.converged_front && flat.converged_rear,
            "SIRP must converge"
        );
        assert_close(flat.gain, 1.00, 0.05, "published polar gain without prior");

        let biased = gain_for(Prior::from_parameters(&parameters));
        eprintln!(
            "prior: gain={:.3} front={:.3} rear={:.3}",
            biased.gain, biased.gain_front, biased.gain_rear
        );
        assert!(biased.converged_front && biased.converged_rear);
        assert_close(biased.gain, 0.62, 0.10, "published polar gain with prior");
        assert!(
            biased.gain < flat.gain - 0.25,
            "the prior must compress the polar gain: {} vs {}",
            biased.gain,
            flat.gain
        );
    }

    // -- 2026 full-sphere interpolation (Sec. 2.5) -------------------------

    /// The NH16 cue set at the requested spectral cue.
    ///
    /// Panics when the `ABRAS_LOCALIZATION_DTF_SOFA` fixture is absent, so an
    /// opted-in (`--ignored`) run can never green on a missing fixture.
    fn nh16_features(cue: SpectralCue) -> SpatialFeatures {
        let path = dtf_sofa_path();
        let sofa = crate::sofa::read_sofa_file(&path).expect("read SOFA");
        let hrirs = BinauralHrirSet::from_sofa(&sofa).expect("binaural set");
        let config = FeatureConfig {
            level_reference: LevelReference::Global,
            spectral_cue: cue,
            ..FeatureConfig::default()
        };
        SpatialFeatures::from_hrirs(&hrirs, &config).expect("features")
    }

    /// A quasi-uniform grid with the bottom cap removed, like a measurement
    /// grid that cannot reach below the listener.
    fn capped_fibonacci(points: usize, min_elevation_deg: f64) -> Vec<[f64; 3]> {
        let z = min_elevation_deg.to_radians().sin();
        fibonacci_sphere(points)
            .into_iter()
            .filter(|d| d[2] >= z)
            .collect()
    }

    /// Cues that are exactly linear in the direction vector.
    fn linear_field(directions: &[[f64; 3]]) -> SpatialFeatures {
        let itd = directions.iter().map(|d| 4.0e-4 * d[1]).collect();
        let ild_db = directions.iter().map(|d| 6.0 * d[1]).collect();
        // Three bands per ear, left then right, as `from_cues` expects.
        let monaural = directions
            .iter()
            .map(|d| {
                vec![
                    -1.0 + 3.0 * d[2],
                    -2.0 - 3.0 * d[2],
                    -3.0 + 1.5 * d[0],
                    1.0 - 3.0 * d[2],
                    2.0 + 3.0 * d[2],
                    3.0 - 1.5 * d[0],
                ]
            })
            .collect();
        SpatialFeatures::from_cues(
            directions.to_vec(),
            itd,
            ild_db,
            monaural,
            SpectralCue::MagnitudeProfiles,
        )
        .expect("linear field")
    }

    #[test]
    fn symmetric_eigenvalues_match_numpy() {
        // Eigenvalues of this 6x6 symmetric matrix from numpy.linalg.eigvalsh.
        let matrix = [
            1.7886284734303186,
            0.17688418451476484,
            0.48890775513976925,
            -0.44056263455316536,
            -0.6505866712204336,
            0.19514864356819203,
            0.17688418451476484,
            -0.6270006768238473,
            0.8328774473385101,
            -0.7891428302354891,
            -1.0134289767373659,
            1.4303665818129436,
            0.48890775513976925,
            0.8328774473385101,
            0.05003364217686021,
            -0.7948619708105319,
            0.03994250927164944,
            -1.3953003222694527,
            -0.44056263455316536,
            -0.7891428302354891,
            -0.7948619708105319,
            -0.20564989942254108,
            0.6628174959438331,
            -0.19485032198072844,
            -0.6505866712204336,
            -1.0134289767373659,
            0.03994250927164944,
            0.6628174959438331,
            -0.76883635031923,
            -0.5168984084272578,
            0.19514864356819203,
            1.4303665818129436,
            -1.3953003222694527,
            -0.19485032198072844,
            -0.5168984084272578,
            -2.4190831731786697,
        ];
        let mut values = symmetric_eigenvalues(&matrix, 6).expect("eigenvalues");
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let expected = [
            -3.899910905382826,
            -1.6005154229794663,
            -1.0544338791663423,
            0.7662962747216402,
            0.9708465971970635,
            2.635809351472819,
        ];
        for (value, want) in values.iter().zip(expected.iter()) {
            assert_close(*value, *want, 1e-12, "6x6 eigenvalue");
        }

        // 3x3 with the closed-form spectrum 2 - sqrt(2), 2, 2 + sqrt(2);
        // positive definite, so its condition number is 2-norm cond.
        let small = [2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0];
        let mut values = symmetric_eigenvalues(&small, 3).expect("eigenvalues");
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let expected = [2.0 - 2.0f64.sqrt(), 2.0, 2.0 + 2.0f64.sqrt()];
        for (value, want) in values.iter().zip(expected.iter()) {
            assert_close(*value, *want, 1e-12, "3x3 eigenvalue");
        }
        assert_close(
            condition_number(&small, 3),
            (2.0 + 2.0f64.sqrt()) / (2.0 - 2.0f64.sqrt()),
            1e-12,
            "3x3 condition number",
        );
        // A matrix with a non-positive eigenvalue has no finite 2-norm
        // condition number in this (Cholesky-side) convention.
        assert!(condition_number(&matrix, 6).is_infinite());
    }

    #[test]
    fn barycentric_weights_partition_unity_and_vertices() {
        let grid = capped_fibonacci(400, -35.0);
        let out = fibonacci_sphere(50);
        let weights = barycentric_weights(&grid, &out, 1).expect("weights");
        assert_eq!(weights.len(), 50);
        for weight in &weights {
            let sum: f64 = weight.gains.iter().sum();
            assert_close(sum, 1.0, 1e-12, "barycentric gain sum");
            assert!(
                weight.gains.iter().all(|g| *g >= 0.0),
                "gains must be non-negative"
            );
            assert!(weight.vertices.iter().all(|v| *v < grid.len()));
        }
        // A sampling direction is a hull vertex and must reproduce itself.
        let probes: Vec<[f64; 3]> = (0..grid.len()).step_by(37).map(|i| grid[i]).collect();
        let identity = barycentric_weights(&grid, &probes, 1).expect("weights");
        for (row, weight) in identity.iter().enumerate() {
            let probe = probes[row];
            let mut on_vertex = 0.0;
            for k in 0..3 {
                if angular_distance_deg(grid[weight.vertices[k]], probe) < 1e-9 {
                    on_vertex += weight.gains[k];
                }
            }
            assert_close(on_vertex, 1.0, 1e-9, "gain on the probe vertex");
        }
        // The energy normalisation must give unit Euclidean norm instead.
        let energy = barycentric_weights(&grid, &out, 2).expect("weights");
        for weight in &energy {
            let norm: f64 = weight.gains.iter().map(|g| g * g).sum::<f64>().sqrt();
            assert_close(norm, 1.0, 1e-12, "barycentric gain norm");
        }
    }

    #[test]
    fn interpolation_methods_reproduce_a_linear_field() {
        let grid = capped_fibonacci(420, -35.0);
        let features = linear_field(&grid);
        let (completed, mirrored) = complement_sampling(&grid).expect("completion");
        assert!(!mirrored.is_empty(), "the capped grid needs a mirror");
        assert!(completed.len() == grid.len() + mirrored.len());
        let order = find_max_order(&grid, 5, 12.25, 1e-2).expect("order");
        eprintln!("capped grid: {} points, stage-1 order {order}", grid.len());
        assert!(order >= 1, "the linear field needs at least order 1");

        let template: Vec<[f64; 3]> = grid.iter().step_by(3).copied().collect();
        let config = TwoStepConfig::default();
        for method in TemplateInterpolation::ALL {
            let out = features
                .interpolate_to(&template, method, &config)
                .unwrap_or_else(|e| panic!("{}: {e}", method.name()));
            // The damped SH expansions carry a small Tikhonov bias on the
            // degree-1 field (largest at fixed order 44); the single-step
            // 2023 fit and the barycentric weights are exact to solver
            // precision.
            let tolerance = match method {
                TemplateInterpolation::ShMax => 5e-2,
                TemplateInterpolation::Sh => 1e-2,
                _ => 1e-8,
            };
            for (row, direction) in template.iter().enumerate() {
                assert_close(
                    out.itd()[row],
                    4.0e-4 * direction[1],
                    tolerance,
                    &format!("{} ITD at row {row}", method.name()),
                );
                assert_close(
                    out.ild_db()[row],
                    6.0 * direction[1],
                    tolerance,
                    &format!("{} ILD at row {row}", method.name()),
                );
                let mp = out.monaural_mp_db().expect("magnitude profiles");
                let bands = mp.len() / (2 * out.n_directions());
                assert_eq!(bands, 3, "{} bands", method.name());
                let expected = [
                    -1.0 + 3.0 * direction[2],
                    -2.0 - 3.0 * direction[2],
                    -3.0 + 1.5 * direction[0],
                    1.0 - 3.0 * direction[2],
                    2.0 + 3.0 * direction[2],
                    3.0 - 1.5 * direction[0],
                ];
                for (band, want) in expected.iter().enumerate() {
                    assert_close(
                        mp[row * 6 + band],
                        *want,
                        tolerance,
                        &format!("{} band {band} row {row}", method.name()),
                    );
                }
            }
        }
    }

    /// Every constructor normalises its direction grid, and `directions()`
    /// promises unit rows: a scaled or zero grid passed to `interpolate_to`
    /// must be normalised or rejected, not stored as given.
    #[test]
    fn interpolate_to_normalises_or_rejects_the_output_grid() {
        let grid = capped_fibonacci(420, -35.0);
        let features = linear_field(&grid);
        let template: Vec<[f64; 3]> = grid
            .iter()
            .step_by(3)
            .map(|d| [2.5 * d[0], 2.5 * d[1], 2.5 * d[2]])
            .collect();
        for method in TemplateInterpolation::ALL {
            let out = features
                .interpolate_to(&template, method, &TwoStepConfig::default())
                .unwrap_or_else(|e| panic!("{}: {e}", method.name()));
            for direction in out.directions() {
                let norm = (direction[0] * direction[0]
                    + direction[1] * direction[1]
                    + direction[2] * direction[2])
                    .sqrt();
                assert_close(norm, 1.0, 1e-12, method.name());
            }
        }
        let zero = [[0.0, 0.0, 0.0]];
        match features.interpolate_to(
            &zero,
            TemplateInterpolation::Barumerli2023,
            &TwoStepConfig::default(),
        ) {
            Err(LocalizationError::InvalidParameter("zero direction vector")) => {}
            other => panic!("a zero output direction must be rejected, got {other:?}"),
        }
    }

    #[test]
    #[ignore = "requires ABRAS_LOCALIZATION_DTF_SOFA: NH16 DTF SOFA, not redistributed"]
    fn order_selection_matches_the_reference_on_nh16() {
        // The expected orders are the output of the reference rule
        // (resample.py::find_max_order with the Bau damping and threshold
        // 12.25) evaluated on this grid with a NumPy port of real_sh_basis.
        let measured = nh16_features(SpectralCue::MagnitudeProfiles);
        let directions = measured.directions().to_vec();
        assert_eq!(directions.len(), 1550);
        assert_eq!(
            find_max_order(&directions, 5, 12.25, 1e-2).expect("order"),
            1,
            "stage-1 order on the NH16 grid"
        );
        let (completed, mirrored) = complement_sampling(&directions).expect("completion");
        assert_eq!(mirrored.len(), 448, "mirrored NH16 directions");
        assert_eq!(
            find_max_order(&completed, 35, 12.25, 1e-2).expect("order"),
            17,
            "stage-2 SH order on the completed NH16 grid"
        );
    }

    #[test]
    fn bic_matches_equation_14() {
        // BIC = k ln(N) - 2 ln L, with nll = -ln L (2026 paper, Eq. 14).
        let nll = 123.456;
        let n_trials = 99usize;
        let expected = 3.0 * (n_trials as f64).ln() + 2.0 * nll;
        assert_close(bic(nll, 3, n_trials), expected, 1e-12, "BIC from Eq. 14");
        // One extra free parameter adds exactly ln(N).
        assert_close(
            bic(nll, 4, n_trials) - bic(nll, 3, n_trials),
            (n_trials as f64).ln(),
            1e-12,
            "BIC penalty per parameter",
        );
        // The fit convenience uses the fitted parameter count.
        let fit = FittedListener {
            parameters: ModelParameters::barumerli2023_nh16_gp(),
            kappa_motor: default_kappa_motor(),
            nll,
            nll_initial: nll + 1.0,
            n_trials,
            n_evaluations: 10,
            params_fitted: vec![FitParameter::SigmaSpectral, FitParameter::SigmaPrior],
        };
        assert_close(
            fit.bic(),
            2.0 * (n_trials as f64).ln() + 2.0 * nll,
            1e-12,
            "FittedListener::bic",
        );
    }

    #[test]
    fn paper_2026_grid_has_the_published_count() {
        // Sec. 2.5: a quasi-uniform grid of T = 2,112 directions.
        let template = match TemplateGrid::paper_2026() {
            TemplateGrid::Fibonacci { points } => points,
            TemplateGrid::Measured => panic!("2026 grid must be generated"),
        };
        assert_eq!(template, 2_112);
        let source_dirs = capped_fibonacci(300, -40.0);
        let features = linear_field(&source_dirs);
        let out = features
            .interpolate(TemplateGrid::paper_2026())
            .expect("2026 template");
        assert_eq!(out.n_directions(), 2_112);
        assert!(
            out.directions()
                .iter()
                .all(|d| (norm(*d) - 1.0).abs() < 1e-12)
        );
    }

    /// Paper Sec. 2.3 and 3.3: responses generated from known parameters must
    /// be recovered by the two-stage maximum-likelihood fit.  The paper's
    /// 28-configuration campaign and its 33-participant HRTFs are not
    /// available here, so this is one configuration on the NH16 set with a
    /// reduced template and trial count; the tolerances are wide enough for
    /// that reduction and narrow enough to fail if the objective or the
    /// interpolation it consumes is wrong.
    #[test]
    #[ignore = "requires ABRAS_LOCALIZATION_DTF_SOFA: NH16 DTF SOFA, not redistributed"]
    fn parameter_recovery_round_trip_nh16() {
        let measured = nh16_features(SpectralCue::MagnitudeProfiles);
        // Templates: every eighth measured direction.  Targets: a spread of
        // near-horizontal directions, where the paper's stage-2 fit is defined.
        let template_indices: Vec<usize> = (0..measured.n_directions()).step_by(8).collect();
        let templates = measured.subset(&template_indices).expect("templates");
        let target_indices: Vec<usize> = measured
            .directions()
            .iter()
            .enumerate()
            .filter(|(_, d)| spherical_elevation_deg(**d).abs() <= 30.0)
            .map(|(index, _)| index)
            .step_by(31)
            .take(33)
            .collect();
        assert!(target_indices.len() >= 24, "enough targets");
        let targets = measured.subset(&target_indices).expect("targets");

        let truth = ModelParameters {
            sigma_itd: ModelParameters::SIGMA_ITD,
            sigma_ild_db: DEFAULT_FIT_SIGMA_ILD_DB,
            sigma_mon_db: 6.0,
            sigma_prior_deg: 30.0,
            sigma_motor_deg: 10.0,
        };
        let model =
            LocalizationModel::new(templates.clone(), truth, Prior::from_parameters(&truth))
                .expect("model");
        let responses = model.simulate(&targets, 3, true, 7).expect("simulate");
        let trials: Vec<LocalizationTrial> = responses
            .iter()
            .map(|response| LocalizationTrial {
                target_index: response.target_index,
                response: response.response,
            })
            .collect();

        let config = FitConfig {
            repetitions: 40,
            max_evaluations: 160,
            seed: 3,
            ..FitConfig::default()
        };
        let fit = fit_listener(&templates, &targets, &trials, &config).expect("fit");
        eprintln!(
            "truth: motor {:.2} deg, mon {:.2} dB, prior {:.2} deg",
            truth.sigma_motor_deg, truth.sigma_mon_db, truth.sigma_prior_deg
        );
        eprintln!(
            "fitted: motor {:.2} deg, mon {:.2} dB, prior {:.2} deg \
             (nll {:.2}, {} evaluations)",
            fit.parameters.sigma_motor_deg,
            fit.parameters.sigma_mon_db,
            fit.parameters.sigma_prior_deg,
            fit.nll,
            fit.n_evaluations
        );
        assert_eq!(fit.n_trials, trials.len());
        assert_eq!(
            fit.params_fitted,
            vec![FitParameter::SigmaSpectral, FitParameter::SigmaPrior]
        );
        // Motor noise is the best-identified parameter in the paper
        // (r = 0.97, mean bias -0.1 deg); allow a 25% band here.
        assert!(
            (fit.parameters.sigma_motor_deg - truth.sigma_motor_deg).abs()
                <= 0.25 * truth.sigma_motor_deg,
            "motor noise not recovered: {:.2} vs {:.2} deg",
            fit.parameters.sigma_motor_deg,
            truth.sigma_motor_deg
        );
        // The paper reports positive biases and weaker recovery for the
        // spectral and prior widths (r = 0.85, 0.84); allow a factor of 1.5.
        let ratio = |fitted: f64, true_value: f64| (fitted / true_value).ln().abs();
        assert!(
            ratio(fit.parameters.sigma_mon_db, truth.sigma_mon_db) <= 1.5f64.ln(),
            "spectral noise not recovered: {:.2} vs {:.2} dB",
            fit.parameters.sigma_mon_db,
            truth.sigma_mon_db
        );
        assert!(
            ratio(fit.parameters.sigma_prior_deg, truth.sigma_prior_deg) <= 1.5f64.ln(),
            "prior width not recovered: {:.2} vs {:.2} deg",
            fit.parameters.sigma_prior_deg,
            truth.sigma_prior_deg
        );
    }

    /// Per-direction spectral amplitude in dB, both ears, one value per FFT
    /// bin in `[low_hz, high_hz]`.
    fn spectral_amplitudes(
        hrirs: &BinauralHrirSet,
        low_hz: f64,
        high_hz: f64,
    ) -> (Vec<f64>, usize) {
        let n = hrirs.len();
        let reference = hrirs
            .left
            .iter()
            .chain(hrirs.right.iter())
            .flat_map(|ir| ir.iter())
            .fold(0.0f64, |acc, s| acc.max(s.abs()))
            .max(f64::MIN_POSITIVE);
        let left: Vec<Vec<f64>> = hrirs
            .left
            .iter()
            .map(|ir| fft::rfft(ir).iter().map(|c| c.norm()).collect())
            .collect();
        let right: Vec<Vec<f64>> = hrirs
            .right
            .iter()
            .map(|ir| fft::rfft(ir).iter().map(|c| c.norm()).collect())
            .collect();
        let bins = left[0].len();
        let bin_hz = hrirs.sample_rate_hz / (2.0 * (bins - 1) as f64);
        let selected: Vec<usize> = (0..bins)
            .filter(|&k| {
                let f = k as f64 * bin_hz;
                f >= low_hz && f <= high_hz
            })
            .collect();
        let floor = reference * 1e-6;
        let mut out = Vec::with_capacity(n * 2 * selected.len());
        for row in 0..n {
            for k in &selected {
                out.push(20.0 * (left[row][*k].max(floor) / reference).log10());
            }
            for k in &selected {
                out.push(20.0 * (right[row][*k].max(floor) / reference).log10());
            }
        }
        (out, selected.len())
    }

    /// Spectral reconstruction error per interpolation method (Sec. 3.2).
    #[test]
    #[ignore = "requires ABRAS_LOCALIZATION_DTF_SOFA: NH16 DTF SOFA, not redistributed"]
    fn spectral_reconstruction_error_per_interpolator_nh16() {
        // Barumerli et al. (2026), Sec. 3.2 reports a spectral-amplitude
        // RMSE over source positions, frequencies and 33 participants:
        // 2.03 +/- 0.04 dB for barumerli2023, 0.23 +/- 0.01 dB for SHMAX,
        // 0.24 +/- 0.00 dB for barycentric and 0.49 +/- 0.02 dB for SH, and
        // concludes that full-sphere coverage and high-frequency spectral
        // preservation dominate the choice of algorithm.
        //
        // Those 33 SONICOM HRTFs are not published, and the paper does not
        // specify the reconstruction protocol (barycentric is exact at its
        // source directions, so the published 0.24 dB cannot be an in-sample
        // error).  Exact reproduction is therefore impossible.  This test
        // measures the same quantity on the NH16 DTF set with an explicit
        // in-sample protocol: all 1550 measured directions are both source
        // and query, each method reconstructs the spectral amplitudes (both
        // ears, 0.7-18 kHz FFT bins) at those directions, and the error is
        // measured against the measured values.  On this data barumerli2023
        // lands in the published 2.03 dB class and is more than three times
        // worse than SHMAX; SHMAX is the best SH method; SH selects order 17
        // here (the paper's denser SONICOM grid gives 11) and does not
        // reproduce the published 0.49 dB.  Barycentric is exact at source
        // directions by construction, so its published floor is not
        // comparable and is asserted only as zero.
        let path = dtf_sofa_path();
        let sofa = crate::sofa::read_sofa_file(&path).expect("read SOFA");
        let hrirs = BinauralHrirSet::from_sofa(&sofa).expect("binaural set");
        let directions = hrirs.directions.clone();
        let (amplitudes, n_bins) = spectral_amplitudes(&hrirs, 700.0, 18_000.0);
        let rows: Vec<usize> = (0..directions.len()).collect();
        let source = SpatialFeatures::from_cues(
            rows.iter().map(|&i| directions[i]).collect(),
            rows.iter().map(|_| 0.0).collect(),
            rows.iter().map(|_| 0.0).collect(),
            rows.iter()
                .map(|&i| amplitudes[i * 2 * n_bins..(i + 1) * 2 * n_bins].to_vec())
                .collect(),
            SpectralCue::MagnitudeProfiles,
        )
        .expect("source features");
        let source_dirs: Vec<[f64; 3]> = rows.iter().map(|&i| directions[i]).collect();
        let config = TwoStepConfig::default();
        let mut rmse = Vec::new();
        for method in TemplateInterpolation::ALL {
            let reconstructed = source
                .interpolate_to(&source_dirs, method, &config)
                .unwrap_or_else(|e| panic!("{}: {e}", method.name()));
            let profiles = reconstructed.monaural_mp_db().expect("profiles");
            let mut sum = 0.0;
            let mut count = 0usize;
            for (row, &index) in rows.iter().enumerate() {
                for k in 0..2 * n_bins {
                    let difference =
                        profiles[row * 2 * n_bins + k] - amplitudes[index * 2 * n_bins + k];
                    sum += difference * difference;
                    count += 1;
                }
            }
            let value = (sum / count as f64).sqrt();
            eprintln!(
                "{}: reconstruction RMSE {value:.4} dB over {} positions x {n_bins} bins",
                method.name(),
                rows.len()
            );
            rmse.push(value);
        }
        let (barumerli, sh, shmax, barycentric) = (rmse[0], rmse[1], rmse[2], rmse[3]);
        // Published: 2.03 (barumerli2023), 0.49 (SH), 0.23 (SHMAX), 0.24
        // (barycentric).  The NH16 DTF spectra are smoother than raw HRTFs, so
        // the absolute errors differ; the ordering and the order-of-magnitude
        // gap are what this data can reproduce.
        assert!(
            barumerli > 1.5 && barumerli < 4.0,
            "barumerli2023 error {barumerli:.3} dB should be of the published 2.03 dB class"
        );
        assert!(
            shmax < 1.5,
            "SHMAX error {shmax:.3} dB should be of the published 0.23 dB class"
        );
        assert!(
            barumerli > 3.0 * shmax,
            "barumerli2023 ({barumerli:.3} dB) must be far worse than SHMAX ({shmax:.3} dB)"
        );
        assert!(
            sh < barumerli && shmax <= sh,
            "ordering barumerli2023 > SH >= SHMAX violated: {barumerli:.3}, {sh:.3}, {shmax:.3}"
        );
        assert!(
            barycentric < 1e-9,
            "barycentric reconstructs source directions exactly, got {barycentric:.3e} dB"
        );
    }

    /// `ABRAS_SABOTAGE_*` switches are affirmative only. Unset, empty, `"0"`,
    /// `"false"`, `"no"` and whitespace must all leave the invariant on; only
    /// `"1"` and `"true"` may turn it off.
    #[test]
    fn sabotage_switches_require_an_explicit_affirmative() {
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
            Some("TRUE"),
        ] {
            assert!(
                !sabotage_flag_enabled(value),
                "{value:?} must not enable a sabotage switch"
            );
        }
        for value in [Some("1"), Some("true")] {
            assert!(
                sabotage_flag_enabled(value),
                "{value:?} must enable a sabotage switch"
            );
        }
    }

    /// A length error must name the array that actually disagrees.
    ///
    /// The historical diagnostic reported `min(left, right)`, so a right array
    /// that was too long produced "expected 3 entries, got 3" — an error that
    /// points at a compliant array.
    #[test]
    fn length_errors_report_the_offending_array() {
        let dirs = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let ir = vec![1.0, 0.0, 0.0, 0.0];
        match BinauralHrirSet::new(
            48_000.0,
            dirs.clone(),
            vec![ir.clone(); 3],
            vec![ir.clone(); 4],
        ) {
            Err(LocalizationError::LengthMismatch {
                what,
                expected,
                got,
            }) => {
                assert_eq!(expected, 3);
                assert_eq!(got, 4, "must name the offending length, not min()");
                assert!(
                    what.contains("right"),
                    "must name the offending array: {what}"
                );
            }
            other => panic!("expected a right-row mismatch, got {other:?}"),
        }

        let mut right = vec![ir.clone(); 3];
        right[1] = vec![1.0; 7];
        match BinauralHrirSet::new(48_000.0, dirs.clone(), vec![ir; 3], right) {
            Err(LocalizationError::LengthMismatch {
                what,
                expected,
                got,
            }) => {
                assert_eq!(expected, 4);
                assert_eq!(got, 7, "must name the offending length, not min()");
                assert!(
                    what.contains("right"),
                    "must name the offending array: {what}"
                );
            }
            other => panic!("expected a right-tap mismatch, got {other:?}"),
        }

        // The cue-row check must report a longer offender the same way.
        match SpatialFeatures::from_cues(
            dirs,
            vec![0.0; 4],
            vec![0.0; 3],
            vec![vec![0.0; 2]; 3],
            SpectralCue::MagnitudeProfiles,
        ) {
            Err(LocalizationError::LengthMismatch { expected, got, .. }) => {
                assert_eq!(expected, 3);
                assert_eq!(got, 4, "must name the offending length, not min()");
            }
            other => panic!("expected a cue-row mismatch, got {other:?}"),
        }
    }

    /// `from_sofa` must decide receiver order explicitly: a tied (or absent)
    /// receiver geometry follows the AES69 order — receiver 0 is the left ear —
    /// while distinct finite y coordinates override it. A non-finite coordinate
    /// is malformed data and must be reported.
    #[test]
    fn from_sofa_receiver_order_is_explicit() {
        use crate::sofa::{PositionMetadata, SimpleFreeFieldHrir, SofaMetadata};

        fn sofa_with_receivers(positions: Vec<[f64; 3]>) -> SimpleFreeFieldHrir {
            SimpleFreeFieldHrir {
                metadata: SofaMetadata::default(),
                m: 1,
                r: 2,
                n: 4,
                sampling_rate_hz: 48_000.0,
                // Receiver 0 carries a 1.0 onset, receiver 1 a 2.0 onset.
                ir: vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
                delay_samples: vec![0.0, 0.0],
                source_position: vec![[0.0, 0.0, 1.0]],
                receiver_position: positions,
                listener_position: vec![[0.0, 0.0, 0.0]],
                listener_view: vec![[1.0, 0.0, 0.0]],
                listener_up: vec![[0.0, 0.0, 1.0]],
                source_view: None,
                source_up: None,
                emitter_position: None,
                position_metadata: PositionMetadata::default(),
                normalization: None,
            }
        }
        // (left onset, right onset) identifies which receiver was used.
        let onsets = |set: &BinauralHrirSet| (set.left[0][0], set.right[0][0]);

        // Tied y: geometry says nothing, so receiver 0 is the left ear.
        // The sabotage switch inverts this fallback, so this assertion is the
        // leg that goes red under ABRAS_SABOTAGE_LOCALIZATION_ORDER.
        let tied = BinauralHrirSet::from_sofa(&sofa_with_receivers(vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]))
        .expect("tied receiver geometry");
        assert_eq!(
            onsets(&tied),
            (1.0, 2.0),
            "a tied receiver geometry must keep receiver 0 = left"
        );

        // Distinct y overrides the convention in both directions.
        let natural = BinauralHrirSet::from_sofa(&sofa_with_receivers(vec![
            [0.0, 0.08, 0.0],
            [0.0, -0.08, 0.0],
        ]))
        .expect("left-first receiver geometry");
        assert_eq!(onsets(&natural), (1.0, 2.0), "+y is the left ear");

        let swapped = BinauralHrirSet::from_sofa(&sofa_with_receivers(vec![
            [0.0, -0.08, 0.0],
            [0.0, 0.08, 0.0],
        ]))
        .expect("right-first receiver geometry");
        assert_eq!(
            onsets(&swapped),
            (2.0, 1.0),
            "the larger +y coordinate must win even when it is receiver 1"
        );

        // Absent positions use the same documented convention as a tie.
        let absent = BinauralHrirSet::from_sofa(&sofa_with_receivers(Vec::new()))
            .expect("absent receiver geometry");
        assert_eq!(onsets(&absent), (1.0, 2.0));

        // A non-finite coordinate is not a tie.
        let bad = BinauralHrirSet::from_sofa(&sofa_with_receivers(vec![
            [f64::NAN, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]));
        assert!(
            matches!(bad, Err(LocalizationError::InvalidParameter(_))),
            "non-finite receiver position must be rejected, got {bad:?}"
        );
    }

    /// `erb_space` is public: an absurd spacing must be refused instead of
    /// asking the allocator for tens of gigabytes.
    #[test]
    fn erb_space_refuses_an_unbounded_band_request() {
        let bands = erb_space(700.0, 18_000.0, DEFAULT_ERB_SPACING).expect("default bands");
        assert_eq!(
            bands.len(),
            28,
            "the paper's 0.7-18 kHz one-ERB grid has 28 bands"
        );
        // 1e-12 ERB spacing asks for ~4e10 bands.
        match erb_space(700.0, 18_000.0, 1e-12) {
            Err(LocalizationError::InvalidSpectralRange { .. }) => {}
            other => panic!("expected a spectral-range error, got {other:?}"),
        }
        assert!(erb_space(700.0, 18_000.0, 1e-12).is_err());
    }

    /// A zero direction is malformed input everywhere; no consumer may quietly
    /// move it to `+x`.
    #[test]
    fn zero_direction_is_rejected_in_every_direction_consumer() {
        let grid = vec![
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
        ];
        let zero = [0.0, 0.0, 0.0];
        let is_zero_direction = |error: &LocalizationError| {
            matches!(
                error,
                LocalizationError::InvalidParameter("zero direction vector")
            )
        };
        match barycentric_weights(&grid, &[zero], 1) {
            Err(error) => assert!(is_zero_direction(&error), "unexpected error: {error}"),
            Ok(_) => panic!("a zero output direction must be rejected"),
        }
        let mut with_zero = grid;
        with_zero.push(zero);
        match complement_sampling(&with_zero) {
            Err(error) => assert!(is_zero_direction(&error), "unexpected error: {error}"),
            Ok(_) => panic!("a zero grid direction must be rejected"),
        }
        match find_max_order(&with_zero, 3, 1e4, 0.01) {
            Err(error) => assert!(is_zero_direction(&error), "unexpected error: {error}"),
            Ok(order) => panic!("a zero grid direction must be rejected, got order {order}"),
        }
    }

    /// `BinauralHrirSet`'s fields are public, so the extractor must re-check the
    /// grid shape instead of zipping to the shorter row.
    #[test]
    fn feature_extraction_rejects_a_ragged_hrir_set() {
        let ir = vec![1.0, 0.0, 0.0, 0.0];
        let ragged = BinauralHrirSet {
            sample_rate_hz: 48_000.0,
            directions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            left: vec![ir.clone(), ir],
            right: vec![vec![1.0, 0.0, 0.0, 0.0], vec![1.0, 0.0]],
        };
        match SpatialFeatures::from_hrirs(&ragged, &FeatureConfig::default()) {
            Err(LocalizationError::LengthMismatch { expected, got, .. }) => {
                assert_eq!(expected, 4);
                assert_eq!(got, 2);
            }
            other => panic!("a ragged HRIR set must be rejected, got {other:?}"),
        }
    }
}
