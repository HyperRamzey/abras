//! ISO 226:2023 normal equal-loudness contours and the Missing-6dB target policy.
//!
//! # ISO 226:2023
//!
//! ISO 226:2023(E) (third edition, 2023-03) defines the sound pressure level of a
//! pure tone at frequency `f` that is perceived as equally loud as a 1 kHz tone
//! whose level is `L_N` phon. `L_N` is both the loudness level in phon and the
//! 1 kHz sound pressure level in dB, so at 1 kHz the two scales coincide.
//!
//! The model is the standard's Formula (1), evaluated with the per-frequency
//! coefficients of Table 1:
//!
//! ```text
//! L_f = (10/alpha_f) * lg{ (4e-10)^(alpha_r - alpha_f)
//!       * [10^(alpha_r * L_N / 10) - 10^(alpha_r * T_r / 10)]
//!       + 10^(alpha_f * (T_f + L_U) / 10) } - L_U
//! ```
//!
//! and Formula (2) for the inverse:
//!
//! ```text
//! L_N = (10/alpha_r) * lg{ [10^(alpha_f * (L_f + L_U) / 10)
//!       - 10^(alpha_f * (T_f + L_U) / 10)] / (4e-10)^(alpha_r - alpha_f)
//!       + 10^(alpha_r * T_r / 10) }
//! ```
//!
//! with `alpha_r = 0.300`, `T_r = 2.4 dB`, and `(p_0/p_a)^2 = 4e-10`
//! (`p_0 = 20 uPa`, `p_a = 1 Pa`).
//!
//! ## Source and cross-check
//!
//! The 29 `(alpha_f, L_U, T_f)` triples in [`ISO226_ALPHA_F`], [`ISO226_L_U_DB`]
//! and [`ISO226_T_F_DB`] are transcribed from **ISO 226:2023(E) Table 1**, page 4
//! of the iTeh Standards preview of the standard
//! (`https://cdn.standards.iteh.ai/samples/83117/6afa5bd94e0e4f32812c28c3b0a7b8ac/ISO-226-2023.pdf`,
//! accessed 2026-12-03). Formula (1) and Formula (2) are transcribed from
//! pages 2-3 of the same preview. The preview is the publisher's own front
//! matter through Annex A; the values are not re-derived from the 2003 edition.
//!
//! The implementation is cross-checked against two independent open
//! implementations of the third edition:
//!
//! * `github.com/GrigoryEvko/iso226-2023` (Table 1 transcription);
//! * `github.com/dsnyder0pc/iso-226`, whose `web/curves.json` publishes the
//!   computed ISO 226:2023 compensation curves and states they were verified
//!   against Annex B to within 0.05 dB.
//!
//! For a 60 phon contour and for the 60-vs-83 dB compensation curve, the values
//! produced here agree with `web/curves.json` to better than `5e-5 dB` across
//! its 150-point in-band grid, which is the precision of that file's rounding.
//!
//! ## What this module computes, and what it does not
//!
//! The standard tabulates the coefficients only at the 29 preferred
//! third-octave frequencies from 20 Hz to 12.5 kHz. [`coefficients_at`]
//! interpolates them linearly in `log10(f)` between those frequencies, the same
//! extension both cross-checked implementations use. Formula (1) is rated from
//! 20 phon upward (90 phon for 20 Hz - 4 kHz, 80 phon for 5 kHz - 12.5 kHz) and
//! is informative only below 20 phon; the standard notes that 90-100 phon data
//! exist only from one institute and only for 20 Hz - 1 kHz. This module does
//! not clamp to a frequency-dependent ceiling: [`LoudnessCompensation::new`]
//! enforces the overall 20-90 phon span, and callers that need the tighter
//! high-frequency limit can compare against [`ISO226_HF_MAX_PHON`].
//!
//! # The Missing-6dB target distinction
//!
//! The "missing 6 dB" is the observation that, at equal loudness, a headphone
//! needs roughly 6 dB more sound pressure at the eardrum than a loudspeaker at
//! low frequencies (Beranek 1949; Munson & Wiener 1952; Rudmose 1982; Fastl et
//! al. 1985; Keidser et al. 2000). Denk, Kohnen, Llorca-Bofi, Vorlander &
//! Kollmeier (2021, *Front. Psychol.* 12:623670,
//! `doi:10.3389/fpsyg.2021.623670`) revisited it and found the mismatch depends
//! on room acoustics and interaural coherence, is largest at low frequencies,
//! and **vanishes when the same waveforms are generated at the eardrum**.
//! Volk & Fastl (2011, AES 131st Convention paper 8488, sec. 2) reach the same
//! conclusion: binaural synthesis that reproduces the loudspeaker's eardrum
//! signals does not show the effect, while a conventional diotic headphone feed
//! does.
//!
//! This module therefore exposes the target choice as an explicit policy rather
//! than a flag:
//!
//! * [`Presentation::BinauralLoudspeakerMatched`] selects
//!   [`TargetBasis::FlatDiffuseField`]: the target is the diffuse-field HRTF
//!   normalized at 1 kHz, with no extra low-frequency shelf. This is the
//!   correct basis for the engine's binaural/room rendering, where the
//!   loudspeaker's eardrum signal is already reproduced and an added shelf
//!   would double the low-frequency energy.
//! * [`Presentation::ConventionalHeadphone`] selects
//!   [`TargetBasis::MissingSixDb`]: the diffuse-field target plus a +6 dB
//!   low-frequency shelf ([`MISSING_SIX_DB_SHELF_DB`], held to
//!   [`MISSING_SIX_DB_HOLD_HZ`] and tapering to 0 dB at
//!   [`MISSING_SIX_DB_ZERO_HZ`]), for a stereo/diotic headphone feed with no
//!   loudspeaker reference. The shelf is a policy choice anchored to the
//!   literature's 4-8 dB low-frequency range and "no difference around 3 kHz"
//!   (Keidser et al. 2000); it is not an ISO 226 value.
//!
//! The two corrections are orthogonal and additive:
//! [`HptfTargetPolicy::target_offset_db`] carries the presentation mismatch and
//! [`HptfTargetPolicy::equal_loudness_gain_db`] carries the level dependence.
//! The level term is identical for both bases - a shelf already present in the
//! target cancels when the phon balance is preserved - so a Missing-6dB policy
//! is exactly the flat policy plus the shelf. That invariant is tested.
//!
//! # Intended production call site
//!
//! The Regime-2 bake takes its diffuse-field target as caller-supplied knots
//! ([`Regime2Config::base_target_df_db`](crate::sofa::Regime2Config::base_target_df_db))
//! and samples them in `sofa::bake_regime2_headphone_correction` via
//! `regime2_target_db`. [`compensated_target_knots`] is the adapter: it adds a
//! policy's total gain to those knots before `Regime2Config::new`, which is the
//! CLI `--df-target` path in `abras-cli`. This module does not mutate that
//! shared path: `Regime2Config` carries no playback or reference level, so
//! choosing and plumbing those levels is a configuration decision outside this
//! module.
//!
//! # Sabotage
//!
//! `ABRAS_SABOTAGE_ISO226=1|true` makes the Missing-6dB shelf identically zero,
//! so `missing_six_db_shelf_holds_six_db_to_500_hz_and_is_zero_by_1_khz`,
//! `total_gain_differs_from_the_flat_target_by_exactly_the_shelf` and
//! `compensated_target_knots_adds_the_policy_gain` go red.
//! Unit-test only: the switch compiles to `false` in the shipped library.

use std::fmt;

/// Preferred third-octave frequencies of ISO 226:2023 Table 1, in Hz.
pub const ISO226_FREQUENCIES_HZ: [f64; 29] = [
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0,
    500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0,
    8000.0, 10000.0, 12500.0,
];

/// Exponent for loudness perception, `alpha_f`, ISO 226:2023 Table 1 column 2.
pub const ISO226_ALPHA_F: [f64; 29] = [
    0.635, 0.602, 0.569, 0.537, 0.509, 0.482, 0.456, 0.433, 0.412, 0.391, 0.373, 0.357, 0.343,
    0.330, 0.320, 0.311, 0.303, 0.300, 0.295, 0.292, 0.290, 0.290, 0.289, 0.289, 0.289, 0.293,
    0.303, 0.323, 0.354,
];

/// Magnitude of the linear transfer function normalized at 1 kHz, `L_U` in dB,
/// ISO 226:2023 Table 1 column 3. The 1 kHz entry is 0.0 by definition.
pub const ISO226_L_U_DB: [f64; 29] = [
    -31.5, -27.2, -23.1, -19.3, -16.1, -13.1, -10.4, -8.2, -6.3, -4.6, -3.2, -2.1, -1.2, -0.5, 0.0,
    0.4, 0.5, 0.0, -2.7, -4.2, -1.2, 1.4, 2.3, 1.0, -2.3, -7.2, -11.2, -10.9, -3.5,
];

/// Threshold of hearing, `T_f` in dB, ISO 226:2023 Table 1 column 4.
pub const ISO226_T_F_DB: [f64; 29] = [
    78.1, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9, 14.4, 11.4, 8.6, 6.2, 4.4, 3.0,
    2.2, 2.4, 3.5, 1.7, -1.3, -4.2, -6.0, -5.4, -1.5, 6.0, 12.6, 13.9, 12.3,
];

/// Exponent for loudness perception at 1 kHz, `alpha_r`, ISO 226:2023 s4.
pub const ISO226_ALPHA_R: f64 = 0.300;

/// Threshold of hearing at 1 kHz, `T_r` in dB, ISO 226:2023 s4.
pub const ISO226_T_R_DB: f64 = 2.4;

/// `(p_0/p_a)^2` with `p_0 = 20 uPa` and `p_a = 1 Pa`, the `4e-10` of Formula (1).
pub const ISO226_P0_OVER_PA_SQUARED: f64 = 4.0e-10;

/// Lowest frequency of the ISO 226:2023 table, in Hz.
pub const ISO226_MIN_FREQUENCY_HZ: f64 = 20.0;

/// Highest frequency of the ISO 226:2023 table, in Hz.
pub const ISO226_MAX_FREQUENCY_HZ: f64 = 12_500.0;

/// Lower limit of Formula (1): below 20 phon the standard calls it informative only.
pub const ISO226_MIN_PHON: f64 = 20.0;

/// Overall upper limit of Formula (1), in phon (90 at and below 4 kHz).
pub const ISO226_MAX_PHON: f64 = 90.0;

/// Frequency above which Formula (1) is rated only to [`ISO226_HF_MAX_PHON`].
pub const ISO226_HF_PHON_LIMIT_HZ: f64 = 5_000.0;

/// Upper limit of Formula (1) for 5 kHz - 12.5 kHz, in phon.
pub const ISO226_HF_MAX_PHON: f64 = 80.0;

/// Height of the Missing-6dB low-frequency shelf, in dB.
///
/// The classic "missing 6 dB" (Rudmose 1982; Denk et al. 2021). The literature
/// reports 4-8 dB across low frequencies, not a single standardized value; this
/// is the policy default, not an ISO 226 quantity.
pub const MISSING_SIX_DB_SHELF_DB: f64 = 6.0;

/// Frequency up to which the Missing-6dB shelf holds its full height, in Hz.
///
/// Keidser et al. (2000) measured about 8 dB around 500 Hz, so the shelf is
/// held through 500 Hz before tapering.
pub const MISSING_SIX_DB_HOLD_HZ: f64 = 500.0;

/// Frequency at which the Missing-6dB shelf reaches 0 dB, in Hz.
///
/// Targets are normalized at 1 kHz, and Keidser et al. (2000) found no
/// headphone/loudspeaker difference around 3 kHz; the taper ends at 1 kHz so
/// the normalization is exact.
pub const MISSING_SIX_DB_ZERO_HZ: f64 = 1_000.0;

/// Why an ISO 226 evaluation or a target-policy evaluation failed.
#[derive(Debug, Clone, PartialEq)]
pub enum Iso226Error {
    /// The frequency was `NaN` or infinite.
    NonFiniteFrequency {
        /// The offending value.
        frequency_hz: f64,
    },
    /// The frequency was outside the tabulated 20 Hz - 12.5 kHz span.
    FrequencyOutOfRange {
        /// The offending value.
        frequency_hz: f64,
    },
    /// A target-curve knot frequency was zero or negative.
    NonPositiveFrequency {
        /// The offending value.
        frequency_hz: f64,
    },
    /// A phon value was `NaN` or infinite.
    NonFinitePhon {
        /// The offending value.
        phon: f64,
    },
    /// A compensation level was outside the standard's 20-90 phon span.
    PhonOutOfRange {
        /// The offending value.
        phon: f64,
    },
    /// A sound pressure level was `NaN` or infinite.
    NonFiniteSpl {
        /// The offending value.
        spl_db: f64,
    },
    /// A target-curve knot level was `NaN` or infinite.
    NonFiniteLevel {
        /// The offending value.
        level_db: f64,
    },
    /// The formula's logarithm argument was non-positive, so no contour exists.
    UndefinedContour {
        /// The frequency at which the formula was evaluated.
        frequency_hz: f64,
    },
}

impl fmt::Display for Iso226Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteFrequency { frequency_hz } => {
                write!(f, "frequency {frequency_hz} Hz is not finite")
            }
            Self::FrequencyOutOfRange { frequency_hz } => write!(
                f,
                "frequency {frequency_hz} Hz is outside the ISO 226:2023 span \
                 {}..={} Hz",
                ISO226_MIN_FREQUENCY_HZ, ISO226_MAX_FREQUENCY_HZ
            ),
            Self::NonPositiveFrequency { frequency_hz } => {
                write!(f, "frequency {frequency_hz} Hz must be > 0")
            }
            Self::NonFinitePhon { phon } => {
                write!(f, "loudness level {phon} phon is not finite")
            }
            Self::PhonOutOfRange { phon } => write!(
                f,
                "loudness level {phon} phon is outside the compensated span \
                 {}..={} phon",
                ISO226_MIN_PHON, ISO226_MAX_PHON
            ),
            Self::NonFiniteSpl { spl_db } => {
                write!(f, "sound pressure level {spl_db} dB is not finite")
            }
            Self::NonFiniteLevel { level_db } => {
                write!(f, "target level {level_db} dB is not finite")
            }
            Self::UndefinedContour { frequency_hz } => write!(
                f,
                "ISO 226:2023 has no defined contour at {frequency_hz} Hz \
                 for that level"
            ),
        }
    }
}

impl std::error::Error for Iso226Error {}

/// The three per-frequency parameters of ISO 226:2023 Formula (1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Iso226Coefficients {
    /// Exponent for loudness perception, `alpha_f`.
    pub alpha_f: f64,
    /// Magnitude term normalized at 1 kHz, `L_U` in dB.
    pub l_u_db: f64,
    /// Threshold of hearing, `T_f` in dB.
    pub t_f_db: f64,
}

fn validate_frequency(frequency_hz: f64) -> Result<(), Iso226Error> {
    if !frequency_hz.is_finite() {
        return Err(Iso226Error::NonFiniteFrequency { frequency_hz });
    }
    if !(ISO226_MIN_FREQUENCY_HZ..=ISO226_MAX_FREQUENCY_HZ).contains(&frequency_hz) {
        return Err(Iso226Error::FrequencyOutOfRange { frequency_hz });
    }
    Ok(())
}

fn validate_compensation_phon(phon: f64) -> Result<(), Iso226Error> {
    if !phon.is_finite() {
        return Err(Iso226Error::NonFinitePhon { phon });
    }
    if !(ISO226_MIN_PHON..=ISO226_MAX_PHON).contains(&phon) {
        return Err(Iso226Error::PhonOutOfRange { phon });
    }
    Ok(())
}

/// The Table 1 coefficients at `frequency_hz`.
///
/// An exact table frequency returns that row verbatim. Any other frequency in
/// `20..=12500 Hz` linearly interpolates each coefficient in `log10(f)`, the
/// extension used by the cross-checked implementations; the standard itself
/// tabulates only the 29 preferred frequencies.
///
/// # Errors
///
/// [`Iso226Error::NonFiniteFrequency`] or
/// [`Iso226Error::FrequencyOutOfRange`].
pub fn coefficients_at(frequency_hz: f64) -> Result<Iso226Coefficients, Iso226Error> {
    validate_frequency(frequency_hz)?;
    if let Ok(index) =
        ISO226_FREQUENCIES_HZ.binary_search_by(|probe| probe.total_cmp(&frequency_hz))
    {
        return Ok(coeff_row(index));
    }
    let upper = ISO226_FREQUENCIES_HZ.partition_point(|&f| f < frequency_hz);
    debug_assert!(upper > 0 && upper < ISO226_FREQUENCIES_HZ.len());
    let lower = upper - 1;
    let x0 = ISO226_FREQUENCIES_HZ[lower].log10();
    let x1 = ISO226_FREQUENCIES_HZ[upper].log10();
    let t = (frequency_hz.log10() - x0) / (x1 - x0);
    let lerp = |a: f64, b: f64| a + t * (b - a);
    Ok(Iso226Coefficients {
        alpha_f: lerp(ISO226_ALPHA_F[lower], ISO226_ALPHA_F[upper]),
        l_u_db: lerp(ISO226_L_U_DB[lower], ISO226_L_U_DB[upper]),
        t_f_db: lerp(ISO226_T_F_DB[lower], ISO226_T_F_DB[upper]),
    })
}

fn coeff_row(index: usize) -> Iso226Coefficients {
    Iso226Coefficients {
        alpha_f: ISO226_ALPHA_F[index],
        l_u_db: ISO226_L_U_DB[index],
        t_f_db: ISO226_T_F_DB[index],
    }
}

/// Sound pressure level in dB of a tone at `frequency_hz` whose loudness level
/// is `phon`, per ISO 226:2023 Formula (1).
///
/// At 1 kHz this is the identity `phon -> phon`. `phon` may be any finite
/// value; the standard's rated range is 20-90 phon at 20 Hz - 4 kHz and 20-80
/// phon at 5 kHz - 12.5 kHz, and it calls the formula informative below
/// 20 phon.
///
/// # Errors
///
/// [`Iso226Error::NonFinitePhon`], [`Iso226Error::NonFiniteFrequency`],
/// [`Iso226Error::FrequencyOutOfRange`], or [`Iso226Error::UndefinedContour`]
/// when the formula's logarithm argument is non-positive.
pub fn spl_from_phon(phon: f64, frequency_hz: f64) -> Result<f64, Iso226Error> {
    if !phon.is_finite() {
        return Err(Iso226Error::NonFinitePhon { phon });
    }
    let c = coefficients_at(frequency_hz)?;
    let base = ISO226_P0_OVER_PA_SQUARED.powf(ISO226_ALPHA_R - c.alpha_f);
    let loudness = 10f64.powf(ISO226_ALPHA_R * phon / 10.0)
        - 10f64.powf(ISO226_ALPHA_R * ISO226_T_R_DB / 10.0);
    let threshold = 10f64.powf(c.alpha_f * (c.t_f_db + c.l_u_db) / 10.0);
    let argument = base * loudness + threshold;
    // Reject a non-finite or non-positive logarithm argument. `is_finite` is
    // tested first and `||` short-circuits, so the ordered `<=` comparison only
    // ever sees a real, non-NaN value: the pair is the exact complement of
    // `argument.is_finite() && argument > 0.0` with identical NaN semantics.
    if !argument.is_finite() || argument <= 0.0 {
        return Err(Iso226Error::UndefinedContour { frequency_hz });
    }
    Ok((10.0 / c.alpha_f) * argument.log10() - c.l_u_db)
}

/// Loudness level in phon of a tone at `frequency_hz` with sound pressure level
/// `spl_db`, per ISO 226:2023 Formula (2).
///
/// The inverse of [`spl_from_phon`] to floating-point precision. The same rated
/// ranges apply.
///
/// # Errors
///
/// [`Iso226Error::NonFiniteSpl`], [`Iso226Error::NonFiniteFrequency`],
/// [`Iso226Error::FrequencyOutOfRange`], or [`Iso226Error::UndefinedContour`].
pub fn phon_from_spl(spl_db: f64, frequency_hz: f64) -> Result<f64, Iso226Error> {
    if !spl_db.is_finite() {
        return Err(Iso226Error::NonFiniteSpl { spl_db });
    }
    let c = coefficients_at(frequency_hz)?;
    let numerator = 10f64.powf(c.alpha_f * (spl_db + c.l_u_db) / 10.0)
        - 10f64.powf(c.alpha_f * (c.t_f_db + c.l_u_db) / 10.0);
    let denominator = ISO226_P0_OVER_PA_SQUARED.powf(ISO226_ALPHA_R - c.alpha_f);
    let argument = numerator / denominator + 10f64.powf(ISO226_ALPHA_R * ISO226_T_R_DB / 10.0);
    // Reject a non-finite or non-positive logarithm argument. `is_finite` is
    // tested first and `||` short-circuits, so the ordered `<=` comparison only
    // ever sees a real, non-NaN value: the pair is the exact complement of
    // `argument.is_finite() && argument > 0.0` with identical NaN semantics.
    if !argument.is_finite() || argument <= 0.0 {
        return Err(Iso226Error::UndefinedContour { frequency_hz });
    }
    Ok((10.0 / ISO226_ALPHA_R) * argument.log10())
}

/// A validated `(playback, reference)` loudness-level pair for level-dependent
/// equal-loudness compensation.
///
/// Both values are 1 kHz levels in dB SPL, which is the loudness level in phon
/// at 1 kHz. [`Self::gain_db`] returns the difference in contour *shape*
/// between the two levels, normalized to 0 dB at 1 kHz:
///
/// ```text
/// G(f) = [S(f, playback) - playback] - [S(f, reference) - reference]
/// ```
///
/// where `S(f, L)` is [`spl_from_phon`]. A systematic offset common to both
/// levels - for example reading broadband C-weighted SPL instead of the
/// loudness level of an equally loud 1 kHz tone - cancels to first order; what
/// matters is that both levels are measured the same way.
///
/// Lowering the level from the reference boosts the low and high extremes
/// (the familiar "loudness" correction); raising it cuts them. At the reference
/// level the gain is identically zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoudnessCompensation {
    playback_phon: f64,
    reference_phon: f64,
}

impl LoudnessCompensation {
    /// Validate a playback/reference pair.
    ///
    /// # Errors
    ///
    /// [`Iso226Error::NonFinitePhon`] or [`Iso226Error::PhonOutOfRange`] when
    /// either value is outside the standard's 20-90 phon span.
    pub fn new(playback_phon: f64, reference_phon: f64) -> Result<Self, Iso226Error> {
        validate_compensation_phon(playback_phon)?;
        validate_compensation_phon(reference_phon)?;
        Ok(Self {
            playback_phon,
            reference_phon,
        })
    }

    /// The playback level in phon (1 kHz dB SPL).
    #[must_use]
    pub fn playback_phon(&self) -> f64 {
        self.playback_phon
    }

    /// The reference (mastering) level in phon (1 kHz dB SPL).
    #[must_use]
    pub fn reference_phon(&self) -> f64 {
        self.reference_phon
    }

    /// The level-dependent compensation at `frequency_hz`, in dB.
    ///
    /// # Errors
    ///
    /// The frequency errors of [`spl_from_phon`].
    pub fn gain_db(&self, frequency_hz: f64) -> Result<f64, Iso226Error> {
        let playback_spl = spl_from_phon(self.playback_phon, frequency_hz)?;
        let reference_spl = spl_from_phon(self.reference_phon, frequency_hz)?;
        Ok((playback_spl - self.playback_phon) - (reference_spl - self.reference_phon))
    }
}

/// The level-dependent equal-loudness compensation at `frequency_hz`, in dB.
///
/// Convenience wrapper around [`LoudnessCompensation`].
///
/// # Errors
///
/// [`LoudnessCompensation::new`] and [`LoudnessCompensation::gain_db`] errors.
pub fn compensation_gain_db(
    playback_phon: f64,
    reference_phon: f64,
    frequency_hz: f64,
) -> Result<f64, Iso226Error> {
    LoudnessCompensation::new(playback_phon, reference_phon)?.gain_db(frequency_hz)
}

/// The headphone target basis relative to a flat diffuse-field HRTF target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetBasis {
    /// The diffuse-field HRTF normalized at 1 kHz, with no extra shelf.
    ///
    /// Correct when the renderer reproduces the loudspeaker's eardrum signals
    /// (binaural/room rendering), where the missing-6dB effect vanishes.
    FlatDiffuseField,
    /// The diffuse-field target plus the +6 dB Missing-6dB low-frequency shelf.
    ///
    /// For a conventional stereo/diotic headphone feed with no loudspeaker
    /// reference, where the headphone-vs-loudspeaker eardrum-level mismatch
    /// applies.
    MissingSixDb,
}

/// How the headphone signal is presented.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Presentation {
    /// The renderer reproduces the loudspeaker's eardrum signals (individual
    /// HRTF and room rendering, as in this engine's binaural chain).
    BinauralLoudspeakerMatched,
    /// A conventional stereo/diotic headphone feed with no loudspeaker
    /// reference.
    ConventionalHeadphone,
}

impl Presentation {
    /// The target basis this presentation requires.
    #[must_use]
    pub fn target_basis(self) -> TargetBasis {
        match self {
            Self::BinauralLoudspeakerMatched => TargetBasis::FlatDiffuseField,
            Self::ConventionalHeadphone => TargetBasis::MissingSixDb,
        }
    }
}

/// The Missing-6dB shelf height at `frequency_hz`, in dB.
///
/// Full height at and below [`MISSING_SIX_DB_HOLD_HZ`], linear in `log10(f)`
/// down to 0 dB at [`MISSING_SIX_DB_ZERO_HZ`], zero above it. Frequencies
/// below 20 Hz hold the shelf flat; the curve is a policy shape, not an ISO
/// 226 quantity.
fn missing_six_db_shelf_db(frequency_hz: f64) -> f64 {
    if iso226_sabotage() {
        return 0.0;
    }
    if frequency_hz <= MISSING_SIX_DB_HOLD_HZ {
        MISSING_SIX_DB_SHELF_DB
    } else if frequency_hz >= MISSING_SIX_DB_ZERO_HZ {
        0.0
    } else {
        let span = (MISSING_SIX_DB_ZERO_HZ / MISSING_SIX_DB_HOLD_HZ).ln();
        let remaining = (MISSING_SIX_DB_ZERO_HZ / frequency_hz).ln();
        MISSING_SIX_DB_SHELF_DB * remaining / span
    }
}

/// The target offset relative to a flat diffuse-field HRTF, in dB.
///
/// [`TargetBasis::FlatDiffuseField`] is identically 0;
/// [`TargetBasis::MissingSixDb`] is [`missing_six_db_shelf_db`].
///
/// # Errors
///
/// [`Iso226Error::NonFiniteFrequency`] or
/// [`Iso226Error::NonPositiveFrequency`].
pub fn target_offset_db(basis: TargetBasis, frequency_hz: f64) -> Result<f64, Iso226Error> {
    if !frequency_hz.is_finite() {
        return Err(Iso226Error::NonFiniteFrequency { frequency_hz });
    }
    if frequency_hz <= 0.0 {
        return Err(Iso226Error::NonPositiveFrequency { frequency_hz });
    }
    Ok(match basis {
        TargetBasis::FlatDiffuseField => 0.0,
        TargetBasis::MissingSixDb => missing_six_db_shelf_db(frequency_hz),
    })
}

/// A validated HpTF target policy: a target basis plus the level-dependent
/// compensation pair.
///
/// The total gain on top of a flat diffuse-field HRTF is
/// [`Self::target_offset_db`] (presentation mismatch) plus
/// [`Self::equal_loudness_gain_db`] (level dependence). The level term does
/// not depend on the basis: a shelf already present in the target cancels when
/// the phon balance is preserved, so switching from
/// [`TargetBasis::FlatDiffuseField`] to [`TargetBasis::MissingSixDb`] changes
/// the total by exactly the shelf at every frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HptfTargetPolicy {
    basis: TargetBasis,
    compensation: LoudnessCompensation,
}

impl HptfTargetPolicy {
    /// Build a policy from a basis and a playback/reference pair.
    ///
    /// # Errors
    ///
    /// [`LoudnessCompensation::new`] errors.
    pub fn new(
        basis: TargetBasis,
        playback_phon: f64,
        reference_phon: f64,
    ) -> Result<Self, Iso226Error> {
        Ok(Self {
            basis,
            compensation: LoudnessCompensation::new(playback_phon, reference_phon)?,
        })
    }

    /// Build a policy from a presentation, resolving the target basis through
    /// [`Presentation::target_basis`].
    ///
    /// # Errors
    ///
    /// [`LoudnessCompensation::new`] errors.
    pub fn from_presentation(
        presentation: Presentation,
        playback_phon: f64,
        reference_phon: f64,
    ) -> Result<Self, Iso226Error> {
        Self::new(presentation.target_basis(), playback_phon, reference_phon)
    }

    /// The selected target basis.
    #[must_use]
    pub fn basis(&self) -> TargetBasis {
        self.basis
    }

    /// The playback/reference pair.
    #[must_use]
    pub fn compensation(&self) -> LoudnessCompensation {
        self.compensation
    }

    /// The target offset at `frequency_hz`, in dB.
    ///
    /// # Errors
    ///
    /// [`target_offset_db`] errors.
    pub fn target_offset_db(&self, frequency_hz: f64) -> Result<f64, Iso226Error> {
        target_offset_db(self.basis, frequency_hz)
    }

    /// The level-dependent equal-loudness gain at `frequency_hz`, in dB.
    ///
    /// # Errors
    ///
    /// [`LoudnessCompensation::gain_db`] errors.
    pub fn equal_loudness_gain_db(&self, frequency_hz: f64) -> Result<f64, Iso226Error> {
        self.compensation.gain_db(frequency_hz)
    }

    /// The total gain on top of a flat diffuse-field HRTF at `frequency_hz`, in
    /// dB: target offset plus level-dependent compensation.
    ///
    /// # Errors
    ///
    /// [`Self::target_offset_db`] or [`Self::equal_loudness_gain_db`] errors.
    pub fn total_gain_db(&self, frequency_hz: f64) -> Result<f64, Iso226Error> {
        Ok(self.target_offset_db(frequency_hz)? + self.equal_loudness_gain_db(frequency_hz)?)
    }
}

/// Add a policy's total gain to caller-supplied diffuse-field target knots.
///
/// Each `(frequency_hz, level_db)` knot becomes
/// `(frequency_hz, level_db + policy.total_gain_db(frequency_hz))`, ready for
/// [`Regime2Config::new`](crate::sofa::Regime2Config::new). Knots outside the
/// ISO 226 span hold the edge compensation (20 Hz or 12.5 kHz) rather than
/// extrapolating the contour, matching the flat-held extrapolation used for the
/// Regime-2 design grid.
///
/// Ordering is preserved and not validated here; the consumer
/// (`validate_regime2_curve`) is the authority on strictly increasing
/// frequencies.
///
/// # Errors
///
/// [`Iso226Error::NonFiniteFrequency`], [`Iso226Error::NonPositiveFrequency`],
/// [`Iso226Error::NonFiniteLevel`], or an interpolation error from
/// [`HptfTargetPolicy::total_gain_db`] at the clamped edge.
pub fn compensated_target_knots(
    base_diffuse_field_db: &[(f64, f64)],
    policy: &HptfTargetPolicy,
) -> Result<Vec<(f64, f64)>, Iso226Error> {
    let mut out = Vec::with_capacity(base_diffuse_field_db.len());
    for &(frequency_hz, level_db) in base_diffuse_field_db {
        if !frequency_hz.is_finite() {
            return Err(Iso226Error::NonFiniteFrequency { frequency_hz });
        }
        if frequency_hz <= 0.0 {
            return Err(Iso226Error::NonPositiveFrequency { frequency_hz });
        }
        if !level_db.is_finite() {
            return Err(Iso226Error::NonFiniteLevel { level_db });
        }
        let eval_hz = frequency_hz.clamp(ISO226_MIN_FREQUENCY_HZ, ISO226_MAX_FREQUENCY_HZ);
        out.push((frequency_hz, level_db + policy.total_gain_db(eval_hz)?));
    }
    Ok(out)
}

/// `ABRAS_SABOTAGE_ISO226=1|true` zeroes the Missing-6dB shelf, so
/// `missing_six_db_shelf_holds_six_db_to_500_hz_and_is_zero_by_1_khz`,
/// `total_gain_differs_from_the_flat_target_by_exactly_the_shelf` and
/// `compensated_target_knots_adds_the_policy_gain` go red.
#[cfg(test)]
fn iso226_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_ISO226").ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// See the `cfg(test)` definition; the shipped library never perturbs the shelf.
#[cfg(not(test))]
#[inline]
fn iso226_sabotage() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL_DB: f64 = 1e-9;

    fn close(actual: f64, expected: f64, what: &str) {
        assert!(
            (actual - expected).abs() <= TOL_DB,
            "{what}: expected {expected:.9} dB, got {actual:.9} dB"
        );
    }

    #[test]
    fn table_1_matches_iso_226_2023() {
        // ISO 226:2023(E) Table 1, page 4 of the iTeh preview. Pinned verbatim
        // so a transcription slip in any column is a test failure.
        let frequencies = [
            20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0,
            400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0,
            5000.0, 6300.0, 8000.0, 10000.0, 12500.0,
        ];
        assert_eq!(ISO226_FREQUENCIES_HZ, frequencies);
        assert_eq!(ISO226_ALPHA_F.len(), frequencies.len());
        assert_eq!(ISO226_L_U_DB.len(), frequencies.len());
        assert_eq!(ISO226_T_F_DB.len(), frequencies.len());
        // The 1 kHz entries define alpha_r and T_r; L_U is zero there by
        // definition. Checking them catches a column misalignment.
        assert_eq!(ISO226_ALPHA_F[17], ISO226_ALPHA_R);
        assert_eq!(ISO226_T_F_DB[17], ISO226_T_R_DB);
        assert_eq!(ISO226_L_U_DB[17], 0.0);
        // Spot values from the published table.
        close(ISO226_ALPHA_F[0], 0.635, "alpha_f at 20 Hz");
        close(ISO226_L_U_DB[0], -31.5, "L_U at 20 Hz");
        close(ISO226_T_F_DB[0], 78.1, "T_f at 20 Hz");
        close(ISO226_ALPHA_F[28], 0.354, "alpha_f at 12.5 kHz");
        close(ISO226_L_U_DB[28], -3.5, "L_U at 12.5 kHz");
        close(ISO226_T_F_DB[28], 12.3, "T_f at 12.5 kHz");
    }

    #[test]
    fn one_khz_maps_phon_to_spl_one_to_one() {
        for phon in [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0] {
            close(
                spl_from_phon(phon, 1000.0).expect("1 kHz is in range"),
                phon,
                "spl_from_phon at 1 kHz",
            );
            close(
                phon_from_spl(phon, 1000.0).expect("1 kHz is in range"),
                phon,
                "phon_from_spl at 1 kHz",
            );
        }
    }

    #[test]
    fn formula_1_reproduces_the_published_contours() {
        // ISO 226:2023 Formula (1) with Table 1, evaluated at the 60 phon
        // contour. The expected values were computed from the standard's own
        // formula and agree with github.com/dsnyder0pc/iso-226's published
        // `web/curves.json` (ISO 226:2023) to better than 5e-5 dB.
        for (frequency_hz, expected_spl_db) in [
            (20.0, 109.368_066_436_817),
            (50.0, 89.930_407_907_493),
            (100.0, 78.504_016_162_159),
            (200.0, 69.731_201_255_658),
            (500.0, 62.062_655_614_863),
            (1000.0, 60.0),
            (2000.0, 59.997_500_037_553),
            (4000.0, 57.650_924_402_632),
            (8000.0, 71.502_992_634_553),
            (12500.0, 68.577_167_570_955),
        ] {
            close(
                spl_from_phon(60.0, frequency_hz).expect("60 phon is rated"),
                expected_spl_db,
                &format!("60 phon at {frequency_hz} Hz"),
            );
        }
        // A second level, to catch a formula that happens to fit at 60 phon.
        for (frequency_hz, expected_spl_db) in [
            (20.0, 99.743_140_398_191),
            (100.0, 64.239_687_846_054),
            (1000.0, 40.0),
            (4000.0, 36.722_270_139_914),
            (10000.0, 54.382_235_181_317),
        ] {
            close(
                spl_from_phon(40.0, frequency_hz).expect("40 phon is rated"),
                expected_spl_db,
                &format!("40 phon at {frequency_hz} Hz"),
            );
        }
        for (frequency_hz, expected_spl_db) in [
            (20.0, 118.860_417_940_770),
            (100.0, 92.460_642_396_735),
            (1000.0, 80.0),
            (4000.0, 78.453_929_776_171),
            (8000.0, 91.330_018_222_910),
        ] {
            close(
                spl_from_phon(80.0, frequency_hz).expect("80 phon is rated"),
                expected_spl_db,
                &format!("80 phon at {frequency_hz} Hz"),
            );
        }
    }

    #[test]
    fn formula_2_inverts_formula_1() {
        // 20/40/60/80 phon are rated at every tabulated frequency; 90 phon is
        // rated only at and below 4 kHz.
        const RATED_AT_ALL: [f64; 5] = [20.0, 40.0, 60.0, 80.0, 90.0];
        const RATED_ABOVE_4KHZ: [f64; 4] = [20.0, 40.0, 60.0, 80.0];
        for (index, &frequency_hz) in ISO226_FREQUENCIES_HZ.iter().enumerate() {
            let levels: &[f64] = if index <= 23 {
                &RATED_AT_ALL
            } else {
                &RATED_ABOVE_4KHZ
            };
            for &phon in levels {
                let spl = spl_from_phon(phon, frequency_hz)
                    .unwrap_or_else(|e| panic!("{phon} phon at {frequency_hz} Hz: {e}"));
                let back = phon_from_spl(spl, frequency_hz)
                    .unwrap_or_else(|e| panic!("inverse at {frequency_hz} Hz: {e}"));
                close(back, phon, "round trip");
            }
        }
    }

    #[test]
    fn coefficients_interpolate_in_log_frequency() {
        let exact = coefficients_at(1000.0).expect("table frequency");
        assert_eq!(exact.alpha_f, ISO226_ALPHA_F[17]);
        assert_eq!(exact.l_u_db, ISO226_L_U_DB[17]);
        assert_eq!(exact.t_f_db, ISO226_T_F_DB[17]);
        // 100 Hz and 125 Hz are adjacent table rows, so the geometric mean
        // (111.8 Hz) is halfway between rows 7 and 8 in log10(f).
        let geometric = (100.0_f64 * 125.0).sqrt();
        let mid = coefficients_at(geometric).expect("in span");
        close(
            mid.alpha_f,
            0.5 * (ISO226_ALPHA_F[7] + ISO226_ALPHA_F[8]),
            "alpha_f",
        );
        close(
            mid.l_u_db,
            0.5 * (ISO226_L_U_DB[7] + ISO226_L_U_DB[8]),
            "L_U",
        );
        close(
            mid.t_f_db,
            0.5 * (ISO226_T_F_DB[7] + ISO226_T_F_DB[8]),
            "T_f",
        );
    }

    #[test]
    fn rejects_frequencies_outside_the_tabulated_span() {
        for bad in [19.999, 12_500.001, f64::NAN, f64::INFINITY] {
            assert!(
                matches!(
                    spl_from_phon(60.0, bad),
                    Err(Iso226Error::NonFiniteFrequency { .. })
                        | Err(Iso226Error::FrequencyOutOfRange { .. })
                ),
                "{bad} Hz must be rejected"
            );
            assert!(
                matches!(
                    phon_from_spl(60.0, bad),
                    Err(Iso226Error::NonFiniteFrequency { .. })
                        | Err(Iso226Error::FrequencyOutOfRange { .. })
                ),
                "{bad} Hz must be rejected by the inverse"
            );
        }
        assert!(spl_from_phon(f64::NAN, 1000.0).is_err());
        assert!(phon_from_spl(f64::NAN, 1000.0).is_err());
    }

    #[test]
    fn rejects_compensation_levels_outside_the_rated_span() {
        for bad in [19.999, 90.001, f64::NAN, f64::INFINITY] {
            assert!(
                LoudnessCompensation::new(bad, 83.0).is_err(),
                "playback {bad} phon must be rejected"
            );
            assert!(
                LoudnessCompensation::new(83.0, bad).is_err(),
                "reference {bad} phon must be rejected"
            );
        }
        assert!(LoudnessCompensation::new(20.0, 90.0).is_ok());
        assert!(LoudnessCompensation::new(90.0, 20.0).is_ok());
    }

    #[test]
    fn compensation_is_zero_at_one_khz_and_at_the_reference() {
        let reference = LoudnessCompensation::new(83.0, 83.0).expect("valid pair");
        for frequency_hz in ISO226_FREQUENCIES_HZ {
            close(
                reference.gain_db(frequency_hz).expect("rated"),
                0.0,
                "playback at reference",
            );
        }
        let lower = LoudnessCompensation::new(60.0, 83.0).expect("valid pair");
        close(
            lower.gain_db(1000.0).expect("rated"),
            0.0,
            "1 kHz normalization",
        );
    }

    #[test]
    fn lowering_the_level_boosts_the_extremes() {
        let compensation = LoudnessCompensation::new(60.0, 83.0).expect("valid pair");
        // ISO 226:2023 Formula (1) evaluated at 60 and 83 phon.
        for (frequency_hz, expected_db) in [
            (20.0, 12.087_601_647_171),
            (100.0, 6.958_617_967_470),
            (500.0, 1.388_887_029_910),
            (1000.0, 0.0),
            (2000.0, -0.817_617_262_058),
            (5000.0, -0.912_470_809_418),
            (12500.0, 3.423_938_482_009),
        ] {
            close(
                compensation.gain_db(frequency_hz).expect("rated"),
                expected_db,
                &format!("60 vs 83 phon at {frequency_hz} Hz"),
            );
        }
        assert!(compensation.gain_db(20.0).expect("rated") > 0.0);
        assert!(compensation.gain_db(12500.0).expect("rated") > 0.0);
    }

    #[test]
    fn raising_the_level_cuts_the_extremes() {
        let compensation = LoudnessCompensation::new(90.0, 83.0).expect("valid pair");
        for (frequency_hz, expected_db) in [
            (20.0, -3.688_380_219),
            (100.0, -2.139_744_486),
            (500.0, -0.432_727_590),
            (1000.0, 0.0),
            (4000.0, 0.270_794_122),
            (12500.0, -1.059_512_619),
        ] {
            close(
                compensation.gain_db(frequency_hz).expect("rated"),
                expected_db,
                &format!("90 vs 83 phon at {frequency_hz} Hz"),
            );
        }
        assert!(compensation.gain_db(20.0).expect("rated") < 0.0);
    }

    #[test]
    fn presentation_selects_the_target_basis() {
        assert_eq!(
            Presentation::BinauralLoudspeakerMatched.target_basis(),
            TargetBasis::FlatDiffuseField
        );
        assert_eq!(
            Presentation::ConventionalHeadphone.target_basis(),
            TargetBasis::MissingSixDb
        );
        let flat = HptfTargetPolicy::from_presentation(
            Presentation::BinauralLoudspeakerMatched,
            60.0,
            83.0,
        )
        .expect("valid policy");
        let missing =
            HptfTargetPolicy::from_presentation(Presentation::ConventionalHeadphone, 60.0, 83.0)
                .expect("valid policy");
        assert_eq!(flat.basis(), TargetBasis::FlatDiffuseField);
        assert_eq!(missing.basis(), TargetBasis::MissingSixDb);
    }

    #[test]
    fn flat_diffuse_field_target_has_no_shelf() {
        for frequency_hz in [1.0, 20.0, 100.0, 500.0, 1000.0, 12_500.0, 20_000.0] {
            assert_eq!(
                target_offset_db(TargetBasis::FlatDiffuseField, frequency_hz).expect("finite"),
                0.0,
                "flat target at {frequency_hz} Hz"
            );
        }
        assert!(target_offset_db(TargetBasis::FlatDiffuseField, 0.0).is_err());
        assert!(target_offset_db(TargetBasis::FlatDiffuseField, f64::NAN).is_err());
    }

    #[test]
    fn missing_six_db_shelf_holds_six_db_to_500_hz_and_is_zero_by_1_khz() {
        // The sabotage discriminator: with ABRAS_SABOTAGE_ISO226=1 every one
        // of these six assertions fails.
        for frequency_hz in [1.0, 20.0, 100.0, 500.0] {
            close(
                target_offset_db(TargetBasis::MissingSixDb, frequency_hz).expect("finite"),
                MISSING_SIX_DB_SHELF_DB,
                &format!("shelf at {frequency_hz} Hz"),
            );
        }
        for frequency_hz in [1000.0, 2000.0, 12_500.0, 20_000.0] {
            close(
                target_offset_db(TargetBasis::MissingSixDb, frequency_hz).expect("finite"),
                0.0,
                &format!("shelf at {frequency_hz} Hz"),
            );
        }
        // Log-linear taper between the two anchors.
        close(
            target_offset_db(TargetBasis::MissingSixDb, 707.106_781_186_547_5).expect("finite"),
            3.0,
            "shelf at the geometric mean of 500 and 1000 Hz",
        );
    }

    #[test]
    fn missing_six_db_shelf_is_monotone_in_log_frequency() {
        let mut previous = f64::INFINITY;
        for step in 0..=60 {
            let frequency_hz = 20.0 * 10f64.powf(step as f64 / 20.0); // 20 Hz .. 20 kHz
            let shelf = target_offset_db(TargetBasis::MissingSixDb, frequency_hz).expect("finite");
            assert!(
                shelf <= previous + 1e-12,
                "shelf rose from {previous} to {shelf} dB at {frequency_hz} Hz"
            );
            assert!((0.0..=MISSING_SIX_DB_SHELF_DB).contains(&shelf));
            previous = shelf;
        }
    }

    #[test]
    fn equal_loudness_gain_is_target_independent() {
        let flat =
            HptfTargetPolicy::new(TargetBasis::FlatDiffuseField, 60.0, 83.0).expect("valid policy");
        let missing =
            HptfTargetPolicy::new(TargetBasis::MissingSixDb, 60.0, 83.0).expect("valid policy");
        for frequency_hz in ISO226_FREQUENCIES_HZ {
            close(
                flat.equal_loudness_gain_db(frequency_hz).expect("rated"),
                missing.equal_loudness_gain_db(frequency_hz).expect("rated"),
                &format!("level term at {frequency_hz} Hz"),
            );
        }
    }

    #[test]
    fn total_gain_differs_from_the_flat_target_by_exactly_the_shelf() {
        let flat =
            HptfTargetPolicy::new(TargetBasis::FlatDiffuseField, 60.0, 83.0).expect("valid policy");
        let missing =
            HptfTargetPolicy::new(TargetBasis::MissingSixDb, 60.0, 83.0).expect("valid policy");
        for step in 0..=40 {
            let frequency_hz = 20.0 * 10f64.powf(step as f64 / 16.0); // 20 Hz .. 6.3 kHz
            let difference = missing.total_gain_db(frequency_hz).expect("rated")
                - flat.total_gain_db(frequency_hz).expect("rated");
            // Independent oracle for the policy shelf: reading it back through
            // `target_offset_db` would make this test agree with the sabotage.
            let shelf = if frequency_hz <= MISSING_SIX_DB_HOLD_HZ {
                MISSING_SIX_DB_SHELF_DB
            } else if frequency_hz >= MISSING_SIX_DB_ZERO_HZ {
                0.0
            } else {
                MISSING_SIX_DB_SHELF_DB * (MISSING_SIX_DB_ZERO_HZ / frequency_hz).ln()
                    / (MISSING_SIX_DB_ZERO_HZ / MISSING_SIX_DB_HOLD_HZ).ln()
            };
            close(
                difference,
                shelf,
                &format!("shelf difference at {frequency_hz} Hz"),
            );
        }
    }

    #[test]
    fn compensated_target_knots_adds_the_policy_gain() {
        let policy =
            HptfTargetPolicy::new(TargetBasis::MissingSixDb, 60.0, 83.0).expect("valid policy");
        let base = [(20.0, -1.0), (1000.0, 0.0), (12500.0, -4.0)];
        let out = compensated_target_knots(&base, &policy).expect("valid knots");
        assert_eq!(out.len(), base.len());
        for (knot, &(frequency_hz, level_db)) in out.iter().zip(base.iter()) {
            assert_eq!(knot.0, frequency_hz);
            let expected = level_db + policy.total_gain_db(frequency_hz).expect("rated");
            close(knot.1, expected, &format!("knot at {frequency_hz} Hz"));
        }
        // Explicit totals: +6 dB shelf + 12.0876 dB compensation at 20 Hz.
        close(out[0].1, -1.0 + 6.0 + 12.087_601_647_171, "20 Hz knot");
        close(out[1].1, 0.0, "1 kHz knot");
    }

    #[test]
    fn compensated_target_knots_holds_the_edge_gain_outside_the_iso_span() {
        let policy =
            HptfTargetPolicy::new(TargetBasis::MissingSixDb, 60.0, 83.0).expect("valid policy");
        let low = compensated_target_knots(&[(10.0, 0.0)], &policy).expect("valid knot")[0].1;
        let at_20 = policy.total_gain_db(20.0).expect("rated");
        close(low, at_20, "10 Hz holds the 20 Hz gain");
        let high = compensated_target_knots(&[(20_000.0, 0.0)], &policy).expect("valid knot")[0].1;
        let at_12500 = policy.total_gain_db(12500.0).expect("rated");
        close(high, at_12500, "20 kHz holds the 12.5 kHz gain");
    }

    #[test]
    fn compensated_target_knots_rejects_invalid_knots() {
        let policy =
            HptfTargetPolicy::new(TargetBasis::MissingSixDb, 60.0, 83.0).expect("valid policy");
        assert!(matches!(
            compensated_target_knots(&[(f64::NAN, 0.0)], &policy),
            Err(Iso226Error::NonFiniteFrequency { .. })
        ));
        assert!(matches!(
            compensated_target_knots(&[(0.0, 0.0)], &policy),
            Err(Iso226Error::NonPositiveFrequency { .. })
        ));
        assert!(matches!(
            compensated_target_knots(&[(1000.0, f64::INFINITY)], &policy),
            Err(Iso226Error::NonFiniteLevel { .. })
        ));
    }

    #[test]
    fn error_messages_name_the_failed_rule() {
        let out_of_range = spl_from_phon(60.0, 10.0).expect_err("10 Hz is not tabulated");
        let text = out_of_range.to_string();
        assert!(text.contains("10") && text.contains("ISO 226"), "{text}");
        let bad_phon = LoudnessCompensation::new(10.0, 83.0).expect_err("10 phon is below span");
        let text = bad_phon.to_string();
        assert!(text.contains("10") && text.contains("phon"), "{text}");
    }
}
