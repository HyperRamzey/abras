//! Headphone transfer function (HpTF) compensation, renderer-independent.
//!
//! This module owns three pieces of the headphone-compensation path:
//!
//! 1. [`autoeq`] — parser and evaluator for the AutoEq / Oratory1990
//!    `ParametricEQ.txt` format (`Preamp:` plus `Filter N: ON PK|LSC|HSC ...`
//!    lines), with biquad magnitude evaluation on an arbitrary frequency grid.
//! 2. [`measurement`] — swept-sine deconvolution of a per-ear headphone
//!    recording, fractional-octave smoothing, and minimum-phase / excess-phase
//!    separation.
//! 3. [`canal`] — detection of the individual ear-canal resonance in the
//!    2–14 kHz band and a small bounded A/B loudness state machine that trims
//!    the compensation peak.
//!
//! Nothing here touches the renderer, the GUI, or real-time buffers: every
//! entry point takes plain slices and returns owned `Vec`s / `Copy` structs.
//!
//! # Sources
//!
//! Formulas are implemented only where the source was retrieved and read:
//!
//! * **AutoEq parametric format and biquad design.** `jaakkopasanen/AutoEq`
//!   commit `7ae0f56d53074872b028649617a22bbb4232feb7` (retrieved 2026-11-28):
//!   `autoeq/peq.py` (`Peaking`, `LowShelf`, `HighShelf`), and
//!   `autoeq/frequency_response.py` (`write_eqapo_parametric_eq`, which emits
//!   `Preamp` and `PK`/`LSC`/`HSC` lines). Profiles under
//!   `results/oratory1990/` were used as test vectors.
//! * **Biquad coefficient formulae.** Robert Bristow-Johnson, *Audio EQ
//!   Cookbook*, W3C Working Group Note, 8 June 2021
//!   (<https://www.w3.org/TR/audio-eq-cookbook/>). `LSC`/`HSC` are the
//!   Q-parameter shelving variants; `PK` is the peaking EQ.
//! * **Swept-sine measurement and inverse filter.** A. Farina, "Simultaneous
//!   Measurement of Impulse Response and Distortion with a Swept-Sine
//!   Technique," AES 108th Convention, Paris, Feb. 2000, preprint 5093. The
//!   inverse filter is the time-reversed sweep with a 6 dB/octave amplitude
//!   envelope, as stated in §2 and the implementation notes.
//! * **HpTF / ear-canal transfer-function context.** D. Hammershøi and
//!   H. Møller, "Sound transmission to and within the human ear canal,"
//!   *J. Acoust. Soc. Am.* 100(1), 408–427, 1996,
//!   doi:10.1121/1.415856. Absolute headphone sensitivity and the definition
//!   of the HpTF belong to IEC 60268-7:2010 (Sound system equipment — Part 7:
//!   Headphones and earphones); this module therefore reports a *relative*
//!   HpTF normalized at a reference frequency, never an absolute SPL.
//! * **Minimum-phase reconstruction.** Real-cepstrum folding, the standard
//!   homomorphic method (A. V. Oppenheim and R. W. Schafer, *Discrete-Time
//!   Signal Processing*, 3rd ed., ch. 13), implemented by
//!   [`crate::fft::minimum_phase_spectrum`].
//! * **Peak interpolation.** Three-bin parabolic interpolation, the estimator
//!   analysed by M. Gasior and J. L. Gonzalez, "Improving FFT Frequency
//!   Measurement Resolution by Parabolic and Gaussian Spectrum Interpolation,"
//!   *AIP Conf. Proc.* 732, 276, 2004, doi:10.1063/1.1831158.
//!
//! No formula in this file is implemented without one of the above sources.

use crate::fft::Complex;

/// Conventional evaluation rate for imported AutoEq profiles.
///
/// AutoEq designs and reports its biquads at the caller's rate
/// (`DEFAULT_FS = 44100` in `autoeq/constants.py`); 48 kHz is this crate's
/// render rate, used here to evaluate imported profiles and to compare
/// against the reference magnitudes in this module's tests.
pub const AUTOEQ_SAMPLE_RATE: f64 = 48_000.0;

/// Default HpTF reference frequency (0 dB normalization point).
pub const DEFAULT_REFERENCE_FREQ_HZ: f64 = 1_000.0;

/// Default smoothing width: 1/12 octave, the AutoEq
/// `DEFAULT_SMOOTHING_WINDOW_SIZE`.
pub const DEFAULT_SMOOTHING_OCTAVES: f64 = 1.0 / 12.0;

/// Default band searched for the individual canal resonance.
pub const DEFAULT_CANAL_BAND_HZ: (f64, f64) = (2_000.0, 14_000.0);

/// Errors produced by profile evaluation and measurement processing.
#[derive(Debug, Clone, PartialEq)]
pub enum HptfError {
    /// Sample rate was zero, negative, or non-finite.
    InvalidSampleRate(f64),
    /// A frequency was zero, negative, or non-finite where a positive
    /// frequency is required.
    InvalidFrequency(f64),
    /// A filter corner frequency reached or exceeded Nyquist.
    FrequencyAboveNyquist { freq_hz: f64, sample_rate: f64 },
    /// An input signal or impulse response was empty or all-zero.
    EmptySignal(&'static str),
    /// Parallel frequency/value arrays had different lengths.
    LengthMismatch { freqs: usize, values: usize },
    /// An input array contained NaN or infinity.
    NonFinite(&'static str),
    /// A configuration value was outside its documented domain.
    InvalidConfig(&'static str),
}

impl std::fmt::Display for HptfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSampleRate(fs) => {
                write!(f, "invalid sample rate {fs}: must be finite and > 0")
            }
            Self::InvalidFrequency(hz) => {
                write!(f, "invalid frequency {hz} Hz: must be finite and > 0")
            }
            Self::FrequencyAboveNyquist {
                freq_hz,
                sample_rate,
            } => write!(
                f,
                "frequency {freq_hz} Hz is at or above Nyquist ({} Hz)",
                sample_rate / 2.0
            ),
            Self::EmptySignal(what) => write!(f, "{what} is empty or all-zero"),
            Self::LengthMismatch { freqs, values } => {
                write!(f, "length mismatch: {freqs} frequencies, {values} values")
            }
            Self::NonFinite(what) => write!(f, "{what} contains NaN or infinity"),
            Self::InvalidConfig(what) => write!(f, "invalid configuration: {what}"),
        }
    }
}

impl std::error::Error for HptfError {}

fn validate_sample_rate(sample_rate: f64) -> Result<(), HptfError> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(HptfError::InvalidSampleRate(sample_rate));
    }
    Ok(())
}

/// AutoEq / Oratory1990 parametric-EQ profiles.
pub mod autoeq {
    use super::{Complex, HptfError, validate_sample_rate};
    use std::f64::consts::PI;
    use std::fmt::Write as _;

    /// Filter types emitted by AutoEq's `write_eqapo_parametric_eq`.
    ///
    /// `LSC` and `HSC` are the Q-parameter shelf variants (Equalizer APO
    /// names); AutoEq uses them because the optimizer tunes Q. Plain `LS`/`HS`
    /// are the *slope*-parameter variants and are deliberately rejected here:
    /// AutoEq never emits them, and silently reinterpreting their `Q` field
    /// would evaluate a different filter than the file specifies.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum FilterKind {
        /// Peaking EQ (`PK`).
        Peaking,
        /// Low shelf with Q (`LSC`).
        LowShelfQ,
        /// High shelf with Q (`HSC`).
        HighShelfQ,
    }

    impl FilterKind {
        /// Canonical AutoEq token.
        pub fn as_str(self) -> &'static str {
            match self {
                Self::Peaking => "PK",
                Self::LowShelfQ => "LSC",
                Self::HighShelfQ => "HSC",
            }
        }

        fn parse(token: &str) -> Option<Self> {
            match token.to_ascii_uppercase().as_str() {
                "PK" => Some(Self::Peaking),
                "LSC" => Some(Self::LowShelfQ),
                "HSC" => Some(Self::HighShelfQ),
                _ => None,
            }
        }
    }

    /// One parametric filter as written in the profile.
    ///
    /// Values are stored exactly as parsed; [`ParametricEq::to_text`] preserves
    /// the canonical AutoEq precision and only widens it when the stored value
    /// would otherwise not round-trip.
    #[derive(Debug, Clone, PartialEq)]
    pub struct EqFilter {
        /// `ON` / `OFF` state. Disabled filters are preserved but not evaluated.
        pub enabled: bool,
        /// Filter type.
        pub kind: FilterKind,
        /// Corner / centre frequency in Hz.
        pub freq_hz: f64,
        /// Gain in dB.
        pub gain_db: f64,
        /// Quality factor (must be > 0).
        pub q: f64,
    }

    /// A complete `ParametricEQ.txt` profile.
    #[derive(Debug, Clone, PartialEq)]
    pub struct ParametricEq {
        /// Global preamp in dB (the file's `Preamp:` line).
        pub preamp_db: f64,
        /// Filters in file order.
        pub filters: Vec<EqFilter>,
    }

    /// One direct-form biquad, coefficients not normalized (`a0` explicit).
    ///
    /// `H(z) = (b0 + b1 z^-1 + b2 z^-2) / (a0 + a1 z^-1 + a2 z^-2)`.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Biquad {
        pub b0: f64,
        pub b1: f64,
        pub b2: f64,
        pub a0: f64,
        pub a1: f64,
        pub a2: f64,
    }

    /// Parse failure with its 1-based source line (`0` = whole-file error).
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ParseError {
        pub line: usize,
        pub kind: ParseErrorKind,
    }

    /// Why a `ParametricEQ.txt` was rejected.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum ParseErrorKind {
        /// The mandatory `Preamp:` line was absent.
        MissingPreamp,
        /// More than one `Preamp:` line.
        DuplicatePreamp,
        /// A line was neither blank, a preamp, nor a filter.
        UnexpectedLine(String),
        /// A `Filter` line did not have the required shape.
        MalformedFilterLine,
        /// `Filter N:` indices must be contiguous and start at 1.
        InvalidFilterIndex { expected: usize, found: usize },
        /// State token was not `ON` or `OFF`.
        InvalidState(String),
        /// Type was not `PK`, `LSC`, or `HSC`.
        UnknownFilterType(String),
        /// A required `Fc` / `Gain` / `Q` field was absent.
        MissingField(&'static str),
        /// A field appeared twice on one line.
        DuplicateField(&'static str),
        /// A key other than `Fc`, `Gain`, or `Q` appeared.
        UnknownField(String),
        /// A numeric token failed to parse.
        InvalidNumber(String),
        /// A numeric field was NaN or infinite.
        NonFinite(&'static str),
        /// A unit token did not match the field's unit.
        UnitMismatch { expected: &'static str },
        /// A parsed value was outside the field's domain (e.g. `Q <= 0`).
        ValueOutOfRange(&'static str),
        /// Tokens followed the last valid field.
        TrailingTokens,
    }

    impl std::fmt::Display for ParseErrorKind {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::MissingPreamp => write!(f, "missing mandatory `Preamp:` line"),
                Self::DuplicatePreamp => write!(f, "duplicate `Preamp:` line"),
                Self::UnexpectedLine(line) => write!(f, "unexpected line `{line}`"),
                Self::MalformedFilterLine => write!(f, "malformed filter line"),
                Self::InvalidFilterIndex { expected, found } => write!(
                    f,
                    "filter index {found} out of sequence (expected {expected})"
                ),
                Self::InvalidState(state) => {
                    write!(f, "filter state `{state}` is not ON or OFF")
                }
                Self::UnknownFilterType(kind) => write!(
                    f,
                    "unsupported filter type `{kind}` (AutoEq emits PK, LSC, HSC)"
                ),
                Self::MissingField(field) => write!(f, "missing `{field}` field"),
                Self::DuplicateField(field) => write!(f, "duplicate `{field}` field"),
                Self::UnknownField(field) => write!(f, "unknown field `{field}`"),
                Self::InvalidNumber(token) => write!(f, "invalid number `{token}`"),
                Self::NonFinite(field) => write!(f, "`{field}` is NaN or infinite"),
                Self::UnitMismatch { expected } => {
                    write!(f, "expected unit `{expected}`")
                }
                Self::ValueOutOfRange(field) => {
                    write!(f, "`{field}` outside its valid range")
                }
                Self::TrailingTokens => write!(f, "trailing tokens after last field"),
            }
        }
    }

    impl std::fmt::Display for ParseError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            if self.line == 0 {
                write!(f, "{}", self.kind)
            } else {
                write!(f, "line {}: {}", self.line, self.kind)
            }
        }
    }

    impl std::error::Error for ParseError {}

    fn line_error(line: usize, kind: ParseErrorKind) -> ParseError {
        ParseError { line, kind }
    }

    fn parse_f64(token: &str, field: &'static str) -> Result<f64, ParseErrorKind> {
        let value: f64 = token
            .parse()
            .map_err(|_| ParseErrorKind::InvalidNumber(token.to_string()))?;
        if !value.is_finite() {
            return Err(ParseErrorKind::NonFinite(field));
        }
        Ok(value)
    }

    /// Format a value at AutoEq's canonical precision when that round-trips,
    /// otherwise widen the precision (up to 12 decimals) so no data is lost.
    fn fmt_number(value: f64, canonical_decimals: usize) -> String {
        for decimals in canonical_decimals..=12 {
            let text = format!("{:.*}", decimals, value);
            if let Ok(parsed) = text.parse::<f64>()
                && parsed == value
            {
                return text;
            }
        }
        format!("{value}")
    }

    /// `ABRAS_SABOTAGE_HPTF_RESPONSE_GRID=1`: skip the query-grid validation in
    /// [`ParametricEq::complex_response`], restoring the pre-fix behavior where a
    /// profile with no enabled filter accepted NaN, negative or above-Nyquist
    /// frequencies. Test-only, explicit `1`/`true`, cached once per process.
    #[cfg(test)]
    fn response_grid_unchecked_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_HPTF_RESPONSE_GRID").as_deref(),
                Ok("1") | Ok("true")
            )
        })
    }

    /// Production twin: the diagnostic switch is compiled out of shipped builds.
    #[cfg(not(test))]
    #[inline]
    fn response_grid_unchecked_sabotage() -> bool {
        false
    }

    impl ParametricEq {
        /// Parse an AutoEq / Oratory1990 `ParametricEQ.txt`.
        ///
        /// The format (AutoEq `write_eqapo_parametric_eq`) is:
        ///
        /// ```text
        /// Preamp: -6.3 dB
        /// Filter 1: ON LSC Fc 105 Hz Gain 6.5 dB Q 0.70
        /// Filter 2: ON PK Fc 125 Hz Gain -2.7 dB Q 0.55
        /// ```
        ///
        /// Validation: exactly one finite `Preamp:`, contiguous filter indices
        /// starting at 1, `ON`/`OFF` state, one of `PK`/`LSC`/`HSC`, finite
        /// `Fc`/`Gain`/`Q`, `Fc > 0`, and `Q > 0`. Blank lines are ignored;
        /// anything else is an error. Sample-rate-dependent checks (Nyquist)
        /// happen when the profile is evaluated.
        pub fn parse(text: &str) -> Result<Self, ParseError> {
            let mut preamp_db: Option<f64> = None;
            let mut filters = Vec::new();
            let mut next_index = 1usize;

            for (offset, raw_line) in text.lines().enumerate() {
                let line_no = offset + 1;
                let line = raw_line.trim();
                if line.is_empty() {
                    continue;
                }

                let tokens: Vec<&str> = line.split_whitespace().collect();
                let head = tokens[0];

                if head.eq_ignore_ascii_case("Preamp:") || head.eq_ignore_ascii_case("Preamp") {
                    if preamp_db.is_some() {
                        return Err(line_error(line_no, ParseErrorKind::DuplicatePreamp));
                    }
                    if tokens.len() < 2 || tokens.len() > 3 {
                        return Err(line_error(line_no, ParseErrorKind::MalformedFilterLine));
                    }
                    let value =
                        parse_f64(tokens[1], "preamp").map_err(|kind| line_error(line_no, kind))?;
                    if tokens.len() == 3 && !tokens[2].eq_ignore_ascii_case("dB") {
                        return Err(line_error(
                            line_no,
                            ParseErrorKind::UnitMismatch { expected: "dB" },
                        ));
                    }
                    preamp_db = Some(value);
                    continue;
                }

                if !head.eq_ignore_ascii_case("Filter") {
                    return Err(line_error(
                        line_no,
                        ParseErrorKind::UnexpectedLine(line.to_string()),
                    ));
                }
                if tokens.len() < 7 {
                    return Err(line_error(line_no, ParseErrorKind::MalformedFilterLine));
                }

                let index_token = tokens[1]
                    .strip_suffix(':')
                    .ok_or(ParseErrorKind::MalformedFilterLine)
                    .map_err(|kind| line_error(line_no, kind))?;
                let index: usize = index_token
                    .parse()
                    .map_err(|_| line_error(line_no, ParseErrorKind::MalformedFilterLine))?;
                if index != next_index {
                    return Err(line_error(
                        line_no,
                        ParseErrorKind::InvalidFilterIndex {
                            expected: next_index,
                            found: index,
                        },
                    ));
                }
                next_index += 1;

                let enabled = match tokens[2].to_ascii_uppercase().as_str() {
                    "ON" => true,
                    "OFF" => false,
                    other => {
                        return Err(line_error(
                            line_no,
                            ParseErrorKind::InvalidState(other.to_string()),
                        ));
                    }
                };

                let kind = FilterKind::parse(tokens[3]).ok_or_else(|| {
                    line_error(
                        line_no,
                        ParseErrorKind::UnknownFilterType(tokens[3].to_string()),
                    )
                })?;

                let mut freq_hz: Option<f64> = None;
                let mut gain_db: Option<f64> = None;
                let mut q: Option<f64> = None;

                let mut i = 4;
                while i < tokens.len() {
                    let key = tokens[i];
                    if key.eq_ignore_ascii_case("Fc") {
                        if freq_hz.is_some() {
                            return Err(line_error(line_no, ParseErrorKind::DuplicateField("Fc")));
                        }
                        let value = tokens.get(i + 1).ok_or_else(|| {
                            line_error(line_no, ParseErrorKind::MissingField("Fc"))
                        })?;
                        let value =
                            parse_f64(value, "Fc").map_err(|kind| line_error(line_no, kind))?;
                        let unit = tokens.get(i + 2).ok_or_else(|| {
                            line_error(line_no, ParseErrorKind::UnitMismatch { expected: "Hz" })
                        })?;
                        if !unit.eq_ignore_ascii_case("Hz") {
                            return Err(line_error(
                                line_no,
                                ParseErrorKind::UnitMismatch { expected: "Hz" },
                            ));
                        }
                        freq_hz = Some(value);
                        i += 3;
                    } else if key.eq_ignore_ascii_case("Gain") {
                        if gain_db.is_some() {
                            return Err(line_error(
                                line_no,
                                ParseErrorKind::DuplicateField("Gain"),
                            ));
                        }
                        let value = tokens.get(i + 1).ok_or_else(|| {
                            line_error(line_no, ParseErrorKind::MissingField("Gain"))
                        })?;
                        let value =
                            parse_f64(value, "Gain").map_err(|kind| line_error(line_no, kind))?;
                        let unit = tokens.get(i + 2).ok_or_else(|| {
                            line_error(line_no, ParseErrorKind::UnitMismatch { expected: "dB" })
                        })?;
                        if !unit.eq_ignore_ascii_case("dB") {
                            return Err(line_error(
                                line_no,
                                ParseErrorKind::UnitMismatch { expected: "dB" },
                            ));
                        }
                        gain_db = Some(value);
                        i += 3;
                    } else if key.eq_ignore_ascii_case("Q") {
                        if q.is_some() {
                            return Err(line_error(line_no, ParseErrorKind::DuplicateField("Q")));
                        }
                        let value = tokens.get(i + 1).ok_or_else(|| {
                            line_error(line_no, ParseErrorKind::MissingField("Q"))
                        })?;
                        q = Some(parse_f64(value, "Q").map_err(|kind| line_error(line_no, kind))?);
                        i += 2;
                    } else {
                        return Err(line_error(
                            line_no,
                            ParseErrorKind::UnknownField(key.to_string()),
                        ));
                    }
                }

                let freq_hz = freq_hz
                    .ok_or_else(|| line_error(line_no, ParseErrorKind::MissingField("Fc")))?;
                let gain_db = gain_db
                    .ok_or_else(|| line_error(line_no, ParseErrorKind::MissingField("Gain")))?;
                let q = q.ok_or_else(|| line_error(line_no, ParseErrorKind::MissingField("Q")))?;

                if freq_hz <= 0.0 {
                    return Err(line_error(
                        line_no,
                        ParseErrorKind::ValueOutOfRange("Fc (must be > 0)"),
                    ));
                }
                if q <= 0.0 {
                    return Err(line_error(
                        line_no,
                        ParseErrorKind::ValueOutOfRange("Q (must be > 0)"),
                    ));
                }

                filters.push(EqFilter {
                    enabled,
                    kind,
                    freq_hz,
                    gain_db,
                    q,
                });
            }

            let preamp_db =
                preamp_db.ok_or_else(|| line_error(0, ParseErrorKind::MissingPreamp))?;

            Ok(Self { preamp_db, filters })
        }

        /// Render back to the canonical AutoEq `ParametricEQ.txt` text.
        ///
        /// Canonical AutoEq files round-trip byte-for-byte; values that need
        /// more precision than AutoEq's format are printed with more decimals
        /// instead of being truncated.
        pub fn to_text(&self) -> String {
            let mut out = String::new();
            let _ = writeln!(out, "Preamp: {} dB", fmt_number(self.preamp_db, 1));
            for (index, filter) in self.filters.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "Filter {}: {} {} Fc {} Hz Gain {} dB Q {}",
                    index + 1,
                    if filter.enabled { "ON" } else { "OFF" },
                    filter.kind.as_str(),
                    fmt_number(filter.freq_hz, 0),
                    fmt_number(filter.gain_db, 1),
                    fmt_number(filter.q, 2),
                );
            }
            out
        }

        /// Complex response of the enabled filters and the preamp at `freqs_hz`.
        ///
        /// Biquads are designed at `sample_rate`. AutoEq's reference design rate
        /// is 44.1 kHz (`DEFAULT_FS` in `autoeq/constants.py`); this crate
        /// evaluates imported profiles at 48 kHz ([`super::AUTOEQ_SAMPLE_RATE`])
        /// to match the render rate. `freqs_hz` may be unsorted but every value
        /// must lie in `[0, sample_rate / 2]`. The grid is validated here even
        /// when no filter is enabled, so a preamp-only or all-disabled profile
        /// cannot smuggle a NaN, negative or above-Nyquist frequency past the
        /// documented domain.
        pub fn complex_response(
            &self,
            freqs_hz: &[f64],
            sample_rate: f64,
        ) -> Result<Vec<Complex>, HptfError> {
            validate_sample_rate(sample_rate)?;
            if !self.preamp_db.is_finite() {
                return Err(HptfError::NonFinite("preamp"));
            }
            // The per-biquad evaluation below also range-checks each frequency,
            // but with no enabled filter that loop never runs. Validate the grid
            // unconditionally instead of relying on a filter being present.
            if !response_grid_unchecked_sabotage() {
                for &freq_hz in freqs_hz {
                    if !freq_hz.is_finite() || freq_hz < 0.0 {
                        return Err(HptfError::InvalidFrequency(freq_hz));
                    }
                    if freq_hz > sample_rate / 2.0 {
                        return Err(HptfError::FrequencyAboveNyquist {
                            freq_hz,
                            sample_rate,
                        });
                    }
                }
            }
            let active: Vec<Biquad> = self
                .filters
                .iter()
                .filter(|filter| filter.enabled)
                .map(|filter| filter.biquad(sample_rate))
                .collect::<Result<_, _>>()?;
            let preamp = 10f64.powf(self.preamp_db / 20.0);
            let mut out = Vec::with_capacity(freqs_hz.len());
            for &freq_hz in freqs_hz {
                let mut response = Complex::new(preamp, 0.0);
                for biquad in &active {
                    response = response.mul(biquad.response(freq_hz, sample_rate)?);
                }
                out.push(response);
            }
            Ok(out)
        }

        /// Combined magnitude in dB on `freqs_hz`, including the preamp.
        ///
        /// Magnitudes below 1e-30 are floored at −600 dB so the result never
        /// contains `-inf` (GUI/JSON friendly).
        pub fn magnitude_db(
            &self,
            freqs_hz: &[f64],
            sample_rate: f64,
        ) -> Result<Vec<f64>, HptfError> {
            Ok(self
                .complex_response(freqs_hz, sample_rate)?
                .iter()
                .map(|response| 20.0 * response.norm().max(1e-30).log10())
                .collect())
        }
    }

    impl EqFilter {
        /// Design this filter as an RBJ biquad at `sample_rate`.
        ///
        /// Sources: W3C Audio EQ Cookbook (2021) peaking/low-shelf/high-shelf
        /// formulae with the Q variant, matching AutoEq `peq.py`.
        pub fn biquad(&self, sample_rate: f64) -> Result<Biquad, HptfError> {
            validate_sample_rate(sample_rate)?;
            if !self.freq_hz.is_finite() || self.freq_hz <= 0.0 {
                return Err(HptfError::InvalidFrequency(self.freq_hz));
            }
            if self.freq_hz >= sample_rate / 2.0 {
                return Err(HptfError::FrequencyAboveNyquist {
                    freq_hz: self.freq_hz,
                    sample_rate,
                });
            }
            if !self.gain_db.is_finite() {
                return Err(HptfError::NonFinite("filter gain"));
            }
            if !self.q.is_finite() || self.q <= 0.0 {
                return Err(HptfError::InvalidConfig("filter Q must be finite and > 0"));
            }

            let a = 10f64.powf(self.gain_db / 40.0);
            let w0 = 2.0 * PI * self.freq_hz / sample_rate;
            let alpha = w0.sin() / (2.0 * self.q);
            let cos_w0 = w0.cos();
            let sqrt_a = a.sqrt();

            let biquad = match self.kind {
                FilterKind::Peaking => Biquad {
                    b0: 1.0 + alpha * a,
                    b1: -2.0 * cos_w0,
                    b2: 1.0 - alpha * a,
                    a0: 1.0 + alpha / a,
                    a1: -2.0 * cos_w0,
                    a2: 1.0 - alpha / a,
                },
                FilterKind::LowShelfQ => Biquad {
                    b0: a * ((a + 1.0) - (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha),
                    b1: 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0),
                    b2: a * ((a + 1.0) - (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha),
                    a0: (a + 1.0) + (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha,
                    a1: -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0),
                    a2: (a + 1.0) + (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha,
                },
                FilterKind::HighShelfQ => Biquad {
                    b0: a * ((a + 1.0) + (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha),
                    b1: -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0),
                    b2: a * ((a + 1.0) + (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha),
                    a0: (a + 1.0) - (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha,
                    a1: 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0),
                    a2: (a + 1.0) - (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha,
                },
            };
            Ok(biquad)
        }
    }

    impl Biquad {
        /// Complex response `H(e^{jω})` at `freq_hz`.
        pub fn response(&self, freq_hz: f64, sample_rate: f64) -> Result<Complex, HptfError> {
            validate_sample_rate(sample_rate)?;
            if !freq_hz.is_finite() || freq_hz < 0.0 {
                return Err(HptfError::InvalidFrequency(freq_hz));
            }
            if freq_hz > sample_rate / 2.0 {
                return Err(HptfError::FrequencyAboveNyquist {
                    freq_hz,
                    sample_rate,
                });
            }
            let w = 2.0 * PI * freq_hz / sample_rate;
            let z1 = Complex::new(w.cos(), -w.sin());
            let z2 = z1.mul(z1);
            let numerator = Complex::new(self.b0, 0.0)
                .add(z1.scale(self.b1))
                .add(z2.scale(self.b2));
            let denominator = Complex::new(self.a0, 0.0)
                .add(z1.scale(self.a1))
                .add(z2.scale(self.a2));
            if denominator.norm_sq() == 0.0 {
                return Err(HptfError::InvalidConfig(
                    "biquad denominator is zero at this frequency",
                ));
            }
            Ok(numerator.div(denominator))
        }

        /// Magnitude in dB at `freq_hz` (`-600 dB` floor).
        pub fn magnitude_db(&self, freq_hz: f64, sample_rate: f64) -> Result<f64, HptfError> {
            let magnitude = self.response(freq_hz, sample_rate)?.norm();
            Ok(20.0 * magnitude.max(1e-30).log10())
        }
    }
}

/// Per-ear HpTF measurement processing.
pub mod measurement {
    use super::{HptfError, validate_sample_rate};
    use crate::fft::{
        Complex, FftPlan, half_kaiser_tail_apply, kaiser_beta, minimum_phase_spectrum,
    };
    use std::cell::RefCell;
    use std::f64::consts::PI;
    use std::rc::Rc;

    /// An exponential (logarithmic) sine sweep, after Farina (AES 2000).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct SweepSpec {
        pub sample_rate: f64,
        /// Start frequency in Hz.
        pub start_hz: f64,
        /// End frequency in Hz; must stay below Nyquist.
        pub end_hz: f64,
        /// Sweep duration in seconds.
        pub duration_s: f64,
    }

    impl SweepSpec {
        /// Validate the sweep domain.
        pub fn validate(&self) -> Result<(), HptfError> {
            validate_sample_rate(self.sample_rate)?;
            if !self.start_hz.is_finite() || self.start_hz <= 0.0 {
                return Err(HptfError::InvalidFrequency(self.start_hz));
            }
            if !self.end_hz.is_finite() || self.end_hz <= self.start_hz {
                return Err(HptfError::InvalidFrequency(self.end_hz));
            }
            if self.end_hz >= self.sample_rate / 2.0 {
                return Err(HptfError::FrequencyAboveNyquist {
                    freq_hz: self.end_hz,
                    sample_rate: self.sample_rate,
                });
            }
            if !self.duration_s.is_finite() || self.duration_s <= 0.0 {
                return Err(HptfError::InvalidConfig("sweep duration must be > 0"));
            }
            if self.sample_count()? < 2 {
                return Err(HptfError::InvalidConfig(
                    "sweep must contain at least 2 samples",
                ));
            }
            Ok(())
        }

        /// Number of discrete samples in the sweep.
        pub fn sample_count(&self) -> Result<usize, HptfError> {
            let count = (self.duration_s * self.sample_rate).round();
            if !count.is_finite() || count < 0.0 || count > usize::MAX as f64 {
                return Err(HptfError::InvalidConfig(
                    "sweep sample count is not representable",
                ));
            }
            Ok(count as usize)
        }

        /// Generate the exponential sweep
        /// `x(t) = sin(K (exp(t / L) - 1))`, `L = T / ln(f2 / f1)`,
        /// `K = 2 π f1 L` (Farina 2000, §2).
        pub fn exponential_sweep(&self) -> Result<Vec<f64>, HptfError> {
            self.validate()?;
            let n = self.sample_count()?;
            let l = self.duration_s / (self.end_hz / self.start_hz).ln();
            let k = 2.0 * PI * self.start_hz * l;
            let mut sweep = Vec::with_capacity(n);
            for index in 0..n {
                let t = index as f64 / self.sample_rate;
                sweep.push((k * ((t / l).exp() - 1.0)).sin());
            }
            Ok(sweep)
        }

        /// Farina inverse filter: the time-reversed sweep with a 6 dB/octave
        /// amplitude envelope (`f / f2` at reversed time), normalized so that
        /// `sweep * inverse` peaks at exactly 1.
        pub fn inverse_filter(&self) -> Result<Vec<f64>, HptfError> {
            let sweep = self.exponential_sweep()?;
            self.inverse_filter_for(&sweep)
        }

        /// Farina inverse filter for a caller-supplied sweep signal.
        ///
        /// `sweep` is the excitation that was actually played — for example a
        /// loopback capture of [`Self::exponential_sweep`] — so the deconvolution
        /// uses the real signal instead of the ideal one. It must hold exactly
        /// [`Self::sample_count`] samples at [`Self::sample_rate`]. The amplitude
        /// envelope and the peak normalization are the ones [`Self::inverse_filter`]
        /// uses; only the sweep samples differ.
        pub fn inverse_filter_from_sweep(&self, sweep: &[f64]) -> Result<Vec<f64>, HptfError> {
            self.validate()?;
            let expected = self.sample_count()?;
            if sweep.len() != expected {
                return Err(HptfError::InvalidConfig(
                    "reference sweep length must equal the sweep spec's sample count",
                ));
            }
            if sweep.iter().any(|value| !value.is_finite()) {
                return Err(HptfError::NonFinite("reference sweep"));
            }
            if sweep.iter().all(|&value| value == 0.0) {
                return Err(HptfError::EmptySignal("reference sweep"));
            }
            self.inverse_filter_for(sweep)
        }

        /// The shared envelope + normalization used by both inverse-filter
        /// constructors. The caller has already validated `sweep`.
        fn inverse_filter_for(&self, sweep: &[f64]) -> Result<Vec<f64>, HptfError> {
            let n = sweep.len();
            let l = self.duration_s / (self.end_hz / self.start_hz).ln();
            let mut inverse = Vec::with_capacity(n);
            for index in 0..n {
                let reversed_time = index as f64 / self.sample_rate;
                inverse.push(sweep[n - 1 - index] * (-reversed_time / l).exp());
            }
            let convolution = convolve(sweep, &inverse)?;
            let mut peak = 0.0_f64;
            for &value in &convolution {
                if value.abs() > peak.abs() {
                    peak = value;
                }
            }
            if peak == 0.0 || !peak.is_finite() {
                return Err(HptfError::InvalidConfig(
                    "inverse-filter normalization produced no peak",
                ));
            }
            for value in &mut inverse {
                *value /= peak;
            }
            Ok(inverse)
        }
    }

    /// FFT plans, most-recently-used last, cached per thread.
    ///
    /// Constructing a plan re-derives every twiddle with `cos`/`sin`: measured
    /// at 9.3 ms for the 524288-point convolution FFT against 43 ms for the
    /// transform itself, so rebuilding it per convolution costs ~18% of a
    /// measurement. A plan is immutable and its construction is deterministic,
    /// which makes reuse arithmetic-identical to a fresh build. Two entries
    /// cover the measurement pipeline (convolution FFT + analysis FFT) without
    /// pinning more than two large twiddle tables per thread.
    const PLAN_CACHE_CAPACITY: usize = 2;

    std::thread_local! {
        static PLAN_CACHE: RefCell<Vec<(usize, Rc<FftPlan>)>> =
            const { RefCell::new(Vec::new()) };
        #[cfg(test)]
        static PLAN_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        #[cfg(test)]
        static LAST_PLAN_CACHED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// `ABRAS_SABOTAGE_HPTF_PLAN_CACHE_OFF=1`: rebuild every plan, the
    /// pre-cache behaviour, so the plan-reuse tests go red. Test-only.
    #[cfg(test)]
    fn plan_cache_disabled() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(
            || match std::env::var("ABRAS_SABOTAGE_HPTF_PLAN_CACHE_OFF") {
                Ok(value) => value == "1" || value == "true",
                Err(_) => false,
            },
        )
    }

    #[cfg(not(test))]
    #[inline]
    fn plan_cache_disabled() -> bool {
        false
    }

    /// `ABRAS_SABOTAGE_HPTF_PLAN_CACHE_SIZE=1`: build a plan for half the
    /// requested length — the classic wrong-key cache bug. Test-only.
    #[cfg(test)]
    fn plan_cache_wrong_size() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(
            || match std::env::var("ABRAS_SABOTAGE_HPTF_PLAN_CACHE_SIZE") {
                Ok(value) => value == "1" || value == "true",
                Err(_) => false,
            },
        )
    }

    #[cfg(not(test))]
    #[inline]
    fn plan_cache_wrong_size() -> bool {
        false
    }

    /// `ABRAS_SABOTAGE_HPTF_PLAN_CACHE_ULP=1`: nudge the DC bin of a cached
    /// convolution by one ulp, so the `to_bits` comparison has to reject a
    /// cache that changes results. Test-only.
    #[cfg(test)]
    fn plan_cache_ulp_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(
            || match std::env::var("ABRAS_SABOTAGE_HPTF_PLAN_CACHE_ULP") {
                Ok(value) => value == "1" || value == "true",
                Err(_) => false,
            },
        )
    }

    #[cfg(not(test))]
    #[inline]
    fn plan_cache_ulp_sabotage() -> bool {
        false
    }

    fn build_plan(n: usize) -> FftPlan {
        #[cfg(test)]
        PLAN_BUILDS.with(|count| count.set(count.get() + 1));
        if plan_cache_wrong_size() {
            return FftPlan::new((n / 2).max(2));
        }
        FftPlan::new(n)
    }

    #[cfg(test)]
    fn mark_plan_cached(hit: bool) {
        LAST_PLAN_CACHED.with(|flag| flag.set(hit));
    }

    #[cfg(not(test))]
    #[inline]
    fn mark_plan_cached(_hit: bool) {}

    fn last_plan_was_cached() -> bool {
        #[cfg(test)]
        {
            LAST_PLAN_CACHED.with(|flag| flag.get())
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    /// The plan for `n`, reusing one this thread already built.
    fn cached_plan(n: usize) -> Rc<FftPlan> {
        if plan_cache_disabled() {
            mark_plan_cached(false);
            return Rc::new(build_plan(n));
        }
        PLAN_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            if let Some(position) = cache.iter().position(|(size, _)| *size == n) {
                let entry = cache.remove(position);
                let plan = Rc::clone(&entry.1);
                cache.push(entry);
                mark_plan_cached(true);
                return plan;
            }
            let plan = Rc::new(build_plan(n));
            if cache.len() >= PLAN_CACHE_CAPACITY {
                cache.remove(0);
            }
            cache.push((n, Rc::clone(&plan)));
            mark_plan_cached(false);
            plan
        })
    }

    #[cfg(test)]
    pub(super) fn clear_plan_cache() {
        PLAN_CACHE.with(|cache| cache.borrow_mut().clear());
        LAST_PLAN_CACHED.with(|flag| flag.set(false));
    }

    #[cfg(test)]
    pub(super) fn plan_build_count() -> usize {
        PLAN_BUILDS.with(|count| count.get())
    }

    #[cfg(test)]
    pub(super) fn reset_plan_build_count() {
        PLAN_BUILDS.with(|count| count.set(0));
    }

    /// Linear convolution by FFT, returning `a.len() + b.len() - 1` samples.
    ///
    /// Deterministic `f64` arithmetic through [`crate::fft`] (no FMA).
    pub fn convolve(a: &[f64], b: &[f64]) -> Result<Vec<f64>, HptfError> {
        if a.is_empty() || b.is_empty() {
            return Err(HptfError::EmptySignal("convolution input"));
        }
        if a.iter().chain(b.iter()).any(|value| !value.is_finite()) {
            return Err(HptfError::NonFinite("convolution input"));
        }
        let needed = a.len() + b.len() - 1;
        // `needed` is 1 for two single-sample operands, but `FftPlan` requires
        // `n >= 2`; clamp so the degenerate-but-valid 1x1 convolution returns
        // instead of panicking out of this `Result` API.
        let naive_fft_size = needed.next_power_of_two();
        let fft_size = if fft_min_sabotage() {
            naive_fft_size
        } else {
            naive_fft_size.max(2)
        };
        let plan = cached_plan(fft_size);
        let mut padded_a = vec![0.0; fft_size];
        let mut padded_b = vec![0.0; fft_size];
        padded_a[..a.len()].copy_from_slice(a);
        padded_b[..b.len()].copy_from_slice(b);

        let mut scratch = vec![Complex::ZERO; fft_size];
        let mut spectrum_a = vec![Complex::ZERO; fft_size / 2 + 1];
        let mut spectrum_b = vec![Complex::ZERO; fft_size / 2 + 1];
        plan.rfft(&padded_a, &mut scratch, &mut spectrum_a);
        plan.rfft(&padded_b, &mut scratch, &mut spectrum_b);
        if plan_cache_ulp_sabotage() && last_plan_was_cached() {
            spectrum_a[0] = Complex::new(
                f64::from_bits(spectrum_a[0].re.to_bits() ^ 1),
                spectrum_a[0].im,
            );
        }
        for (bin_a, bin_b) in spectrum_a.iter_mut().zip(spectrum_b.iter()) {
            *bin_a = bin_a.mul(*bin_b);
        }
        let mut output = vec![0.0; fft_size];
        plan.irfft(&spectrum_a, &mut scratch, &mut output);
        output.truncate(needed);
        Ok(output)
    }

    /// `ABRAS_SABOTAGE_HPTF_FFT_MIN=1`: restore the unclamped FFT size so a
    /// 1x1 convolution asks `FftPlan` for `n = 1` and panics, proving the
    /// `max(2)` clamp is load-bearing.
    #[cfg(test)]
    fn fft_min_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| match std::env::var("ABRAS_SABOTAGE_HPTF_FFT_MIN") {
            Ok(v) => v == "1" || v == "true",
            Err(_) => false,
        })
    }

    #[cfg(not(test))]
    #[inline]
    fn fft_min_sabotage() -> bool {
        false
    }

    /// `ABRAS_SABOTAGE_HPTF_SMOOTH_WINDOW_OFF_BY_ONE=1`: shift the prefix-sum
    /// window's lower index down by one bin — the classic off-by-one a
    /// prefix-sum rewrite can introduce. Test-only, explicit `1`/`true`,
    /// cached once per process.
    #[cfg(test)]
    fn smooth_window_off_by_one_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(
            || match std::env::var("ABRAS_SABOTAGE_HPTF_SMOOTH_WINDOW_OFF_BY_ONE") {
                Ok(v) => v == "1" || v == "true",
                Err(_) => false,
            },
        )
    }

    #[cfg(not(test))]
    #[inline]
    fn smooth_window_off_by_one_sabotage() -> bool {
        false
    }

    /// `ABRAS_SABOTAGE_HPTF_RESAMPLE_BAND=1`: restore the pre-fix
    /// `resample_log` grid, which emitted a final point above `f_max` whenever
    /// the octave span was not an integral number of steps. Test-only, explicit
    /// `1`/`true`, cached once per process.
    #[cfg(test)]
    fn resample_band_unchecked_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_HPTF_RESAMPLE_BAND").as_deref(),
                Ok("1") | Ok("true")
            )
        })
    }

    /// Production twin: the diagnostic switch is compiled out of shipped builds.
    #[cfg(not(test))]
    #[inline]
    fn resample_band_unchecked_sabotage() -> bool {
        false
    }

    /// Index of the largest absolute sample, or `None` for an empty signal.
    pub fn peak_index(signal: &[f64]) -> Option<usize> {
        signal
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .map(|(index, _)| index)
    }

    /// Fractional-octave smoothing of a dB magnitude spectrum.
    ///
    /// Averages **power** over `[f * 2^(-w/2), f * 2^(+w/2)]`, where `w` is
    /// `window_octaves` (default [`super::DEFAULT_SMOOTHING_OCTAVES`] = 1/12).
    /// `freqs_hz` must be non-decreasing; the DC bin is passed through.
    pub fn fractional_octave_smooth_power(
        freqs_hz: &[f64],
        magnitude_db: &[f64],
        window_octaves: f64,
    ) -> Result<Vec<f64>, HptfError> {
        if freqs_hz.len() != magnitude_db.len() {
            return Err(HptfError::LengthMismatch {
                freqs: freqs_hz.len(),
                values: magnitude_db.len(),
            });
        }
        if !window_octaves.is_finite() || window_octaves <= 0.0 {
            return Err(HptfError::InvalidConfig(
                "smoothing window must be finite and > 0 octaves",
            ));
        }
        if freqs_hz.is_empty() {
            return Ok(Vec::new());
        }
        if freqs_hz.iter().any(|f| !f.is_finite()) || magnitude_db.iter().any(|db| !db.is_finite())
        {
            return Err(HptfError::NonFinite("smoothing input"));
        }
        if freqs_hz.windows(2).any(|pair| pair[1] < pair[0]) {
            return Err(HptfError::InvalidConfig(
                "smoothing frequencies must be non-decreasing",
            ));
        }

        let half_width = window_octaves / 2.0;
        let power: Vec<f64> = magnitude_db
            .iter()
            .map(|db| 10f64.powf(db / 10.0))
            .collect();
        // Prefix sums over `power`, so a fractional-octave window costs one
        // subtraction instead of a fresh O(window) scan per bin. `power` is
        // non-negative by construction (10^db), so the running sum is monotone.
        // The window mean is O(1); the result differs from the per-bin serial
        // scan only by the rounding of the two prefix values.
        let mut prefix = Vec::with_capacity(power.len() + 1);
        prefix.push(0.0_f64);
        let mut running = 0.0_f64;
        for &value in &power {
            running += value;
            prefix.push(running);
        }
        let lower_ratio = 2f64.powf(-half_width);
        let upper_ratio = 2f64.powf(half_width);
        let mut smoothed = Vec::with_capacity(freqs_hz.len());
        for (index, &freq_hz) in freqs_hz.iter().enumerate() {
            if freq_hz <= 0.0 {
                smoothed.push(magnitude_db[index]);
                continue;
            }
            let lower = freq_hz * lower_ratio;
            let upper = freq_hz * upper_ratio;
            let mut start = freqs_hz.partition_point(|&f| f < lower);
            let mut end = freqs_hz.partition_point(|&f| f <= upper);
            start = start.min(index);
            end = end.max(index + 1);
            if smooth_window_off_by_one_sabotage() {
                start = start.saturating_sub(1);
            }
            let sum = prefix[end] - prefix[start];
            let mean = sum / (end - start) as f64;
            smoothed.push(10.0 * mean.max(1e-300).log10());
        }
        Ok(smoothed)
    }

    /// Resample a curve onto a `points_per_octave` logarithmic grid.
    ///
    /// Linear interpolation in `ln(f)`; outside the input range the nearest
    /// endpoint value is held. The returned grid starts at `f_min` and never
    /// exceeds `f_max`: when `f_max / f_min` is not an integral number of steps,
    /// the final uniform step is dropped rather than overshooting the requested
    /// band (the same rule as [`global_fit::uniform_log_grid`]). Intended for
    /// plotting and AutoEq comparison.
    pub fn resample_log(
        freqs_hz: &[f64],
        values: &[f64],
        f_min: f64,
        f_max: f64,
        points_per_octave: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), HptfError> {
        if freqs_hz.len() != values.len() {
            return Err(HptfError::LengthMismatch {
                freqs: freqs_hz.len(),
                values: values.len(),
            });
        }
        if freqs_hz.is_empty() {
            return Err(HptfError::EmptySignal("resample input"));
        }
        if !f_min.is_finite() || !f_max.is_finite() || f_min <= 0.0 || f_max <= f_min {
            return Err(HptfError::InvalidConfig(
                "resample range must satisfy 0 < f_min < f_max",
            ));
        }
        if points_per_octave == 0 || points_per_octave > 1024 {
            return Err(HptfError::InvalidConfig(
                "points_per_octave must be in 1..=1024",
            ));
        }
        if freqs_hz.iter().any(|f| !f.is_finite()) || values.iter().any(|v| !v.is_finite()) {
            return Err(HptfError::NonFinite("resample input"));
        }
        if freqs_hz.windows(2).any(|pair| pair[1] < pair[0]) {
            return Err(HptfError::InvalidConfig(
                "resample frequencies must be non-decreasing",
            ));
        }

        let octaves = (f_max / f_min).log2();
        let count = (octaves * points_per_octave as f64).ceil() as usize + 1;
        let mut out_freqs = Vec::with_capacity(count);
        let mut out_values = Vec::with_capacity(count);
        for index in 0..count {
            let freq_hz = f_min * 2f64.powf(index as f64 / points_per_octave as f64);
            // The uniform grid rounds up to cover the octave span, so the last
            // step can land above `f_max` (up to one full step). Stop at the
            // requested band edge instead of emitting an out-of-range point.
            if !resample_band_unchecked_sabotage() && freq_hz > f_max * (1.0 + 1e-12) {
                break;
            }
            let upper_index = freqs_hz.partition_point(|&f| f < freq_hz);
            let value = if upper_index == 0 {
                values[0]
            } else if upper_index >= freqs_hz.len() {
                values[values.len() - 1]
            } else {
                let f0 = freqs_hz[upper_index - 1];
                let f1 = freqs_hz[upper_index];
                if f0 <= 0.0 || f1 <= f0 {
                    values[upper_index]
                } else {
                    let t = ((freq_hz.ln() - f0.ln()) / (f1.ln() - f0.ln())).clamp(0.0, 1.0);
                    values[upper_index - 1] + t * (values[upper_index] - values[upper_index - 1])
                }
            };
            out_freqs.push(freq_hz);
            out_values.push(value);
        }
        Ok((out_freqs, out_values))
    }

    /// Configuration for [`process_measurement`].
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct MeasurementConfig {
        pub sample_rate: f64,
        /// Normalization frequency; the returned HpTF is 0 dB here.
        pub reference_freq_hz: f64,
        /// Smoothing width in octaves.
        pub smoothing_octaves: f64,
        /// FFT size used for the HpTF spectrum (power of two).
        pub fft_size: usize,
        /// Samples retained after impulse-response alignment.
        pub ir_length: usize,
        /// Samples kept before the detected impulse peak.
        pub pre_roll: usize,
    }

    impl Default for MeasurementConfig {
        fn default() -> Self {
            Self {
                sample_rate: super::AUTOEQ_SAMPLE_RATE,
                reference_freq_hz: super::DEFAULT_REFERENCE_FREQ_HZ,
                smoothing_octaves: super::DEFAULT_SMOOTHING_OCTAVES,
                fft_size: 65_536,
                ir_length: 16_384,
                pre_roll: 64,
            }
        }
    }

    impl MeasurementConfig {
        pub fn validate(&self) -> Result<(), HptfError> {
            validate_sample_rate(self.sample_rate)?;
            if !self.reference_freq_hz.is_finite()
                || self.reference_freq_hz <= 0.0
                || self.reference_freq_hz >= self.sample_rate / 2.0
            {
                return Err(HptfError::InvalidFrequency(self.reference_freq_hz));
            }
            if !self.smoothing_octaves.is_finite() || self.smoothing_octaves <= 0.0 {
                return Err(HptfError::InvalidConfig(
                    "smoothing_octaves must be finite and > 0",
                ));
            }
            if !self.fft_size.is_power_of_two() || self.fft_size < 256 {
                return Err(HptfError::InvalidConfig(
                    "fft_size must be a power of two >= 256",
                ));
            }
            if self.ir_length == 0 || self.ir_length > self.fft_size {
                return Err(HptfError::InvalidConfig(
                    "ir_length must be in 1..=fft_size",
                ));
            }
            if self.pre_roll >= self.ir_length {
                return Err(HptfError::InvalidConfig("pre_roll must be < ir_length"));
            }
            Ok(())
        }
    }

    /// Processed per-ear HpTF.
    ///
    /// `magnitude_db` is smoothed and normalized to 0 dB at
    /// [`MeasurementConfig::reference_freq_hz`], so it describes the *shape*
    /// of the HpTF, not absolute sensitivity (which requires an IEC 60268-7
    /// acoustic coupler calibration).
    ///
    /// Phases are in radians on the same one-sided FFT grid. The bulk delay to
    /// the impulse peak has been removed before the phase split, so a
    /// minimum-phase response has `excess_phase_rad ≈ 0` up to two floors: the
    /// minimum phase is reconstructed from the *smoothed* magnitude (≈0.006 rad
    /// RMS at 1/12 octave for a 12 dB Q4 resonance), and the Farina
    /// deconvolution kernel itself carries ≈0.2 rad RMS of phase ripple above
    /// 1.5 kHz (independent of sweep length). Below those floors the excess
    /// phase is not meaningful.
    #[derive(Debug, Clone, PartialEq)]
    pub struct HptfMeasurement {
        pub sample_rate: f64,
        pub freq_hz: Vec<f64>,
        pub magnitude_db: Vec<f64>,
        pub minimum_phase_rad: Vec<f64>,
        pub excess_phase_rad: Vec<f64>,
        /// Aligned, tail-tapered impulse response (`ir_length` samples).
        pub impulse_response: Vec<f64>,
        /// Peak index in the raw deconvolved signal.
        pub peak_index: usize,
        /// Samples removed from the phase reference (peak offset after trim).
        pub bulk_delay_samples: usize,
        pub smoothing_octaves: f64,
        pub reference_freq_hz: f64,
    }

    impl HptfMeasurement {
        /// Linear magnitude of the smoothed HpTF.
        pub fn magnitude_linear(&self) -> Vec<f64> {
            self.magnitude_db
                .iter()
                .map(|db| 10f64.powf(db / 20.0))
                .collect()
        }

        /// FFT bin spacing in Hz.
        pub fn bin_hz(&self) -> f64 {
            if self.freq_hz.len() < 2 {
                0.0
            } else {
                self.freq_hz[1] - self.freq_hz[0]
            }
        }
    }

    /// Deconvolve a swept-sine recording and split the result into minimum and
    /// excess phase.
    ///
    /// `recording` is the microphone/ear signal for one ear; `inverse_filter`
    /// is the matching Farina inverse filter (see
    /// [`SweepSpec::inverse_filter`]). The raw linear convolution is aligned on
    /// its peak, trimmed to [`MeasurementConfig::ir_length`], tail-tapered with
    /// a Kaiser window, and transformed at [`MeasurementConfig::fft_size`].
    pub fn process_measurement(
        recording: &[f64],
        inverse_filter: &[f64],
        config: &MeasurementConfig,
    ) -> Result<HptfMeasurement, HptfError> {
        config.validate()?;
        if recording.is_empty() {
            return Err(HptfError::EmptySignal("recording"));
        }
        if inverse_filter.is_empty() {
            return Err(HptfError::EmptySignal("inverse filter"));
        }
        if recording.iter().any(|value| !value.is_finite())
            || inverse_filter.iter().any(|value| !value.is_finite())
        {
            return Err(HptfError::NonFinite("measurement input"));
        }

        let raw_ir = convolve(recording, inverse_filter)?;
        let peak =
            peak_index(&raw_ir).ok_or(HptfError::EmptySignal("deconvolved impulse response"))?;
        if raw_ir[peak].abs() <= 1e-300 {
            return Err(HptfError::EmptySignal("deconvolved impulse response"));
        }

        let start = peak.saturating_sub(config.pre_roll);
        let available = raw_ir.len() - start;
        let take = config.ir_length.min(available);
        let mut impulse_response = vec![0.0; config.ir_length];
        impulse_response[..take].copy_from_slice(&raw_ir[start..start + take]);

        // Taper the tail so truncation does not ring through the spectrum.
        let tail = (config.ir_length / 8).max(1);
        half_kaiser_tail_apply(&mut impulse_response, tail, kaiser_beta(80.0));

        let mut padded = impulse_response.clone();
        padded.resize(config.fft_size, 0.0);

        let plan = cached_plan(config.fft_size);
        let mut scratch = vec![Complex::ZERO; config.fft_size];
        let mut bins = vec![Complex::ZERO; config.fft_size / 2 + 1];
        plan.rfft(&padded, &mut scratch, &mut bins);

        // The peak sits `bulk_delay` samples after the trim start. Remove that
        // known delay so the excess phase is referenced to the impulse peak.
        let bulk_delay = peak - start;
        if bulk_delay > 0 {
            let n = config.fft_size as f64;
            for (index, bin) in bins.iter_mut().enumerate() {
                let phase = 2.0 * PI * index as f64 * bulk_delay as f64 / n;
                *bin = bin.mul(Complex::from_polar(1.0, phase));
            }
        }

        let freq_hz: Vec<f64> = (0..bins.len())
            .map(|index| index as f64 * config.sample_rate / config.fft_size as f64)
            .collect();
        let raw_db: Vec<f64> = bins
            .iter()
            .map(|bin| 20.0 * bin.norm().max(1e-30).log10())
            .collect();
        let mut magnitude_db =
            fractional_octave_smooth_power(&freq_hz, &raw_db, config.smoothing_octaves)?;
        let reference_db = interpolate_log_freq(&freq_hz, &magnitude_db, config.reference_freq_hz)?;
        for value in &mut magnitude_db {
            *value -= reference_db;
        }

        let linear_magnitude: Vec<f64> = magnitude_db
            .iter()
            .map(|db| 10f64.powf(db / 20.0))
            .collect();
        let minimum_phase_spectrum_bins = minimum_phase_spectrum(&linear_magnitude, &plan);
        let minimum_phase_rad: Vec<f64> = minimum_phase_spectrum_bins
            .iter()
            .map(|bin| bin.arg())
            .collect();
        let excess_phase_rad: Vec<f64> = bins
            .iter()
            .zip(minimum_phase_rad.iter())
            .map(|(bin, min_phase)| wrap_phase(bin.arg() - min_phase))
            .collect();

        Ok(HptfMeasurement {
            sample_rate: config.sample_rate,
            freq_hz,
            magnitude_db,
            minimum_phase_rad,
            excess_phase_rad,
            impulse_response,
            peak_index: peak,
            bulk_delay_samples: bulk_delay,
            smoothing_octaves: config.smoothing_octaves,
            reference_freq_hz: config.reference_freq_hz,
        })
    }

    /// Wrap a phase to `[-π, π)`.
    pub fn wrap_phase(rad: f64) -> f64 {
        if !rad.is_finite() {
            return rad;
        }
        let two_pi = 2.0 * PI;
        (rad + PI).rem_euclid(two_pi) - PI
    }

    /// Piecewise-linear fallback kept only for the sabotage leg of
    /// `hptf_profile_interpolation_is_fritsch_carlson_pchip`.
    fn interpolate_log_freq_linear(freqs_hz: &[f64], values: &[f64], freq_hz: f64) -> f64 {
        let upper = freqs_hz.partition_point(|&f| f < freq_hz);
        if upper == 0 {
            return values[0];
        }
        if upper >= freqs_hz.len() {
            return values[values.len() - 1];
        }
        let f0 = freqs_hz[upper - 1];
        let f1 = freqs_hz[upper];
        if f0 <= 0.0 || f1 <= f0 {
            return values[upper];
        }
        let t = ((freq_hz.ln() - f0.ln()) / (f1.ln() - f0.ln())).clamp(0.0, 1.0);
        values[upper - 1] + t * (values[upper] - values[upper - 1])
    }

    /// Evaluate a `(frequency, level)` profile at `freq_hz` with the
    /// Fritsch–Carlson monotone cubic interpolator ([`crate::pchip::Pchip`], the
    /// same one the room model uses) in `log10(f)`. Queries are clamped to the
    /// knot range. Piecewise-linear segments leave a slope step at every interior
    /// knot; a compensation curve must not carry that step.
    pub(crate) fn interpolate_log_freq(
        freqs_hz: &[f64],
        values: &[f64],
        freq_hz: f64,
    ) -> Result<f64, HptfError> {
        if freqs_hz.len() != values.len() {
            return Err(HptfError::LengthMismatch {
                freqs: freqs_hz.len(),
                values: values.len(),
            });
        }
        if freqs_hz.is_empty() {
            return Err(HptfError::EmptySignal("interpolation grid"));
        }
        if !freq_hz.is_finite() || freq_hz <= 0.0 {
            return Err(HptfError::InvalidFrequency(freq_hz));
        }
        if pchip_linear_sabotage() {
            return Ok(interpolate_log_freq_linear(freqs_hz, values, freq_hz));
        }
        // A measured grid starts at DC (0 Hz), where the level is meaningless
        // after smoothing and PCHIP's log axis cannot represent it; drop that
        // node only. Anything else non-positive or non-finite is corruption.
        let mut nodes = Vec::with_capacity(freqs_hz.len());
        let mut levels = Vec::with_capacity(values.len());
        for (&f, &v) in freqs_hz.iter().zip(values) {
            if f == 0.0 {
                continue;
            }
            if !f.is_finite() || f < 0.0 {
                return Err(HptfError::InvalidFrequency(f));
            }
            nodes.push(f);
            levels.push(v);
        }
        if nodes.is_empty() {
            return Err(HptfError::InvalidFrequency(0.0));
        }
        Ok(crate::pchip::Pchip::new(&nodes, &levels).eval(freq_hz))
    }

    /// Test-only sabotage for the PCHIP-wiring test: restoring the old
    /// piecewise-linear interpolation must turn
    /// `hptf_profile_interpolation_is_fritsch_carlson_pchip` red. Explicit
    /// `1`/`true` opt-in (not presence-sensitive), cached once. The
    /// environment is read only in test builds, matching the room table's
    /// `band_value_linear_sabotage`, so a shipped library never consults it.
    fn pchip_linear_sabotage() -> bool {
        #[cfg(test)]
        {
            static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FLAG.get_or_init(|| match std::env::var("ABRAS_SABOTAGE_PCHIP_LINEAR") {
                Ok(v) => v == "1" || v == "true",
                Err(_) => false,
            })
        }
        #[cfg(not(test))]
        {
            false
        }
    }
}

/// Individual canal-resonance detection and compensation-peak tuning.
///
/// # GUI wiring contract
///
/// A GUI needs to do exactly four things:
///
/// 1. Run [`detect_canal_resonance`] on the measured HpTF
///    ([`super::measurement::HptfMeasurement::freq_hz`] /
///    [`super::measurement::HptfMeasurement::magnitude_db`]).
/// 2. Create a [`CanalPeakTuner`] with the allowed gain bounds.
/// 3. Loop: get [`CanalPeakTuner::trial`], play **A** = the canal-band
///    stimulus with the trial compensation gain applied (and the headphone's
///    measured HpTF inverted), play **B** = the fixed neutral reference
///    stimulus, ask which is louder, and call [`CanalPeakTuner::submit`].
/// 4. On [`TunerState::Converged`], apply `gain_db` at the detected resonance
///    frequency (the compensation-peak gain).
///
/// The state machine is deterministic, needs no clock or randomness, and is
/// bounded by [`CanalTunerConfig::max_trials`].
pub mod canal {
    use super::HptfError;

    /// Configuration for [`detect_canal_resonance`].
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct CanalPeakConfig {
        /// Search band in Hz.
        pub band_hz: (f64, f64),
        /// Minimum peak prominence in dB for a resonance to be reported.
        pub min_prominence_db: f64,
    }

    impl Default for CanalPeakConfig {
        fn default() -> Self {
            Self {
                band_hz: super::DEFAULT_CANAL_BAND_HZ,
                min_prominence_db: 3.0,
            }
        }
    }

    /// A detected canal resonance.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct CanalResonance {
        /// Parabolic-interpolated peak frequency in Hz.
        pub freq_hz: f64,
        /// Peak level in dB on the input scale.
        pub level_db: f64,
        /// Peak level minus the higher adjacent valley, in dB.
        pub prominence_db: f64,
    }

    /// Find the dominant individual canal resonance in the configured band.
    ///
    /// Every local maximum in the band is scored by its prominence (peak level
    /// minus the higher of the adjacent valleys); the most prominent one is
    /// reported, then refined with three-point parabolic interpolation
    /// (Gasior & Gonzalez 2004). Returns `Ok(None)` when no peak reaches
    /// [`CanalPeakConfig::min_prominence_db`], or when the band has no local
    /// maximum at all (flat or monotone), which is not a resonance.
    pub fn detect_canal_resonance(
        freqs_hz: &[f64],
        magnitude_db: &[f64],
        config: CanalPeakConfig,
    ) -> Result<Option<CanalResonance>, HptfError> {
        if freqs_hz.len() != magnitude_db.len() {
            return Err(HptfError::LengthMismatch {
                freqs: freqs_hz.len(),
                values: magnitude_db.len(),
            });
        }
        if freqs_hz.is_empty() {
            return Ok(None);
        }
        if freqs_hz.iter().any(|f| !f.is_finite()) || magnitude_db.iter().any(|db| !db.is_finite())
        {
            return Err(HptfError::NonFinite("canal-detection input"));
        }
        if freqs_hz.windows(2).any(|pair| pair[1] < pair[0]) {
            return Err(HptfError::InvalidConfig(
                "canal-detection frequencies must be non-decreasing",
            ));
        }
        let (band_low, band_high) = config.band_hz;
        if !band_low.is_finite()
            || !band_high.is_finite()
            || band_low <= 0.0
            || band_high <= band_low
        {
            return Err(HptfError::InvalidConfig(
                "canal band must satisfy 0 < low < high",
            ));
        }
        if !config.min_prominence_db.is_finite() {
            return Err(HptfError::InvalidConfig("min_prominence_db must be finite"));
        }

        let low_index = freqs_hz.partition_point(|&f| f < band_low);
        let high_index = freqs_hz.partition_point(|&f| f <= band_high);
        if high_index < low_index + 3 {
            return Ok(None);
        }

        let mut best: Option<(usize, f64)> = None;
        for index in (low_index + 1)..(high_index - 1) {
            let is_local_max = magnitude_db[index] >= magnitude_db[index - 1]
                && magnitude_db[index] > magnitude_db[index + 1];
            if !is_local_max {
                continue;
            }
            let prominence = prominence_at(magnitude_db, index, low_index, high_index);
            let better = match best {
                None => true,
                Some((best_index, best_prominence)) => {
                    prominence > best_prominence + 1e-12
                        || ((prominence - best_prominence).abs() <= 1e-12
                            && (magnitude_db[index] > magnitude_db[best_index]
                                || (magnitude_db[index] == magnitude_db[best_index]
                                    && index < best_index)))
                }
            };
            if better {
                best = Some((index, prominence));
            }
        }

        // A band with no local maximum (flat or monotone) has no resonance to
        // report; falling back to its argmax would invent one with zero
        // prominence, which even a zero gate could not distinguish from a peak.
        let Some((peak_index, prominence)) = best else {
            return Ok(None);
        };

        if prominence < config.min_prominence_db {
            return Ok(None);
        }

        let (freq_hz, level_db) = refine_peak(freqs_hz, magnitude_db, peak_index);
        Ok(Some(CanalResonance {
            freq_hz,
            level_db,
            prominence_db: prominence,
        }))
    }

    /// `ABRAS_SABOTAGE_HPTP_PROMINENCE=1`: restore the pre-fix stopping rule in
    /// [`prominence_at`] so the shallow-ripple test can be shown red before it counts.
    /// Test-only and cached once per process; `0`, empty, or any other value disables it.
    #[cfg(test)]
    #[inline]
    fn prominence_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_HPTP_PROMINENCE").as_deref(),
                Ok("1") | Ok("true")
            )
        })
    }

    /// Production twin: the diagnostic switch is compiled out of shipped builds.
    #[cfg(not(test))]
    #[inline]
    fn prominence_sabotage() -> bool {
        false
    }

    fn prominence_at(values: &[f64], index: usize, low: usize, high: usize) -> f64 {
        // `ABRAS_SABOTAGE_HPTP_PROMINENCE=1` restores the pre-fix rule (stop at
        // the first local dip on each slope), which caps a real resonance's
        // prominence at the depth of a shallow slope ripple. The ripple test is
        // shown red under this switch before its green counts. Test-only and
        // cached once per process; `0` or any other value disables it.
        if prominence_sabotage() {
            let mut left = index;
            while left > low && values[left - 1] <= values[left] {
                left -= 1;
            }
            let mut right = index;
            while right + 1 < high && values[right + 1] <= values[right] {
                right += 1;
            }
            let base = values[left].max(values[right]);
            return (values[index] - base).max(0.0);
        }
        // Topographic prominence: walk each slope until a value exceeds the peak
        // (or the band edge), tracking the running minimum. The key col is the
        // higher of the two minima, so a shallow dip on a slope cannot end the
        // descent. Prominence is the peak minus that col, clamped at zero.
        let peak = values[index];
        let mut left_min = peak;
        let mut left = index;
        while left > low && values[left - 1] <= peak {
            left -= 1;
            left_min = left_min.min(values[left]);
        }
        let mut right_min = peak;
        let mut right = index;
        while right + 1 < high && values[right + 1] <= peak {
            right += 1;
            right_min = right_min.min(values[right]);
        }
        (peak - left_min.max(right_min)).max(0.0)
    }

    fn refine_peak(freqs_hz: &[f64], values: &[f64], index: usize) -> (f64, f64) {
        if index == 0 || index + 1 >= values.len() {
            return (freqs_hz[index], values[index]);
        }
        let (x0, x1, x2) = (freqs_hz[index - 1], freqs_hz[index], freqs_hz[index + 1]);
        let (y0, y1, y2) = (values[index - 1], values[index], values[index + 1]);
        if !(x0 < x1 && x1 < x2) {
            return (x1, y1);
        }
        // Coefficients of the interpolating parabola y = a x^2 + b x + c,
        // scaled by a common determinant factor that cancels in the vertex.
        let a = (x1 - x2) * y0 + (x2 - x0) * y1 + (x0 - x1) * y2;
        let b = (x2 * x2 - x1 * x1) * y0 + (x0 * x0 - x2 * x2) * y1 + (x1 * x1 - x0 * x0) * y2;
        if a.abs() <= f64::EPSILON {
            return (x1, y1);
        }
        let vertex = -b / (2.0 * a);
        if vertex <= x0 || vertex >= x2 {
            return (x1, y1);
        }
        let l0 = (vertex - x1) * (vertex - x2) / ((x0 - x1) * (x0 - x2));
        let l1 = (vertex - x0) * (vertex - x2) / ((x1 - x0) * (x1 - x2));
        let l2 = (vertex - x0) * (vertex - x1) / ((x2 - x0) * (x2 - x1));
        let level = y0 * l0 + y1 * l1 + y2 * l2;
        if level.is_finite() {
            (vertex, level)
        } else {
            (x1, y1)
        }
    }

    /// Listener response in one A/B loudness trial.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Judgment {
        /// Presentation A (the compensated canal peak) was louder.
        FirstLouder,
        /// Presentation B (the fixed reference) was louder.
        SecondLouder,
        /// The two presentations matched.
        Equal,
    }

    /// One A/B trial requested from the GUI.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Trial {
        /// Compensation gain in dB to apply to the canal-peak stimulus.
        pub gain_db: f64,
        /// 1-based trial number.
        pub index: usize,
    }

    /// Bounded tuner state.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub enum TunerState {
        /// No trial is pending; call [`CanalPeakTuner::trial`].
        Idle,
        /// A trial is pending judgment.
        Awaiting(Trial),
        /// The interval shrank below the tolerance, or the listener reported
        /// equality.
        Converged { gain_db: f64, trials: usize },
        /// [`CanalTunerConfig::max_trials`] was reached before convergence.
        Exhausted { best_db: f64, trials: usize },
    }

    /// Bounds and stopping rule for [`CanalPeakTuner`].
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct CanalTunerConfig {
        pub min_gain_db: f64,
        pub max_gain_db: f64,
        pub tolerance_db: f64,
        pub max_trials: usize,
    }

    impl Default for CanalTunerConfig {
        fn default() -> Self {
            Self {
                min_gain_db: -12.0,
                max_gain_db: 12.0,
                tolerance_db: 0.25,
                max_trials: 24,
            }
        }
    }

    impl CanalTunerConfig {
        pub fn validate(&self) -> Result<(), TunerError> {
            if !self.min_gain_db.is_finite() || !self.max_gain_db.is_finite() {
                return Err(TunerError::InvalidConfig("gain bounds must be finite"));
            }
            if self.max_gain_db <= self.min_gain_db {
                return Err(TunerError::InvalidConfig(
                    "max_gain_db must exceed min_gain_db",
                ));
            }
            if !self.tolerance_db.is_finite() || self.tolerance_db <= 0.0 {
                return Err(TunerError::InvalidConfig(
                    "tolerance_db must be finite and > 0",
                ));
            }
            if self.max_trials == 0 {
                return Err(TunerError::InvalidConfig("max_trials must be >= 1"));
            }
            Ok(())
        }
    }

    /// Tuner errors.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum TunerError {
        InvalidConfig(&'static str),
        NoTrialPending,
        AlreadyFinished,
    }

    impl std::fmt::Display for TunerError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::InvalidConfig(message) => write!(f, "invalid tuner config: {message}"),
                Self::NoTrialPending => write!(f, "no trial is pending"),
                Self::AlreadyFinished => write!(f, "tuner has already finished"),
            }
        }
    }

    impl std::error::Error for TunerError {}

    /// Deterministic bisection on the listener's preferred canal-peak gain.
    ///
    /// The search interval starts at the configured gain bounds and always
    /// contains the listener's matching gain. Each trial presents the midpoint:
    ///
    /// * `FirstLouder` (compensated peak louder than the reference) → the
    ///   preferred gain is at or below the trial, so the upper bound moves down.
    /// * `SecondLouder` (reference louder) → the lower bound moves up.
    /// * `Equal` → the trial is the answer.
    ///
    /// The interval shrinks by half per trial, so convergence takes at most
    /// `ceil(log2((max - min) / tolerance))` trials and is additionally capped
    /// by [`CanalTunerConfig::max_trials`].
    #[derive(Debug, Clone, PartialEq)]
    pub struct CanalPeakTuner {
        config: CanalTunerConfig,
        lower_db: f64,
        upper_db: f64,
        state: TunerState,
        trials: usize,
    }

    impl CanalPeakTuner {
        pub fn new(config: CanalTunerConfig) -> Result<Self, TunerError> {
            config.validate()?;
            Ok(Self {
                lower_db: config.min_gain_db,
                upper_db: config.max_gain_db,
                config,
                state: TunerState::Idle,
                trials: 0,
            })
        }

        /// Current state (cheap to poll from a GUI event loop).
        pub fn state(&self) -> TunerState {
            self.state
        }

        /// Number of completed trials.
        pub fn trials(&self) -> usize {
            self.trials
        }

        /// Current best gain estimate, even before convergence.
        pub fn estimate_db(&self) -> f64 {
            match self.state {
                TunerState::Awaiting(trial) => trial.gain_db,
                TunerState::Converged { gain_db, .. } => gain_db,
                TunerState::Exhausted { best_db, .. } => best_db,
                TunerState::Idle => 0.5 * (self.lower_db + self.upper_db),
            }
        }

        /// The finished gain, once converged or exhausted.
        pub fn result(&self) -> Option<f64> {
            match self.state {
                TunerState::Converged { gain_db, .. } => Some(gain_db),
                TunerState::Exhausted { best_db, .. } => Some(best_db),
                _ => None,
            }
        }

        /// Return the pending trial, starting one if the tuner is idle.
        pub fn trial(&mut self) -> Result<Trial, TunerError> {
            match self.state {
                TunerState::Awaiting(trial) => Ok(trial),
                TunerState::Idle => {
                    let trial = Trial {
                        gain_db: 0.5 * (self.lower_db + self.upper_db),
                        index: self.trials + 1,
                    };
                    self.state = TunerState::Awaiting(trial);
                    Ok(trial)
                }
                TunerState::Converged { .. } | TunerState::Exhausted { .. } => {
                    Err(TunerError::AlreadyFinished)
                }
            }
        }

        /// Consume the listener's judgment for the pending trial.
        pub fn submit(&mut self, judgment: Judgment) -> Result<(), TunerError> {
            let trial = match self.state {
                TunerState::Awaiting(trial) => trial,
                TunerState::Idle => return Err(TunerError::NoTrialPending),
                TunerState::Converged { .. } | TunerState::Exhausted { .. } => {
                    return Err(TunerError::AlreadyFinished);
                }
            };

            self.trials += 1;
            match judgment {
                Judgment::FirstLouder => self.upper_db = trial.gain_db,
                Judgment::SecondLouder => self.lower_db = trial.gain_db,
                Judgment::Equal => {
                    self.state = TunerState::Converged {
                        gain_db: trial.gain_db,
                        trials: self.trials,
                    };
                    return Ok(());
                }
            }

            let midpoint = 0.5 * (self.lower_db + self.upper_db);
            if self.upper_db - self.lower_db <= self.config.tolerance_db {
                self.state = TunerState::Converged {
                    gain_db: midpoint,
                    trials: self.trials,
                };
            } else if self.trials >= self.config.max_trials {
                self.state = TunerState::Exhausted {
                    best_db: midpoint,
                    trials: self.trials,
                };
            } else {
                self.state = TunerState::Idle;
            }
            Ok(())
        }
    }
}

/// Microphone-free tuner (Wave I-3): Griesinger / BALD-EQ band calibration,
/// per-band L/R Center-Lock, the equal-loudness 3-peak hunter, and the
/// multi-seating capsule inversion.
///
/// # Sources
///
/// The design of record is the operator research brief `HPB`
/// (`/mnt/aosp/backups/abras-private-docs-2026-12-02/handoffs/hptf-personalization-2026-12-02.md`,
/// listed in `target/agent-logs/release/feature-inventory.md`) §1B and §2
/// item 2, with the queue entry at LED 5777‑5782:
///
/// * **Griesinger 2016 (ICA / AES)** — individual headphone equalization with no
///   microphone: calibrate 1/3-octave noise bands to equal loudness against a
///   reference, which removes the individual canal/concha peaks in 2–12 kHz.
///   [`BaldEqSession`] is that calibration as a Bayesian active-learning loop:
///   each trial compares one band (at a trial compensation gain) with the same
///   band through the reference chain, and the next `(band, gain)` is chosen by
///   maximum expected Shannon-entropy reduction (BALD), the same criterion as
///   [`crate::cochlea::PersonalizationSession`]. A same-band comparison makes
///   the outer/middle-ear transfer and the loudness-growth exponent cancel, so
///   the matching gain is a level match at the eardrum. The test drives the
///   loop with an independent ordinal-logistic listener and requires every
///   band's converged target to recover the injected deviation within 0.75 dB.
/// * **Masiero & Fels, AES 130th Convention, 2011** — perceptually robust
///   inversion: invert the **upper envelope** over several headphone seatings,
///   never the median, because the ear forgives a narrow dip but not a narrow
///   peak. [`MultiSeatingWizard`] implements the envelope and the
///   dip-gain-limited inversion (`boost_limit_db` defaults to 0).
/// * **Schärer & Lindau, AES 126th Convention, 2009** — regularized inversion
///   with gain limitation on dips; the same `boost_limit_db` / `cut_limit_db`
///   bounds.
/// * **Bristow-Johnson, Audio EQ Cookbook (W3C 2021)** — the peaking-filter
///   `Q = sqrt(2^N)/(2^N - 1)` bandwidth relation used to give every 1/3-octave
///   correction the width of the analysis band ([`THIRD_OCTAVE_Q`]).
///
/// # Sabotage switch
///
/// `ABRAS_SABOTAGE_MICFREE_TUNER=1` (affirmative `1`/`true` only, cached once
/// per process, compiled out of shipped builds) restores three pre-fix
/// shortcuts so each invariant test can be shown red before it counts:
/// the BALD selector probes the **least** informative band at a fixed 0 dB
/// instead of the maximum-information pair, the Center-Lock bisection drives the
/// trim **away** from the reported image side, and the multi-seating envelope
/// collapses to the median instead of the upper envelope.
pub mod micfree {
    use super::HptfError;
    use super::canal::TunerError;

    /// ISO 1/3-octave nominal centre frequencies covered by the mic-free tuner,
    /// 2–12.5 kHz (the 2–14 kHz band of the brief; the top band's upper edge is
    /// 14.0 kHz).
    pub const BANDS_HZ: [f64; 9] = [
        2_000.0, 2_500.0, 3_150.0, 4_000.0, 5_000.0, 6_300.0, 8_000.0, 10_000.0, 12_500.0,
    ];

    /// The brief's eight-frequency L/R balance sweep (2000–10000 Hz, 1/3-octave
    /// nominal centres).
    pub const CENTER_LOCK_BANDS_HZ: [f64; 8] = [
        2_000.0, 2_500.0, 3_150.0, 4_000.0, 5_000.0, 6_300.0, 8_000.0, 10_000.0,
    ];

    /// RBJ peaking-filter `Q` whose half-gain bandwidth is exactly one
    /// 1/3-octave band: `Q = sqrt(2^(1/3)) / (2^(1/3) - 1)` (Audio EQ Cookbook,
    /// the `Q = sqrt(2^N)/(2^N - 1)` relation).
    pub const THIRD_OCTAVE_Q: f64 = 4.318_473_046_963_146;

    /// One 1/3-octave band width in octaves.
    pub const THIRD_OCTAVE_WIDTH: f64 = 1.0 / 3.0;

    /// `ABRAS_SABOTAGE_MICFREE_TUNER` — test-only, affirmative only.
    #[cfg(test)]
    fn sabotage_micfree_tuner() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_MICFREE_TUNER").as_deref(),
                Ok("1") | Ok("true")
            )
        })
    }

    /// Production twin: the diagnostic switch is compiled out of shipped builds.
    #[cfg(not(test))]
    #[inline]
    fn sabotage_micfree_tuner() -> bool {
        false
    }

    #[inline]
    fn sigmoid(x: f64) -> f64 {
        let x = x.clamp(-40.0, 40.0);
        1.0 / (1.0 + (-x).exp())
    }

    /// Ordinal-logistic loudness comparison with a symmetric deadband.
    ///
    /// `x = beta * (gain + deviation)` is the listener's noisy decision variable;
    /// returns `[P(band louder), P(equal), P(reference louder)]`, a proper
    /// distribution for every finite `x` and `threshold >= 0`.
    #[inline]
    fn ordinal_outcomes(x: f64, threshold: f64) -> [f64; 3] {
        let lower = sigmoid(x - threshold);
        let upper = sigmoid(x + threshold);
        [lower, upper - lower, 1.0 - upper]
    }

    fn shannon_bits(probabilities: &[f64]) -> f64 {
        let mut entropy = 0.0_f64;
        for &p in probabilities {
            if p > 1e-18 {
                entropy -= p * p.log2();
            }
        }
        entropy
    }

    /// Validate a frequency/magnitude pair used by the band analysis.
    fn validate_curve(
        freq_hz: &[f64],
        magnitude_db: &[f64],
        what: &'static str,
    ) -> Result<(), HptfError> {
        if freq_hz.len() != magnitude_db.len() {
            return Err(HptfError::LengthMismatch {
                freqs: freq_hz.len(),
                values: magnitude_db.len(),
            });
        }
        if freq_hz.len() < 2 {
            return Err(HptfError::EmptySignal(what));
        }
        if freq_hz
            .iter()
            .chain(magnitude_db.iter())
            .any(|value| !value.is_finite())
        {
            return Err(HptfError::NonFinite(what));
        }
        if freq_hz.windows(2).any(|pair| pair[1] < pair[0]) {
            return Err(HptfError::InvalidConfig(
                "band-analysis frequencies must be non-decreasing",
            ));
        }
        Ok(())
    }

    /// Energy-average level of each analysis band, in dB.
    ///
    /// Each band is `center * 2^(±width/2)`; the contained points are integrated
    /// as power (`10^(dB/10)`) with trapezoid weights over log-frequency, so a
    /// flat 0 dB curve reads 0 dB in every band and a band covering a +6 dB
    /// region reads +6 dB. This is the 1/3-octave band loudness measure behind
    /// the Griesinger calibration: a band's energy, not its centre bin.
    pub fn band_levels_db(
        freq_hz: &[f64],
        magnitude_db: &[f64],
        band_centers_hz: &[f64],
        width_octaves: f64,
    ) -> Result<Vec<f64>, HptfError> {
        validate_curve(freq_hz, magnitude_db, "band-level input")?;
        if !width_octaves.is_finite() || width_octaves <= 0.0 || width_octaves > 3.0 {
            return Err(HptfError::InvalidConfig(
                "band width must be finite and in (0, 3] octaves",
            ));
        }
        if band_centers_hz.is_empty() {
            return Err(HptfError::InvalidConfig("band centres must not be empty"));
        }
        if band_centers_hz
            .iter()
            .any(|freq| !freq.is_finite() || *freq <= 0.0)
            || band_centers_hz.windows(2).any(|pair| pair[1] <= pair[0])
        {
            return Err(HptfError::InvalidConfig(
                "band centres must be finite, positive and strictly ascending",
            ));
        }

        let half = 0.5 * width_octaves;
        let mut levels = Vec::with_capacity(band_centers_hz.len());
        for &center in band_centers_hz {
            let low = center * 2f64.powf(-half);
            let high = center * 2f64.powf(half);
            let start = freq_hz.partition_point(|&freq| freq < low);
            let end = freq_hz.partition_point(|&freq| freq <= high);
            if end < start + 2 {
                return Err(HptfError::InvalidConfig(
                    "a band contains fewer than two measurement bins",
                ));
            }
            let mut power_num = 0.0_f64;
            let mut weight_sum = 0.0_f64;
            for index in start..(end - 1) {
                let f0 = freq_hz[index];
                let f1 = freq_hz[index + 1];
                if f0 <= 0.0 || f1 <= f0 {
                    continue;
                }
                let weight = (f1 / f0).ln();
                let p0 = 10f64.powf(magnitude_db[index] / 10.0);
                let p1 = 10f64.powf(magnitude_db[index + 1] / 10.0);
                power_num += weight * 0.5 * (p0 + p1);
                weight_sum += weight;
            }
            if weight_sum <= 0.0 {
                return Err(HptfError::InvalidConfig(
                    "a band has no positive log-frequency span",
                ));
            }
            levels.push(10.0 * (power_num / weight_sum).log10());
        }
        Ok(levels)
    }

    /// Per-band equal-loudness target gains from a measured/imported response.
    ///
    /// `target[b] = clamp(reference_level - level[b], -cut_limit, boost_limit)`:
    /// the gain that moves band `b` to the reference band's energy. The default
    /// `boost_limit_db = 0` makes the target cut-only, the Masiero & Fels rule
    /// (a dip is left alone; a peak is removed). This is the model side of the
    /// "on top of AutoEq/Squiglink" step; [`BaldEqSession`] supplies the
    /// perceptual side with the same band grid.
    #[derive(Debug, Clone, PartialEq)]
    pub struct BandTargetConfig {
        /// Band centre frequencies in Hz.
        pub bands_hz: Vec<f64>,
        /// Band width in octaves.
        pub width_octaves: f64,
        /// Index of the band every other band is matched to.
        pub reference_band: usize,
        /// Largest cut the target may ask for, dB (positive number).
        pub cut_limit_db: f64,
        /// Largest boost the target may ask for, dB (0 = cut-only).
        pub boost_limit_db: f64,
    }

    impl Default for BandTargetConfig {
        fn default() -> Self {
            Self {
                bands_hz: BANDS_HZ.to_vec(),
                width_octaves: THIRD_OCTAVE_WIDTH,
                reference_band: 0,
                cut_limit_db: 18.0,
                boost_limit_db: 0.0,
            }
        }
    }

    impl BandTargetConfig {
        /// Validate the band layout and the gain bounds.
        pub fn validate(&self) -> Result<(), HptfError> {
            if self.reference_band >= self.bands_hz.len() {
                return Err(HptfError::InvalidConfig(
                    "reference_band is outside the band list",
                ));
            }
            if !self.cut_limit_db.is_finite() || self.cut_limit_db <= 0.0 {
                return Err(HptfError::InvalidConfig(
                    "cut_limit_db must be finite and > 0",
                ));
            }
            if !self.boost_limit_db.is_finite() || self.boost_limit_db < 0.0 {
                return Err(HptfError::InvalidConfig(
                    "boost_limit_db must be finite and >= 0",
                ));
            }
            Ok(())
        }
    }

    /// Compute the per-band target gains of [`BandTargetConfig`].
    pub fn band_targets_db(
        freq_hz: &[f64],
        magnitude_db: &[f64],
        config: &BandTargetConfig,
    ) -> Result<Vec<f64>, HptfError> {
        config.validate()?;
        let levels = band_levels_db(
            freq_hz,
            magnitude_db,
            &config.bands_hz,
            config.width_octaves,
        )?;
        let reference = levels[config.reference_band];
        Ok(levels
            .iter()
            .map(|&level| (reference - level).clamp(-config.cut_limit_db, config.boost_limit_db))
            .collect())
    }

    // ------------------------------------------------------------------
    // 1. Griesinger / BALD-EQ band calibration
    // ------------------------------------------------------------------

    /// Configuration of [`BaldEqSession`].
    #[derive(Debug, Clone, PartialEq)]
    pub struct BaldEqConfig {
        /// Band centre frequencies in Hz.
        pub bands_hz: Vec<f64>,
        /// Index of the fixed 0 dB reference band.
        pub reference_band: usize,
        /// Lower trial/hypothesis bound in dB (a cut).
        pub gain_min_db: f64,
        /// Upper trial/hypothesis bound in dB (a boost).
        pub gain_max_db: f64,
        /// Grid step in dB.
        pub gain_step_db: f64,
        /// Psychometric slope in 1/dB.
        pub beta_per_db: f64,
        /// Loudness deadband of the listener, dB.
        pub deadband_db: f64,
        /// Hard trial budget.
        pub max_trials: usize,
    }

    impl Default for BaldEqConfig {
        fn default() -> Self {
            Self {
                bands_hz: BANDS_HZ.to_vec(),
                reference_band: 0,
                gain_min_db: -12.0,
                gain_max_db: 12.0,
                gain_step_db: 1.0,
                beta_per_db: 1.8,
                deadband_db: 0.5,
                max_trials: 48,
            }
        }
    }

    impl BaldEqConfig {
        /// Validate the grid, the reference index and the psychometric constants.
        pub fn validate(&self) -> Result<(), HptfError> {
            if self.bands_hz.len() < 2 {
                return Err(HptfError::InvalidConfig("BALD-EQ needs at least two bands"));
            }
            if self.reference_band >= self.bands_hz.len() {
                return Err(HptfError::InvalidConfig(
                    "reference_band is outside the band list",
                ));
            }
            if self.bands_hz.windows(2).any(|pair| pair[1] <= pair[0]) {
                return Err(HptfError::InvalidConfig(
                    "BALD-EQ band centres must be strictly ascending",
                ));
            }
            if !self.gain_min_db.is_finite()
                || !self.gain_max_db.is_finite()
                || self.gain_max_db <= self.gain_min_db
            {
                return Err(HptfError::InvalidConfig(
                    "BALD-EQ gain bounds must be finite with max > min",
                ));
            }
            if !self.gain_step_db.is_finite()
                || self.gain_step_db <= 0.0
                || self.gain_step_db > self.gain_max_db - self.gain_min_db
            {
                return Err(HptfError::InvalidConfig(
                    "BALD-EQ gain_step_db must be in (0, max - min]",
                ));
            }
            if !self.beta_per_db.is_finite() || self.beta_per_db <= 0.0 {
                return Err(HptfError::InvalidConfig(
                    "BALD-EQ beta_per_db must be finite and > 0",
                ));
            }
            if !self.deadband_db.is_finite() || self.deadband_db < 0.0 {
                return Err(HptfError::InvalidConfig(
                    "BALD-EQ deadband_db must be finite and >= 0",
                ));
            }
            if self.max_trials == 0 {
                return Err(HptfError::InvalidConfig("BALD-EQ max_trials must be >= 1"));
            }
            Ok(())
        }

        fn grid(&self) -> Vec<f64> {
            let count =
                ((self.gain_max_db - self.gain_min_db) / self.gain_step_db).round() as usize + 1;
            (0..count)
                .map(|index| self.gain_min_db + index as f64 * self.gain_step_db)
                .collect()
        }
    }

    /// What the listener reported for one [`BaldEqTrial`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum EqJudgment {
        /// The compensated band was louder than the reference.
        BandLouder,
        /// The reference was louder than the compensated band.
        ReferenceLouder,
        /// The two presentations matched.
        Equal,
    }

    /// One band-vs-reference A/B trial.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct BaldEqTrial {
        /// Band index in [`BaldEqConfig::bands_hz`].
        pub band: usize,
        /// Band centre frequency in Hz.
        pub freq_hz: f64,
        /// Compensation gain applied to the band in this trial, dB.
        pub gain_db: f64,
        /// 1-based trial number.
        pub index: usize,
    }

    /// Bayesian active-learning equal-loudness calibration (Griesinger / BALD-EQ).
    ///
    /// Each non-reference band carries an independent discrete posterior over its
    /// deviation `D_b` from the reference band's loudness, on the
    /// [`BaldEqConfig`] gain grid. The observation model is the ordinal logistic
    /// loudness comparison with a deadband:
    ///
    /// `x = beta (g + D)`, `P(band louder) = σ(x - βδ)`,
    /// `P(reference louder) = 1 - σ(x + βδ)`,
    /// `P(equal) = σ(x + βδ) - σ(x - βδ)`.
    ///
    /// Trials are chosen by BALD: the `(band, gain)` pair maximizing
    /// `H(E[p(y|D)]) - E[H(p(y|D))]`, the exact expected entropy reduction of the
    /// factorized joint posterior. [`Self::targets_db`] is `-E[D_b]`, the gain
    /// that equalizes band `b` to the reference.
    #[derive(Debug, Clone)]
    pub struct BaldEqSession {
        config: BaldEqConfig,
        grid_db: Vec<f64>,
        posterior: Vec<Vec<f64>>,
        trials: usize,
        pending: Option<BaldEqTrial>,
        finished: bool,
        initial_entropy_bits: f64,
    }

    impl BaldEqSession {
        /// Build a session with a uniform prior over every band's gain grid.
        pub fn new(config: BaldEqConfig) -> Result<Self, HptfError> {
            config.validate()?;
            let grid_db = config.grid();
            let mut posterior =
                vec![vec![1.0 / grid_db.len() as f64; grid_db.len()]; config.bands_hz.len()];
            // The reference band is 0 dB by definition; pin it so its entropy does
            // not pollute the convergence measure.
            let zero_index = grid_db
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .map(|(index, _)| index)
                .unwrap_or(0);
            posterior[config.reference_band].fill(0.0);
            posterior[config.reference_band][zero_index] = 1.0;
            let initial_entropy_bits = posterior.iter().map(|p| shannon_bits(p)).sum();
            Ok(Self {
                config,
                grid_db,
                posterior,
                trials: 0,
                pending: None,
                finished: false,
                initial_entropy_bits,
            })
        }

        /// Session configuration.
        pub fn config(&self) -> &BaldEqConfig {
            &self.config
        }

        /// Completed trials.
        pub fn trials(&self) -> usize {
            self.trials
        }

        /// `true` once [`BaldEqConfig::max_trials`] is reached.
        pub fn is_finished(&self) -> bool {
            self.finished
        }

        /// Total posterior Shannon entropy over the non-reference bands, bits.
        pub fn entropy_bits(&self) -> f64 {
            self.posterior.iter().map(|p| shannon_bits(p)).sum()
        }

        /// Entropy of each band's posterior, bits (reference band reads 0).
        pub fn band_entropies_bits(&self) -> Vec<f64> {
            self.posterior.iter().map(|p| shannon_bits(p)).collect()
        }

        /// Convergence progress in `[0, 1]`.
        pub fn confidence(&self) -> f64 {
            if self.initial_entropy_bits <= 1e-9 {
                return 1.0;
            }
            (1.0 - self.entropy_bits() / self.initial_entropy_bits).clamp(0.0, 1.0)
        }

        fn outcome_probabilities(&self, deviation_db: f64, gain_db: f64) -> [f64; 3] {
            let x = self.config.beta_per_db * (gain_db + deviation_db);
            let threshold = self.config.beta_per_db * self.config.deadband_db;
            ordinal_outcomes(x, threshold)
        }

        /// The pending trial, selecting the next maximum-information one if idle.
        pub fn trial(&mut self) -> Result<BaldEqTrial, TunerError> {
            if self.finished {
                return Err(TunerError::AlreadyFinished);
            }
            if let Some(trial) = self.pending {
                return Ok(trial);
            }
            let (band, gain_db) = self.select_trial();
            let trial = BaldEqTrial {
                band,
                freq_hz: self.config.bands_hz[band],
                gain_db,
                index: self.trials + 1,
            };
            self.pending = Some(trial);
            Ok(trial)
        }

        /// Consume the listener's judgment and update that band's posterior.
        pub fn submit(&mut self, judgment: EqJudgment) -> Result<(), TunerError> {
            let trial = match self.pending {
                Some(trial) => trial,
                None if self.finished => return Err(TunerError::AlreadyFinished),
                None => return Err(TunerError::NoTrialPending),
            };
            let observed = match judgment {
                EqJudgment::BandLouder => 0,
                EqJudgment::Equal => 1,
                EqJudgment::ReferenceLouder => 2,
            };
            let beta = self.config.beta_per_db;
            let threshold = beta * self.config.deadband_db;
            let grid_db = &self.grid_db;
            let posterior = &mut self.posterior[trial.band];
            let mut sum = 0.0_f64;
            for (index, weight) in posterior.iter_mut().enumerate() {
                let x = beta * (grid_db[index] + trial.gain_db);
                let likelihood = ordinal_outcomes(x, threshold)[observed];
                *weight *= likelihood;
                sum += *weight;
            }
            if sum.is_finite() && sum > 1e-300 {
                for weight in posterior.iter_mut() {
                    *weight /= sum;
                }
            } else {
                let uniform = 1.0 / posterior.len() as f64;
                posterior.fill(uniform);
            }
            self.trials += 1;
            self.pending = None;
            if self.trials >= self.config.max_trials {
                self.finished = true;
            }
            Ok(())
        }

        /// Per-band correction targets, `-E[D_b]` in dB (reference band 0).
        pub fn targets_db(&self) -> Vec<f64> {
            self.posterior
                .iter()
                .enumerate()
                .map(|(band, posterior)| {
                    if band == self.config.reference_band {
                        0.0
                    } else {
                        -posterior
                            .iter()
                            .zip(self.grid_db.iter())
                            .map(|(&weight, &deviation)| weight * deviation)
                            .sum::<f64>()
                    }
                })
                .collect()
        }

        fn expected_information_gain(&self, band: usize, gain_db: f64) -> f64 {
            let posterior = &self.posterior[band];
            let mut marginal = [0.0_f64; 3];
            let mut conditional_entropy = 0.0_f64;
            for (index, &weight) in posterior.iter().enumerate() {
                if weight < 1e-15 {
                    continue;
                }
                let probabilities = self.outcome_probabilities(self.grid_db[index], gain_db);
                for (slot, &p) in marginal.iter_mut().zip(probabilities.iter()) {
                    *slot += weight * p;
                }
                conditional_entropy += weight * shannon_bits(&probabilities);
            }
            shannon_bits(&marginal) - conditional_entropy
        }

        fn select_trial(&self) -> (usize, f64) {
            if sabotage_micfree_tuner() {
                // Pre-fix shortcut: probe the least informative band at 0 dB.
                let mut band = 0usize;
                let mut lowest = f64::INFINITY;
                for candidate in 0..self.posterior.len() {
                    if candidate == self.config.reference_band {
                        continue;
                    }
                    let entropy = shannon_bits(&self.posterior[candidate]);
                    if entropy < lowest {
                        lowest = entropy;
                        band = candidate;
                    }
                }
                let gain = self
                    .grid_db
                    .iter()
                    .copied()
                    .min_by(|a, b| a.abs().total_cmp(&b.abs()))
                    .unwrap_or(0.0);
                return (band, gain);
            }
            let mut best = (-1.0_f64, 0usize, 0.0_f64);
            for band in 0..self.posterior.len() {
                if band == self.config.reference_band {
                    continue;
                }
                for &gain_db in &self.grid_db {
                    let gain = self.expected_information_gain(band, gain_db);
                    if gain > best.0 {
                        best = (gain, band, gain_db);
                    }
                }
            }
            (best.1, best.2)
        }
    }

    // ------------------------------------------------------------------
    // 2. Per-band L/R Center-Lock
    // ------------------------------------------------------------------

    /// Configuration of [`CenterLockSweep`].
    #[derive(Debug, Clone, PartialEq)]
    pub struct CenterLockConfig {
        /// Frequencies of the balance sweep in Hz.
        pub bands_hz: Vec<f64>,
        /// Lower bound of the right-channel trim, dB.
        pub trim_min_db: f64,
        /// Upper bound of the right-channel trim, dB.
        pub trim_max_db: f64,
        /// Bisection tolerance, dB.
        pub tolerance_db: f64,
        /// Per-band trial budget.
        pub max_trials_per_band: usize,
    }

    impl Default for CenterLockConfig {
        fn default() -> Self {
            Self {
                bands_hz: CENTER_LOCK_BANDS_HZ.to_vec(),
                trim_min_db: -12.0,
                trim_max_db: 12.0,
                tolerance_db: 0.25,
                max_trials_per_band: 10,
            }
        }
    }

    impl CenterLockConfig {
        /// Validate the sweep layout and the bounds.
        pub fn validate(&self) -> Result<(), HptfError> {
            if self.bands_hz.is_empty() {
                return Err(HptfError::InvalidConfig(
                    "Center-Lock needs at least one band",
                ));
            }
            if self
                .bands_hz
                .iter()
                .any(|freq| !freq.is_finite() || *freq <= 0.0)
                || self.bands_hz.windows(2).any(|pair| pair[1] <= pair[0])
            {
                return Err(HptfError::InvalidConfig(
                    "Center-Lock bands must be finite, positive and strictly ascending",
                ));
            }
            if !self.trim_min_db.is_finite()
                || !self.trim_max_db.is_finite()
                || self.trim_max_db <= self.trim_min_db
            {
                return Err(HptfError::InvalidConfig(
                    "Center-Lock trim bounds must be finite with max > min",
                ));
            }
            if !self.tolerance_db.is_finite() || self.tolerance_db <= 0.0 {
                return Err(HptfError::InvalidConfig(
                    "Center-Lock tolerance_db must be finite and > 0",
                ));
            }
            if self.max_trials_per_band == 0 {
                return Err(HptfError::InvalidConfig(
                    "Center-Lock max_trials_per_band must be >= 1",
                ));
            }
            Ok(())
        }
    }

    /// What the listener reported about the phantom image of one band.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum LockJudgment {
        /// The image pulled left: the right channel needs more gain.
        LeftLouder,
        /// The image pulled right: the right channel needs less gain.
        RightLouder,
        /// The image is dead ahead.
        Centered,
    }

    /// One band of the L/R balance sweep.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct LockTrial {
        /// Band index in [`CenterLockConfig::bands_hz`].
        pub band: usize,
        /// Band frequency in Hz.
        pub freq_hz: f64,
        /// Right-channel trim applied in this trial, dB.
        pub right_trim_db: f64,
        /// 1-based trial number within the band.
        pub band_trial: usize,
        /// 1-based trial number over the whole sweep.
        pub index: usize,
    }

    /// Per-band L/R Center-Lock: a bounded bisection on the right-channel trim.
    ///
    /// Each band is presented diotically with a right-channel trim. The listener
    /// reports which side the phantom image pulled to; `LeftLouder` means the
    /// right channel is too quiet, so the search interval moves up. A band ends
    /// on `Centered` (the trial is the answer) or when the interval shrinks below
    /// [`CenterLockConfig::tolerance_db`] / the per-band budget is spent (the
    /// midpoint is the best estimate). The sweep ends when every band has an
    /// estimate, so the total is bounded by `bands * max_trials_per_band`.
    /// The purpose is the brief's item 1: remove ear asymmetry and the 1–3 dB
    /// factory L/R driver spread band by band.
    #[derive(Debug, Clone)]
    pub struct CenterLockSweep {
        config: CenterLockConfig,
        lower: Vec<f64>,
        upper: Vec<f64>,
        band_trials: Vec<usize>,
        results: Vec<Option<f64>>,
        band: usize,
        trials: usize,
        pending: Option<LockTrial>,
        finished: bool,
    }

    impl CenterLockSweep {
        /// Start a sweep at the configured trim bounds.
        pub fn new(config: CenterLockConfig) -> Result<Self, HptfError> {
            config.validate()?;
            let bands = config.bands_hz.len();
            Ok(Self {
                lower: vec![config.trim_min_db; bands],
                upper: vec![config.trim_max_db; bands],
                band_trials: vec![0; bands],
                results: vec![None; bands],
                band: 0,
                trials: 0,
                pending: None,
                finished: false,
                config,
            })
        }

        /// Sweep configuration.
        pub fn config(&self) -> &CenterLockConfig {
            &self.config
        }

        /// Completed trials over the whole sweep.
        pub fn trials(&self) -> usize {
            self.trials
        }

        /// `true` once every band has an estimate.
        pub fn is_finished(&self) -> bool {
            self.finished
        }

        /// Band currently being swept (or the last one once finished).
        pub fn current_band(&self) -> usize {
            self.band
        }

        /// Per-band trial counts.
        pub fn band_trials(&self) -> &[usize] {
            &self.band_trials
        }

        /// The pending trial, starting the current band's next bisection step.
        pub fn trial(&mut self) -> Result<LockTrial, TunerError> {
            if self.finished {
                return Err(TunerError::AlreadyFinished);
            }
            if let Some(trial) = self.pending {
                return Ok(trial);
            }
            let band = self.band;
            let trial = LockTrial {
                band,
                freq_hz: self.config.bands_hz[band],
                right_trim_db: 0.5 * (self.lower[band] + self.upper[band]),
                band_trial: self.band_trials[band] + 1,
                index: self.trials + 1,
            };
            self.pending = Some(trial);
            Ok(trial)
        }

        /// Consume the listener's judgment for the pending band trial.
        pub fn submit(&mut self, judgment: LockJudgment) -> Result<(), TunerError> {
            let trial = match self.pending {
                Some(trial) => trial,
                None if self.finished => return Err(TunerError::AlreadyFinished),
                None => return Err(TunerError::NoTrialPending),
            };
            let band = trial.band;
            self.trials += 1;
            self.band_trials[band] += 1;
            // `ABRAS_SABOTAGE_MICFREE_TUNER=1` reverses the bisection direction so
            // `micfree_center_lock_recovers_the_per_band_trim` reds.
            let sabotage = sabotage_micfree_tuner();
            match judgment {
                LockJudgment::LeftLouder => {
                    if sabotage {
                        self.upper[band] = trial.right_trim_db;
                    } else {
                        self.lower[band] = trial.right_trim_db;
                    }
                }
                LockJudgment::RightLouder => {
                    if sabotage {
                        self.lower[band] = trial.right_trim_db;
                    } else {
                        self.upper[band] = trial.right_trim_db;
                    }
                }
                LockJudgment::Centered => {
                    self.results[band] = Some(trial.right_trim_db);
                }
            }
            if self.results[band].is_none() {
                let midpoint = 0.5 * (self.lower[band] + self.upper[band]);
                if self.upper[band] - self.lower[band] <= self.config.tolerance_db
                    || self.band_trials[band] >= self.config.max_trials_per_band
                {
                    self.results[band] = Some(midpoint);
                }
            }
            self.pending = None;
            if self.results[band].is_some() {
                self.advance();
            }
            Ok(())
        }

        fn advance(&mut self) {
            let next =
                (self.band + 1..self.results.len()).find(|&index| self.results[index].is_none());
            match next {
                Some(index) => self.band = index,
                None => self.finished = true,
            }
        }

        /// Current trim estimate per band, dB (midpoint before resolution).
        pub fn trims_db(&self) -> Vec<f64> {
            self.results
                .iter()
                .enumerate()
                .map(|(band, result)| result.unwrap_or(0.5 * (self.lower[band] + self.upper[band])))
                .collect()
        }

        /// The finished per-band trims, once every band is resolved.
        pub fn result_db(&self) -> Option<Vec<f64>> {
            if !self.finished {
                return None;
            }
            Some(
                self.results
                    .iter()
                    .map(|result| result.unwrap_or(0.0))
                    .collect(),
            )
        }
    }

    // ------------------------------------------------------------------
    // 3. Equal-loudness 3-peak hunter
    // ------------------------------------------------------------------

    /// Configuration of [`peak_corrections_from_targets`].
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct PeakHunterConfig {
        /// Maximum number of peaking corrections to emit (the brief's three).
        pub max_peaks: usize,
        /// Minimum cut depth, dB, for a band to be hunted.
        pub min_deviation_db: f64,
        /// Minimum separation between hunted bands, in bands.
        pub min_separation_bands: usize,
        /// Largest cut a correction may apply, dB (positive number).
        pub cut_limit_db: f64,
    }

    impl Default for PeakHunterConfig {
        fn default() -> Self {
            Self {
                max_peaks: 3,
                min_deviation_db: 2.0,
                min_separation_bands: 2,
                cut_limit_db: 18.0,
            }
        }
    }

    impl PeakHunterConfig {
        /// Validate the hunter's bounds.
        pub fn validate(&self) -> Result<(), HptfError> {
            if self.max_peaks == 0 {
                return Err(HptfError::InvalidConfig("max_peaks must be >= 1"));
            }
            if !self.min_deviation_db.is_finite() || self.min_deviation_db < 0.0 {
                return Err(HptfError::InvalidConfig(
                    "min_deviation_db must be finite and >= 0",
                ));
            }
            if !self.cut_limit_db.is_finite() || self.cut_limit_db <= 0.0 {
                return Err(HptfError::InvalidConfig(
                    "cut_limit_db must be finite and > 0",
                ));
            }
            Ok(())
        }
    }

    /// One peaking correction produced by the hunter.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct PeakCorrection {
        /// Band index in the target list.
        pub band: usize,
        /// Peak centre frequency in Hz.
        pub freq_hz: f64,
        /// Correction gain in dB (negative = cut).
        pub gain_db: f64,
        /// Peaking-filter Q, [`THIRD_OCTAVE_Q`].
        pub q: f64,
    }

    /// Turn per-band equal-loudness targets into up to `max_peaks` peaking cuts.
    ///
    /// Bands are ranked by target (most negative first); a band is hunted when
    /// its target is at least [`PeakHunterConfig::min_deviation_db`] of cut, and
    /// bands closer than [`PeakHunterConfig::min_separation_bands`] to an
    /// already-selected band are skipped so one broad resonance does not become
    /// two filters. Every correction is cut-only (the target clamps at
    /// `-cut_limit_db`), widened to the 1/3-octave analysis band by
    /// [`THIRD_OCTAVE_Q`]. Returned in ascending band order.
    pub fn peak_corrections_from_targets(
        targets_db: &[f64],
        bands_hz: &[f64],
        config: &PeakHunterConfig,
    ) -> Result<Vec<PeakCorrection>, HptfError> {
        config.validate()?;
        if targets_db.len() != bands_hz.len() {
            return Err(HptfError::LengthMismatch {
                freqs: bands_hz.len(),
                values: targets_db.len(),
            });
        }
        if targets_db.is_empty() {
            return Err(HptfError::EmptySignal("peak-hunter targets"));
        }
        if targets_db.iter().any(|value| !value.is_finite())
            || bands_hz
                .iter()
                .any(|freq| !freq.is_finite() || *freq <= 0.0)
        {
            return Err(HptfError::NonFinite("peak-hunter input"));
        }
        if bands_hz.windows(2).any(|pair| pair[1] <= pair[0]) {
            return Err(HptfError::InvalidConfig(
                "peak-hunter bands must be strictly ascending",
            ));
        }

        let mut ranked: Vec<usize> = (0..targets_db.len()).collect();
        ranked.sort_by(|&a, &b| targets_db[a].total_cmp(&targets_db[b]).then(a.cmp(&b)));

        let mut selected: Vec<usize> = Vec::with_capacity(config.max_peaks);
        for band in ranked {
            if selected.len() >= config.max_peaks {
                break;
            }
            if targets_db[band] > -config.min_deviation_db {
                continue;
            }
            if selected
                .iter()
                .any(|&other| band.abs_diff(other) < config.min_separation_bands)
            {
                continue;
            }
            selected.push(band);
        }
        selected.sort_unstable();
        Ok(selected
            .into_iter()
            .map(|band| PeakCorrection {
                band,
                freq_hz: bands_hz[band],
                gain_db: targets_db[band].max(-config.cut_limit_db),
                q: THIRD_OCTAVE_Q,
            })
            .collect())
    }

    // ------------------------------------------------------------------
    // 4. Multi-seating capsule wizard (Masiero & Fels upper envelope)
    // ------------------------------------------------------------------

    /// One seating's measured magnitude curve.
    #[derive(Debug, Clone, PartialEq)]
    pub struct SeatingCurve {
        /// Ascending frequency axis in Hz.
        pub freq_hz: Vec<f64>,
        /// Magnitude in dB, normalized to the measurement reference.
        pub magnitude_db: Vec<f64>,
    }

    impl SeatingCurve {
        /// Validate the curve's shape before it enters a run.
        pub fn validate(&self) -> Result<(), HptfError> {
            validate_curve(&self.freq_hz, &self.magnitude_db, "seating curve")
        }
    }

    /// Configuration of [`MultiSeatingWizard`].
    #[derive(Debug, Clone, PartialEq)]
    pub struct MultiSeatingConfig {
        /// Number of reseatings the run expects (5 in the brief).
        pub expected_seatings: usize,
        /// Common grid lower edge, Hz.
        pub grid_f_min_hz: f64,
        /// Common grid upper edge, Hz.
        pub grid_f_max_hz: f64,
        /// Common grid density.
        pub points_per_octave: usize,
        /// Flat target level, dB.
        pub target_db: f64,
        /// Largest boost the inversion may apply, dB (0 = Masiero–Fels dips).
        pub boost_limit_db: f64,
        /// Largest cut the inversion may apply, dB (positive number).
        pub cut_limit_db: f64,
    }

    impl Default for MultiSeatingConfig {
        fn default() -> Self {
            Self {
                expected_seatings: 5,
                grid_f_min_hz: 20.0,
                grid_f_max_hz: 20_000.0,
                points_per_octave: 24,
                target_db: 0.0,
                boost_limit_db: 0.0,
                cut_limit_db: 18.0,
            }
        }
    }

    impl MultiSeatingConfig {
        /// Validate the seating count and the inversion bounds.
        pub fn validate(&self) -> Result<(), HptfError> {
            if !(2..=32).contains(&self.expected_seatings) {
                return Err(HptfError::InvalidConfig(
                    "expected_seatings must be in 2..=32",
                ));
            }
            if !self.grid_f_min_hz.is_finite()
                || !self.grid_f_max_hz.is_finite()
                || self.grid_f_min_hz <= 0.0
                || self.grid_f_max_hz <= self.grid_f_min_hz
            {
                return Err(HptfError::InvalidConfig(
                    "grid bounds must be finite with 0 < min < max",
                ));
            }
            if self.points_per_octave == 0 || self.points_per_octave > 1024 {
                return Err(HptfError::InvalidConfig(
                    "points_per_octave must be in 1..=1024",
                ));
            }
            if !self.target_db.is_finite() {
                return Err(HptfError::InvalidConfig("target_db must be finite"));
            }
            if !self.boost_limit_db.is_finite() || self.boost_limit_db < 0.0 {
                return Err(HptfError::InvalidConfig(
                    "boost_limit_db must be finite and >= 0",
                ));
            }
            if !self.cut_limit_db.is_finite() || self.cut_limit_db <= 0.0 {
                return Err(HptfError::InvalidConfig(
                    "cut_limit_db must be finite and > 0",
                ));
            }
            Ok(())
        }
    }

    /// The Masiero–Fels inversion of one completed seating run.
    #[derive(Debug, Clone, PartialEq)]
    pub struct SeatingInversion {
        /// Common analysis grid, Hz.
        pub freq_hz: Vec<f64>,
        /// Pointwise upper envelope over the seatings, dB.
        pub envelope_db: Vec<f64>,
        /// Correction to apply, dB (cut-only by default).
        pub correction_db: Vec<f64>,
        /// Number of seatings the envelope covered.
        pub seatings: usize,
    }

    /// Multi-seating capsule flow: collect reseatings, invert the upper envelope.
    ///
    /// Each seating curve is resampled to one log grid
    /// ([`super::measurement::resample_log`], no smoothing of its own). The
    /// inversion is
    /// `correction = clamp(target - max_seatings(level), -cut_limit, boost_limit)`:
    /// the maximum, not the median, because a reseating can only move the
    /// response inside the measured envelope; inverting the maximum guarantees
    /// no future seating produces an uncorrected peak (Masiero & Fels 2011) at
    /// the cost of a harmless dip under the other seatings. `boost_limit_db = 0`
    /// leaves dips uncorrected, the Schärer & Lindau gain limitation.
    #[derive(Debug, Clone)]
    pub struct MultiSeatingWizard {
        config: MultiSeatingConfig,
        grid_hz: Option<Vec<f64>>,
        curves: Vec<Vec<f64>>,
        finished: bool,
    }

    impl MultiSeatingWizard {
        /// Start a run.
        pub fn new(config: MultiSeatingConfig) -> Result<Self, HptfError> {
            config.validate()?;
            Ok(Self {
                config,
                grid_hz: None,
                curves: Vec::new(),
                finished: false,
            })
        }

        /// Run configuration.
        pub fn config(&self) -> &MultiSeatingConfig {
            &self.config
        }

        /// Seatings recorded so far.
        pub fn recorded(&self) -> usize {
            self.curves.len()
        }

        /// Seatings still missing.
        pub fn remaining(&self) -> usize {
            self.config
                .expected_seatings
                .saturating_sub(self.curves.len())
        }

        /// `true` once every expected seating is recorded.
        pub fn is_complete(&self) -> bool {
            self.finished
        }

        /// Add one seating. Returns the number recorded after the push.
        pub fn add_seating(&mut self, curve: &SeatingCurve) -> Result<usize, HptfError> {
            if self.finished {
                return Err(HptfError::InvalidConfig(
                    "all seatings are already recorded",
                ));
            }
            curve.validate()?;
            let (grid, resampled) = super::measurement::resample_log(
                &curve.freq_hz,
                &curve.magnitude_db,
                self.config.grid_f_min_hz,
                self.config.grid_f_max_hz,
                self.config.points_per_octave,
            )?;
            match &self.grid_hz {
                Some(existing) => {
                    if existing.len() != grid.len()
                        || existing
                            .iter()
                            .zip(grid.iter())
                            .any(|(a, b)| (a - b).abs() > 1e-9)
                    {
                        return Err(HptfError::InvalidConfig(
                            "seating curves did not resample to the same grid",
                        ));
                    }
                }
                None => self.grid_hz = Some(grid),
            }
            self.curves.push(resampled);
            if self.curves.len() == self.config.expected_seatings {
                self.finished = true;
            }
            Ok(self.curves.len())
        }

        /// The inversion, available only after the last expected seating.
        pub fn inversion(&self) -> Option<SeatingInversion> {
            if !self.finished {
                return None;
            }
            let grid = self.grid_hz.as_ref()?;
            let mut envelope_db = vec![0.0_f64; grid.len()];
            for (bin, envelope) in envelope_db.iter_mut().enumerate() {
                let mut column: Vec<f64> = self.curves.iter().map(|curve| curve[bin]).collect();
                *envelope = if sabotage_micfree_tuner() {
                    median_of(&mut column)
                } else {
                    column.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                };
            }
            let correction_db = envelope_db
                .iter()
                .map(|&envelope| {
                    (self.config.target_db - envelope)
                        .clamp(-self.config.cut_limit_db, self.config.boost_limit_db)
                })
                .collect();
            Some(SeatingInversion {
                freq_hz: grid.clone(),
                envelope_db,
                correction_db,
                seatings: self.curves.len(),
            })
        }
    }

    fn median_of(values: &mut [f64]) -> f64 {
        values.sort_by(f64::total_cmp);
        let middle = values.len() / 2;
        if values.len().is_multiple_of(2) && middle > 0 {
            0.5 * (values[middle - 1] + values[middle])
        } else {
            values[middle]
        }
    }
}

/// Transducer-coupling (FEC) priors.
///
/// Provenance: operator-supplied HyprEQ/FEC/DTF spec (roadmap
/// "Implementation spec — binaural transducer coupling, DTF bridge, HyprEQ port",
/// §A and §D3) and the HyprEQ port source this repo already tracks a PCHIP port
/// from (`HyprEQ/src/global_fit.rs::fec_uncertainty_sigma_db`,
/// `HyprEQ/src/fixture.rs::AcousticClass`). Constants:
///
/// * [`FecPrior::ClosedBack`] — +1.50 dB peak at 7 kHz: the sealed cup lowers the
///   eardrum transfer by ~1.5 dB at 6–8 kHz relative to free air (Møller,
///   Hammershøi, Jensen & Sørensen, *JAES* 43(4), 203–217, 1995).
/// * [`FecPrior::OpenBack`] — 0 dB: free-air equivalent coupling is the reference
///   condition (Hammershøi & Møller, *J. Acoust. Soc. Am.* 100(1), 408–427, 1996).
/// * [`FecPrior::Iem711`] — a parametric anti-resonance notch placed in the
///   occluded-canal λ/2 band, 7.2–9.2 kHz, −5…−7 dB, Q = 6 (spec §A2: the
///   ear-tip-to-eardrum tube becomes a hard half-wave resonator).
///
/// [`FecPrior::uncertainty_sigma_db`] also provides the `σ_fec(f)` term of the
/// global-fit weight model `w(f) = 1/(σ_r² + σ_rig² + σ_fec²)` (task 2).
pub mod fec {
    use super::HptfError;

    /// Closed-back FEC prior peak gain (Møller et al. 1995).
    pub const CLOSED_BACK_PEAK_DB: f64 = 1.50;
    /// Closed-back FEC prior peak frequency.
    pub const CLOSED_BACK_PEAK_HZ: f64 = 7_000.0;
    /// Raised-cosine envelope support of the closed-back prior.
    pub const CLOSED_BACK_LO_HZ: f64 = 2_000.0;
    pub const CLOSED_BACK_HI_HZ: f64 = 16_000.0;

    /// IEM insertion-resonance placement band (spec §A2: 7.2–9.2 kHz).
    pub const IEM_NOTCH_MIN_HZ: f64 = 7_200.0;
    pub const IEM_NOTCH_MAX_HZ: f64 = 9_200.0;
    /// Default notch centre: middle of the insertion-resonance band.
    pub const IEM_NOTCH_DEFAULT_HZ: f64 = 8_200.0;
    /// Spec mitigation depth range: −5…−7 dB.
    pub const IEM_NOTCH_MIN_DEPTH_DB: f64 = -7.0;
    pub const IEM_NOTCH_MAX_DEPTH_DB: f64 = -5.0;
    pub const IEM_NOTCH_DEFAULT_DEPTH_DB: f64 = -6.0;
    /// Spec mitigation quality factor.
    pub const IEM_NOTCH_Q: f64 = 6.0;

    /// Parameters of the parametric IEM 711 anti-resonance notch.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Iem711Params {
        /// Notch centre in Hz; must stay inside 7.2–9.2 kHz.
        pub notch_hz: f64,
        /// Peak attenuation in dB (negative); must stay inside −7…−5 dB.
        pub depth_db: f64,
        /// Biquad quality factor (spec's mitigation uses Q = 6).
        pub q: f64,
    }

    impl Default for Iem711Params {
        fn default() -> Self {
            Self {
                notch_hz: IEM_NOTCH_DEFAULT_HZ,
                depth_db: IEM_NOTCH_DEFAULT_DEPTH_DB,
                q: IEM_NOTCH_Q,
            }
        }
    }

    impl Iem711Params {
        /// Validate the spec's placement/depth domain.
        pub fn validated(notch_hz: f64, depth_db: f64, q: f64) -> Result<Self, HptfError> {
            if !notch_hz.is_finite() || !(IEM_NOTCH_MIN_HZ..=IEM_NOTCH_MAX_HZ).contains(&notch_hz) {
                return Err(HptfError::InvalidConfig(
                    "IEM711 notch must lie in 7200..=9200 Hz",
                ));
            }
            if !depth_db.is_finite()
                || !(IEM_NOTCH_MIN_DEPTH_DB..=IEM_NOTCH_MAX_DEPTH_DB).contains(&depth_db)
            {
                return Err(HptfError::InvalidConfig(
                    "IEM711 notch depth must lie in -7.0..=-5.0 dB",
                ));
            }
            if !q.is_finite() || q <= 0.0 {
                return Err(HptfError::InvalidConfig("IEM711 notch Q must be > 0"));
            }
            Ok(Self {
                notch_hz,
                depth_db,
                q,
            })
        }
    }

    /// Headphone acoustic class: the FEC prior's input, ported from
    /// `HyprEQ/src/fixture.rs::AcousticClass` (commit
    /// `4bc0ceae3eeddb973327ee7402370affb7386981`, v1.0.1).
    ///
    /// The class decides whether an impedance-loading prior applies at all: an
    /// open-back (free-air equivalent coupling) design has no sealed cavity, so
    /// its `σ_fec` is zero; a sealed cup and an in-ear monitor do.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub enum AcousticClass {
        OpenBack,
        ClosedBack,
        InEar,
        #[default]
        Unknown,
    }

    impl AcousticClass {
        /// Every class, in HyprEQ's display order.
        pub const ALL: [Self; 4] = [Self::OpenBack, Self::ClosedBack, Self::InEar, Self::Unknown];

        /// Read a class from a database string (`"open"`, `"closed"`, …).
        /// Vocabulary is HyprEQ's `AcousticClass::parse`.
        #[must_use]
        pub fn parse(text: &str) -> Option<Self> {
            match text
                .trim()
                .to_ascii_lowercase()
                .replace(['-', ' '], "_")
                .as_str()
            {
                "open" | "open_back" | "openback" => Some(Self::OpenBack),
                "closed" | "closed_back" | "closedback" | "sealed" => Some(Self::ClosedBack),
                "in_ear" | "inear" | "iem" | "in_ear_monitor" => Some(Self::InEar),
                "unknown" | "unspecified" | "" => Some(Self::Unknown),
                _ => None,
            }
        }

        /// Stable label for plans and the GUI selector.
        #[must_use]
        pub fn label(self) -> &'static str {
            match self {
                Self::OpenBack => "open-back",
                Self::ClosedBack => "closed-back",
                Self::InEar => "in-ear",
                Self::Unknown => "unknown",
            }
        }

        /// Whether this class needs an FEC/loading prior at all: only a sealed
        /// cup or an IEM presents a trapped volume to the driver.
        #[must_use]
        pub fn needs_fec_prior(self) -> bool {
            matches!(self, Self::ClosedBack | Self::InEar)
        }
    }

    /// When to apply the FEC uncertainty prior.
    ///
    /// HyprEQ has no forced-on state: its CLI selects the acoustic class (or
    /// leaves it unknown) and the prior applies only for the sealed/IEM
    /// classes. A forced "on" for an open-back or unknown class would be
    /// indistinguishable from `Auto`, because `σ_fec` is zero for those
    /// classes — so only `Auto` and `Off` exist here.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub enum FecPolicy {
        /// Apply it exactly when the acoustic class needs it (closed-back/IEM).
        #[default]
        Auto,
        /// Never apply it.
        Off,
    }

    impl FecPolicy {
        /// Every policy, in display order.
        pub const ALL: [Self; 2] = [Self::Auto, Self::Off];

        /// Stable label for the GUI selector.
        #[must_use]
        pub fn label(self) -> &'static str {
            match self {
                Self::Auto => "Auto",
                Self::Off => "Off",
            }
        }

        /// Parse the selector vocabulary.
        #[must_use]
        pub fn parse(text: &str) -> Option<Self> {
            match text.trim().to_ascii_lowercase().as_str() {
                "auto" => Some(Self::Auto),
                "off" => Some(Self::Off),
                _ => None,
            }
        }

        /// Whether the prior is applied for `class`.
        #[must_use]
        pub fn applies(self, class: AcousticClass) -> bool {
            match self {
                Self::Auto => class.needs_fec_prior(),
                Self::Off => false,
            }
        }
    }

    /// Acoustic-impedance loading uncertainty `σ_fec(f)` in dB for an acoustic
    /// class: ported verbatim from
    /// `HyprEQ/src/global_fit.rs::fec_uncertainty_sigma_db` (commit
    /// `4bc0ceae`, v1.0.1). Zero for [`AcousticClass::OpenBack`] and
    /// [`AcousticClass::Unknown`]; a raised-cosine log2-frequency envelope
    /// 2–16 kHz peaking at 7 kHz at 1.5 dB for a sealed cup, and 1.5–16 kHz
    /// peaking at 7 kHz at 2.5 dB for an IEM (Møller et al. 1995).
    ///
    /// Sabotage: `ABRAS_SABOTAGE_HPTF_FEC_OFF=1` returns zero for every class so
    /// the checked-in FEC fixture can be shown red without editing the source.
    #[must_use]
    pub fn fec_uncertainty_sigma_db(f_hz: f64, class: AcousticClass) -> f64 {
        if fec_off_sabotage() || !f_hz.is_finite() || f_hz <= 0.0 {
            return 0.0;
        }
        match class {
            AcousticClass::OpenBack | AcousticClass::Unknown => 0.0,
            AcousticClass::ClosedBack => raised_cosine_peak(
                f_hz,
                CLOSED_BACK_LO_HZ,
                CLOSED_BACK_PEAK_HZ,
                CLOSED_BACK_HI_HZ,
                CLOSED_BACK_PEAK_DB,
            ),
            AcousticClass::InEar => raised_cosine_peak(f_hz, 1_500.0, 7_000.0, 16_000.0, 2.5),
        }
    }

    /// `σ_fec(f)` after the Auto/Off gate.
    #[must_use]
    pub fn fec_sigma_for_policy(f_hz: f64, class: AcousticClass, policy: FecPolicy) -> f64 {
        if policy.applies(class) {
            fec_uncertainty_sigma_db(f_hz, class)
        } else {
            0.0
        }
    }

    #[cfg(test)]
    fn fec_off_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| match std::env::var("ABRAS_SABOTAGE_HPTF_FEC_OFF") {
            Ok(v) => v == "1" || v == "true",
            Err(_) => false,
        })
    }

    #[cfg(not(test))]
    #[inline]
    fn fec_off_sabotage() -> bool {
        false
    }

    /// `ABRAS_SABOTAGE_HPTF_IEM_PARAMS=1`: skip the public-field validation of
    /// [`Iem711Params`] inside the response evaluator, restoring the pre-fix
    /// behavior that silently returned -600 dB for a zero Q or a zero centre.
    /// Test-only, explicit `1`/`true`, cached once per process.
    #[cfg(test)]
    fn iem_params_unchecked_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_HPTF_IEM_PARAMS").as_deref(),
                Ok("1") | Ok("true")
            )
        })
    }

    /// Production twin: the diagnostic switch is compiled out of shipped builds.
    #[cfg(not(test))]
    #[inline]
    fn iem_params_unchecked_sabotage() -> bool {
        false
    }

    /// One of the three transducer-coupling priors.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub enum FecPrior {
        /// Free-air equivalent coupling; the reference condition.
        OpenBack,
        /// Sealed cup: +1.50 dB at 7 kHz (Møller et al. 1995).
        ClosedBack,
        /// In-ear monitor on a 711-style coupler: parametric anti-resonance notch.
        Iem711(Iem711Params),
    }

    impl FecPrior {
        /// The prior's magnitude response in dB at `f_hz`, relative to free air.
        ///
        /// The IEM notch is a peaking biquad (RBJ Audio EQ Cookbook, W3C 2021)
        /// evaluated at `sample_rate`; the closed-back prior is a C¹
        /// raised-cosine peak so it adds no ripple outside 2–16 kHz.
        pub fn response_db(&self, f_hz: f64, sample_rate: f64) -> Result<f64, HptfError> {
            if !f_hz.is_finite() || f_hz < 0.0 {
                return Err(HptfError::InvalidFrequency(f_hz));
            }
            match self {
                Self::OpenBack => Ok(0.0),
                Self::ClosedBack => Ok(raised_cosine_peak(
                    f_hz,
                    CLOSED_BACK_LO_HZ,
                    CLOSED_BACK_PEAK_HZ,
                    CLOSED_BACK_HI_HZ,
                    CLOSED_BACK_PEAK_DB,
                )),
                Self::Iem711(params) => peaking_notch_db(f_hz, *params, sample_rate),
            }
        }

        /// The [`AcousticClass`] this prior models.
        #[must_use]
        pub fn acoustic_class(self) -> AcousticClass {
            match self {
                Self::OpenBack => AcousticClass::OpenBack,
                Self::ClosedBack => AcousticClass::ClosedBack,
                Self::Iem711(_) => AcousticClass::InEar,
            }
        }

        /// Acoustic-impedance loading uncertainty `σ_fec(f)` in dB, the third term
        /// of the global fit's weight model. Delegates to the class-based
        /// [`fec_uncertainty_sigma_db`], the HyprEQ surface.
        pub fn uncertainty_sigma_db(&self, f_hz: f64) -> f64 {
            fec_uncertainty_sigma_db(f_hz, self.acoustic_class())
        }
    }

    /// C¹ raised-cosine peak in log2-frequency: 0 at `lo` and `hi`, `peak_db` at
    /// `peak`, with zero derivative at all three points. This is HyprEQ's
    /// conservative engineering envelope for the FEC prior (see
    /// `fec_uncertainty_sigma_db` doc there); it is not a table from the paper.
    fn raised_cosine_peak(f_hz: f64, lo: f64, peak: f64, hi: f64, peak_db: f64) -> f64 {
        if !f_hz.is_finite() || f_hz <= lo || f_hz >= hi {
            return 0.0;
        }
        let lf = f_hz.log2();
        let t = if f_hz <= peak {
            (lf - lo.log2()) / (peak.log2() - lo.log2())
        } else {
            (hi.log2() - lf) / (hi.log2() - peak.log2())
        };
        let w = 0.5 * (1.0 - (std::f64::consts::PI * t).cos());
        peak_db * w
    }

    /// Magnitude response of an RBJ peaking EQ used as the IEM anti-resonance
    /// notch. `gain_db` is the response at `notch_hz` (RBJ: `A = 10^(gain/40)`,
    /// `|H(w0)| = A²`).
    fn peaking_notch_db(
        f_hz: f64,
        params: Iem711Params,
        sample_rate: f64,
    ) -> Result<f64, HptfError> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return Err(HptfError::InvalidSampleRate(sample_rate));
        }
        // `Iem711Params` has public fields, so `Iem711Params::validated` is not
        // the only way to build one. Validate at evaluation (the same contract
        // `EqFilter::biquad` enforces for its public fields): a zero Q makes
        // `alpha` infinite and the response a silent floor of -600 dB, and a
        // zero/negative/Nan centre has no defined notch at all.
        if !iem_params_unchecked_sabotage() {
            if !params.notch_hz.is_finite() || params.notch_hz <= 0.0 {
                return Err(HptfError::InvalidFrequency(params.notch_hz));
            }
            if !params.depth_db.is_finite() {
                return Err(HptfError::NonFinite("IEM711 notch depth"));
            }
            if !params.q.is_finite() || params.q <= 0.0 {
                return Err(HptfError::InvalidConfig(
                    "IEM711 notch Q must be finite and > 0",
                ));
            }
        }
        if f_hz >= sample_rate / 2.0 {
            return Err(HptfError::FrequencyAboveNyquist {
                freq_hz: f_hz,
                sample_rate,
            });
        }
        if params.notch_hz >= sample_rate / 2.0 {
            return Err(HptfError::FrequencyAboveNyquist {
                freq_hz: params.notch_hz,
                sample_rate,
            });
        }
        let a = 10.0_f64.powf(params.depth_db / 40.0);
        let w0 = 2.0 * std::f64::consts::PI * params.notch_hz / sample_rate;
        let alpha = w0.sin() / (2.0 * params.q);
        let (b0, b1, b2) = (1.0 + alpha * a, -2.0 * w0.cos(), 1.0 - alpha * a);
        let (a0, a1, a2) = (1.0 + alpha / a, -2.0 * w0.cos(), 1.0 - alpha / a);
        let w = 2.0 * std::f64::consts::PI * f_hz / sample_rate;
        // H(e^{jw}) = (b0 + b1 e^{-jw} + b2 e^{-2jw}) / (a0 + a1 e^{-jw} + a2 e^{-2jw})
        let (cw, sw) = (w.cos(), w.sin());
        let num_re = b0 + b1 * cw + b2 * (2.0 * w).cos();
        let num_im = -(b1 * sw + b2 * (2.0 * w).sin());
        let den_re = a0 + a1 * cw + a2 * (2.0 * w).cos();
        let den_im = -(a1 * sw + a2 * (2.0 * w).sin());
        let mag =
            (num_re * num_re + num_im * num_im).sqrt() / (den_re * den_re + den_im * den_im).sqrt();
        Ok(20.0 * mag.max(1e-300).log10())
    }
}

/// The processing choices a bake must honour, resolved from the user's
/// selectors. The Regime-2 bake takes the equivalent
/// [`Regime2Config`](crate::sofa::Regime2Config) fields directly: its
/// `regularize` mode resolves [`global_fit::Policy`] against the bake's own
/// measured curve, and `fec_uncertainty` gates the same class-shaped
/// `σ_fec(f)` that [`Self::fec_sigma_db`] returns. A path that hardcoded
/// [`global_fit::Policy::auto`] or applied the FEC uncertainty
/// unconditionally would make these selectors decorative.
///
/// `fec` here gates only the *uncertainty* term `σ_fec(f)`. The coupling
/// prior `fec::FecPrior` (which adds +1.5 dB at 7 kHz to a sealed-cup target)
/// remains a separate input: the policy can turn the uncertainty off without
/// changing the target curve, exactly as HyprEQ's `--fec` handling does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProcessingChoices {
    /// How the regularized-inversion knee is chosen.
    pub regularize: global_fit::RegularizeMode,
    /// Whether the FEC uncertainty term is applied for the selected class.
    pub fec: fec::FecPolicy,
    /// The headphone's acoustic class (Auto's gate and the σ_fec shape).
    pub acoustic_class: fec::AcousticClass,
}

impl Default for ProcessingChoices {
    fn default() -> Self {
        Self {
            regularize: global_fit::RegularizeMode::Auto,
            fec: fec::FecPolicy::Auto,
            acoustic_class: fec::AcousticClass::Unknown,
        }
    }
}

impl ProcessingChoices {
    /// The regularization policy this choice resolves to for a measured
    /// diffuse-field curve (replaces a hardcoded `Policy::auto`).
    #[must_use]
    pub fn regularize_policy(&self, raw_f: &[f64], raw_g: &[f64]) -> global_fit::Policy {
        self.regularize.policy(raw_f, raw_g)
    }

    /// `σ_fec(f)` in dB after the Auto/Off gate (replaces an unconditional
    /// `FecPrior::uncertainty_sigma_db` in the bake's weight model).
    #[must_use]
    pub fn fec_sigma_db(&self, f_hz: f64) -> f64 {
        fec::fec_sigma_for_policy(f_hz, self.acoustic_class, self.fec)
    }
}

/// Measurement-ensemble import and robust cross-placement statistics.
///
/// The existing [`autoeq`] parser reads *parametric filter profiles*
/// (`Preamp:`/`Filter N: ...`); it cannot read a measured frequency response.
/// Public AutoEQ and Fiik exports ship measurements as CSV: a frequency column
/// plus one dB column per placement / unit / subject. This module imports that
/// shape and collapses the ensemble with the robust statistics the global fit's
/// `σ_r(f)` term needs (port of `HyprEQ/src/robust_fit.rs::analyze_ensemble`):
///
/// * dB-domain mean and median;
/// * linear power-domain RMS average, `10·log10(mean 10^(L/10))` (Schärer &
///   Lindau, AES 126th Paper 7721, 2009; Lindau & Brinkmann, *JAES* 60(1/2),
///   54–62, 2012), which suppresses placement-dependent narrow notches;
/// * `σ_r = 1.4826 · MAD`, the outlier-resistant Gaussian-consistent scale;
/// * the outlier-resistant upper-variance envelope
///   `median + α · 1.4826 · MAD` (Masiero & Fels, AES 130th Paper 8388, 2011,
///   define `mean + k · std`; the median/MAD substitution is HyprEQ's robust
///   adaptation), which turns a shifting notch into a harmless micro-dip.
pub mod ensemble {
    use super::HptfError;
    use crate::pchip::Pchip;

    /// Default upper-variance weight `α` = 1.0, the value HyprEQ's CLI
    /// resolves for `--ensemble-mode upper-variance` when `--ensemble-alpha`
    /// is unset or 0 (`HyprEQ/src/main.rs:3081-3085`). HyprEQ's own fixture
    /// test passes 1.5 explicitly; the abras default follows the CLI, not that
    /// test. Masiero & Fels use `k = 2` on mean/std.
    pub const UPPER_VARIANCE_DEFAULT_ALPHA: f64 = 1.0;

    /// A parsed multi-measurement frequency-response export.
    #[derive(Debug, Clone, PartialEq)]
    pub struct MeasurementEnsemble {
        /// Ascending frequency axis in Hz.
        pub freq_hz: Vec<f64>,
        /// One dB curve per measurement column, all aligned to `freq_hz`.
        pub curves_db: Vec<Vec<f64>>,
    }

    impl MeasurementEnsemble {
        /// Number of measurement curves.
        pub fn count(&self) -> usize {
            self.curves_db.len()
        }

        /// The `index`-th curve as `(frequency, level)` points.
        pub fn curve_points(&self, index: usize) -> Option<Vec<(f64, f64)>> {
            let curve = self.curves_db.get(index)?;
            Some(
                self.freq_hz
                    .iter()
                    .copied()
                    .zip(curve.iter().copied())
                    .collect(),
            )
        }
    }

    /// The physical channel a measurement file belongs to.
    ///
    /// Squiglink's database files name the channel in the file name — `B27 L.txt`
    /// / `B27 R.txt`, and the headphone reseatings `- R1.txt` … `- R5.txt` —
    /// which is how a multi-file import is grouped. A file whose name carries no
    /// channel token is [`Self::Unspecified`]; several such files (e.g. one CSV
    /// column per placement) still form one ensemble.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub enum EnsembleChannel {
        /// Left ear.
        Left,
        /// Right ear.
        Right,
        /// No channel token in the file name.
        #[default]
        Unspecified,
    }

    impl EnsembleChannel {
        /// Every channel, in report order.
        pub const ALL: [Self; 3] = [Self::Left, Self::Right, Self::Unspecified];

        /// Display label.
        #[must_use]
        pub fn label(self) -> &'static str {
            match self {
                Self::Left => "Left",
                Self::Right => "Right",
                Self::Unspecified => "Unspecified",
            }
        }

        /// Classify a file name or catalogue label by its last alphanumeric
        /// token.
        ///
        /// Recognised suffixes (case-insensitive): `L`/`Left`, `R`/`Right` and
        /// their reseating forms `L1…`/`R1…` — the shapes Squiglink's data trees
        /// use (`B27 L.txt`, `- R1.txt`). Catalogue rows carry a
        /// `"model · source · rig · L"` label whose host contains dots, so a
        /// leading ` · `-separated ear token is checked before the file
        /// extension is stripped. Only the final token counts, so a model name
        /// that merely contains an `r` or an `l` is not misclassified.
        #[must_use]
        pub fn from_name(name: &str) -> Self {
            if let Some((_, tail)) = name.rsplit_once(" · ") {
                let channel = Self::from_token(tail);
                if channel != Self::Unspecified {
                    return channel;
                }
            }
            let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
            let stem = file.rsplit_once('.').map_or(file, |(stem, _)| stem);
            Self::from_token(stem)
        }

        /// Classify the final token of `text` as an ear/sample suffix.
        fn from_token(text: &str) -> Self {
            let Some(token) = text
                .split(|c: char| !c.is_alphanumeric())
                .rfind(|token| !token.is_empty())
            else {
                return Self::Unspecified;
            };
            let token = token.to_ascii_lowercase();
            let is = |word: &str| {
                token == word
                    || (token.len() > word.len()
                        && token.starts_with(word)
                        && token[word.len()..].chars().all(|c| c.is_ascii_digit()))
            };
            if is("left") || is("l") {
                Self::Left
            } else if is("right") || is("r") {
                Self::Right
            } else {
                Self::Unspecified
            }
        }
    }

    /// Identity of the rig a measurement file was captured on.
    ///
    /// Ear and reseating are per-file properties — several seatings of both ears
    /// on one rig are exactly what an ensemble is — so the gate compares
    /// `fixture` and `setup` only. An empty `fixture` and `setup` mean the
    /// caller declared no rig (a plain local file): two unstated files may
    /// combine, but a stated rig and an unstated one may not, because sameness
    /// cannot be verified.
    #[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
    pub struct MeasurementRig {
        /// The fixture or measurement database the file came from.
        pub fixture: String,
        /// The setup/publisher that operated the fixture.
        pub setup: String,
        /// Which ear this file measures.
        pub ear: EnsembleChannel,
        /// Which reseating of that ear, when the name carries one.
        pub reseat: Option<u32>,
    }

    impl MeasurementRig {
        /// Build a rig identity from its four parts.
        #[must_use]
        pub fn new(
            fixture: impl Into<String>,
            setup: impl Into<String>,
            ear: EnsembleChannel,
            reseat: Option<u32>,
        ) -> Self {
            Self {
                fixture: fixture.into(),
                setup: setup.into(),
                ear,
                reseat,
            }
        }

        /// Whether both sides name the same fixture and setup. Ear and reseating
        /// are deliberately not compared.
        #[must_use]
        pub fn same_rig(&self, other: &Self) -> bool {
            self.fixture.trim() == other.fixture.trim() && self.setup.trim() == other.setup.trim()
        }

        /// Whether neither a fixture nor a setup is declared.
        #[must_use]
        pub fn is_unstated(&self) -> bool {
            self.fixture.trim().is_empty() && self.setup.trim().is_empty()
        }

        /// A display label naming both halves.
        #[must_use]
        pub fn label(&self) -> String {
            format!("{} @ {}", self.fixture.trim(), self.setup.trim())
        }
    }

    /// A typed refusal to add a file measured on a different rig.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct RigMismatch {
        /// Source already in the ensemble.
        pub existing_source: String,
        /// The rig it was measured on.
        pub existing_rig: MeasurementRig,
        /// Source being added.
        pub incoming_source: String,
        /// The rig it was measured on.
        pub incoming_rig: MeasurementRig,
    }

    impl std::fmt::Display for RigMismatch {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                f,
                "refusing `{}`: it was measured on `{}` but the ensemble already holds `{}` \
                 from `{}` — measurements from different rigs cannot be mixed",
                self.incoming_source,
                self.incoming_rig.label(),
                self.existing_source,
                self.existing_rig.label(),
            )
        }
    }

    impl std::error::Error for RigMismatch {}

    /// One parsed measurement file inside a [`MultiEnsemble`].
    #[derive(Debug, Clone, PartialEq)]
    pub struct EnsembleMember {
        /// File path or caller label the curves came from.
        pub source: String,
        /// Channel every curve in this file belongs to.
        pub channel: EnsembleChannel,
        /// The rig the file was measured on; unstated when the caller has no
        /// catalogue metadata.
        pub rig: MeasurementRig,
        /// The parsed curves (one per CSV column, or the single Squiglink curve).
        pub ensemble: MeasurementEnsemble,
    }

    /// N measurement files imported as one ensemble.
    ///
    /// Each file keeps its own frequency axis; [`Self::analyze`] resamples every
    /// curve onto the common grid exactly as [`analyze_ensemble_with`] does, so
    /// files exported on different grids combine directly. A file imported twice
    /// under the same `source` replaces its earlier member instead of doubling
    /// its weight.
    #[derive(Debug, Clone, Default, PartialEq)]
    pub struct MultiEnsemble {
        /// Files in import order.
        pub members: Vec<EnsembleMember>,
        /// The rig every member shares; `None` until the first file lands.
        pub rig: Option<MeasurementRig>,
    }

    impl MultiEnsemble {
        /// An empty ensemble.
        #[must_use]
        pub fn new() -> Self {
            Self::default()
        }

        /// Whether no file has been imported.
        #[must_use]
        pub fn is_empty(&self) -> bool {
            self.members.is_empty()
        }

        /// Number of imported files.
        #[must_use]
        pub fn file_count(&self) -> usize {
            self.members.len()
        }

        /// Total curves across every file.
        #[must_use]
        pub fn count(&self) -> usize {
            self.members
                .iter()
                .map(|member| member.ensemble.count())
                .sum()
        }

        /// Longest frequency axis among the files (the summary's row count).
        #[must_use]
        pub fn rows(&self) -> usize {
            self.members
                .iter()
                .map(|member| member.ensemble.freq_hz.len())
                .max()
                .unwrap_or(0)
        }

        /// Drop every file and the declared rig.
        pub fn clear(&mut self) {
            self.members.clear();
            self.rig = None;
        }

        /// Append one file, replacing a member with the same `source`.
        ///
        /// Sabotage: `ABRAS_SABOTAGE_MULTI_ENSEMBLE=1` restores the old
        /// replace-on-import behaviour, so the accumulation regression test can
        /// be shown red without editing the source. It is read once per process
        /// (the gate exports it before `cargo test`); any value other than
        /// `1`/`true` leaves accumulation on.
        pub fn push_file(
            &mut self,
            source: &str,
            channel: EnsembleChannel,
            ensemble: MeasurementEnsemble,
        ) {
            let _ = self.push_file_with_rig(source, channel, MeasurementRig::default(), ensemble);
        }

        /// Append one file under a declared [`MeasurementRig`], refusing a file
        /// measured on a different rig.
        ///
        /// The first file fixes the ensemble's rig; every later file must name
        /// the same `fixture` and `setup` (ear and reseating may differ freely).
        /// A stated rig and an unstated one are a mismatch as well — sameness
        /// cannot be verified — while two unstated files may combine, so a
        /// plain local import keeps working. A refusal leaves the ensemble
        /// untouched and names both sides in the typed [`RigMismatch`].
        ///
        /// Sabotage: `ABRAS_SABOTAGE_ENSEMBLE_RIG=1` bypasses the rig gate so
        /// the mixed-rig refusal test can be shown red. Read once per process.
        pub fn push_file_with_rig(
            &mut self,
            source: &str,
            channel: EnsembleChannel,
            rig: MeasurementRig,
            ensemble: MeasurementEnsemble,
        ) -> Result<(), Box<RigMismatch>> {
            if let Some(existing) = &self.rig
                && !sabotage_ensemble_rig()
                && !existing.same_rig(&rig)
            {
                let existing_source = self
                    .members
                    .first()
                    .map(|member| member.source.clone())
                    .unwrap_or_default();
                return Err(Box::new(RigMismatch {
                    existing_source,
                    existing_rig: existing.clone(),
                    incoming_source: source.to_string(),
                    incoming_rig: rig,
                }));
            }
            if sabotage_multi_ensemble() {
                self.members.clear();
                self.rig = None;
            }
            if self.rig.is_none() {
                self.rig = Some(rig.clone());
            }
            let member = EnsembleMember {
                source: source.to_string(),
                channel,
                rig,
                ensemble,
            };
            if let Some(existing) = self
                .members
                .iter_mut()
                .find(|existing| existing.source == member.source)
            {
                *existing = member;
            } else {
                self.members.push(member);
            }
            Ok(())
        }

        /// Every curve with its channel, in import order.
        #[must_use]
        pub fn curves(&self) -> Vec<(EnsembleChannel, Vec<(f64, f64)>)> {
            let mut curves = Vec::with_capacity(self.count());
            for member in &self.members {
                for index in 0..member.ensemble.count() {
                    if let Some(points) = member.ensemble.curve_points(index) {
                        curves.push((member.channel, points));
                    }
                }
            }
            curves
        }

        /// Resample every curve onto `f_grid` and compute the statistics once
        /// over all files and once per channel. The per-channel `sigma_r_db` is
        /// the spread across that channel's own files/reseatings, not the
        /// combined spread.
        #[must_use]
        pub fn analyze(
            &self,
            f_grid: &[f64],
            smooth_oct: Option<f64>,
            mode: EnsembleMode,
        ) -> Option<MultiEnsembleStats> {
            let tagged = self.curves();
            if tagged.is_empty() {
                return None;
            }
            let all: Vec<Vec<(f64, f64)>> = tagged.iter().map(|(_, curve)| curve.clone()).collect();
            let overall = analyze_ensemble_with(&all, f_grid, smooth_oct, mode)?;
            let mut per_channel = Vec::new();
            for channel in EnsembleChannel::ALL {
                let curves: Vec<Vec<(f64, f64)>> = tagged
                    .iter()
                    .filter(|(tag, _)| *tag == channel)
                    .map(|(_, curve)| curve.clone())
                    .collect();
                if curves.is_empty() {
                    continue;
                }
                let files = self
                    .members
                    .iter()
                    .filter(|member| member.channel == channel)
                    .count();
                if let Some(stats) = analyze_ensemble_with(&curves, f_grid, smooth_oct, mode) {
                    per_channel.push(EnsembleChannelStats {
                        channel,
                        files,
                        curves: stats.count,
                        stats,
                    });
                }
            }
            Some(MultiEnsembleStats {
                overall,
                per_channel,
            })
        }
    }

    /// Statistics for one channel group of a [`MultiEnsemble`].
    #[derive(Debug, Clone, PartialEq)]
    pub struct EnsembleChannelStats {
        /// The group this entry describes.
        pub channel: EnsembleChannel,
        /// Files contributing to the group.
        pub files: usize,
        /// Curves that survived resampling (a file can hold several).
        pub curves: usize,
        /// The channel's own statistics; `sigma_r_db` is its per-channel spread.
        pub stats: EnsembleStats,
    }

    /// Overall and per-channel statistics of a [`MultiEnsemble`].
    #[derive(Debug, Clone, PartialEq)]
    pub struct MultiEnsembleStats {
        /// All curves together — the collapsed curve the panel draws.
        pub overall: EnsembleStats,
        /// One entry per channel that carries at least one analyzable curve.
        pub per_channel: Vec<EnsembleChannelStats>,
    }

    /// How an ensemble is collapsed to one design curve. Ported from
    /// `HyprEQ/src/robust_fit.rs::EnsembleMode` (commit `4bc0ceae`, v1.0.1).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub enum EnsembleMode {
        /// Pointwise dB-domain arithmetic mean (baseline reference only).
        Average,
        /// Pointwise median (survives one bad clamp/seal outlier).
        Median,
        /// Linear power-domain RMS average: `10·log10(mean 10^(L/10))`.
        Rms,
        /// Outlier-resistant upper-variance envelope:
        /// `median + alpha · (1.4826 · MAD)`.
        UpperVariance {
            /// Envelope width in robust standard deviations.
            alpha: f64,
        },
    }

    impl EnsembleMode {
        /// Canonical CLI/selector vocabulary, in HyprEQ's order.
        pub const CHOICES: [&'static str; 4] = ["median", "rms", "upper-variance", "average"];

        /// Parse a mode word together with `alpha` (used only by
        /// `upper-variance`). Vocabulary matches HyprEQ's `EnsembleMode::parse`.
        #[must_use]
        pub fn parse(text: &str, alpha: f64) -> Option<Self> {
            match text.trim().to_ascii_lowercase().as_str() {
                "median" => Some(Self::Median),
                "rms" => Some(Self::Rms),
                "upper-variance" => Some(Self::UpperVariance { alpha }),
                "average" => Some(Self::Average),
                _ => None,
            }
        }

        /// Canonical label for reports.
        #[must_use]
        pub fn as_str(self) -> &'static str {
            match self {
                Self::Average => "average",
                Self::Median => "median",
                Self::Rms => "rms",
                Self::UpperVariance { .. } => "upper-variance",
            }
        }

        /// Whether two modes are the same collapse order, ignoring `alpha`
        /// (the GUI selector's selected state must not vanish when the weight
        /// is edited).
        #[must_use]
        pub fn same_kind(self, other: Self) -> bool {
            matches!(
                (self, other),
                (Self::Average, Self::Average)
                    | (Self::Median, Self::Median)
                    | (Self::Rms, Self::Rms)
                    | (Self::UpperVariance { .. }, Self::UpperVariance { .. })
            )
        }
    }

    /// Cross-placement statistics on a common grid.
    #[derive(Debug, Clone, PartialEq)]
    pub struct EnsembleStats {
        pub f_hz: Vec<f64>,
        pub mean_db: Vec<f64>,
        pub rms_db: Vec<f64>,
        pub median_db: Vec<f64>,
        /// `1.4826 · MAD` across placements, the global fit's `σ_r(f)`.
        pub sigma_r_db: Vec<f64>,
        /// The collapsed curve for the chosen [`EnsembleMode`].
        pub safe_db: Vec<f64>,
        pub count: usize,
    }

    impl EnsembleStats {
        /// The measured `(f, σ_r(f))` knots a bake takes as its `σ_r` input
        /// (e.g. `sofa::Regime2Config::sigma_r_db`). Bins with a non-finite
        /// spread are dropped; the caller decides what a short list means.
        #[must_use]
        pub fn sigma_r_knots(&self) -> Vec<(f64, f64)> {
            self.f_hz
                .iter()
                .copied()
                .zip(self.sigma_r_db.iter().copied())
                .filter(|(f, sigma)| f.is_finite() && *f > 0.0 && sigma.is_finite())
                .collect()
        }
    }

    /// Parse a multi-measurement frequency-response CSV.
    ///
    /// This is the layout of AutoEq's `measurements/**/frequency,raw` exports and
    /// of the Oratory1990 numeric measurements AutoEq redistributes; Oratory1990's
    /// own presets are published as PDFs and are not accepted here. Squiglink's
    /// headerless tab export has its own parser, [`parse_squiglink_tsv`].
    ///
    /// The first non-empty line is a header. The frequency column is the one
    /// whose name contains `freq` or `hz` (case-insensitive), else column 0.
    /// Every other numeric column is one measurement curve in dB. Quoted
    /// headers (`"frequency","raw","smoothed","error"`), comma or semicolon
    /// separators, `#` comments and blank lines are accepted. Rows are sorted by
    /// frequency and repeated frequencies keep the last row; at least two rows
    /// and one measurement column are required, and every value must be finite.
    pub fn parse_measurement_ensemble_csv(text: &str) -> Result<MeasurementEnsemble, HptfError> {
        let mut lines = text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'));
        let header = lines
            .next()
            .ok_or(HptfError::EmptySignal("measurement CSV header"))?;
        let separator = if header.contains(';') { ';' } else { ',' };
        let names: Vec<String> = header
            .split(separator)
            .map(|cell| {
                cell.trim()
                    .trim_matches('"')
                    .trim_matches('\'')
                    .trim()
                    .to_ascii_lowercase()
            })
            .collect();
        if names.len() < 2 {
            return Err(HptfError::InvalidConfig(
                "measurement CSV needs a frequency column and at least one level column",
            ));
        }
        let freq_col = names
            .iter()
            .position(|name| name.contains("freq") || name.contains("hz"))
            .unwrap_or(0);
        let curve_cols: Vec<usize> = (0..names.len()).filter(|&i| i != freq_col).collect();
        if curve_cols.is_empty() {
            return Err(HptfError::InvalidConfig(
                "measurement CSV needs at least one level column",
            ));
        }

        let n_cols = names.len();
        let mut rows: Vec<(f64, Vec<f64>)> = Vec::new();
        for line in lines {
            let cells: Vec<&str> = line.split(separator).map(str::trim).collect();
            if cells.len() != n_cols {
                return Err(HptfError::InvalidConfig(
                    "measurement CSV row does not match the header column count",
                ));
            }
            let parse = |cell: &str| -> Result<f64, HptfError> {
                let value: f64 = cell.parse().map_err(|_| {
                    HptfError::InvalidConfig("measurement CSV has a non-numeric cell")
                })?;
                if !value.is_finite() {
                    return Err(HptfError::NonFinite("measurement CSV cell"));
                }
                Ok(value)
            };
            let f_hz = parse(cells[freq_col])?;
            if f_hz <= 0.0 {
                return Err(HptfError::InvalidFrequency(f_hz));
            }
            let levels = curve_cols
                .iter()
                .map(|&col| parse(cells[col]))
                .collect::<Result<Vec<_>, _>>()?;
            rows.push((f_hz, levels));
        }
        if rows.len() < 2 {
            return Err(HptfError::InvalidConfig(
                "measurement CSV needs at least two data rows",
            ));
        }
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        rows.dedup_by(|a, b| {
            if a.0 == b.0 {
                b.1.clone_from(&a.1);
                true
            } else {
                false
            }
        });
        // `dedup_by` keeps the *first* of equal keys and lets the closure drop
        // the later one; the assignment above makes the survivor carry the last
        // row's levels, which is the documented last-write-wins rule.
        let mut freq_hz = Vec::with_capacity(rows.len());
        let mut curves_db = vec![Vec::with_capacity(rows.len()); curve_cols.len()];
        for (f_hz, levels) in rows {
            freq_hz.push(f_hz);
            for (curve, level) in curves_db.iter_mut().zip(levels) {
                curve.push(level);
            }
        }
        Ok(MeasurementEnsemble { freq_hz, curves_db })
    }

    /// Parse one file of Squiglink measurement text.
    ///
    /// The acceptance rule follows the official frontend's own `tsvParse`
    /// (`squiglink/lab`, `config.js:84-89`, verified 2026-12-03): every line is
    /// split on runs of whitespace or commas, the first two fields are taken as
    /// `(frequency, level)`, and lines whose first token is not numeric — REW
    /// and AudioTool headers (`Frequency<TAB>dB<TAB>Unweighted`), `*` comments
    /// and the `saved`/`peak` footers of a real database export — are skipped.
    /// That accepts both the headerless `frequency<TAB>magnitude` "Export
    /// graph" text and the real database files under `squiglink/lab`'s `data/`
    /// tree (e.g. `B27 L.txt`, 480 measured rows, 19.5 Hz–20 kHz). Unlike the
    /// JavaScript, a line that starts with a frequency but carries no numeric
    /// level is a typed error rather than a silently dropped row, and values
    /// must parse in full (`20Hz` is refused, not read as `20`). `#` comments,
    /// blank lines and duplicate frequencies (last row wins) are handled as
    /// before; at least two data rows are required and every value must be
    /// finite with a positive frequency.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_HPTF_SQUIGLINK_DELIMITER=1` restores the
    /// legacy strict shape (exactly two tab-separated columns per line), which
    /// rejects the real header/footer text and turns the fixture tests red. It
    /// is read at call time; any other value leaves the real rule in place.
    pub fn parse_squiglink_tsv(text: &str) -> Result<MeasurementEnsemble, HptfError> {
        #[cfg(test)]
        let sabotage_delimiter = matches!(
            std::env::var("ABRAS_SABOTAGE_HPTF_SQUIGLINK_DELIMITER").as_deref(),
            Ok("1") | Ok("true")
        );
        #[cfg(not(test))]
        let sabotage_delimiter = false;
        let parse_cell = |cell: &str| -> Result<f64, HptfError> {
            let value: f64 = cell
                .parse()
                .map_err(|_| HptfError::InvalidConfig("Squiglink text has a non-numeric cell"))?;
            if !value.is_finite() {
                return Err(HptfError::NonFinite("Squiglink text cell"));
            }
            Ok(value)
        };
        let mut rows: Vec<(f64, f64)> = Vec::new();
        for line in text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#') && !line.starts_with('*'))
        {
            if sabotage_delimiter {
                let cells: Vec<&str> = line.split('\t').map(str::trim).collect();
                if cells.len() != 2 {
                    return Err(HptfError::InvalidConfig(
                        "Squiglink text needs exactly two tab-separated columns per line",
                    ));
                }
                let f_hz = parse_cell(cells[0])?;
                if f_hz <= 0.0 {
                    return Err(HptfError::InvalidFrequency(f_hz));
                }
                rows.push((f_hz, parse_cell(cells[1])?));
                continue;
            }
            let mut tokens = line
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter(|token| !token.is_empty());
            let first = tokens.next().unwrap_or("").trim();
            if first.is_empty() {
                continue;
            }
            let Ok(f_hz) = first.parse::<f64>() else {
                // A header or footer line, exactly as the frontend drops it.
                continue;
            };
            if !f_hz.is_finite() {
                return Err(HptfError::NonFinite("Squiglink text cell"));
            }
            if f_hz <= 0.0 {
                return Err(HptfError::InvalidFrequency(f_hz));
            }
            let level = parse_cell(tokens.next().unwrap_or("").trim())?;
            rows.push((f_hz, level));
        }
        if rows.len() < 2 {
            return Err(HptfError::InvalidConfig(
                "Squiglink text needs at least two data rows",
            ));
        }
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        rows.dedup_by(|a, b| {
            if a.0 == b.0 {
                b.1 = a.1;
                true
            } else {
                false
            }
        });
        let mut freq_hz = Vec::with_capacity(rows.len());
        let mut levels = Vec::with_capacity(rows.len());
        for (f_hz, level) in rows {
            freq_hz.push(f_hz);
            levels.push(level);
        }
        Ok(MeasurementEnsemble {
            freq_hz,
            curves_db: vec![levels],
        })
    }

    /// Resample each `(frequency, level)` curve onto `f_grid` with PCHIP and
    /// compute the ensemble statistics without extra smoothing.
    pub fn analyze_ensemble(
        curves: &[Vec<(f64, f64)>],
        f_grid: &[f64],
        mode: EnsembleMode,
    ) -> Option<EnsembleStats> {
        analyze_ensemble_with(curves, f_grid, None, mode)
    }

    /// [`analyze_ensemble`] with optional fractional-octave smoothing applied
    /// to every resampled curve before the statistics (HyprEQ's `smooth_oct`;
    /// its CLI uses `Some(1/6)`). A curve with a non-finite value after
    /// smoothing is dropped, exactly as in HyprEQ.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_HPTF_FORCE_MEDIAN=1` collapses every mode to
    /// the pointwise median behind the selector's back, so the RMS and
    /// upper-variance fixtures can be shown red without editing the source.
    pub fn analyze_ensemble_with(
        curves: &[Vec<(f64, f64)>],
        f_grid: &[f64],
        smooth_oct: Option<f64>,
        mode: EnsembleMode,
    ) -> Option<EnsembleStats> {
        if curves.is_empty() || f_grid.is_empty() {
            return None;
        }
        let mut resampled: Vec<Vec<f64>> = Vec::with_capacity(curves.len());
        for raw in curves {
            let mut pts: Vec<(f64, f64)> = raw
                .iter()
                .copied()
                .filter(|(f, g)| f.is_finite() && *f > 0.0 && g.is_finite())
                .collect();
            pts.sort_by(|a, b| a.0.total_cmp(&b.0));
            pts.dedup_by(|a, b| a.0 == b.0);
            if pts.len() < 2 {
                continue;
            }
            let (fs, gs): (Vec<f64>, Vec<f64>) = pts.into_iter().unzip();
            let vals = Pchip::new(&fs, &gs).eval_grid(f_grid);
            let smoothed = match smooth_oct {
                Some(oct) if oct.is_finite() && oct > 0.0 => {
                    super::global_fit::smooth_octave(f_grid, &vals, oct)
                }
                _ => vals,
            };
            if smoothed.iter().all(|v| v.is_finite()) {
                resampled.push(smoothed);
            }
        }
        let m = resampled.len();
        if m == 0 {
            return None;
        }
        let k = f_grid.len();
        let mut mean_db = vec![0.0; k];
        let mut rms_db = vec![0.0; k];
        let mut median_db = vec![0.0; k];
        let mut sigma_r_db = vec![0.0; k];
        let mut safe_db = vec![0.0; k];
        let mut col = vec![0.0; m];
        for bin in 0..k {
            let mut sum = 0.0;
            let mut max_v = f64::NEG_INFINITY;
            for (j, curve) in resampled.iter().enumerate() {
                let v = curve[bin];
                col[j] = v;
                sum += v;
                max_v = max_v.max(v);
            }
            let mu = sum / m as f64;
            // Log-sum-exp in linear power keeps arbitrary SPL offsets finite.
            let mut psum = 0.0;
            for &v in &col {
                psum += 10.0_f64.powf((v - max_v) / 10.0);
            }
            let rms = max_v + 10.0 * (psum / m as f64).log10();
            let mut sorted = col.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let med = median_of_sorted(&sorted);
            let devs: Vec<f64> = col.iter().map(|&v| (v - med).abs()).collect();
            let mut devs_sorted = devs;
            devs_sorted.sort_by(|a, b| a.total_cmp(b));
            let sig = 1.4826 * median_of_sorted(&devs_sorted);
            mean_db[bin] = mu;
            rms_db[bin] = rms;
            median_db[bin] = med;
            sigma_r_db[bin] = sig;
            safe_db[bin] = if force_median_sabotage() {
                med
            } else {
                match mode {
                    EnsembleMode::Average => mu,
                    EnsembleMode::Median => med,
                    EnsembleMode::Rms => rms,
                    EnsembleMode::UpperVariance { alpha } => {
                        let a = if alpha.is_finite() { alpha } else { 0.0 };
                        med + a * sig
                    }
                }
            };
        }
        Some(EnsembleStats {
            f_hz: f_grid.to_vec(),
            mean_db,
            rms_db,
            median_db,
            sigma_r_db,
            safe_db,
            count: m,
        })
    }

    #[cfg(test)]
    fn force_median_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| match std::env::var("ABRAS_SABOTAGE_HPTF_FORCE_MEDIAN") {
            Ok(v) => v == "1" || v == "true",
            Err(_) => false,
        })
    }

    #[cfg(not(test))]
    #[inline]
    fn force_median_sabotage() -> bool {
        false
    }

    /// `ABRAS_SABOTAGE_MULTI_ENSEMBLE`: make every file import replace the
    /// previous ensemble, the pre-H3 behaviour. Read once per process; the gate
    /// exports it before `cargo test`. Only an explicit `1`/`true` enables it.
    #[cfg(test)]
    fn sabotage_multi_ensemble() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_MULTI_ENSEMBLE").as_deref(),
                Ok("1") | Ok("true")
            )
        })
    }

    #[cfg(not(test))]
    #[inline]
    fn sabotage_multi_ensemble() -> bool {
        false
    }

    /// `ABRAS_SABOTAGE_ENSEMBLE_RIG`: bypass the rig gate so the mixed-rig
    /// refusal test goes red. Read once per process; only `1`/`true` enable it.
    #[cfg(test)]
    fn sabotage_ensemble_rig() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_ENSEMBLE_RIG").as_deref(),
                Ok("1") | Ok("true")
            )
        })
    }

    #[cfg(not(test))]
    #[inline]
    fn sabotage_ensemble_rig() -> bool {
        false
    }

    fn median_of_sorted(sorted: &[f64]) -> f64 {
        if sorted.is_empty() {
            return f64::NAN;
        }
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 1 {
            sorted[mid]
        } else {
            (sorted[mid - 1] + sorted[mid]) / 2.0
        }
    }
}

/// Global curvature-constrained box-QP fit, adaptive knee and minimum-phase FIR
/// synthesis (HyprEQ port, tasks 2).
///
/// Ported term-for-term from the local HyprEQ reference:
/// `HyprEQ/src/global_fit.rs` (QP, pentadiagonal LDL^T, ADMM, noise weights),
/// `HyprEQ/src/fit.rs` (adaptive half-octave knee policy) and
/// `HyprEQ/src/ir.rs` (Hilbert-cepstral minimum-phase synthesis). The objective:
///
/// `J(q) = Σ_k w_k (q_k − r_k)² + λ0 Σ_k (q_k − a_k)² + λ2 Σ_k (Δ²q_k)²`,
/// `Δ²q_k = q_{k+1} − 2q_k + q_{k−1}` in log2-frequency (octave) space, subject to
/// `q_min_k ≤ q_k ≤ q_max_k`, with
/// `w(f) = 1 / (σ_r²(f) + σ_rig²(f) + σ_fec²(f))` (times the ERB log density,
/// with a 0.30 dB variance floor). Solved in O(K) per iteration by a single
/// pentadiagonal LDL^T factorization plus over-relaxed ADMM (`α = 1.6`).
pub mod global_fit {
    use super::HptfError;
    use crate::fft::{Complex, FftPlan, half_kaiser_tail_apply, minimum_phase_spectrum};
    use crate::pchip::Pchip;

    /// Uniform log-frequency grid at `bins_per_octave` resolution (48 is the
    /// Harman PPR grid used by HyprEQ).
    #[must_use]
    pub fn uniform_log_grid(f_min_hz: f64, f_max_hz: f64, bins_per_octave: usize) -> Vec<f64> {
        if !f_min_hz.is_finite()
            || !f_max_hz.is_finite()
            || f_min_hz <= 0.0
            || f_max_hz <= f_min_hz
            || bins_per_octave == 0
        {
            return Vec::new();
        }
        let octaves = (f_max_hz / f_min_hz).log2();
        let steps = (octaves * (bins_per_octave as f64)).round() as usize;
        let mut grid = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let f = f_min_hz * 2f64.powf((i as f64) / (bins_per_octave as f64));
            if f <= f_max_hz * (1.0 + 1e-12) {
                grid.push(f.min(f_max_hz));
            }
        }
        grid
    }

    /// ERB log density `(f / ERB(f)) / (1000 / ERB(1000))`, relative to 1 kHz.
    /// Ported from `HyprEQ/src/psycho.rs::erb_log_density`; the ERB formula is
    /// Glasberg & Moore (1990), already in [`crate::fft::erb_hz`].
    #[must_use]
    pub fn erb_log_density(f_hz: f64) -> f64 {
        if !f_hz.is_finite() || f_hz <= 0.0 {
            return 1.0;
        }
        let erb = crate::fft::erb_hz(f_hz);
        let erb_1k = crate::fft::erb_hz(1_000.0);
        (f_hz / erb) / (1_000.0 / erb_1k)
    }

    /// Configuration for the global curvature-constrained box-QP optimizer.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct GlobalFitConfig {
        /// Unity-anchor penalty (keeps uncertain regions near `anchor_db`).
        pub lambda_0: f64,
        /// Second-difference curvature penalty in octave space.
        pub lambda_2: f64,
        /// Variance floor `(dB)` preventing infinite weights where `σ_total == 0`.
        pub sigma_floor_db: f64,
        /// Scale per-bin weights by ERB log density.
        pub use_erb_weights: bool,
        /// Over-relaxation factor in `(1.0, 1.8)` for ADMM.
        pub admm_alpha: f64,
        /// Maximum ADMM iterations when box constraints activate.
        pub max_iters: usize,
        /// Stopping tolerance on primal and dual residuals.
        pub tol: f64,
        /// Asymmetric peak-vs-notch penalty ratio `γ >= 1`. `1.0` is the
        /// symmetric quadratic loss (Bücklein 1981 asymmetry is HyprEQ's model).
        pub peak_penalty_ratio: f64,
    }

    impl Default for GlobalFitConfig {
        fn default() -> Self {
            Self {
                lambda_0: 0.02,
                lambda_2: 50.0,
                sigma_floor_db: 0.30,
                use_erb_weights: true,
                admm_alpha: 1.6,
                max_iters: 600,
                tol: 1e-8,
                peak_penalty_ratio: 1.0,
            }
        }
    }

    /// Problem vectors on a common log-frequency grid.
    #[derive(Clone, Debug)]
    pub struct GlobalFitInput {
        pub f_hz: Vec<f64>,
        pub raw_error_db: Vec<f64>,
        pub total_sigma_db: Vec<f64>,
        pub anchor_db: Vec<f64>,
        pub q_min_db: Vec<f64>,
        pub q_max_db: Vec<f64>,
    }

    /// Output of [`solve_global_qp`].
    #[derive(Clone, Debug)]
    pub struct GlobalFitResult {
        pub f_hz: Vec<f64>,
        pub q_db: Vec<f64>,
        pub iterations: usize,
        pub converged: bool,
    }

    /// `σ_total(f) = sqrt(σ_r² + σ_rig² + σ_fec²)`, the noise model whose inverse
    /// square is the QP data weight. All three arrays must have the same length;
    /// returns `None` otherwise.
    #[must_use]
    pub fn total_sigma_db(
        sigma_r_db: &[f64],
        sigma_rig_db: &[f64],
        sigma_fec_db: &[f64],
    ) -> Option<Vec<f64>> {
        if sigma_r_db.len() != sigma_rig_db.len() || sigma_r_db.len() != sigma_fec_db.len() {
            return None;
        }
        Some(
            sigma_r_db
                .iter()
                .zip(sigma_rig_db)
                .zip(sigma_fec_db)
                .map(|((&r, &rig), &fec)| (r * r + rig * rig + fec * fec).sqrt())
                .collect(),
        )
    }

    struct PentadiagLdlt {
        d: Vec<f64>,
        l1: Vec<f64>,
        l2: Vec<f64>,
    }

    impl PentadiagLdlt {
        fn factor(d0: &[f64], d1: &[f64], d2: &[f64]) -> Option<Self> {
            let k = d0.len();
            if k == 0 || d1.len() != k.saturating_sub(1) || d2.len() != k.saturating_sub(2) {
                return None;
            }
            let mut d = vec![0.0; k];
            let mut l1 = vec![0.0; k.saturating_sub(1)];
            let mut l2 = vec![0.0; k.saturating_sub(2)];
            for i in 0..k {
                let mut val = d0[i];
                if i >= 1 {
                    val -= l1[i - 1] * l1[i - 1] * d[i - 1];
                }
                if i >= 2 {
                    val -= l2[i - 2] * l2[i - 2] * d[i - 2];
                }
                if !val.is_finite() || val <= 1e-18 {
                    return None;
                }
                d[i] = val;
                if i + 1 < k {
                    let mut num = d1[i];
                    if i >= 1 {
                        num -= l2[i - 1] * l1[i - 1] * d[i - 1];
                    }
                    l1[i] = num / val;
                }
                if i + 2 < k {
                    l2[i] = d2[i] / val;
                }
            }
            Some(Self { d, l1, l2 })
        }

        fn solve(&self, rhs: &[f64]) -> Vec<f64> {
            let k = self.d.len();
            let mut y = rhs.to_vec();
            for i in 0..k {
                if i >= 1 {
                    y[i] -= self.l1[i - 1] * y[i - 1];
                }
                if i >= 2 {
                    y[i] -= self.l2[i - 2] * y[i - 2];
                }
            }
            let mut x = vec![0.0; k];
            for i in (0..k).rev() {
                let mut v = y[i] / self.d[i];
                if i + 1 < k {
                    v -= self.l1[i] * x[i + 1];
                }
                if i + 2 < k {
                    v -= self.l2[i] * x[i + 2];
                }
                x[i] = v;
            }
            x
        }
    }

    fn build_system(w: &[f64], lam0: f64, lam2: f64, rho: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let k = w.len();
        let mut d0: Vec<f64> = w.iter().map(|&wi| wi + lam0 + rho).collect();
        let mut d1 = vec![0.0; k.saturating_sub(1)];
        let mut d2 = vec![0.0; k.saturating_sub(2)];
        for j in 0..k.saturating_sub(2) {
            d0[j] += lam2;
            d0[j + 1] += 4.0 * lam2;
            d0[j + 2] += lam2;
            d1[j] += -2.0 * lam2;
            d1[j + 1] += -2.0 * lam2;
            d2[j] += lam2;
        }
        (d0, d1, d2)
    }

    /// Solve the global curvature-constrained box-QP.
    ///
    /// First attempts a single exact unconstrained LDL^T solve; if all box bounds
    /// already hold, returns in one solve. Otherwise runs over-relaxed ADMM with a
    /// cached factorization. Returns `None` only when the inputs are malformed or
    /// the system cannot be factored.
    #[must_use]
    pub fn solve_global_qp(
        input: &GlobalFitInput,
        cfg: &GlobalFitConfig,
    ) -> Option<GlobalFitResult> {
        let k = input.f_hz.len();
        if k == 0
            || input.raw_error_db.len() != k
            || input.total_sigma_db.len() != k
            || input.anchor_db.len() != k
            || input.q_min_db.len() != k
            || input.q_max_db.len() != k
        {
            return None;
        }

        let lam0 = cfg.lambda_0.max(1e-9);
        let lam2 = cfg.lambda_2.max(0.0);
        let floor_sq = cfg.sigma_floor_db.max(1e-4).powi(2);

        let mut w = Vec::with_capacity(k);
        for (&f, &sig) in input.f_hz.iter().zip(&input.total_sigma_db) {
            let var = if sig.is_finite() {
                sig * sig + floor_sq
            } else {
                1e12
            };
            let erb_w = if cfg.use_erb_weights && f.is_finite() && f > 0.0 {
                erb_log_density(f)
            } else {
                1.0
            };
            w.push(erb_w / var);
        }
        // A bin with no measurement leaves the fit entirely: a non-finite error
        // zeroes its data row weight (the anchor and curvature terms still apply).
        for (wi, &r) in w.iter_mut().zip(&input.raw_error_db) {
            if !r.is_finite() {
                *wi = 0.0;
            }
        }
        // Sabotage: equal data weights must turn the QP weight contract red.
        if qp_equal_weights_sabotage() {
            w.fill(1.0);
        }

        let gamma = if cfg.peak_penalty_ratio.is_finite() && cfg.peak_penalty_ratio > 1.0 {
            cfg.peak_penalty_ratio
        } else {
            1.0
        };
        let r_safe: Vec<f64> = input
            .raw_error_db
            .iter()
            .map(|&ri| if ri.is_finite() { ri } else { 0.0 })
            .collect();
        let rhs0: Vec<f64> = w
            .iter()
            .zip(&r_safe)
            .zip(&input.anchor_db)
            .map(|((&wi, &ri), &ai)| {
                let a_safe = if ai.is_finite() { ai } else { 0.0 };
                wi * ri + lam0 * a_safe
            })
            .collect();

        let (q_lo, q_hi) = box_bounds(&input.q_min_db, &input.q_max_db);
        let (u0, u1, u2) = build_system(&w, lam0, lam2, 0.0);
        let unconst = PentadiagLdlt::factor(&u0, &u1, &u2)?;
        let q0 = unconst.solve(&rhs0);
        let bounds_ok = q0
            .iter()
            .zip(q_lo.iter().zip(&q_hi))
            .all(|(&q, (&lo, &hi))| q >= lo && q <= hi);
        let asym_inactive = gamma == 1.0
            || q0
                .iter()
                .zip(r_safe.iter().zip(&w))
                .all(|(&q, (&r, &wi))| wi == 0.0 || q <= r);
        if bounds_ok && asym_inactive {
            return Some(GlobalFitResult {
                f_hz: input.f_hz.clone(),
                q_db: q0,
                iterations: 1,
                converged: true,
            });
        }

        let w_med = median_db(&w);
        let rho = if gamma > 1.0 {
            (2.0 * (0.5 * (1.0 + gamma) * w_med + lam0)).clamp(0.5, 20.0)
        } else {
            (2.0 * (w_med + lam0)).clamp(0.5, 10.0)
        };
        let (d0, d1, d2) = build_system(&w, lam0, lam2, rho);
        let factor = PentadiagLdlt::factor(&d0, &d1, &d2)?;

        let excess: Vec<f64> = w.iter().map(|&wi| (gamma - 1.0) * wi).collect();
        let mut z: Vec<f64> = q0
            .iter()
            .zip(q_lo.iter().zip(&q_hi))
            .map(|(&q, (&lo, &hi))| q.clamp(lo, hi))
            .collect();
        let mut u = vec![0.0; k];
        let mut rhs = vec![0.0; k];
        let alpha = cfg.admm_alpha.clamp(1.0, 1.8);

        for it in 0..cfg.max_iters {
            for i in 0..k {
                rhs[i] = rhs0[i] + rho * (z[i] - u[i]);
            }
            let q = factor.solve(&rhs);
            let mut r_pri = 0.0f64;
            let mut r_dual = 0.0f64;
            for i in 0..k {
                let q_hat = alpha * q[i] + (1.0 - alpha) * z[i];
                let v = q_hat + u[i];
                let z_star = if excess[i] > 0.0 && v > r_safe[i] {
                    (excess[i] * r_safe[i] + rho * v) / (excess[i] + rho)
                } else {
                    v
                };
                let z_new = z_star.clamp(q_lo[i], q_hi[i]);
                u[i] += q_hat - z_new;
                r_pri = r_pri.max((q[i] - z_new).abs());
                r_dual = r_dual.max(rho * (z_new - z[i]).abs());
                z[i] = z_new;
            }
            if r_pri <= cfg.tol && r_dual <= cfg.tol {
                return Some(GlobalFitResult {
                    f_hz: input.f_hz.clone(),
                    q_db: z,
                    iterations: it + 1,
                    converged: true,
                });
            }
        }

        Some(GlobalFitResult {
            f_hz: input.f_hz.clone(),
            q_db: z,
            iterations: cfg.max_iters,
            converged: false,
        })
    }

    /// Normalize caller-supplied box bounds to finite, ordered `(lo, hi)` pairs.
    /// NaN / wrong-side infinities mean "no bound on that side"; a reversed pair
    /// is swapped, so `clamp` never panics on data-file input.
    fn box_bounds(q_min_db: &[f64], q_max_db: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = q_min_db.len().min(q_max_db.len());
        let mut lo = Vec::with_capacity(n);
        let mut hi = Vec::with_capacity(n);
        for i in 0..n {
            let is_q_min_inf = q_min_db[i] == f64::INFINITY;
            let is_q_max_neg_inf = q_max_db[i] == f64::NEG_INFINITY;
            let a = if q_min_db[i].is_nan() || q_min_db[i] == f64::NEG_INFINITY {
                f64::MIN
            } else {
                q_min_db[i]
            };
            let b = if q_max_db[i].is_nan() || q_max_db[i] == f64::INFINITY {
                f64::MAX
            } else {
                q_max_db[i]
            };
            let (l, h) = if is_q_min_inf && q_max_db[i].is_finite() {
                (q_max_db[i], q_max_db[i])
            } else if is_q_max_neg_inf && q_min_db[i].is_finite() {
                (q_min_db[i], q_min_db[i])
            } else if a <= b {
                (a, b)
            } else if a.is_finite() && b.is_finite() {
                (b, a)
            } else {
                (0.0, 0.0)
            };
            lo.push(l);
            hi.push(h);
        }
        (lo, hi)
    }

    #[cfg(test)]
    fn qp_equal_weights_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| match std::env::var("ABRAS_SABOTAGE_QP_EQUAL_WEIGHTS") {
            Ok(v) => v == "1" || v == "true",
            Err(_) => false,
        })
    }

    #[cfg(not(test))]
    #[inline]
    fn qp_equal_weights_sabotage() -> bool {
        false
    }

    // ------------------------------------------------------------------
    // Adaptive knee (HyprEQ/src/fit.rs, "Policy::auto")
    // ------------------------------------------------------------------

    /// Octave width of the window that decides what "smooth" means for the fit
    /// residual: half an octave (Gómez-Bolaños 2016's choice for this estimate).
    pub const RESIDUAL_SMOOTH_OCTAVE: f64 = 0.5;
    /// Octave width the residual itself is smoothed by before becoming the knee.
    pub const BETA_SMOOTH_OCTAVE: f64 = 1.0 / 6.0;
    /// How fast the regularization grows per dB of residual past the knee.
    pub const KNEE_PER_DB: f64 = 8.0;
    /// Lowest knee the automatic estimate will use, in dB of deviation: 3.0 dB.
    pub const LAMBDA_FLOOR_DB: f64 = 3.0;
    /// Quantile of the deviation the automatic knee is read from (top decile);
    /// a tail statistic so a sparse notch cannot raise the knee.
    pub const AUTO_TAIL_QUANTILE: f64 = 0.90;
    /// How far above that quantile the automatic knee sits.
    pub const AUTO_TAIL_FACTOR: f64 = 1.3;

    /// A regularization policy: knee position, steepness and the two windows.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Policy {
        /// Residual level (dB) at which a band is half-trusted.
        pub lambda_db: f64,
        /// Order of magnitude of regularization per dB past the knee.
        pub kappa: f64,
        /// Window that defines the residual (half an octave).
        pub residual_octave: f64,
        /// Window the residual is smoothed by before becoming the knee.
        pub beta_octave: f64,
    }

    impl Default for Policy {
        fn default() -> Self {
            Self {
                lambda_db: LAMBDA_FLOOR_DB,
                kappa: KNEE_PER_DB,
                residual_octave: RESIDUAL_SMOOTH_OCTAVE,
                beta_octave: BETA_SMOOTH_OCTAVE,
            }
        }
    }

    impl Policy {
        /// A policy with the knee set by hand.
        #[must_use]
        pub fn fixed(lambda_db: f64) -> Self {
            Self {
                lambda_db,
                ..Self::default()
            }
        }

        /// Estimate the knee from the curve itself:
        /// `max(3.0 dB, 1.3 · q90(deviation))` with the deviation smoothed over a
        /// half-octave residual window (spec: "adaptive half-octave knee at
        /// 3.0 dB").
        #[must_use]
        pub fn auto(raw_f: &[f64], raw_g: &[f64]) -> Self {
            if knee_fixed_sabotage() {
                return Self::default();
            }
            let s = deviation(raw_f, raw_g, RESIDUAL_SMOOTH_OCTAVE, BETA_SMOOTH_OCTAVE);
            let tail = quantile(&s, AUTO_TAIL_QUANTILE);
            let knee = if tail.is_finite() {
                AUTO_TAIL_FACTOR * tail
            } else {
                0.0
            };
            Self {
                lambda_db: knee.max(LAMBDA_FLOOR_DB),
                ..Self::default()
            }
        }
    }

    /// How the correction's regularization is chosen.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub enum RegularizeMode {
        /// Adaptive knee read from the measured curve ([`Policy::auto`]).
        #[default]
        Auto,
        /// Fixed 3.0 dB floor knee (HyprEQ's half-octave knee at 3.0 dB).
        On,
        /// No regularization: exact inversion (`β = 0`).
        Off,
    }

    impl RegularizeMode {
        /// Every mode, in display order.
        pub const ALL: [Self; 3] = [Self::Auto, Self::On, Self::Off];

        /// Stable label for the GUI selector.
        #[must_use]
        pub fn label(self) -> &'static str {
            match self {
                Self::Auto => "Auto",
                Self::On => "On",
                Self::Off => "Off",
            }
        }

        /// Parse the selector vocabulary.
        #[must_use]
        pub fn parse(text: &str) -> Option<Self> {
            match text.trim().to_ascii_lowercase().as_str() {
                "auto" => Some(Self::Auto),
                "on" => Some(Self::On),
                "off" => Some(Self::Off),
                _ => None,
            }
        }

        /// The policy this mode resolves to for a measured curve.
        #[must_use]
        pub fn policy(self, raw_f: &[f64], raw_g: &[f64]) -> Policy {
            match self {
                Self::Auto => Policy::auto(raw_f, raw_g),
                Self::On => Policy::default(),
                // λ = +∞ is HyprEQ's "no regularization" end: β = 0 everywhere.
                Self::Off => Policy::fixed(f64::INFINITY),
            }
        }
    }

    #[cfg(test)]
    fn knee_fixed_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| match std::env::var("ABRAS_SABOTAGE_KNEE_FIXED") {
            Ok(v) => v == "1" || v == "true",
            Err(_) => false,
        })
    }

    #[cfg(not(test))]
    #[inline]
    fn knee_fixed_sabotage() -> bool {
        false
    }

    /// Fractional-octave moving average on the log2 axis (HyprEQ's trapezoid
    /// rule: each sample owns the interval halfway to its neighbours, the end
    /// samples own half a spacing). Non-finite values poison only the windows
    /// that contain them; a NaN frequency is left off the axis.
    #[must_use]
    pub fn smooth_octave(f: &[f64], g: &[f64], fraction: f64) -> Vec<f64> {
        let n = f.len().min(g.len());
        if n == 0 || !(fraction.is_finite() && fraction > 0.0) {
            return vec![f64::NAN; n];
        }
        let half = fraction / 2.0;
        let mut hz = Vec::with_capacity(n);
        let mut val = Vec::with_capacity(n);
        let mut keep = Vec::with_capacity(n);
        for i in 0..n {
            let ok = f[i].is_finite() && f[i] > 0.0;
            if ok {
                hz.push(f[i]);
                val.push(g[i]);
            }
            keep.push(ok);
        }
        let m = hz.len();
        let mut out = vec![f64::NAN; n];
        if m == 0 {
            return out;
        }
        let c: Vec<f64> = hz.iter().map(|h| h.log2()).collect();
        let mut edge = Vec::with_capacity(m + 1);
        if m == 1 {
            edge.push(c[0] - 0.5);
            edge.push(c[0] + 0.5);
        } else {
            edge.push(c[0] - (c[1] - c[0]) / 2.0);
            for i in 1..m {
                edge.push((c[i - 1] + c[i]) / 2.0);
            }
            edge.push(c[m - 1] + (c[m - 1] - c[m - 2]) / 2.0);
        }
        let mut w = Vec::with_capacity(m);
        let mut wg = Vec::with_capacity(m);
        let mut bad = Vec::with_capacity(m);
        for j in 0..m {
            let width = (edge[j + 1] - edge[j]).max(0.0);
            let finite = val[j].is_finite();
            w.push(if finite { width } else { 0.0 });
            wg.push(if finite { width * val[j] } else { 0.0 });
            bad.push(if finite { 0.0 } else { 1.0 });
        }
        let mut pw = Vec::with_capacity(m + 1);
        let mut pwg = Vec::with_capacity(m + 1);
        let mut pbad = Vec::with_capacity(m + 1);
        pw.push(0.0);
        pwg.push(0.0);
        pbad.push(0.0);
        for j in 0..m {
            pw.push(pw[j] + w[j]);
            pwg.push(pwg[j] + wg[j]);
            pbad.push(pbad[j] + bad[j]);
        }
        let mut full_lo = 0usize;
        let mut full_hi = 0usize;
        let mut p = 0usize;
        for i in 0..n {
            if !keep[i] {
                continue;
            }
            let lo2 = c[p] - half;
            let hi2 = c[p] + half;
            while full_lo < m && edge[full_lo] < lo2 {
                full_lo += 1;
            }
            if full_hi < full_lo {
                full_hi = full_lo;
            }
            while full_hi < m && edge[full_hi + 1] <= hi2 {
                full_hi += 1;
            }
            let mut first = full_lo;
            let mut last_plus = full_hi;
            let mut weight = pw[full_hi] - pw[full_lo];
            let mut wsum = pwg[full_hi] - pwg[full_lo];
            if full_lo > 0 && edge[full_lo] > lo2 {
                let over = edge[full_lo].min(hi2) - lo2;
                weight += over;
                wsum += over * val[full_lo - 1];
                first = full_lo - 1;
            }
            if full_hi < m && edge[full_hi] < hi2 {
                let over = hi2 - edge[full_hi];
                weight += over;
                wsum += over * val[full_hi];
                last_plus = full_hi + 1;
            }
            if pbad[last_plus] - pbad[first] > 0.0 {
                out[i] = f64::NAN;
            } else if weight > 0.0 {
                out[i] = wsum / weight;
            } else {
                out[i] = val[p];
            }
            p += 1;
        }
        out
    }

    /// Absolute deviation of the curve from its own octave-smoothed version:
    /// the wide-window residual, then a light smoothing of its magnitude.
    #[must_use]
    pub fn deviation(f: &[f64], g: &[f64], residual_octave: f64, beta_octave: f64) -> Vec<f64> {
        let n = f.len().min(g.len());
        let smooth = smooth_octave(f, g, residual_octave);
        let residual: Vec<f64> = (0..n).map(|i| (g[i] - smooth[i]).abs()).collect();
        smooth_octave(f, &residual, beta_octave)
    }

    /// The `q`-th quantile by nearest rank (index `⌈q·n⌉ − 1` of the sorted
    /// finite values); empty input is `NaN`.
    #[must_use]
    pub fn quantile(xs: &[f64], q: f64) -> f64 {
        let mut v: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
        if v.is_empty() || !(q.is_finite() && (0.0..=1.0).contains(&q)) {
            return f64::NAN;
        }
        v.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let rank = (q * v.len() as f64).ceil() as usize;
        v[rank.saturating_sub(1).min(v.len() - 1)]
    }

    /// A curve's own reference level: the median of its finite levels
    /// (HyprEQ `fit::reference_db`). The regularized inversion weighs `|S|²`
    /// against a load, so `S` must be relative to this reference, not absolute.
    #[must_use]
    pub fn reference_db(raw: &[(f64, f64)]) -> f64 {
        let g: Vec<f64> = raw.iter().map(|&(_, y)| y).collect();
        median_db(&g)
    }

    /// The deviation-based regularization load `β` at one frequency (HyprEQ
    /// `fit::beta`): `β = 10^(κ·(s − λ)/10)`. `β = 1` exactly at the knee
    /// (`s = λ`), far below it on ordinary texture (the correction proceeds),
    /// far above it on a narrow feature (the band is bypassed). A non-finite
    /// deviation is a broken measurement and gets an infinite load.
    #[must_use]
    pub fn beta(s_db: f64, policy: &Policy) -> f64 {
        if !s_db.is_finite() {
            return f64::INFINITY;
        }
        if !policy.lambda_db.is_finite() {
            return if policy.lambda_db > 0.0 {
                0.0
            } else {
                f64::INFINITY
            };
        }
        let exponent = policy.kappa * (s_db - policy.lambda_db) / 10.0;
        10.0_f64.powf(exponent)
    }

    /// `β` at `query_hz` read from the measured curve's own half-octave
    /// deviation (HyprEQ `fit::beta_at_freqs`). The deviation is interpolated
    /// directly, without a second smoothing pass, so narrow features survive
    /// to raise the load.
    #[must_use]
    pub fn beta_at_freqs(
        raw_f: &[f64],
        raw_g: &[f64],
        query_hz: &[f64],
        policy: &Policy,
    ) -> Vec<f64> {
        if raw_f.len() != raw_g.len() || raw_f.len() < 2 {
            return vec![f64::INFINITY; query_hz.len()];
        }
        let valid: Vec<(f64, f64)> = raw_f
            .iter()
            .zip(raw_g)
            .filter(|&(&f, &g)| f.is_finite() && f > 0.0 && g.is_finite())
            .map(|(&f, &g)| (f, g))
            .collect();
        if valid.len() < 2 {
            return vec![f64::INFINITY; query_hz.len()];
        }
        let (vf, vg): (Vec<f64>, Vec<f64>) = valid.into_iter().unzip();
        let s = deviation(&vf, &vg, policy.residual_octave, policy.beta_octave);
        let curve = Pchip::new(&vf, &s);
        query_hz
            .iter()
            .map(|&hz| beta(curve.eval(hz), policy))
            .collect()
    }

    /// Regularized inversion gain at one frequency (HyprEQ
    /// `fit::regularized_gain_db`): `G = (h·d + β) / (h² + β)` with
    /// `h = 10^(raw/20)` the measured magnitude and `d = 10^(target/20)`.
    /// `β = 0` is the exact inverse `d/h`; `β → ∞` bypasses to unity.
    #[must_use]
    pub fn regularized_gain_db(raw_db: f64, target_db: f64, beta: f64) -> f64 {
        if !raw_db.is_finite() || !target_db.is_finite() {
            return f64::NAN;
        }
        if !beta.is_finite() && beta > 0.0 {
            return 0.0;
        }
        if beta <= 0.0 {
            return target_db - raw_db;
        }
        let h = 10.0_f64.powf(raw_db / 20.0);
        let d = 10.0_f64.powf(target_db / 20.0);
        let g = (h * d + beta) / (h * h + beta);
        if g.is_finite() && g > 0.0 {
            20.0 * g.log10()
        } else {
            f64::NAN
        }
    }

    /// Shrink an existing correction toward a bypass by the trust factor at
    /// that band (HyprEQ `fit::regularize_correction`, commit `4bc0ceae`):
    ///
    /// `G_reg = (|S|²·G + β) / (|S|² + β)`, with `S = 10^(raw_db/20)` the
    /// measured magnitude and `G = 10^(gain_db/20)` the correction.
    ///
    /// This is [`regularized_gain_db`] with the target taken to be whatever the
    /// correction already implies (`D = S·G`): `|S|·|S·G| = |S|²·G`, the same
    /// numerator. The load is compared against `|S|²`, so `raw_db` must be
    /// relative to the curve's own reference ([`reference_db`]). On a dip —
    /// `|S|² ≪ β` — the boost is walked back toward 0 dB instead of chasing a
    /// coupler resonance; a broad shelf two octaves lower, where `|S|² ≫ β`,
    /// is returned untouched, bit-for-bit when `β = 0`.
    #[must_use]
    pub fn regularize_correction(raw_db: f64, gain_db: f64, beta: f64) -> f64 {
        if !raw_db.is_finite() || !gain_db.is_finite() {
            return f64::NAN;
        }
        if !beta.is_finite() && beta > 0.0 {
            return 0.0; // infinite load: bypass.
        }
        if beta <= 0.0 {
            return gain_db; // no load: the curve as written, exactly.
        }
        let power = 10.0_f64.powf(raw_db / 10.0); // |S|²
        let g = 10.0_f64.powf(gain_db / 20.0);
        let reg = (power * g + beta) / (power + beta);
        if reg.is_finite() && reg > 0.0 {
            20.0 * reg.log10()
        } else {
            f64::NAN
        }
    }

    fn median_db(xs: &[f64]) -> f64 {
        let mut v: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            return 0.0;
        }
        v.sort_unstable_by(|a, b| a.total_cmp(b));
        let mid = v.len() / 2;
        if v.len() % 2 == 1 {
            v[mid]
        } else {
            (v[mid - 1] + v[mid]) / 2.0
        }
    }

    // ------------------------------------------------------------------
    // 64-bit minimum-phase Hilbert FIR synthesis (HyprEQ/src/ir.rs)
    // ------------------------------------------------------------------

    /// Result of [`synthesize_minimum_phase_fir`].
    #[derive(Debug, Clone, PartialEq)]
    pub struct MinPhaseFir {
        /// The truncated, tail-faded minimum-phase FIR (`n_taps` f64 samples).
        pub ir: Vec<f64>,
        /// Largest boost in the control curve before normalization, dB.
        pub max_boost_db: f64,
        /// Applied preamp, dB (`headroom_db - max_boost_db`).
        pub preamp_db: f64,
    }

    /// Synthesize a 64-bit (`f64`) minimum-phase FIR from control knots by
    /// Hilbert–cepstral folding: log-magnitude → Hermitian spectrum → real
    /// cepstrum → causal folding → exponentiate (HyprEQ's method; the reusable
    /// primitive is [`crate::fft::minimum_phase_spectrum`]). The result has the
    /// requested magnitude and the smallest achievable phase lag, so its energy
    /// sits at the start of the IR (no pre-ringing).
    ///
    /// `n_fft` must be a power of two and `>= 4` (the FFT plan asserts that
    /// precondition, so this function validates it and returns
    /// [`HptfError::InvalidConfig`] instead of panicking); `n_taps` in
    /// `1..=n_fft`; `n_tail` is the half-Kaiser fade applied to the last
    /// samples (`0` disables it).
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_minimum_phase_fir(
        control_pts: &[(f64, f64)],
        sample_rate: f64,
        n_fft: usize,
        n_taps: usize,
        n_tail: usize,
        headroom_db: f64,
        kaiser_beta: f64,
    ) -> Result<MinPhaseFir, HptfError> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return Err(HptfError::InvalidSampleRate(sample_rate));
        }
        // Both scalars enter the spectrum directly (`preamp_db` shifts every
        // magnitude bin, `kaiser_beta` sets the tail window). A non-finite value
        // would otherwise leave `preamp_db` NaN (the caller's undo then turns
        // every tap NaN) or the tapered tail NaN, instead of the typed error
        // this `Result` API promises for a malformed request.
        if !fir_config_unchecked_sabotage() {
            if !headroom_db.is_finite() {
                return Err(HptfError::InvalidConfig("headroom_db must be finite"));
            }
            if !kaiser_beta.is_finite() {
                return Err(HptfError::InvalidConfig("kaiser_beta must be finite"));
            }
        }
        if control_pts.len() < 2 {
            return Err(HptfError::InvalidConfig(
                "control curve needs at least two knots to interpolate",
            ));
        }
        if n_fft < 4 || !n_fft.is_power_of_two() {
            return Err(HptfError::InvalidConfig(
                "n_fft must be a power of two and >= 4",
            ));
        }
        if n_taps == 0 || n_taps > n_fft {
            return Err(HptfError::InvalidConfig("n_taps must be in 1..=n_fft"));
        }
        if control_pts
            .iter()
            .any(|(f, g)| !f.is_finite() || *f <= 0.0 || !g.is_finite())
        {
            return Err(HptfError::InvalidFrequency(
                control_pts
                    .iter()
                    .map(|(f, _)| *f)
                    .find(|f| !f.is_finite() || *f <= 0.0)
                    .unwrap_or(sample_rate),
            ));
        }
        let (f_nodes, g_nodes): (Vec<f64>, Vec<f64>) = control_pts.iter().copied().unzip();
        let pchip = Pchip::new(&f_nodes, &g_nodes);
        let plan = FftPlan::new(n_fft);
        let n_bins = n_fft / 2 + 1;
        let bin_hz = sample_rate / n_fft as f64;
        let target_db: Vec<f64> = (0..n_bins).map(|k| pchip.eval(k as f64 * bin_hz)).collect();
        let max_boost_db = target_db.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let preamp_db = headroom_db - max_boost_db;
        let mag_lin: Vec<f64> = target_db
            .iter()
            .map(|db| 10.0_f64.powf((db + preamp_db) / 20.0))
            .collect();
        let spec: Vec<Complex> = if min_phase_sabotage() {
            // Sabotage: zero-phase (linear-phase) synthesis. The IR becomes
            // symmetric about n_fft/2, so the causal-energy contract goes red.
            mag_lin.iter().map(|&m| Complex::new(m, 0.0)).collect()
        } else {
            minimum_phase_spectrum(&mag_lin, &plan)
        };
        let mut scratch = vec![Complex::ZERO; n_fft];
        let mut full = vec![0.0; n_fft];
        plan.irfft(&spec, &mut scratch, &mut full);
        let mut ir = full[..n_taps].to_vec();
        half_kaiser_tail_apply(&mut ir, n_tail, kaiser_beta);
        Ok(MinPhaseFir {
            ir,
            max_boost_db,
            preamp_db,
        })
    }

    #[cfg(test)]
    fn min_phase_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(
            || match std::env::var("ABRAS_SABOTAGE_MINPHASE_ZERO_PHASE") {
                Ok(v) => v == "1" || v == "true",
                Err(_) => false,
            },
        )
    }

    #[cfg(not(test))]
    #[inline]
    fn min_phase_sabotage() -> bool {
        false
    }

    /// `ABRAS_SABOTAGE_HPTF_FIR_CONFIG=1`: skip the `headroom_db` /
    /// `kaiser_beta` finiteness checks in [`synthesize_minimum_phase_fir`],
    /// restoring the pre-fix behavior that silently produced a NaN preamp or
    /// NaN tail. Test-only, explicit `1`/`true`, cached once per process.
    #[cfg(test)]
    fn fir_config_unchecked_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_HPTF_FIR_CONFIG").as_deref(),
                Ok("1") | Ok("true")
            )
        })
    }

    /// Production twin: the diagnostic switch is compiled out of shipped builds.
    #[cfg(not(test))]
    #[inline]
    fn fir_config_unchecked_sabotage() -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::autoeq::{Biquad, EqFilter, FilterKind, ParametricEq, ParseErrorKind};
    use super::canal::{
        CanalPeakConfig, CanalPeakTuner, CanalTunerConfig, Judgment, Trial, TunerError, TunerState,
        detect_canal_resonance,
    };
    use super::measurement::{
        HptfMeasurement, MeasurementConfig, SweepSpec, clear_plan_cache, convolve,
        fractional_octave_smooth_power, peak_index, plan_build_count, process_measurement,
        reset_plan_build_count,
    };
    use super::micfree::{
        BANDS_HZ, BaldEqConfig, BaldEqSession, BandTargetConfig, CenterLockConfig, CenterLockSweep,
        EqJudgment, LockJudgment, MultiSeatingConfig, MultiSeatingWizard, PeakHunterConfig,
        SeatingCurve, THIRD_OCTAVE_Q, band_levels_db, band_targets_db,
        peak_corrections_from_targets,
    };
    use super::*;

    // Real AutoEq profiles, retrieved 2026-11-28 from
    // https://raw.githubusercontent.com/jaakkopasanen/AutoEq/master/results/oratory1990/
    // at master commit 7ae0f56d53074872b028649617a22bbb4232feb7.
    const HD600_PROFILE: &str = r#"Preamp: -6.3 dB
Filter 1: ON LSC Fc 105 Hz Gain 6.5 dB Q 0.70
Filter 2: ON PK Fc 125 Hz Gain -2.7 dB Q 0.55
Filter 3: ON PK Fc 8445 Hz Gain 3.3 dB Q 1.61
Filter 4: ON PK Fc 522 Hz Gain 0.7 dB Q 1.02
Filter 5: ON PK Fc 1298 Hz Gain -1.2 dB Q 2.14
Filter 6: ON HSC Fc 10000 Hz Gain -3.1 dB Q 0.70
Filter 7: ON PK Fc 3158 Hz Gain -1.8 dB Q 3.67
Filter 8: ON PK Fc 2166 Hz Gain 0.9 dB Q 3.32
Filter 9: ON PK Fc 6639 Hz Gain 2.2 dB Q 5.82
Filter 10: ON PK Fc 5433 Hz Gain -1.2 dB Q 5.70
"#;

    const HD800_PROFILE: &str = r#"Preamp: -6.1 dB
Filter 1: ON LSC Fc 105 Hz Gain 6.4 dB Q 0.70
Filter 2: ON PK Fc 1928 Hz Gain 3.5 dB Q 1.28
Filter 3: ON PK Fc 176 Hz Gain -2.0 dB Q 0.58
Filter 4: ON PK Fc 5764 Hz Gain -7.8 dB Q 3.59
Filter 5: ON PK Fc 22 Hz Gain -0.4 dB Q 4.35
Filter 6: ON HSC Fc 10000 Hz Gain -4.2 dB Q 0.70
Filter 7: ON PK Fc 3534 Hz Gain 1.4 dB Q 5.71
Filter 8: ON PK Fc 3643 Hz Gain -0.3 dB Q 4.55
Filter 9: ON PK Fc 6708 Hz Gain 1.2 dB Q 6.00
Filter 10: ON PK Fc 1026 Hz Gain -0.2 dB Q 2.62
"#;

    const ARIA_PROFILE: &str = r#"Preamp: -3.4 dB
Filter 1: ON LSC Fc 105 Hz Gain -0.2 dB Q 0.70
Filter 2: ON PK Fc 164 Hz Gain -2.6 dB Q 0.92
Filter 3: ON PK Fc 6460 Hz Gain 3.5 dB Q 2.43
Filter 4: ON PK Fc 659 Hz Gain 1.4 dB Q 1.59
Filter 5: ON PK Fc 3108 Hz Gain 0.5 dB Q 1.51
Filter 6: ON HSC Fc 10000 Hz Gain -5.3 dB Q 0.70
Filter 7: ON PK Fc 8665 Hz Gain 2.1 dB Q 2.79
Filter 8: ON PK Fc 1408 Hz Gain -0.5 dB Q 2.30
Filter 9: ON PK Fc 54 Hz Gain 0.9 dB Q 5.32
Filter 10: ON PK Fc 31 Hz Gain -0.4 dB Q 2.21
"#;

    // Reference dB values computed independently with Python from the exact
    // AutoEq `peq.py` biquad coefficients and direct complex evaluation at
    // fs = 48 kHz (script checked against the AutoEq `PEQ.fr` formula).
    const REF_FREQS: [f64; 8] = [
        20.0, 100.0, 1_000.0, 3_000.0, 3_500.0, 5_000.0, 10_000.0, 20_000.0,
    ];
    const HD600_REF_DB: [f64; 8] = [
        -0.037009977979,
        -5.271131454473,
        -6.704610940844,
        -7.638438619393,
        -7.193787506129,
        -6.334969742198,
        -5.626675927123,
        -9.354233813712,
    ];
    const ARIA_REF_DB: [f64; 4] = [
        -3.720172998281,
        -3.095017107177,
        -2.138815517230,
        -8.667208336096,
    ];
    const ARIA_REF_FREQS: [f64; 4] = [20.0, 1_000.0, 5_000.0, 20_000.0];

    fn parse(text: &str) -> ParametricEq {
        ParametricEq::parse(text).expect("profile should parse")
    }

    #[test]
    fn hptf_parses_fetched_oratory_profiles() {
        for (text, expected_preamp) in [
            (HD600_PROFILE, -6.3),
            (HD800_PROFILE, -6.1),
            (ARIA_PROFILE, -3.4),
        ] {
            let profile = parse(text);
            assert_eq!(profile.preamp_db, expected_preamp);
            assert_eq!(profile.filters.len(), 10);
            assert!(profile.filters.iter().all(|filter| filter.enabled));
        }

        let hd600 = parse(HD600_PROFILE);
        assert_eq!(
            hd600.filters[0],
            EqFilter {
                enabled: true,
                kind: FilterKind::LowShelfQ,
                freq_hz: 105.0,
                gain_db: 6.5,
                q: 0.70,
            }
        );
        assert_eq!(hd600.filters[5].kind, FilterKind::HighShelfQ);
        assert_eq!(hd600.filters[2].kind, FilterKind::Peaking);
    }

    #[test]
    fn hptf_round_trips_canonical_profiles_byte_for_byte() {
        for text in [HD600_PROFILE, HD800_PROFILE, ARIA_PROFILE] {
            assert_eq!(parse(text).to_text(), text);
        }
    }

    #[test]
    fn hptf_round_trips_extended_precision() {
        let text = "Preamp: -1.25 dB\nFilter 1: OFF PK Fc 1234.5 Hz Gain -2.25 dB Q 0.712345\n";
        let profile = parse(text);
        let rendered = profile.to_text();
        assert!(rendered.contains("Fc 1234.5 Hz"));
        assert!(rendered.contains("Gain -2.25 dB"));
        assert!(rendered.contains("Q 0.712345"));
        assert_eq!(parse(&rendered), profile);
    }

    #[test]
    fn hptf_rejects_unknown_filter_type() {
        let text = "Preamp: 0 dB\nFilter 1: ON LS Fc 100 Hz Gain 3 dB Q 0.7\n";
        let error = ParametricEq::parse(text).unwrap_err();
        assert_eq!(error.line, 2);
        assert!(matches!(
            &error.kind,
            ParseErrorKind::UnknownFilterType(kind) if kind == "LS"
        ));
    }

    #[test]
    fn hptf_rejects_nonpositive_q() {
        for q in ["-0.70", "0.00"] {
            let text = format!("Preamp: 0 dB\nFilter 1: ON PK Fc 1000 Hz Gain 3 dB Q {q}\n");
            let error = ParametricEq::parse(&text).unwrap_err();
            assert_eq!(error.line, 2);
            assert!(matches!(
                error.kind,
                ParseErrorKind::ValueOutOfRange(field) if field.starts_with("Q")
            ));
        }
    }

    #[test]
    fn hptf_rejects_missing_preamp() {
        let text = "Filter 1: ON PK Fc 1000 Hz Gain 3 dB Q 0.7\n";
        let error = ParametricEq::parse(text).unwrap_err();
        assert_eq!(error.kind, ParseErrorKind::MissingPreamp);
        assert_eq!(error.line, 0);

        let duplicate = "Preamp: 0 dB\nPreamp: -1 dB\n";
        assert_eq!(
            ParametricEq::parse(duplicate).unwrap_err().kind,
            ParseErrorKind::DuplicatePreamp
        );
    }

    #[test]
    fn hptf_rejects_nonfinite_values() {
        for gain in ["inf", "-inf", "NaN"] {
            let text = format!("Preamp: 0 dB\nFilter 1: ON PK Fc 1000 Hz Gain {gain} dB Q 0.7\n");
            let error = ParametricEq::parse(&text).unwrap_err();
            assert_eq!(error.line, 2);
            assert!(matches!(error.kind, ParseErrorKind::NonFinite("Gain")));
        }
    }

    #[test]
    fn hptf_rejects_out_of_sequence_filter_indices() {
        let first_two = "Preamp: 0 dB\nFilter 2: ON PK Fc 1000 Hz Gain 3 dB Q 0.7\n";
        assert_eq!(
            ParametricEq::parse(first_two).unwrap_err().kind,
            ParseErrorKind::InvalidFilterIndex {
                expected: 1,
                found: 2
            }
        );

        let duplicate = concat!(
            "Preamp: 0 dB\n",
            "Filter 1: ON PK Fc 1000 Hz Gain 3 dB Q 0.7\n",
            "Filter 1: ON PK Fc 2000 Hz Gain 3 dB Q 0.7\n",
        );
        assert_eq!(
            ParametricEq::parse(duplicate).unwrap_err().kind,
            ParseErrorKind::InvalidFilterIndex {
                expected: 2,
                found: 1
            }
        );
    }

    #[test]
    fn hptf_rejects_wrong_units_and_unknown_fields() {
        let wrong_unit = "Preamp: 0 dB\nFilter 1: ON PK Fc 1000 Hz Gain 3 dB Q 0.7 S 1.0\n";
        let error = ParametricEq::parse(wrong_unit).unwrap_err();
        assert!(matches!(
            error.kind,
            ParseErrorKind::UnknownField(field) if field == "S"
        ));

        let hz_missing = "Preamp: 0 dB\nFilter 1: ON PK Fc 1000 Gain 3 dB Q 0.7\n";
        let error = ParametricEq::parse(hz_missing).unwrap_err();
        assert!(matches!(
            error.kind,
            ParseErrorKind::UnitMismatch { expected: "Hz" }
        ));
    }

    #[test]
    fn hptf_disabled_filters_are_preserved_but_not_evaluated() {
        let with_disabled = concat!(
            "Preamp: -2.0 dB\n",
            "Filter 1: ON PK Fc 1000 Hz Gain 3 dB Q 1.0\n",
            "Filter 2: OFF PK Fc 4000 Hz Gain -9 dB Q 2.0\n",
        );
        let without_disabled = concat!(
            "Preamp: -2.0 dB\n",
            "Filter 1: ON PK Fc 1000 Hz Gain 3 dB Q 1.0\n",
        );
        let profile = parse(with_disabled);
        assert!(profile.to_text().contains("Filter 2: OFF PK"));
        let freqs = [20.0, 1_000.0, 4_000.0, 10_000.0];
        assert_eq!(
            profile.magnitude_db(&freqs, AUTOEQ_SAMPLE_RATE).unwrap(),
            parse(without_disabled)
                .magnitude_db(&freqs, AUTOEQ_SAMPLE_RATE)
                .unwrap()
        );
    }

    #[test]
    fn hptf_complex_response_validates_the_grid_without_enabled_filters() {
        // Frequency-domain validation used to live only in `Biquad::response`,
        // so a preamp-only profile (no enabled filter) accepted NaN, negative
        // and above-Nyquist query frequencies. The documented domain must hold
        // regardless of the filter list.
        let profile = ParametricEq {
            preamp_db: -6.0,
            filters: vec![EqFilter {
                enabled: false,
                kind: FilterKind::Peaking,
                freq_hz: 3_500.0,
                gain_db: 6.0,
                q: 1.0,
            }],
        };
        let error = profile
            .complex_response(&[1_000.0, f64::NAN], AUTOEQ_SAMPLE_RATE)
            .expect_err("a NaN frequency must be rejected");
        assert!(matches!(error, HptfError::InvalidFrequency(f) if f.is_nan()));
        assert!(matches!(
            profile.complex_response(&[-1.0], AUTOEQ_SAMPLE_RATE),
            Err(HptfError::InvalidFrequency(f)) if f == -1.0
        ));
        assert!(matches!(
            profile.magnitude_db(&[24_001.0], AUTOEQ_SAMPLE_RATE),
            Err(HptfError::FrequencyAboveNyquist { .. })
        ));
        // The documented inclusive edges still pass, and the value is the preamp.
        let response = profile
            .complex_response(&[0.0, 24_000.0], AUTOEQ_SAMPLE_RATE)
            .expect("DC and Nyquist are inside the documented domain");
        assert_eq!(response.len(), 2);
        let preamp = 10f64.powf(-6.0 / 20.0);
        for r in response {
            assert!((r.norm() - preamp).abs() < 1e-12);
        }
    }

    #[test]
    fn hptf_matches_autoeq_reference_magnitudes() {
        let hd600 = parse(HD600_PROFILE);
        let got = hd600.magnitude_db(&REF_FREQS, AUTOEQ_SAMPLE_RATE).unwrap();
        for (index, (&got, &expected)) in got.iter().zip(HD600_REF_DB.iter()).enumerate() {
            assert!(
                (got - expected).abs() < 1e-8,
                "HD600 at {} Hz: got {got}, expected {expected}",
                REF_FREQS[index]
            );
        }

        let aria = parse(ARIA_PROFILE);
        let got = aria
            .magnitude_db(&ARIA_REF_FREQS, AUTOEQ_SAMPLE_RATE)
            .unwrap();
        for (index, (&got, &expected)) in got.iter().zip(ARIA_REF_DB.iter()).enumerate() {
            assert!(
                (got - expected).abs() < 1e-8,
                "Aria at {} Hz: got {got}, expected {expected}",
                ARIA_REF_FREQS[index]
            );
        }
    }

    #[test]
    fn hptf_peaking_gain_at_center_is_exact() {
        for gain_db in [12.0, -9.0, 0.0] {
            let filter = EqFilter {
                enabled: true,
                kind: FilterKind::Peaking,
                freq_hz: 3_500.0,
                gain_db,
                q: 4.0,
            };
            let biquad = filter.biquad(AUTOEQ_SAMPLE_RATE).unwrap();
            let measured = biquad.magnitude_db(3_500.0, AUTOEQ_SAMPLE_RATE).unwrap();
            assert!(
                (measured - gain_db).abs() < 1e-9,
                "peaking gain {gain_db} dB measured as {measured} dB"
            );
        }
    }

    #[test]
    fn hptf_peaking_phase_sign_matches_the_rbj_design() {
        // |H| is invariant under alpha -> -alpha (the coefficient order simply
        // reverses), so a wrong Q sign is only observable in phase. Below the
        // resonance H leads, above it lags; alpha -> -alpha flips both signs.
        let biquad = EqFilter {
            enabled: true,
            kind: FilterKind::Peaking,
            freq_hz: 3_500.0,
            gain_db: 12.0,
            q: 4.0,
        }
        .biquad(AUTOEQ_SAMPLE_RATE)
        .unwrap();
        let below = biquad.response(2_000.0, AUTOEQ_SAMPLE_RATE).unwrap().arg();
        let above = biquad.response(5_000.0, AUTOEQ_SAMPLE_RATE).unwrap().arg();
        assert!(
            below > 0.1,
            "phase below the resonance should lead, got {below} rad"
        );
        assert!(
            above < -0.1,
            "phase above the resonance should lag, got {above} rad"
        );
    }

    #[test]
    fn hptf_shelf_limits_match_rbj_design() {
        let low = EqFilter {
            enabled: true,
            kind: FilterKind::LowShelfQ,
            freq_hz: 100.0,
            gain_db: 6.0,
            q: 0.70,
        }
        .biquad(AUTOEQ_SAMPLE_RATE)
        .unwrap();
        assert!((low.magnitude_db(20.0, AUTOEQ_SAMPLE_RATE).unwrap() - 6.0).abs() < 0.05);
        assert!((low.magnitude_db(100.0, AUTOEQ_SAMPLE_RATE).unwrap() - 3.0).abs() < 1e-9);
        assert!(
            low.magnitude_db(10_000.0, AUTOEQ_SAMPLE_RATE)
                .unwrap()
                .abs()
                < 0.01
        );

        let high = EqFilter {
            enabled: true,
            kind: FilterKind::HighShelfQ,
            freq_hz: 100.0,
            gain_db: 6.0,
            q: 0.70,
        }
        .biquad(AUTOEQ_SAMPLE_RATE)
        .unwrap();
        assert!(high.magnitude_db(20.0, AUTOEQ_SAMPLE_RATE).unwrap().abs() < 0.05);
        assert!((high.magnitude_db(100.0, AUTOEQ_SAMPLE_RATE).unwrap() - 3.0).abs() < 1e-9);
        assert!((high.magnitude_db(10_000.0, AUTOEQ_SAMPLE_RATE).unwrap() - 6.0).abs() < 0.01);
    }

    #[test]
    fn hptf_profile_preamp_is_negative_peak_gain() {
        // AutoEq writes Preamp = -max(filter curve), rounded to 0.1 dB.
        let points = 4_000;
        let freqs: Vec<f64> = (0..points)
            .map(|index| 20.0 * 1_000f64.powf(index as f64 / (points - 1) as f64))
            .collect();
        for text in [HD600_PROFILE, HD800_PROFILE, ARIA_PROFILE] {
            let profile = parse(text);
            let db = profile.magnitude_db(&freqs, AUTOEQ_SAMPLE_RATE).unwrap();
            let peak = db.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert!(
                peak.abs() <= 0.05,
                "preamp does not cancel the peak: {peak} dB"
            );
        }
    }

    #[test]
    fn hptf_biquad_rejects_nyquist_corner() {
        let filter = EqFilter {
            enabled: true,
            kind: FilterKind::Peaking,
            freq_hz: 24_000.0,
            gain_db: 3.0,
            q: 1.0,
        };
        assert!(matches!(
            filter.biquad(48_000.0),
            Err(HptfError::FrequencyAboveNyquist { .. })
        ));
    }

    #[test]
    fn hptf_biquad_struct_is_direct_form() {
        // A zero-gain peaking filter is exactly unity.
        let biquad: Biquad = EqFilter {
            enabled: true,
            kind: FilterKind::Peaking,
            freq_hz: 1_000.0,
            gain_db: 0.0,
            q: 1.0,
        }
        .biquad(48_000.0)
        .unwrap();
        for frequency in [0.0, 100.0, 1_000.0, 10_000.0, 24_000.0] {
            let response = biquad.response(frequency, 48_000.0).unwrap();
            assert!((response.re - 1.0).abs() < 1e-12);
            assert!(response.im.abs() < 1e-12);
        }
    }

    fn synthetic_profile() -> ParametricEq {
        ParametricEq {
            preamp_db: 0.0,
            filters: vec![
                EqFilter {
                    enabled: true,
                    kind: FilterKind::LowShelfQ,
                    freq_hz: 100.0,
                    gain_db: 3.0,
                    q: 0.70,
                },
                EqFilter {
                    enabled: true,
                    kind: FilterKind::Peaking,
                    freq_hz: 3_500.0,
                    gain_db: 12.0,
                    q: 4.0,
                },
                EqFilter {
                    enabled: true,
                    kind: FilterKind::HighShelfQ,
                    freq_hz: 10_000.0,
                    gain_db: -4.0,
                    q: 0.70,
                },
            ],
        }
    }

    /// Impulse response of a parametric profile at `sample_rate`, `n` samples.
    fn profile_impulse_response(profile: &ParametricEq, sample_rate: f64, n: usize) -> Vec<f64> {
        let freqs: Vec<f64> = (0..=n / 2)
            .map(|bin| bin as f64 * sample_rate / n as f64)
            .collect();
        let bins = profile.complex_response(&freqs, sample_rate).unwrap();
        crate::fft::irfft(&bins)
    }

    fn synthetic_sweep() -> (SweepSpec, Vec<f64>, Vec<f64>) {
        let spec = SweepSpec {
            sample_rate: 48_000.0,
            start_hz: 20.0,
            end_hz: 20_000.0,
            duration_s: 0.5,
        };
        let sweep = spec.exponential_sweep().unwrap();
        let inverse = spec.inverse_filter().unwrap();
        (spec, sweep, inverse)
    }

    fn value_at(measurement: &HptfMeasurement, freq_hz: f64) -> f64 {
        let index = measurement
            .freq_hz
            .iter()
            .position(|&f| f >= freq_hz)
            .expect("frequency inside the FFT grid");
        measurement.magnitude_db[index]
    }

    #[test]
    fn hptf_sweep_inverse_deconvolves_to_a_unit_delta() {
        let (_spec, sweep, inverse) = synthetic_sweep();
        let delta = convolve(&sweep, &inverse).unwrap();
        let peak = peak_index(&delta).unwrap();
        assert_eq!(peak, sweep.len() - 1, "delta must land at N - 1");
        assert!(
            (delta[peak] - 1.0).abs() < 1e-9,
            "delta peak is {}",
            delta[peak]
        );
        let max_sidelobe = delta
            .iter()
            .enumerate()
            .filter(|(index, _)| (*index as i64 - peak as i64).abs() > 5)
            .map(|(_, value)| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_sidelobe < 0.06,
            "inverse filter leaves a {max_sidelobe} sidelobe (expected < 0.06)"
        );

        // The envelope is load-bearing: without it the sidelobe is ~0.5.
        let envelope_free: Vec<f64> = (0..sweep.len())
            .map(|i| sweep[sweep.len() - 1 - i])
            .collect();
        let bad = convolve(&sweep, &envelope_free).unwrap();
        let bad_peak = peak_index(&bad).unwrap();
        let bad_sidelobe = bad
            .iter()
            .enumerate()
            .filter(|(index, _)| (*index as i64 - bad_peak as i64).abs() > 5)
            .map(|(_, value)| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(bad_sidelobe > 0.2, "sabotaged inverse should ring");
    }

    #[test]
    fn hptf_convolve_accepts_single_sample_operands() {
        // The linear output of two 1-sample operands is 1 sample, so the raw
        // `needed.next_power_of_two()` is 1 and `FftPlan::new` panics on its
        // `n >= 2` precondition. The clamp must make this `Result` return.
        // `ABRAS_SABOTAGE_HPTF_FFT_MIN=1` restores the panic.
        assert_eq!(convolve(&[3.0], &[5.0]).unwrap(), vec![15.0]);
        assert_eq!(convolve(&[-2.0], &[0.25]).unwrap(), vec![-0.5]);
        // An asymmetric pair still lands on the same length rule.
        assert_eq!(
            convolve(&[2.0], &[1.0, 2.0, 3.0]).unwrap(),
            vec![2.0, 4.0, 6.0]
        );
    }

    #[test]
    fn resample_log_never_leaves_the_requested_band() {
        use super::measurement::resample_log;
        let freqs = [20.0, 200.0, 2_000.0, 20_000.0];
        let values = [0.0, 1.0, -1.0, 3.0];
        // Every range below has a non-integral octave span at its rate, which
        // is exactly where the pre-fix ceil+1 grid stepped past `f_max`.
        for (f_min, f_max, points_per_octave) in [
            (20.0, 20_000.0, 48usize),
            (100.0, 1_000.0, 12usize),
            (20.0, 20_000.0, 3usize),
        ] {
            let (out_f, out_v) = resample_log(&freqs, &values, f_min, f_max, points_per_octave)
                .expect("valid resample range");
            assert_eq!(out_f.len(), out_v.len());
            assert_eq!(out_f[0], f_min);
            for (index, &f) in out_f.iter().enumerate() {
                assert!(
                    f >= f_min && f <= f_max * (1.0 + 1e-12),
                    "point {index} = {f} Hz outside [{f_min}, {f_max}] at {points_per_octave} ppo"
                );
            }
            for pair in out_f.windows(2) {
                let step = (pair[1] / pair[0]).log2() * points_per_octave as f64;
                assert!((step - 1.0).abs() < 1e-9, "non-uniform step {step}");
            }
        }
    }

    #[test]
    fn hptf_sweep_spec_validation() {
        let bad_start = SweepSpec {
            sample_rate: 48_000.0,
            start_hz: 0.0,
            end_hz: 20_000.0,
            duration_s: 0.5,
        };
        assert!(matches!(
            bad_start.validate(),
            Err(HptfError::InvalidFrequency(_))
        ));

        let above_nyquist = SweepSpec {
            sample_rate: 48_000.0,
            start_hz: 20.0,
            end_hz: 24_000.0,
            duration_s: 0.5,
        };
        assert!(matches!(
            above_nyquist.validate(),
            Err(HptfError::FrequencyAboveNyquist { .. })
        ));

        let zero_duration = SweepSpec {
            sample_rate: 48_000.0,
            start_hz: 20.0,
            end_hz: 20_000.0,
            duration_s: 0.0,
        };
        assert!(matches!(
            zero_duration.validate(),
            Err(HptfError::InvalidConfig(_))
        ));
    }

    /// A reference sweep that matches the spec reproduces the generated
    /// kernel exactly; a different captured sweep must change it. Sabotaging
    /// `inverse_filter_from_sweep` to ignore its argument (returning
    /// `inverse_filter()`) makes the second half of this test red.
    #[test]
    fn hptf_inverse_filter_from_sweep_uses_the_reference_samples() {
        let (spec, sweep, generated) = synthetic_sweep();
        let from_sweep = spec.inverse_filter_from_sweep(&sweep).unwrap();
        assert_eq!(
            from_sweep, generated,
            "the generated sweep and a copy of it must give the same kernel"
        );

        // A captured sweep whose band differs from the spec's is still a
        // legal same-length input; the kernel must follow the samples rather
        // than regenerate the ideal 20 kHz sweep.
        let other = SweepSpec {
            end_hz: 10_000.0,
            ..spec
        }
        .exponential_sweep()
        .unwrap();
        let altered = spec.inverse_filter_from_sweep(&other).unwrap();
        let largest_change = altered
            .iter()
            .zip(generated.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let scale = generated
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            largest_change > 0.5 * scale,
            "a different reference sweep changed the kernel by only \
             {largest_change} ({:.1}% of its peak {scale})",
            100.0 * largest_change / scale
        );

        // The rejection paths are typed, not panics.
        assert!(matches!(
            spec.inverse_filter_from_sweep(&sweep[..sweep.len() - 1]),
            Err(HptfError::InvalidConfig(_))
        ));
        assert!(matches!(
            spec.inverse_filter_from_sweep(&vec![0.0; sweep.len()]),
            Err(HptfError::EmptySignal("reference sweep"))
        ));
        let mut non_finite = sweep.clone();
        non_finite[0] = f64::NAN;
        assert!(matches!(
            spec.inverse_filter_from_sweep(&non_finite),
            Err(HptfError::NonFinite("reference sweep"))
        ));
    }

    #[test]
    fn hptf_measurement_recovers_known_canal_peak() {
        let fs = 48_000.0;
        let profile = synthetic_profile();
        let impulse = profile_impulse_response(&profile, fs, 32_768);
        let (_spec, sweep, inverse) = synthetic_sweep();
        let recording = convolve(&sweep, &impulse).unwrap();

        let config = MeasurementConfig {
            sample_rate: fs,
            fft_size: 32_768,
            ir_length: 16_384,
            pre_roll: 64,
            ..Default::default()
        };
        let measured = process_measurement(&recording, &inverse, &config).unwrap();

        let reference = profile.magnitude_db(&[1_000.0, 3_500.0], fs).unwrap();
        let expected_relative_db = reference[1] - reference[0];

        let resonance = detect_canal_resonance(
            &measured.freq_hz,
            &measured.magnitude_db,
            CanalPeakConfig::default(),
        )
        .unwrap()
        .expect("the +12 dB canal peak must be detected");

        assert!(
            (resonance.freq_hz - 3_500.0).abs() <= 40.0,
            "recovered canal peak at {} Hz (expected 3500 +/- 40)",
            resonance.freq_hz
        );
        assert!(
            (resonance.level_db - expected_relative_db).abs() <= 0.5,
            "recovered level {} dB vs expected {expected_relative_db} dB",
            resonance.level_db
        );

        // A minimum-phase headphone response must have ~zero excess phase.
        let excess: Vec<f64> = measured
            .excess_phase_rad
            .iter()
            .zip(measured.freq_hz.iter())
            .filter(|(_, freq)| (200.0..=8_000.0).contains(*freq))
            .map(|(phase, _)| *phase)
            .collect();
        let rms = (excess.iter().map(|p| p * p).sum::<f64>() / excess.len() as f64).sqrt();
        // The Farina deconvolution kernel is not a perfect delta: its own phase
        // ripple is ~0.22 rad RMS above 1.5 kHz for this 12 dB Q4 resonance and
        // is independent of sweep length (verified 0.5-4 s). That is the floor
        // for a sweep-based excess-phase estimate; the split itself is checked
        // exactly by `hptf_minimum_phase_split_recovers_a_known_response`.
        assert!(
            rms < 0.35,
            "sweep-based excess phase has {rms} rad RMS (kernel floor is ~0.22)"
        );
    }

    #[test]
    fn hptf_minimum_phase_split_recovers_a_known_response() {
        // Feed the impulse response directly with a unit-delta inverse filter,
        // so the deconvolution is exact and only the phase split is under test.
        let fs = 48_000.0;
        let profile = synthetic_profile();
        let impulse = profile_impulse_response(&profile, fs, 32_768);
        let config = MeasurementConfig {
            sample_rate: fs,
            fft_size: 32_768,
            ir_length: 16_384,
            pre_roll: 64,
            ..Default::default()
        };
        let measured = process_measurement(&impulse, &[1.0], &config).unwrap();
        assert_eq!(measured.peak_index, 0);
        assert_eq!(measured.bulk_delay_samples, 0);

        // Smoothed |H| loses ~0.28 dB at the Q4 peak, which perturbs the
        // minimum phase by ~0.006 rad RMS; nothing else may contribute.
        let excess: Vec<f64> = measured
            .excess_phase_rad
            .iter()
            .zip(measured.freq_hz.iter())
            .filter(|(_, freq)| (200.0..=8_000.0).contains(*freq))
            .map(|(phase, _)| *phase)
            .collect();
        let rms = (excess.iter().map(|p| p * p).sum::<f64>() / excess.len() as f64).sqrt();
        assert!(
            rms < 0.02,
            "minimum-phase split has {rms} rad excess-phase RMS"
        );

        // And the recovered magnitude matches the designed response.
        let reference = profile
            .magnitude_db(&[1_000.0, 3_500.0, 10_000.0], fs)
            .unwrap();
        let measured_reference = value_at(&measured, 1_000.0);
        for (index, freq) in [1_000.0, 3_500.0, 10_000.0].iter().enumerate() {
            let expected = reference[index] - reference[0];
            let got = value_at(&measured, *freq) - measured_reference;
            assert!(
                (got - expected).abs() < 0.5,
                "magnitude at {freq} Hz: got {got} dB, expected {expected} dB"
            );
        }
    }

    #[test]
    fn hptf_sabotaged_inverse_filter_breaks_recovery() {
        let fs = 48_000.0;
        let profile = synthetic_profile();
        let impulse = profile_impulse_response(&profile, fs, 32_768);
        let (_spec, sweep, inverse) = synthetic_sweep();
        let recording = convolve(&sweep, &impulse).unwrap();

        let config = MeasurementConfig {
            sample_rate: fs,
            fft_size: 32_768,
            ir_length: 16_384,
            pre_roll: 64,
            ..Default::default()
        };
        let good = process_measurement(&recording, &inverse, &config).unwrap();
        // Sabotage: deconvolve with the forward sweep instead of its inverse.
        let bad = process_measurement(&recording, &sweep, &config).unwrap();

        let reference = profile.magnitude_db(&[1_000.0, 3_500.0], fs).unwrap();
        let expected_relative_db = reference[1] - reference[0];
        let bad_at_peak = value_at(&bad, 3_500.0);
        assert!(
            (bad_at_peak - expected_relative_db).abs() > 5.0,
            "sabotaged inverse still reports {bad_at_peak} dB at 3.5 kHz"
        );
        assert!(
            (bad_at_peak - value_at(&good, 3_500.0)).abs() > 5.0,
            "good and sabotaged pipelines must disagree"
        );

        let band: Vec<usize> = (0..bad.freq_hz.len())
            .filter(|&index| (2_000.0..=14_000.0).contains(&bad.freq_hz[index]))
            .collect();
        let rms = (band
            .iter()
            .map(|&index| (bad.magnitude_db[index] - good.magnitude_db[index]).powi(2))
            .sum::<f64>()
            / band.len() as f64)
            .sqrt();
        assert!(rms > 3.0, "sabotaged HpTF differs by only {rms} dB RMS");
    }

    #[test]
    fn hptf_excess_phase_detects_a_nonminimum_phase_response() {
        let fs = 48_000.0;
        let profile = synthetic_profile();
        let impulse = profile_impulse_response(&profile, fs, 32_768);
        let mut mixed = impulse.clone();
        for index in 10..mixed.len() {
            mixed[index] += 0.5 * impulse[index - 10];
        }
        let (_spec, sweep, inverse) = synthetic_sweep();
        let recording = convolve(&sweep, &mixed).unwrap();
        let config = MeasurementConfig {
            sample_rate: fs,
            fft_size: 32_768,
            ir_length: 16_384,
            pre_roll: 64,
            ..Default::default()
        };
        let measured = process_measurement(&recording, &inverse, &config).unwrap();
        let excess: Vec<f64> = measured
            .excess_phase_rad
            .iter()
            .zip(measured.freq_hz.iter())
            .filter(|(_, freq)| (200.0..=8_000.0).contains(*freq))
            .map(|(phase, _)| *phase)
            .collect();
        let rms = (excess.iter().map(|p| p * p).sum::<f64>() / excess.len() as f64).sqrt();
        assert!(
            rms > 0.1,
            "a delayed echo must leave excess phase, got {rms} rad RMS"
        );
    }

    #[test]
    fn hptf_smoothing_preserves_flat_and_attenuates_a_spike() {
        let points = 1_000;
        let freqs: Vec<f64> = (0..points)
            .map(|i| 20.0 * 2f64.powf(i as f64 / 100.0))
            .collect();
        let flat = vec![0.0; points];
        let smoothed =
            fractional_octave_smooth_power(&freqs, &flat, DEFAULT_SMOOTHING_OCTAVES).unwrap();
        assert!(smoothed.iter().all(|db| db.abs() < 1e-12));

        let mut spike = vec![0.0; points];
        spike[500] = 40.0;
        let smoothed =
            fractional_octave_smooth_power(&freqs, &spike, DEFAULT_SMOOTHING_OCTAVES).unwrap();
        assert!(
            smoothed[500] < 32.0,
            "1/12-octave smoothing left the spike at {} dB",
            smoothed[500]
        );
        assert!(smoothed[0].abs() < 0.01);
        assert!(smoothed[999].abs() < 0.01);
    }

    /// The per-bin serial mean the prefix-sum smoother replaced. Kept here as
    /// the reference the O(bins) path is checked against.
    fn serial_fractional_octave_smooth_power(
        freqs_hz: &[f64],
        magnitude_db: &[f64],
        window_octaves: f64,
    ) -> Vec<f64> {
        let half_width = window_octaves / 2.0;
        let power: Vec<f64> = magnitude_db
            .iter()
            .map(|db| 10f64.powf(db / 10.0))
            .collect();
        let mut smoothed = Vec::with_capacity(freqs_hz.len());
        for (index, &freq_hz) in freqs_hz.iter().enumerate() {
            if freq_hz <= 0.0 {
                smoothed.push(magnitude_db[index]);
                continue;
            }
            let lower = freq_hz * 2f64.powf(-half_width);
            let upper = freq_hz * 2f64.powf(half_width);
            let mut start = freqs_hz.partition_point(|&f| f < lower);
            let mut end = freqs_hz.partition_point(|&f| f <= upper);
            start = start.min(index);
            end = end.max(index + 1);
            let slice = &power[start..end];
            let mean = slice.iter().sum::<f64>() / slice.len() as f64;
            smoothed.push(10.0 * mean.max(1e-300).log10());
        }
        smoothed
    }

    /// The prefix-sum smoother must stay within a few ulp of the per-bin
    /// serial mean on the production shape (48 kHz / 65536 FFT, 1/12 octave,
    /// 1578-bin window at 20 kHz). The bound is far tighter than anything
    /// audible; it exists to catch a wrong window or index, not drift.
    #[test]
    fn fractional_octave_smooth_matches_the_serial_reference() {
        let n_fft = 65_536usize;
        let bins = n_fft / 2 + 1;
        let df = 48_000.0 / n_fft as f64;
        let freqs: Vec<f64> = (0..bins).map(|k| k as f64 * df).collect();
        let magnitude: Vec<f64> = (0..bins)
            .map(|k| {
                let t = k as f64 / bins as f64;
                12.0 * (t * 37.0).sin() + 4.0 * (t * 411.0).cos() - 6.0 * t
            })
            .collect();

        let prefix_sum =
            fractional_octave_smooth_power(&freqs, &magnitude, DEFAULT_SMOOTHING_OCTAVES).unwrap();
        let serial =
            serial_fractional_octave_smooth_power(&freqs, &magnitude, DEFAULT_SMOOTHING_OCTAVES);
        assert_eq!(prefix_sum.len(), serial.len());

        let mut max_delta = 0.0_f64;
        let mut differing = 0usize;
        for (fast, slow) in prefix_sum.iter().zip(serial.iter()) {
            let delta = (fast - slow).abs();
            if delta > 0.0 {
                differing += 1;
            }
            max_delta = max_delta.max(delta);
        }
        assert!(
            max_delta <= 1e-9,
            "prefix-sum smoothing departs from the serial reference by {max_delta} dB \
             over {differing} of {bins} bins"
        );

        // The fixture must exercise a real window: at the top of the band the
        // smoothed value cannot equal the raw one.
        assert!(
            (prefix_sum[bins - 1] - magnitude[bins - 1]).abs() > 0.05,
            "the top-bin window did not smooth: {} vs raw {}",
            prefix_sum[bins - 1],
            magnitude[bins - 1]
        );
    }

    #[test]
    fn hptf_canal_detection_picks_the_most_prominent_peak() {
        let freqs: Vec<f64> = (1_000..=16_000).map(|f| f as f64).collect();
        let magnitude: Vec<f64> = freqs
            .iter()
            .map(|&f| {
                10.0 * (-0.5 * ((f - 3_200.0) / 120.0).powi(2)).exp()
                    + 6.0 * (-0.5 * ((f - 9_000.0) / 200.0).powi(2)).exp()
                    + 20.0 * (-0.5 * ((f - 15_500.0) / 100.0).powi(2)).exp()
            })
            .collect();

        let found = detect_canal_resonance(&freqs, &magnitude, CanalPeakConfig::default())
            .unwrap()
            .expect("3.2 kHz peak is inside the default band");
        assert!(
            (found.freq_hz - 3_200.0).abs() <= 2.0,
            "parabolic peak at {} Hz",
            found.freq_hz
        );
        assert!((found.level_db - 10.0).abs() < 0.05);
        assert!((found.prominence_db - 10.0).abs() < 0.1);

        // A band-limited search must ignore the louder out-of-band peak.
        let out_of_band = CanalPeakConfig {
            band_hz: (2_000.0, 14_000.0),
            min_prominence_db: 3.0,
        };
        let found = detect_canal_resonance(&freqs, &magnitude, out_of_band)
            .unwrap()
            .unwrap();
        assert!((found.freq_hz - 3_200.0).abs() <= 2.0);

        // Flat and monotone responses have no resonance.
        let flat = vec![0.0; freqs.len()];
        assert!(
            detect_canal_resonance(&freqs, &flat, CanalPeakConfig::default())
                .unwrap()
                .is_none()
        );
        let rising: Vec<f64> = freqs.iter().map(|f| f / 1_000.0).collect();
        assert!(
            detect_canal_resonance(&freqs, &rising, CanalPeakConfig::default())
                .unwrap()
                .is_none()
        );
        // Even a zero gate must not turn a monotone or flat band's argmax into a
        // resonance: with no local maximum there is no peak to report.
        let zero_gate = CanalPeakConfig {
            band_hz: (1_000.0, 16_000.0),
            min_prominence_db: 0.0,
        };
        for response in [&flat, &rising] {
            assert!(
                detect_canal_resonance(&freqs, response, zero_gate)
                    .unwrap()
                    .is_none(),
                "a band with no local maximum must return None even with a zero gate"
            );
        }
    }

    /// A genuine +10 dB resonance whose slopes carry a shallow 0.4 dB ripple,
    /// sampled on a 1/12-octave grid. Topographic prominence walks past the
    /// ripple to the key col and reports ~10 dB; the pre-fix rule stopped at the
    /// first local dip on each slope, reported ~0.4 dB, and the 3 dB gate then
    /// rejected the real resonance. `ABRAS_SABOTAGE_HPTP_PROMINENCE=1` restores
    /// that stopping rule so this test can be shown red before it counts.
    #[test]
    fn hptf_canal_prominence_walks_past_shallow_slope_ripple() {
        let freqs: Vec<f64> = (0..)
            .map(|i| 1_000.0 * 2f64.powf(i as f64 / 12.0))
            .take_while(|&f| f <= 20_000.0)
            .collect();
        let peak_hz = 4_000.0;
        let magnitude: Vec<f64> = freqs
            .iter()
            .map(|&f| {
                let d = (f / peak_hz).log2();
                let resonance = 10.0 * (-0.5 * (d / 0.35).powi(2)).exp();
                let ripple = 0.4
                    * (std::f64::consts::TAU * (d - 0.04) / 0.25).sin()
                    * (-0.5 * (d / 0.6).powi(2)).exp();
                resonance + ripple
            })
            .collect();

        let found = detect_canal_resonance(&freqs, &magnitude, CanalPeakConfig::default())
            .unwrap()
            .expect("a real +10 dB resonance must survive a 0.4 dB slope ripple");
        assert!(
            (found.freq_hz - peak_hz).abs() <= 250.0,
            "reported peak at {} Hz, expected within one 1/12-octave step of {peak_hz} Hz",
            found.freq_hz
        );
        assert!(
            found.prominence_db > 9.5,
            "topographic prominence must be near 10 dB, got {:.3} dB",
            found.prominence_db
        );
    }

    /// A genuinely shallow 2 dB bump must still fall below the default 3 dB
    /// prominence gate; the prominence walk runs to the band edges (baseline 0).
    #[test]
    fn hptf_canal_rejects_a_genuinely_shallow_bump() {
        let freqs: Vec<f64> = (0..)
            .map(|i| 1_000.0 * 2f64.powf(i as f64 / 12.0))
            .take_while(|&f| f <= 20_000.0)
            .collect();
        let magnitude: Vec<f64> = freqs
            .iter()
            .map(|&f| 2.0 * (-0.5 * ((f / 4_000.0).log2() / 0.35).powi(2)).exp())
            .collect();
        assert!(
            detect_canal_resonance(&freqs, &magnitude, CanalPeakConfig::default())
                .unwrap()
                .is_none(),
            "a 2 dB bump is below the 3 dB prominence gate"
        );
    }

    struct SimulatedListener {
        preferred_db: f64,
        deadband_db: f64,
    }

    impl SimulatedListener {
        fn judge(&self, trial: Trial) -> Judgment {
            let delta = trial.gain_db - self.preferred_db;
            if delta > self.deadband_db {
                Judgment::FirstLouder
            } else if delta < -self.deadband_db {
                Judgment::SecondLouder
            } else {
                Judgment::Equal
            }
        }
    }

    fn run_tuner(listener: &SimulatedListener) -> (Vec<f64>, Option<f64>, TunerState) {
        let mut tuner = CanalPeakTuner::new(CanalTunerConfig::default()).unwrap();
        let mut gains = Vec::new();
        loop {
            match tuner.state() {
                TunerState::Converged { .. } | TunerState::Exhausted { .. } => break,
                _ => {}
            }
            let trial = tuner.trial().unwrap();
            gains.push(trial.gain_db);
            tuner.submit(listener.judge(trial)).unwrap();
            assert!(gains.len() < 64, "tuner did not terminate");
        }
        (gains, tuner.result(), tuner.state())
    }

    #[test]
    fn hptf_tuner_converges_and_is_deterministic() {
        let listener = SimulatedListener {
            preferred_db: 5.3,
            deadband_db: 0.3,
        };
        let (gains, result, state) = run_tuner(&listener);
        let result = result.expect("converged tuner has a result");
        assert!(
            (result - 5.3).abs() <= 0.15,
            "tuner returned {result} dB for a 5.3 dB preference"
        );
        match state {
            TunerState::Converged { trials, .. } => {
                assert_eq!(trials, gains.len());
                assert!(trials <= 10, "converged in {trials} trials");
            }
            other => panic!("expected convergence, got {other:?}"),
        }

        let (second_gains, second_result, _) = run_tuner(&listener);
        assert_eq!(gains, second_gains, "trial sequence must be deterministic");
        assert_eq!(result, second_result.expect("second run converges"));
    }

    #[test]
    fn hptf_tuner_is_bounded_when_the_listener_never_agrees() {
        let config = CanalTunerConfig {
            min_gain_db: -12.0,
            max_gain_db: 12.0,
            tolerance_db: 0.25,
            max_trials: 5,
        };
        let mut tuner = CanalPeakTuner::new(config).unwrap();
        let mut rounds = 0;
        loop {
            match tuner.state() {
                TunerState::Exhausted { best_db, trials } => {
                    assert_eq!(trials, 5);
                    assert_eq!(tuner.trials(), 5);
                    assert!(best_db.abs() <= 12.0);
                    break;
                }
                TunerState::Converged { .. } => panic!("contradictory listener cannot converge"),
                _ => {
                    tuner.trial().unwrap();
                    tuner.submit(Judgment::FirstLouder).unwrap();
                }
            }
            rounds += 1;
            assert!(rounds <= 5, "max_trials was not enforced");
        }
        assert_eq!(tuner.trial().unwrap_err(), TunerError::AlreadyFinished);
        assert_eq!(
            tuner.submit(Judgment::Equal).unwrap_err(),
            TunerError::AlreadyFinished
        );
    }

    #[test]
    fn hptf_tuner_rejects_invalid_use() {
        let mut tuner = CanalPeakTuner::new(CanalTunerConfig::default()).unwrap();
        assert_eq!(
            tuner.submit(Judgment::Equal),
            Err(TunerError::NoTrialPending)
        );
        let first = tuner.trial().unwrap();
        assert_eq!(first.index, 1);
        assert_eq!(tuner.trial().unwrap(), first, "pending trial is idempotent");
        tuner.submit(Judgment::Equal).unwrap();
        assert!(tuner.trial().is_err());

        assert!(matches!(
            CanalPeakTuner::new(CanalTunerConfig {
                min_gain_db: 6.0,
                max_gain_db: 6.0,
                ..Default::default()
            }),
            Err(TunerError::InvalidConfig(_))
        ));
        assert!(matches!(
            CanalPeakTuner::new(CanalTunerConfig {
                tolerance_db: 0.0,
                ..Default::default()
            }),
            Err(TunerError::InvalidConfig(_))
        ));
        assert!(matches!(
            CanalPeakTuner::new(CanalTunerConfig {
                max_trials: 0,
                ..Default::default()
            }),
            Err(TunerError::InvalidConfig(_))
        ));
    }

    // ------------------------------------------------------------------
    // Mic-free tuner (Wave I-3)
    // ------------------------------------------------------------------

    /// 1/96-octave grid from 1 kHz to 16 kHz, dense enough that a 1/3-octave
    /// trapezoid and a uniform power mean agree to well under 0.1 dB.
    fn micfree_curve_grid() -> Vec<f64> {
        (0..)
            .map(|index| 1_000.0 * 2f64.powf(index as f64 / 96.0))
            .take_while(|&freq| freq <= 16_000.0)
            .collect()
    }

    /// Three known cochlear resonances on a flat 0 dB baseline: the synthetic
    /// "known cochlear filter in" fixture. Peak parameters are the RBJ filters
    /// used by AutoEq, so the expected response is exact.
    fn micfree_three_resonance_curve() -> (Vec<f64>, Vec<f64>) {
        let freq_hz = micfree_curve_grid();
        let filters = [
            EqFilter {
                enabled: true,
                kind: FilterKind::Peaking,
                freq_hz: 3_150.0,
                gain_db: 8.0,
                q: 2.0,
            },
            EqFilter {
                enabled: true,
                kind: FilterKind::Peaking,
                freq_hz: 6_300.0,
                gain_db: 6.0,
                q: 1.5,
            },
            EqFilter {
                enabled: true,
                kind: FilterKind::Peaking,
                freq_hz: 9_500.0,
                gain_db: 5.0,
                q: 3.0,
            },
        ];
        let biquads: Vec<Biquad> = filters
            .iter()
            .map(|filter| filter.biquad(AUTOEQ_SAMPLE_RATE).expect("fixture filter"))
            .collect();
        let magnitude_db = freq_hz
            .iter()
            .map(|&freq| {
                biquads
                    .iter()
                    .map(|biquad| {
                        biquad
                            .magnitude_db(freq, AUTOEQ_SAMPLE_RATE)
                            .expect("fixture magnitude")
                    })
                    .sum()
            })
            .collect();
        (freq_hz, magnitude_db)
    }

    /// Independent band-energy oracle: uniform power mean over the points inside
    /// the band. Deliberately not the production log-frequency trapezoid, so the
    /// band-level test cannot pass by sharing the implementation.
    fn uniform_power_band_level(freq_hz: &[f64], magnitude_db: &[f64], center_hz: f64) -> f64 {
        let low = center_hz * 2f64.powf(-1.0 / 6.0);
        let high = center_hz * 2f64.powf(1.0 / 6.0);
        let mut power = 0.0_f64;
        let mut count = 0usize;
        for (&freq, &db) in freq_hz.iter().zip(magnitude_db.iter()) {
            if freq >= low && freq <= high {
                power += 10f64.powf(db / 10.0);
                count += 1;
            }
        }
        assert!(count >= 2, "fixture band {center_hz} Hz has too few points");
        10.0 * (power / count as f64).log10()
    }

    fn run_bald_eq(session: &mut BaldEqSession, truth: &[f64]) -> Vec<(usize, f64)> {
        let beta = session.config().beta_per_db;
        let threshold = beta * session.config().deadband_db;
        let mut log = Vec::new();
        let mut rounds = 0;
        while !session.is_finished() {
            let trial = session.trial().expect("unfinished session offers a trial");
            log.push((trial.band, trial.gain_db));
            let x = beta * (trial.gain_db + truth[trial.band]);
            let judgment = if x > threshold {
                EqJudgment::BandLouder
            } else if x < -threshold {
                EqJudgment::ReferenceLouder
            } else {
                EqJudgment::Equal
            };
            session.submit(judgment).expect("pending trial accepts");
            rounds += 1;
            assert!(
                rounds <= session.config().max_trials,
                "session overran its budget"
            );
        }
        log
    }

    #[test]
    fn micfree_band_levels_measure_power_and_reject_bad_bands() {
        let freq_hz = micfree_curve_grid();
        let flat = vec![0.0_f64; freq_hz.len()];
        let levels = band_levels_db(&freq_hz, &flat, &BANDS_HZ, 1.0 / 3.0).unwrap();
        for (band, &level) in levels.iter().enumerate() {
            assert!(
                level.abs() < 1e-9,
                "flat 0 dB curve must read 0 dB in band {band}, got {level}"
            );
        }

        // A +10 dB plateau covering exactly the 2 kHz band: that band reads it,
        // the neighbours only see the tiny nominal-centre overlap.
        let plateau: Vec<f64> = freq_hz
            .iter()
            .map(|&freq| {
                if (2_000.0 * 2f64.powf(-1.0 / 6.0)..=2_000.0 * 2f64.powf(1.0 / 6.0))
                    .contains(&freq)
                {
                    10.0
                } else {
                    0.0
                }
            })
            .collect();
        let levels = band_levels_db(&freq_hz, &plateau, &BANDS_HZ, 1.0 / 3.0).unwrap();
        assert!(
            levels[0] > 9.5,
            "the 2 kHz band must read the plateau, got {:.3} dB",
            levels[0]
        );
        // The nominal 2.5 kHz band starts at 2227 Hz, inside the plateau's 2245 Hz
        // top edge, so it leaks ~1.2 dB by construction; the next band is clear.
        assert!(
            levels[1] < 2.0,
            "the 2.5 kHz band must stay near 0 dB, got {:.3} dB",
            levels[1]
        );
        assert!(
            levels[2].abs() < 1e-9,
            "the 3.15 kHz band is outside the plateau, got {:.3} dB",
            levels[2]
        );

        assert!(band_levels_db(&freq_hz[..2], &flat, &BANDS_HZ, 1.0 / 3.0).is_err());
        assert!(band_levels_db(&freq_hz, &flat[..10], &BANDS_HZ, 1.0 / 3.0).is_err());
        assert!(band_levels_db(&freq_hz, &flat, &BANDS_HZ, 0.0).is_err());
        assert!(band_levels_db(&freq_hz, &flat, &[3_000.0, 2_000.0], 1.0 / 3.0).is_err());
    }

    #[test]
    fn micfree_known_three_resonance_filter_yields_expected_band_targets() {
        let (freq_hz, magnitude_db) = micfree_three_resonance_curve();
        let levels = band_levels_db(&freq_hz, &magnitude_db, &BANDS_HZ, 1.0 / 3.0).unwrap();
        for (band, &center) in BANDS_HZ.iter().enumerate() {
            let oracle = uniform_power_band_level(&freq_hz, &magnitude_db, center);
            assert!(
                (levels[band] - oracle).abs() < 0.15,
                "band {band}: trapezoid {:.3} dB vs uniform power mean {:.3} dB",
                levels[band],
                oracle
            );
        }

        let targets =
            band_targets_db(&freq_hz, &magnitude_db, &BandTargetConfig::default()).unwrap();
        assert_eq!(targets[0], 0.0, "the reference band has a zero target");
        assert!(
            targets.iter().all(|&target| target <= 1e-12),
            "the default target is cut-only: {targets:?}"
        );
        assert!(targets[2] < -5.5, "3.15 kHz target {:.2} dB", targets[2]);
        assert!(targets[5] < -4.0, "6.3 kHz target {:.2} dB", targets[5]);
        assert!(targets[7] < -3.0, "10 kHz target {:.2} dB", targets[7]);
        for band in 1..BANDS_HZ.len() {
            let expected = (levels[0] - levels[band]).clamp(-18.0, 0.0);
            assert!(
                (targets[band] - expected).abs() < 1e-12,
                "band {band} target must be the clamped reference-minus-level gain"
            );
        }
    }

    #[test]
    fn micfree_bald_eq_converges_on_a_known_cochlea() {
        let (freq_hz, magnitude_db) = micfree_three_resonance_curve();
        let targets =
            band_targets_db(&freq_hz, &magnitude_db, &BandTargetConfig::default()).unwrap();
        // The listener's true band deviation is the negative of the target gain.
        let truth: Vec<f64> = targets.iter().map(|&target| -target).collect();

        let config = BaldEqConfig {
            max_trials: 40,
            ..BaldEqConfig::default()
        };
        let mut session = BaldEqSession::new(config.clone()).unwrap();
        assert_eq!(
            session.confidence(),
            0.0,
            "a uniform prior has zero confidence"
        );
        let log = run_bald_eq(&mut session, &truth);
        let recovered = session.targets_db();
        eprintln!(
            "BALD-EQ after {} trials ({} distinct (band,gain) probes): targets {:?}",
            session.trials(),
            log.len(),
            recovered
        );
        for band in 1..BANDS_HZ.len() {
            assert!(
                (recovered[band] - targets[band]).abs() <= 0.75,
                "band {band}: recovered {:+.3} dB, expected {:+.3} dB",
                recovered[band],
                targets[band]
            );
        }
        assert_eq!(recovered[0], 0.0);
        assert!(
            session.confidence() > 0.75,
            "posterior confidence {:.3}",
            session.confidence()
        );

        // Deterministic: the same listener replays the same trial sequence.
        let mut replay = BaldEqSession::new(config).unwrap();
        let second_log = run_bald_eq(&mut replay, &truth);
        assert_eq!(log, second_log, "BALD selection must be deterministic");
        let replayed = replay.targets_db();
        for band in 0..BANDS_HZ.len() {
            assert!(
                (replayed[band] - recovered[band]).abs() < 1e-12,
                "replay changed band {band}: {} vs {}",
                replayed[band],
                recovered[band]
            );
        }
    }

    #[test]
    fn micfree_center_lock_recovers_the_per_band_trim() {
        // True required right-channel trims from a synthetic L/R imbalance.
        let truth = [0.6, -1.2, 1.8, 2.4, -2.1, 3.2, -1.4, 0.9];
        let deadband_db = 0.2;
        let mut sweep = CenterLockSweep::new(CenterLockConfig::default()).unwrap();
        let mut rounds = 0;
        while !sweep.is_finished() {
            let trial = sweep.trial().expect("unfinished sweep offers a trial");
            let delta = trial.right_trim_db - truth[trial.band];
            let judgment = if delta > deadband_db {
                LockJudgment::RightLouder
            } else if delta < -deadband_db {
                LockJudgment::LeftLouder
            } else {
                LockJudgment::Centered
            };
            sweep.submit(judgment).expect("pending trial accepts");
            rounds += 1;
            assert!(rounds <= 8 * 10, "sweep overran its budget");
        }
        let result = sweep.result_db().expect("a finished sweep has a result");
        for (band, &expected) in truth.iter().enumerate() {
            assert!(
                (result[band] - expected).abs() <= 0.25,
                "band {band}: trim {:.3} dB, expected {:.3} dB",
                result[band],
                expected
            );
        }
        assert!(sweep.trial().is_err(), "a finished sweep refuses trials");
        assert_eq!(
            sweep.submit(LockJudgment::Centered).unwrap_err(),
            TunerError::AlreadyFinished
        );

        // Determinism.
        let mut replay = CenterLockSweep::new(CenterLockConfig::default()).unwrap();
        let mut replay_result = Vec::new();
        while !replay.is_finished() {
            let trial = replay.trial().unwrap();
            let delta = trial.right_trim_db - truth[trial.band];
            let judgment = if delta > deadband_db {
                LockJudgment::RightLouder
            } else if delta < -deadband_db {
                LockJudgment::LeftLouder
            } else {
                LockJudgment::Centered
            };
            replay.submit(judgment).unwrap();
        }
        replay_result.extend(replay.result_db().unwrap());
        assert_eq!(replay_result, result);
    }

    #[test]
    fn micfree_center_lock_is_bounded_with_a_contradictory_listener() {
        let config = CenterLockConfig {
            max_trials_per_band: 4,
            ..CenterLockConfig::default()
        };
        let mut sweep = CenterLockSweep::new(config).unwrap();
        let mut rounds = 0;
        while !sweep.is_finished() {
            sweep.trial().unwrap();
            sweep.submit(LockJudgment::LeftLouder).unwrap();
            rounds += 1;
            assert!(rounds <= 8 * 4, "per-band budget was not enforced");
        }
        assert_eq!(sweep.trials(), 8 * 4);
        assert_eq!(sweep.band_trials(), &[4usize; 8]);
        for trim in sweep.result_db().unwrap() {
            assert!(trim.is_finite() && (-12.0..=12.0).contains(&trim));
        }
        assert_eq!(sweep.trial().unwrap_err(), TunerError::AlreadyFinished);
    }

    #[test]
    fn micfree_hunter_cuts_known_peaks_and_never_boosts() {
        let (freq_hz, magnitude_db) = micfree_three_resonance_curve();
        let targets =
            band_targets_db(&freq_hz, &magnitude_db, &BandTargetConfig::default()).unwrap();
        let corrections =
            peak_corrections_from_targets(&targets, &BANDS_HZ, &PeakHunterConfig::default())
                .unwrap();
        let bands: Vec<usize> = corrections.iter().map(|peak| peak.band).collect();
        assert_eq!(
            bands,
            vec![2, 5, 7],
            "the three separated resonances must be hunted, got {bands:?}"
        );
        for peak in &corrections {
            assert!(
                peak.gain_db <= 0.0,
                "a correction must never boost: {:?}",
                peak
            );
            assert!(
                (peak.gain_db - targets[peak.band]).abs() < 1e-12,
                "the cut must be the band target"
            );
            assert!((peak.q - THIRD_OCTAVE_Q).abs() < 1e-12);
            assert!((peak.freq_hz - BANDS_HZ[peak.band]).abs() < 1e-12);
        }

        // The hunter is bounded by max_peaks and honours the separation rule.
        let flat = vec![0.0_f64; BANDS_HZ.len()];
        assert!(
            peak_corrections_from_targets(&flat, &BANDS_HZ, &PeakHunterConfig::default())
                .unwrap()
                .is_empty()
        );
        let all = vec![-6.0_f64; BANDS_HZ.len()];
        let limited = peak_corrections_from_targets(
            &all,
            &BANDS_HZ,
            &PeakHunterConfig {
                max_peaks: 2,
                min_separation_bands: 2,
                ..PeakHunterConfig::default()
            },
        )
        .unwrap();
        assert_eq!(limited.len(), 2);
        assert_eq!(limited[0].band, 0);
        assert_eq!(limited[1].band, 2);
    }

    #[test]
    fn micfree_hunter_correction_reduces_the_measured_resonances() {
        let (freq_hz, magnitude_db) = micfree_three_resonance_curve();
        let targets =
            band_targets_db(&freq_hz, &magnitude_db, &BandTargetConfig::default()).unwrap();
        let corrections =
            peak_corrections_from_targets(&targets, &BANDS_HZ, &PeakHunterConfig::default())
                .unwrap();
        let biquads: Vec<Biquad> = corrections
            .iter()
            .map(|peak| {
                EqFilter {
                    enabled: true,
                    kind: FilterKind::Peaking,
                    freq_hz: peak.freq_hz,
                    gain_db: peak.gain_db,
                    q: peak.q,
                }
                .biquad(AUTOEQ_SAMPLE_RATE)
                .expect("correction filter")
            })
            .collect();
        let corrected: Vec<f64> = freq_hz
            .iter()
            .enumerate()
            .map(|(index, &freq)| {
                magnitude_db[index]
                    + biquads
                        .iter()
                        .map(|biquad| {
                            biquad
                                .magnitude_db(freq, AUTOEQ_SAMPLE_RATE)
                                .expect("correction magnitude")
                        })
                        .sum::<f64>()
            })
            .collect();
        let before = band_levels_db(&freq_hz, &magnitude_db, &BANDS_HZ, 1.0 / 3.0).unwrap();
        let after = band_levels_db(&freq_hz, &corrected, &BANDS_HZ, 1.0 / 3.0).unwrap();
        for peak in &corrections {
            let deviation_before = (before[peak.band] - before[0]).abs();
            let deviation_after = (after[peak.band] - after[0]).abs();
            assert!(
                deviation_after < 0.5 * deviation_before,
                "band {} deviation only moved {:.2} -> {:.2} dB",
                peak.band,
                deviation_before,
                deviation_after
            );
        }
        for band in 0..BANDS_HZ.len() {
            let before_db = before[band] - before[0];
            let after_db = after[band] - after[0];
            assert!(
                after_db <= before_db + 0.25,
                "band {band} got louder under the cut: {before_db:.2} -> {after_db:.2} dB"
            );
        }
    }

    fn micfree_seating_curves() -> Vec<SeatingCurve> {
        let freq_hz: Vec<f64> = (0..)
            .map(|index| 20.0 * 2f64.powf(index as f64 / 24.0))
            .take_while(|&freq| freq <= 20_000.0)
            .collect();
        // Five reseatings: the 6.3 kHz bump moves between +4 and +7 dB, and one
        // seating has a 3 kHz dip.
        let bumps = [4.0_f64, 5.0, 7.0, 6.0, 5.0];
        bumps
            .iter()
            .enumerate()
            .map(|(seating, &bump)| {
                let magnitude_db = freq_hz
                    .iter()
                    .map(|&freq| {
                        let d = (freq / 6_300.0).log2();
                        let peak = bump * (-0.5 * (d / 0.20).powi(2)).exp();
                        let dip = if seating == 2 {
                            -2.0 * (-0.5 * ((freq / 3_000.0).log2() / 0.25).powi(2)).exp()
                        } else {
                            0.0
                        };
                        peak + dip
                    })
                    .collect();
                SeatingCurve {
                    freq_hz: freq_hz.clone(),
                    magnitude_db,
                }
            })
            .collect()
    }

    #[test]
    fn micfree_multi_seating_inverts_the_upper_envelope_and_never_boosts() {
        let curves = micfree_seating_curves();
        let mut wizard = MultiSeatingWizard::new(MultiSeatingConfig::default()).unwrap();
        assert!(wizard.inversion().is_none());
        assert_eq!(wizard.remaining(), 5);
        for (index, curve) in curves.iter().enumerate() {
            let recorded = wizard.add_seating(curve).unwrap();
            assert_eq!(recorded, index + 1);
            assert_eq!(wizard.is_complete(), recorded == 5);
        }
        assert!(wizard.is_complete());
        assert_eq!(wizard.remaining(), 0);
        let inversion = wizard.inversion().unwrap();
        assert_eq!(inversion.seatings, 5);
        assert_eq!(inversion.freq_hz.len(), inversion.envelope_db.len());
        assert_eq!(inversion.freq_hz.len(), inversion.correction_db.len());

        // The envelope is the pointwise maximum of every seating, not the median.
        for (bin, &envelope) in inversion.envelope_db.iter().enumerate() {
            let maximum = curves
                .iter()
                .map(|curve| {
                    let f = inversion.freq_hz[bin];
                    // Resample the fixture the same way the wizard did.
                    let upper = curve.freq_hz.partition_point(|&x| x < f);
                    if upper == 0 {
                        curve.magnitude_db[0]
                    } else if upper >= curve.freq_hz.len() {
                        curve.magnitude_db[curve.magnitude_db.len() - 1]
                    } else {
                        let f0 = curve.freq_hz[upper - 1];
                        let f1 = curve.freq_hz[upper];
                        let t = ((f.ln() - f0.ln()) / (f1.ln() - f0.ln())).clamp(0.0, 1.0);
                        curve.magnitude_db[upper - 1]
                            + t * (curve.magnitude_db[upper] - curve.magnitude_db[upper - 1])
                    }
                })
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(
                (envelope - maximum).abs() < 0.05,
                "bin {bin} envelope {envelope:.3} dB vs max {maximum:.3} dB"
            );
        }

        // Masiero–Fels: the inversion never boosts, and no seating ends above the
        // flat 0 dB target once the correction is applied.
        let mut clipped = 0usize;
        for &correction in &inversion.correction_db {
            assert!(correction <= 1e-12, "the inversion boosted {correction} dB");
            if correction < -1e-9 {
                clipped += 1;
            }
        }
        assert!(clipped > 0, "the fixture's peaks must be cut");
        for (bin, &envelope) in inversion.envelope_db.iter().enumerate() {
            assert!(
                envelope + inversion.correction_db[bin] <= 1e-9,
                "seating envelope stayed above target after correction at bin {bin}"
            );
        }

        // After the last expected seating the wizard refuses another one.
        let extra = curves[0].clone();
        assert!(wizard.add_seating(&extra).is_err());
    }

    #[test]
    fn micfree_rejects_invalid_configs() {
        assert!(
            BaldEqSession::new(BaldEqConfig {
                reference_band: 9,
                ..BaldEqConfig::default()
            })
            .is_err()
        );
        assert!(
            BaldEqSession::new(BaldEqConfig {
                gain_step_db: 0.0,
                ..BaldEqConfig::default()
            })
            .is_err()
        );
        assert!(
            BaldEqSession::new(BaldEqConfig {
                max_trials: 0,
                ..BaldEqConfig::default()
            })
            .is_err()
        );

        assert!(
            CenterLockSweep::new(CenterLockConfig {
                tolerance_db: -1.0,
                ..CenterLockConfig::default()
            })
            .is_err()
        );
        assert!(
            CenterLockSweep::new(CenterLockConfig {
                bands_hz: Vec::new(),
                ..CenterLockConfig::default()
            })
            .is_err()
        );

        assert!(
            peak_corrections_from_targets(&[0.0; 9], &BANDS_HZ[..8], &PeakHunterConfig::default())
                .is_err()
        );
        assert!(
            peak_corrections_from_targets(
                &[0.0; 9],
                &BANDS_HZ,
                &PeakHunterConfig {
                    max_peaks: 0,
                    ..PeakHunterConfig::default()
                }
            )
            .is_err()
        );

        assert!(
            MultiSeatingWizard::new(MultiSeatingConfig {
                expected_seatings: 1,
                ..MultiSeatingConfig::default()
            })
            .is_err()
        );
        assert!(
            MultiSeatingWizard::new(MultiSeatingConfig {
                boost_limit_db: -1.0,
                ..MultiSeatingConfig::default()
            })
            .is_err()
        );
    }

    /// `wrap_phase` documents the half-open range `[-π, π)`: `+π` maps onto
    /// the included lower end, and `-π` is a fixed point.
    #[test]
    fn wrap_phase_range_is_half_open_at_minus_pi() {
        use super::measurement::wrap_phase;
        use std::f64::consts::PI;
        assert_eq!(wrap_phase(PI), -PI);
        assert_eq!(wrap_phase(-PI), -PI);
        assert_eq!(wrap_phase(0.0), 0.0);
        assert!((wrap_phase(0.25 * PI) - 0.25 * PI).abs() < 1e-12);
        assert!((wrap_phase(-0.25 * PI) + 0.25 * PI).abs() < 1e-12);
    }

    // ------------------------------------------------------------------
    // Task 1: PCHIP profile interpolation + measurement ensembles
    // ------------------------------------------------------------------

    #[test]
    fn hptf_profile_interpolation_is_fritsch_carlson_pchip() {
        use super::measurement::interpolate_log_freq;
        let freqs = [100.0, 220.0, 480.0, 1000.0, 2400.0];
        let vals = [0.0, 5.0, 5.5, -1.0, 2.0];
        let pchip = crate::pchip::Pchip::new(&freqs, &vals);
        for &f in &[130.0, 300.0, 700.0, 1500.0, 2100.0] {
            let got = interpolate_log_freq(&freqs, &vals, f).unwrap();
            let want = pchip.eval(f);
            assert!((got - want).abs() < 1e-12, "f={f}: {got} != PCHIP {want}");
        }
        // The old piecewise-linear rule disagrees in the interior, so this
        // discriminates the wiring: `ABRAS_SABOTAGE_PCHIP_LINEAR` turns it red.
        let f = 150.0_f64;
        let t = ((f.ln() - freqs[0].ln()) / (freqs[1].ln() - freqs[0].ln())).clamp(0.0, 1.0);
        let linear = vals[0] + t * (vals[1] - vals[0]);
        let got = interpolate_log_freq(&freqs, &vals, f).unwrap();
        assert!(
            (got - linear).abs() > 1e-3,
            "PCHIP and piecewise-linear coincide at {f} Hz ({got}); the test cannot discriminate"
        );
    }

    #[test]
    fn ensemble_csv_imports_autoeq_export_with_last_write_wins() {
        use super::ensemble::parse_measurement_ensemble_csv;
        let text = "# AutoEQ-style export\n\
                    \"frequency\",\"sample 1\",\"sample 2\"\n\
                    1000,0.0,3.0\n\
                    2000,6.0,9.0\n\
                    1000,1.0,4.0\n";
        let e = parse_measurement_ensemble_csv(text).unwrap();
        assert_eq!(e.count(), 2);
        assert_eq!(e.freq_hz, vec![1000.0, 2000.0]);
        assert_eq!(e.curves_db[0], vec![1.0, 6.0], "later 1 kHz row wins");
        assert_eq!(e.curves_db[1], vec![4.0, 9.0]);
        assert_eq!(
            e.curve_points(1).unwrap(),
            vec![(1000.0, 4.0), (2000.0, 9.0)]
        );
        assert!(e.curve_points(2).is_none());
    }

    #[test]
    fn ensemble_csv_rejects_malformed_exports() {
        use super::ensemble::parse_measurement_ensemble_csv;
        assert!(parse_measurement_ensemble_csv("").is_err());
        assert!(parse_measurement_ensemble_csv("frequency,sample 1\n1000,0\n").is_err());
        assert!(parse_measurement_ensemble_csv("frequency,sample 1\n1000,x\n2000,0\n").is_err());
        assert!(parse_measurement_ensemble_csv("frequency,sample 1\n-5,0\n2000,0\n").is_err());
        assert!(parse_measurement_ensemble_csv("frequency\n1000\n2000\n").is_err());
    }

    #[test]
    fn ensemble_csv_refuses_zero_frequency_with_the_positive_contract() {
        use super::HptfError;
        use super::ensemble::parse_measurement_ensemble_csv;
        let error = parse_measurement_ensemble_csv("frequency,raw\n0,0\n20000,1\n").unwrap_err();
        assert!(
            matches!(error, HptfError::InvalidFrequency(hz) if hz == 0.0),
            "{error:?}"
        );
        let message = error.to_string();
        assert!(message.contains("must be finite and > 0"), "{message}");
        assert!(!message.contains(">= 0"), "{message}");
    }

    #[test]
    fn squiglink_tsv_imports_the_headerless_export() {
        use super::ensemble::parse_squiglink_tsv;
        let text = "20.000000\t85.500000\n\
                    1000.000000\t90.250000\n\
                    1000.000000\t91.000000\n\
                    20000.000000\t80.125000\n";
        let e = parse_squiglink_tsv(text).unwrap();
        assert_eq!(e.count(), 1, "one Squiglink file is one channel");
        assert_eq!(e.freq_hz, vec![20.0, 1000.0, 20000.0]);
        assert_eq!(
            e.curves_db[0],
            vec![85.5, 91.0, 80.125],
            "later 1 kHz row wins"
        );
    }

    /// The real acceptance rule is the frontend's own `tsvParse`
    /// (`squiglink/lab` `config.js:84-89`): headers, `*` comments and
    /// `saved`/`peak` footers are skipped; whitespace or comma separates the
    /// first two numeric tokens; extra columns are ignored.
    #[test]
    fn squiglink_tsv_imports_real_database_exports_and_skips_their_headers() {
        use super::ensemble::parse_squiglink_tsv;
        let text = "\n\
                    Frequency\tdB\tUnweighted\n\
                    19.5\t56.6 \n\
                    20.1\t57.1\n\
                    * REW comment 20 20000\n\
                    saved\t--/-/--, --:-- AM\n\
                    peak\t0.0Hz\n\
                    1000, 90.0\n\
                    1000 91.0\n\
                    20000\t80.0\n";
        let e = parse_squiglink_tsv(text).expect("real database export");
        assert_eq!(e.freq_hz, vec![19.5, 20.1, 1000.0, 20000.0]);
        assert_eq!(
            e.curves_db[0],
            vec![56.6, 57.1, 91.0, 80.0],
            "later 1 kHz row wins"
        );
    }

    #[test]
    fn squiglink_tsv_rejects_bad_values_and_accepts_extra_columns() {
        use super::ensemble::parse_squiglink_tsv;
        let err = |text: &str| parse_squiglink_tsv(text).unwrap_err().to_string();
        assert!(err("20\t85\n").contains("at least two data rows"));
        // Extra columns are ignored, exactly as the frontend slices the first two.
        assert_eq!(
            parse_squiglink_tsv("20\t85\t0\n20000\t80\t0\n")
                .expect("three columns are accepted")
                .count(),
            1
        );
        // AudioTool's comma separator is part of the real acceptance rule.
        assert!(parse_squiglink_tsv("20,85\n20000,80\n").is_ok());
        // A numeric frequency with no numeric level is a data error, not a header.
        assert!(err("20\tlevel\n20000\t80\n").contains("non-numeric"));
        assert!(err("0\t85\n20000\t80\n").contains("invalid frequency"));
        assert!(err("Frequency\tdB\nsaved\t--/--\n").contains("at least two data rows"));
        assert!(parse_squiglink_tsv("20\t85\n20000\t80\n").is_ok());
    }

    /// Build a one-curve ensemble on the given knots (test helper).
    fn ensemble_of(points: &[(f64, f64)]) -> super::ensemble::MeasurementEnsemble {
        use super::ensemble::MeasurementEnsemble;
        MeasurementEnsemble {
            freq_hz: points.iter().map(|&(f, _)| f).collect(),
            curves_db: vec![points.iter().map(|&(_, db)| db).collect()],
        }
    }

    #[test]
    fn ensemble_channel_classification_reads_real_squiglink_names() {
        use super::ensemble::EnsembleChannel;
        assert_eq!(
            EnsembleChannel::from_name("B27 L.txt"),
            EnsembleChannel::Left
        );
        assert_eq!(
            EnsembleChannel::from_name("B27 R.txt"),
            EnsembleChannel::Right
        );
        assert_eq!(
            EnsembleChannel::from_name("- R1.txt"),
            EnsembleChannel::Right,
            "a Squiglink reseating file"
        );
        assert_eq!(
            EnsembleChannel::from_name("--A R5.txt"),
            EnsembleChannel::Right
        );
        // Catalogue labels end with the ear token after a host full of dots
        // (`MeasurementRef::label`); the dots must not be read as a file
        // extension.
        assert_eq!(
            EnsembleChannel::from_name("B27 · crinacle.squig.link · crinacle.squig.link · L"),
            EnsembleChannel::Left
        );
        assert_eq!(
            EnsembleChannel::from_name("B27 · crinacle.squig.link · crinacle.squig.link · R2"),
            EnsembleChannel::Right
        );
        assert_eq!(
            EnsembleChannel::from_name("/data/HD 600 Left.txt"),
            EnsembleChannel::Left
        );
        assert_eq!(
            EnsembleChannel::from_name("headphone_l.csv"),
            EnsembleChannel::Left
        );
        assert_eq!(
            EnsembleChannel::from_name("HD 600 [1].txt"),
            EnsembleChannel::Unspecified,
            "a sample number is not a channel"
        );
        assert_eq!(
            EnsembleChannel::from_name("Hifiman RE600.txt"),
            EnsembleChannel::Unspecified,
            "an `R` inside a model token is not a channel"
        );
        assert_eq!(EnsembleChannel::from_name(""), EnsembleChannel::Unspecified);
    }

    /// Sabotage leg: `ABRAS_SABOTAGE_MULTI_ENSEMBLE=1` makes every import replace
    /// the previous ensemble, so the file counts here drop to one. Restore by
    /// unsetting the switch.
    #[test]
    fn multi_ensemble_groups_n_files_and_reports_per_channel_sigma() {
        use super::ensemble::{EnsembleChannel, EnsembleMode, MultiEnsemble};
        let mut multi = MultiEnsemble::new();
        multi.push_file(
            "B27 L.txt",
            EnsembleChannel::Left,
            ensemble_of(&[(20.0, 0.0), (20_000.0, 0.0)]),
        );
        multi.push_file(
            "B27 L reseat.txt",
            EnsembleChannel::Left,
            ensemble_of(&[(20.0, 10.0), (20_000.0, 10.0)]),
        );
        multi.push_file(
            "B27 R.txt",
            EnsembleChannel::Right,
            ensemble_of(&[(20.0, 5.0), (20_000.0, 5.0)]),
        );
        assert_eq!(multi.file_count(), 3, "three files accumulate");
        assert_eq!(multi.count(), 3);
        assert_eq!(multi.rows(), 2);
        let grid = [20.0, 20_000.0];
        let stats = multi
            .analyze(&grid, None, EnsembleMode::Rms)
            .expect("stats");
        assert_eq!(stats.overall.count, 3);
        assert_eq!(stats.per_channel.len(), 2, "Left and Right only");
        let left = &stats.per_channel[0];
        assert_eq!(left.channel, EnsembleChannel::Left);
        assert_eq!(left.files, 2);
        assert_eq!(left.curves, 2);
        // Left reseatings 0 and 10 dB: median 5, MAD 5, sigma_r = 1.4826 * 5.
        for sigma in &left.stats.sigma_r_db {
            assert!((sigma - 1.4826 * 5.0).abs() < 1e-12);
        }
        let right = &stats.per_channel[1];
        assert_eq!(right.channel, EnsembleChannel::Right);
        assert_eq!(right.files, 1);
        assert!(
            right.stats.sigma_r_db.iter().all(|sigma| *sigma == 0.0),
            "one curve has no spread"
        );
        // Combined: 0, 10, 5 -> median 5, MAD 5.
        assert!((stats.overall.sigma_r_db[0] - 1.4826 * 5.0).abs() < 1e-12);
    }

    #[test]
    fn multi_ensemble_reimport_replaces_instead_of_doubling() {
        use super::ensemble::{EnsembleChannel, EnsembleMode, MultiEnsemble};
        let mut multi = MultiEnsemble::new();
        multi.push_file(
            "same.txt",
            EnsembleChannel::Unspecified,
            ensemble_of(&[(20.0, 0.0), (20_000.0, 0.0)]),
        );
        multi.push_file(
            "other.txt",
            EnsembleChannel::Right,
            ensemble_of(&[(20.0, 5.0), (20_000.0, 5.0)]),
        );
        assert_eq!(multi.file_count(), 2);
        // Re-importing the same source replaces that member; it never doubles.
        multi.push_file(
            "same.txt",
            EnsembleChannel::Left,
            ensemble_of(&[(20.0, 1.0), (20_000.0, 1.0)]),
        );
        assert_eq!(
            multi.file_count(),
            2,
            "same source replaces, never duplicates"
        );
        assert_eq!(multi.members[0].channel, EnsembleChannel::Left);
        assert_eq!(multi.members[0].ensemble.curves_db[0], vec![1.0, 1.0]);
        let stats = multi
            .analyze(&[20.0, 20_000.0], None, EnsembleMode::Median)
            .expect("stats");
        assert_eq!(stats.overall.count, 2);
    }

    /// Sabotage leg: `ABRAS_SABOTAGE_ENSEMBLE_RIG=1` bypasses the gate, so the
    /// mixed-rig refusal below goes red (the second file lands). Restore by
    /// unsetting the switch.
    #[test]
    fn multi_ensemble_refuses_a_file_from_a_different_rig() {
        use super::ensemble::{EnsembleChannel, EnsembleMode, MeasurementRig, MultiEnsemble};
        let mut multi = MultiEnsemble::new();
        multi
            .push_file_with_rig(
                "B27 L.txt",
                EnsembleChannel::Left,
                MeasurementRig::new(
                    "GRAS 45BC-10",
                    "crinacle.squig.link",
                    EnsembleChannel::Left,
                    None,
                ),
                ensemble_of(&[(20.0, 0.0), (20_000.0, 0.0)]),
            )
            .expect("the first file fixes the rig");
        let refusal = multi
            .push_file_with_rig(
                "B27 R.txt",
                EnsembleChannel::Right,
                MeasurementRig::new("711", "oratory1990", EnsembleChannel::Right, None),
                ensemble_of(&[(20.0, 5.0), (20_000.0, 5.0)]),
            )
            .expect_err("a different fixture must be refused");
        assert_eq!(refusal.incoming_source, "B27 R.txt");
        assert_eq!(refusal.existing_rig.fixture, "GRAS 45BC-10");
        assert_eq!(refusal.incoming_rig.fixture, "711");
        let message = refusal.to_string();
        assert!(
            message.contains("GRAS 45BC-10 @ crinacle.squig.link"),
            "{message}"
        );
        assert!(message.contains("711 @ oratory1990"), "{message}");
        assert_eq!(
            multi.file_count(),
            1,
            "the refusal leaves the ensemble untouched"
        );
        assert_eq!(
            multi.rig.as_ref().map(|rig| rig.fixture.as_str()),
            Some("GRAS 45BC-10")
        );
        // Ear and reseating differ freely: same fixture and setup accumulate.
        multi
            .push_file_with_rig(
                "B27 R2.txt",
                EnsembleChannel::Right,
                MeasurementRig::new(
                    "GRAS 45BC-10",
                    "crinacle.squig.link",
                    EnsembleChannel::Right,
                    Some(2),
                ),
                ensemble_of(&[(20.0, 5.0), (20_000.0, 5.0)]),
            )
            .expect("same rig, other ear and reseating");
        assert_eq!(multi.file_count(), 2);
        assert_eq!(
            multi.members[1].rig.reseat,
            Some(2),
            "the member keeps its own ear/reseating"
        );
        // Replacing a member with a file from another rig is refused too.
        assert!(
            multi
                .push_file_with_rig(
                    "B27 L.txt",
                    EnsembleChannel::Left,
                    MeasurementRig::new("711", "oratory1990", EnsembleChannel::Left, None),
                    ensemble_of(&[(20.0, 1.0), (20_000.0, 1.0)]),
                )
                .is_err()
        );
        assert_eq!(multi.members[0].ensemble.curves_db[0], vec![0.0, 0.0]);
        let stats = multi
            .analyze(&[20.0, 20_000.0], None, EnsembleMode::Rms)
            .expect("stats");
        assert_eq!(stats.per_channel.len(), 2);
    }

    #[test]
    fn multi_ensemble_refuses_an_unverifiable_rig_mix() {
        use super::ensemble::{EnsembleChannel, MeasurementRig, MultiEnsemble};
        let mut multi = MultiEnsemble::new();
        multi.push_file(
            "local.csv",
            EnsembleChannel::Unspecified,
            ensemble_of(&[(20.0, 0.0), (20_000.0, 0.0)]),
        );
        let refusal = multi
            .push_file_with_rig(
                "B27 L.txt",
                EnsembleChannel::Left,
                MeasurementRig::new(
                    "GRAS 45BC-10",
                    "crinacle.squig.link",
                    EnsembleChannel::Left,
                    None,
                ),
                ensemble_of(&[(20.0, 5.0), (20_000.0, 5.0)]),
            )
            .expect_err("a stated rig cannot be verified against an unstated one");
        assert!(refusal.to_string().contains("cannot be mixed"));
        assert!(refusal.existing_rig.is_unstated());
        assert_eq!(multi.file_count(), 1);
        // Two unstated files still combine: a plain local import keeps working.
        multi.push_file(
            "local2.csv",
            EnsembleChannel::Unspecified,
            ensemble_of(&[(20.0, 1.0), (20_000.0, 1.0)]),
        );
        assert_eq!(multi.file_count(), 2);
        let rig = MeasurementRig::default();
        assert!(rig.is_unstated());
        assert_eq!(rig.label(), " @ ");
        assert!(rig.same_rig(&MeasurementRig::default()));
        assert!(!rig.same_rig(&MeasurementRig::new("711", "", EnsembleChannel::Left, None)));
    }

    #[test]
    fn ensemble_stats_use_power_rms_and_mad_sigma() {
        use super::ensemble::{EnsembleMode, analyze_ensemble};
        let a = vec![(1000.0, 0.0), (2000.0, 0.0)];
        let b = vec![(1000.0, 6.020599913279624), (2000.0, 6.020599913279624)];
        let grid = [1000.0, 2000.0];
        let stats = analyze_ensemble(&[a.clone(), b.clone()], &grid, EnsembleMode::Rms).unwrap();
        assert_eq!(stats.count, 2);
        for bin in 0..2 {
            assert!((stats.mean_db[bin] - 3.010299956639812).abs() < 1e-12);
            assert!((stats.median_db[bin] - 3.010299956639812).abs() < 1e-12);
            // 10 log10((1 + 4)/2) = 3.9794 dB, not the dB mean 3.0103 dB.
            assert!((stats.rms_db[bin] - 3.979400086720376).abs() < 1e-12);
            assert!((stats.sigma_r_db[bin] - 4.463070715714185).abs() < 1e-12);
            assert_eq!(stats.safe_db[bin], stats.rms_db[bin]);
        }
        let avg = analyze_ensemble(&[a, b], &grid, EnsembleMode::Average).unwrap();
        assert!((avg.safe_db[0] - 3.010299956639812).abs() < 1e-12);
    }

    // ------------------------------------------------------------------
    // HyprEQ ensemble-mode port (commit 4bc0ceae, v1.0.1)
    // ------------------------------------------------------------------

    /// Parity fixture shared by the checked-in expected vectors below. Every
    /// curve has knots exactly on the analysis grid, so PCHIP returns its
    /// nodes and the comparison isolates the ensemble statistics.
    fn hypr_eq_parity_ensemble() -> (Vec<Vec<(f64, f64)>>, Vec<f64>) {
        let grid = vec![100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0];
        let levels: [[f64; 7]; 6] = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0],
            [-3.0, 1.5, -0.5, 2.5, -1.5, 0.5, -2.5],
            [0.5, 0.5, -20.0, 0.5, 0.5, 0.5, 0.5],
            [2.0, -1.0, 0.0, 4.0, -3.0, 1.0, 0.0],
            [-1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0],
        ];
        let curves = levels
            .iter()
            .map(|row| grid.iter().copied().zip(row.iter().copied()).collect())
            .collect();
        (curves, grid)
    }

    /// Parity: the expected RMS curve is HyprEQ's own output, produced by the
    /// harness in `target/agent-logs/spec-audit/hptf-port/parity-harness`
    /// (log `hypr-eq-parity.log` beside it; that tree is untracked scratch
    /// because `target/` is gitignored — rerun with
    /// `CARGO_TARGET_DIR=/mnt/aosp/Projects/HyprEQ/target cargo run --offline`)
    /// against HyprEQ `4bc0ceae3eeddb973327ee7402370affb7386981`.
    #[test]
    fn ensemble_rms_curve_matches_the_hypr_eq_fixture() {
        use super::ensemble::{EnsembleMode, analyze_ensemble};
        let (curves, grid) = hypr_eq_parity_ensemble();
        let expected_rms = [
            0.18516905754323454,
            -0.02916534713663088,
            0.11107757810680852,
            1.145159909058152,
            0.8444265476713122,
            -0.1816999870763374,
            2.198968861855536,
        ];
        let stats = analyze_ensemble(&curves, &grid, EnsembleMode::Rms).expect("rms stats");
        assert_eq!(stats.count, 6);
        for (bin, &expected) in expected_rms.iter().enumerate() {
            assert!(
                (stats.rms_db[bin] - expected).abs() < 1e-12,
                "rms bin {bin}: {} vs HyprEQ {expected}",
                stats.rms_db[bin]
            );
            assert_eq!(stats.safe_db[bin], stats.rms_db[bin]);
        }
    }

    /// Parity: median/MAD and the upper-variance envelope, same HyprEQ fixture.
    #[test]
    fn ensemble_upper_variance_matches_the_hypr_eq_fixture() {
        use super::ensemble::{EnsembleMode, UPPER_VARIANCE_DEFAULT_ALPHA, analyze_ensemble};
        let (curves, grid) = hypr_eq_parity_ensemble();
        let expected_median = [0.25, 0.0, 0.0, 0.25, -0.5, 0.25, 0.25];
        let expected_sigma = [1.4826, 1.11195, 1.11195, 1.85325, 1.4826, 0.37065, 0.7413];
        let expected_safe = [
            2.4739,
            1.6679249999999999,
            1.6679249999999999,
            3.0298749999999997,
            1.7239,
            0.805975,
            1.36195,
        ];
        let stats = analyze_ensemble(&curves, &grid, EnsembleMode::UpperVariance { alpha: 1.5 })
            .expect("upper-variance stats");
        for bin in 0..grid.len() {
            assert!((stats.median_db[bin] - expected_median[bin]).abs() < 1e-12);
            assert!((stats.sigma_r_db[bin] - expected_sigma[bin]).abs() < 1e-12);
            assert!(
                (stats.safe_db[bin] - expected_safe[bin]).abs() < 1e-12,
                "safe bin {bin}: {} vs HyprEQ {}",
                stats.safe_db[bin],
                expected_safe[bin]
            );
            assert!(
                (stats.safe_db[bin] - (stats.median_db[bin] + 1.5 * stats.sigma_r_db[bin])).abs()
                    < 1e-12
            );
        }

        // HyprEQ's CLI resolves `--ensemble-alpha 0` to 1.0 for
        // upper-variance (`main.rs:3081-3085`); the default must be that value,
        // and the safe curve must be the α=1.0 vector HyprEQ prints.
        assert_eq!(UPPER_VARIANCE_DEFAULT_ALPHA, 1.0);
        let expected_default = [
            1.7326,
            1.11195,
            1.11195,
            2.10325,
            0.9825999999999999,
            0.6206499999999999,
            0.9913,
        ];
        let stats = analyze_ensemble(
            &curves,
            &grid,
            EnsembleMode::UpperVariance {
                alpha: UPPER_VARIANCE_DEFAULT_ALPHA,
            },
        )
        .expect("default-alpha stats");
        for (bin, &expected) in expected_default.iter().enumerate() {
            assert!(
                (stats.safe_db[bin] - expected).abs() < 1e-12,
                "default-alpha safe bin {bin}: {} vs HyprEQ {expected}",
                stats.safe_db[bin]
            );
        }
    }

    /// Parity: the fractional-octave smoothing HyprEQ's CLI applies
    /// (`analyze_ensemble(..., Some(1.0 / 6.0), ..., 400)`,
    /// `HyprEQ/src/main.rs:3100`) on a 121-bin notch fixture. Sampled values
    /// are HyprEQ's own output from the same harness log.
    #[test]
    fn ensemble_smoothing_matches_the_hypr_eq_cli() {
        use super::ensemble::{EnsembleMode, analyze_ensemble, analyze_ensemble_with};
        let grid: Vec<f64> = (0..=120)
            .map(|i| 20.0 * 1000.0_f64.powf(i as f64 / 120.0))
            .collect();
        let depths = [-10.0, -2.0, -5.0, -8.0, -3.0];
        let curves: Vec<Vec<(f64, f64)>> = depths
            .iter()
            .map(|&d| {
                grid.iter()
                    .map(|&f| {
                        let z = (f / 4000.0).log2() / 0.1;
                        (f, d * (-0.5 * z * z).exp())
                    })
                    .collect()
            })
            .collect();
        let idx = [80usize, 86, 89, 91, 92, 93, 95, 98, 104];
        let expected_f = [
            1999.9999999999995,
            2825.0750892455085,
            3357.608036245121,
            3767.2981789796,
            3990.524629937761,
            4226.978079673294,
            4742.747411323309,
            5636.765862528908,
            7962.1434110699465,
        ];
        let expected_safe = [
            -2.7733299449117445e-19,
            -0.0002291242015613546,
            -0.44707125289125027,
            -3.240486245553676,
            -4.0850351252619905,
            -3.3590028611557674,
            -0.507907894389495,
            -0.00030517268865809315,
            -5.1784057097744835e-19,
        ];
        let stats = analyze_ensemble_with(&curves, &grid, Some(1.0 / 6.0), EnsembleMode::Rms)
            .expect("smoothed ensemble");
        assert_eq!(stats.count, 5);
        for (k, &i) in idx.iter().enumerate() {
            assert!(
                (stats.f_hz[i] - expected_f[k]).abs() < 1e-9,
                "sample {k}: f {} vs HyprEQ {}",
                stats.f_hz[i],
                expected_f[k]
            );
            assert!(
                (stats.safe_db[i] - expected_safe[k]).abs() < 1e-9,
                "sample {k} at {:.1} Hz: {} vs HyprEQ {}",
                stats.f_hz[i],
                stats.safe_db[i],
                expected_safe[k]
            );
        }
        // The smoothing must be what produced those numbers: the unsmoothed
        // RMS at the notch centre differs by more than half a dB.
        let raw = analyze_ensemble(&curves, &grid, EnsembleMode::Rms).expect("raw ensemble");
        assert!(
            (raw.safe_db[92] - stats.safe_db[92]).abs() > 0.5,
            "the smoothed and raw notch values are {} vs {} — the fixture does not \
             exercise smoothing",
            raw.safe_db[92],
            stats.safe_db[92]
        );
    }

    /// Port of HyprEQ `robust_fit::tests::mad_and_upper_envelope_protect_against_unstable_notches`
    /// (bootstrap intervals omitted: not part of the mode semantics).
    #[test]
    fn upper_variance_lifts_an_unstable_notch_above_the_median() {
        use super::ensemble::{EnsembleMode, analyze_ensemble};
        let grid: Vec<f64> = (0..=120)
            .map(|i| 20.0 * 1000.0_f64.powf(i as f64 / 120.0))
            .collect();
        let depths = [-10.0, -2.0, -5.0, -8.0, -3.0];
        let curves: Vec<Vec<(f64, f64)>> = depths
            .iter()
            .map(|&d| {
                grid.iter()
                    .map(|&f| {
                        let z = (f / 4000.0).log2() / 0.1;
                        (f, d * (-0.5 * z * z).exp())
                    })
                    .collect()
            })
            .collect();
        let stats = analyze_ensemble(&curves, &grid, EnsembleMode::UpperVariance { alpha: 1.5 })
            .expect("valid ensemble");
        let i_1k = grid
            .iter()
            .position(|&f| (f - 1000.0).abs() < 40.0)
            .unwrap();
        let i_4k = grid
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - 4000.0).abs().total_cmp(&(b.1 - 4000.0).abs()))
            .unwrap()
            .0;
        assert!(stats.sigma_r_db[i_1k] < 0.05);
        assert!(
            stats.sigma_r_db[i_4k] > 2.5,
            "expected large MAD at 4 kHz, got {}",
            stats.sigma_r_db[i_4k]
        );
        assert!(
            stats.safe_db[i_4k] > stats.median_db[i_4k] + 2.0,
            "upper-variance envelope must lift above the median at an unstable notch"
        );
    }

    /// Port of HyprEQ `robust_fit::tests::rms_mode_suppresses_shifting_notch_and_satisfies_jensen_inequality`.
    #[test]
    fn rms_mode_matches_the_hypr_eq_jensen_fixture() {
        use super::ensemble::{EnsembleMode, analyze_ensemble};
        let grid = vec![100.0, 500.0, 1000.0, 4000.0, 8000.0];
        let clean: Vec<(f64, f64)> = grid.iter().map(|&f| (f, 0.0)).collect();
        let notched: Vec<(f64, f64)> = grid
            .iter()
            .map(|&f| {
                let level = if (f - 4000.0).abs() < 1.0 { -20.0 } else { 0.0 };
                (f, level)
            })
            .collect();
        let stats = analyze_ensemble(
            &[clean.clone(), clean.clone(), clean, notched],
            &grid,
            EnsembleMode::Rms,
        )
        .expect("rms stats");
        // Analytic RMS at 4 kHz: 10*log10((3 + 0.01) / 4) = -1.234942 dB vs mean -5 dB.
        let expected_rms = 10.0 * ((3.0 + 0.01_f64) / 4.0).log10();
        assert!((stats.rms_db[3] - expected_rms).abs() < 1e-12);
        assert!((stats.safe_db[3] - expected_rms).abs() < 1e-12);
        assert!((stats.mean_db[3] - (-5.0)).abs() < 1e-12);
        for (&r, &m) in stats.rms_db.iter().zip(&stats.mean_db) {
            assert!(r >= m - 1e-12, "RMS {r} must be >= mean {m}");
        }
    }

    /// Port of HyprEQ `robust_fit::tests::rms_mode_is_overflow_safe_at_extreme_spl_offsets`.
    #[test]
    fn rms_mode_is_overflow_safe_at_extreme_spl_offsets() {
        use super::ensemble::{EnsembleMode, analyze_ensemble};
        let grid = vec![100.0, 1000.0, 10_000.0];
        let hi: Vec<(f64, f64)> = grid.iter().map(|&f| (f, 5000.0)).collect();
        let lo: Vec<(f64, f64)> = grid.iter().map(|&f| (f, -5000.0)).collect();
        let s_hi = analyze_ensemble(&[hi.clone(), hi], &grid, EnsembleMode::Rms).expect("hi stats");
        let s_lo = analyze_ensemble(&[lo.clone(), lo], &grid, EnsembleMode::Rms).expect("lo stats");
        for &v in &s_hi.rms_db {
            assert!(v.is_finite() && (v - 5000.0).abs() < 1e-9);
        }
        for &v in &s_lo.rms_db {
            assert!(v.is_finite() && (v - (-5000.0)).abs() < 1e-9);
        }
    }

    #[test]
    fn ensemble_mode_parse_round_trips_all_hypr_eq_choices() {
        use super::ensemble::EnsembleMode;
        for word in EnsembleMode::CHOICES {
            let parsed = EnsembleMode::parse(word, 0.75).expect("valid choice");
            assert_eq!(parsed.as_str(), word);
            assert!(parsed.same_kind(parsed));
        }
        assert!(EnsembleMode::parse("invalid", 0.0).is_none());
        assert!(
            EnsembleMode::UpperVariance { alpha: 1.0 }
                .same_kind(EnsembleMode::UpperVariance { alpha: 2.0 })
        );
        assert!(!EnsembleMode::UpperVariance { alpha: 1.0 }.same_kind(EnsembleMode::Median));
    }

    /// FEC class fixture, ported from
    /// `HyprEQ/src/global_fit.rs::tests::fec_uncertainty_prior_distinguishes_open_closed_and_inear`.
    #[test]
    fn fec_class_sigma_matches_the_hypr_eq_fixture() {
        use super::fec::{AcousticClass, fec_uncertainty_sigma_db};
        for class in [AcousticClass::OpenBack, AcousticClass::Unknown] {
            for f in [1_000.0, 7_000.0, 18_000.0] {
                assert_eq!(fec_uncertainty_sigma_db(f, class), 0.0, "{class:?} at {f}");
            }
        }
        assert!((fec_uncertainty_sigma_db(7_000.0, AcousticClass::ClosedBack) - 1.5).abs() < 1e-12);
        assert!((fec_uncertainty_sigma_db(7_000.0, AcousticClass::InEar) - 2.5).abs() < 1e-12);
        for class in [AcousticClass::ClosedBack, AcousticClass::InEar] {
            assert_eq!(fec_uncertainty_sigma_db(1_000.0, class), 0.0, "{class:?}");
            assert_eq!(fec_uncertainty_sigma_db(18_000.0, class), 0.0, "{class:?}");
        }
        assert!(fec_uncertainty_sigma_db(f64::NAN, AcousticClass::InEar) == 0.0);
    }

    #[test]
    fn fec_acoustic_class_vocabulary_and_policy_gate() {
        use super::fec::{AcousticClass, FecPolicy, fec_sigma_for_policy};
        assert_eq!(
            AcousticClass::parse("sealed"),
            Some(AcousticClass::ClosedBack)
        );
        assert_eq!(AcousticClass::parse("IEM"), Some(AcousticClass::InEar));
        assert_eq!(AcousticClass::parse(""), Some(AcousticClass::Unknown));
        assert_eq!(AcousticClass::parse("planar"), None);
        assert!(AcousticClass::ClosedBack.needs_fec_prior());
        assert!(AcousticClass::InEar.needs_fec_prior());
        assert!(!AcousticClass::Unknown.needs_fec_prior());
        assert!(!AcousticClass::OpenBack.needs_fec_prior());

        assert!(FecPolicy::Auto.applies(AcousticClass::ClosedBack));
        assert!(FecPolicy::Auto.applies(AcousticClass::InEar));
        assert!(!FecPolicy::Auto.applies(AcousticClass::OpenBack));
        assert!(!FecPolicy::Auto.applies(AcousticClass::Unknown));
        assert!(!FecPolicy::Off.applies(AcousticClass::InEar));
        assert_eq!(
            fec_sigma_for_policy(7_000.0, AcousticClass::InEar, FecPolicy::Auto),
            2.5
        );
        assert_eq!(
            fec_sigma_for_policy(7_000.0, AcousticClass::InEar, FecPolicy::Off),
            0.0
        );
        // HyprEQ has no forced-on state; the GUI must not offer one either.
        assert_eq!(FecPolicy::ALL.len(), 2);
        assert_eq!(FecPolicy::parse("on"), None);
        for policy in FecPolicy::ALL {
            assert_eq!(
                FecPolicy::parse(policy.label()).map(FecPolicy::label),
                Some(policy.label())
            );
        }
    }

    /// The GUI's selector triple resolves to exactly the two decisions the
    /// Regime-2 bake consumes (`RegularizeMode`, gated `σ_fec`).
    #[test]
    fn processing_choices_resolve_the_bake_gate() {
        use super::fec::{AcousticClass, FecPolicy};
        use super::global_fit::RegularizeMode;
        let auto = super::ProcessingChoices::default();
        assert_eq!(auto.regularize, RegularizeMode::Auto);
        assert_eq!(auto.fec, FecPolicy::Auto);
        assert_eq!(auto.acoustic_class, AcousticClass::Unknown);
        assert_eq!(auto.fec_sigma_db(7_000.0), 0.0, "unknown class: σ_fec 0");

        let closed = super::ProcessingChoices {
            acoustic_class: AcousticClass::ClosedBack,
            ..auto
        };
        assert!((closed.fec_sigma_db(7_000.0) - 1.5).abs() < 1e-12);
        let off = super::ProcessingChoices {
            fec: FecPolicy::Off,
            ..closed
        };
        assert_eq!(off.fec_sigma_db(7_000.0), 0.0);

        let f = [100.0, 200.0, 400.0];
        let g = [0.0, 6.0, 0.0];
        let on = super::ProcessingChoices {
            regularize: RegularizeMode::On,
            ..auto
        };
        assert_eq!(on.regularize_policy(&f, &g).lambda_db, 3.0);
        let off = super::ProcessingChoices {
            regularize: RegularizeMode::Off,
            ..auto
        };
        assert!(off.regularize_policy(&f, &g).lambda_db.is_infinite());
        assert!(auto.regularize_policy(&f, &g).lambda_db >= 3.0);
    }

    /// Numeric fixture from `HyprEQ/src/fit.rs` tests: the `|S|²` regularized
    /// inversion and its dip gain limitation.
    #[test]
    fn regularize_correction_matches_the_hypr_eq_fixture_and_identity() {
        use super::global_fit::{regularize_correction, regularized_gain_db};
        let fixture = regularize_correction(-4.87, 4.26, 9.7);
        assert!(
            (fixture - 0.177).abs() < 0.005,
            "HyprEQ fixture: {fixture} dB"
        );
        assert!(regularize_correction(6.0, 6.0, 5.0) > 3.0);
        assert_eq!(regularize_correction(-6.0, 6.0, 0.0), 6.0);
        assert_eq!(regularize_correction(-6.0, 6.0, f64::INFINITY), 0.0);
        // Identity: substitute D = S*G into regularized_gain_db.
        for &(raw, gain, beta) in &[(-4.87, 4.26, 9.7), (3.0, -2.0, 1.0), (0.0, 5.0, 0.5)] {
            let direct = regularize_correction(raw, gain, beta);
            let via = regularized_gain_db(raw, raw + gain, beta);
            assert!(
                (direct - via).abs() < 1e-12,
                "raw {raw} gain {gain} beta {beta}: {direct} vs {via}"
            );
        }
    }

    #[test]
    fn regularize_mode_resolves_auto_on_off() {
        use super::global_fit::{RegularizeMode, beta};
        let f = [100.0, 200.0, 400.0, 800.0, 1600.0];
        let g = [0.0, 0.0, 6.0, 0.0, 0.0];
        let auto = RegularizeMode::Auto.policy(&f, &g);
        assert!(auto.lambda_db.is_finite() && auto.lambda_db >= 3.0);
        assert_eq!(RegularizeMode::On.policy(&f, &g).lambda_db, 3.0);
        let off = RegularizeMode::Off.policy(&f, &g);
        assert!(off.lambda_db.is_infinite());
        assert_eq!(beta(0.0, &off), 0.0);
        for mode in RegularizeMode::ALL {
            assert_eq!(
                RegularizeMode::parse(mode.label()).map(RegularizeMode::label),
                Some(mode.label())
            );
        }
        assert!(RegularizeMode::parse("sometimes").is_none());
    }

    // ------------------------------------------------------------------
    // Task 3: FEC priors
    // ------------------------------------------------------------------

    #[test]
    fn fec_closed_back_matches_moller_1995_peak() {
        use super::fec::FecPrior;
        let prior = FecPrior::ClosedBack;
        assert!((prior.response_db(7000.0, 48000.0).unwrap() - 1.5).abs() < 1e-12);
        for f in [2000.0, 16_000.0, 100.0, 24_000.0] {
            assert_eq!(prior.response_db(f, 48000.0).unwrap(), 0.0);
        }
        let mid = prior.response_db(5000.0, 48000.0).unwrap();
        assert!(mid > 0.0 && mid < 1.5);
        assert!(prior.response_db(6500.0, 48000.0).unwrap() > mid);
    }

    #[test]
    fn fec_open_back_is_the_unity_reference() {
        use super::fec::FecPrior;
        let prior = FecPrior::OpenBack;
        for f in [20.0, 440.0, 7000.0, 20_000.0] {
            assert_eq!(prior.response_db(f, 48000.0).unwrap(), 0.0);
        }
        assert!(prior.response_db(-1.0, 48000.0).is_err());
    }

    #[test]
    fn fec_iem711_notch_placement_depth_and_validation() {
        use super::fec::{FecPrior, Iem711Params};
        let prior = FecPrior::Iem711(Iem711Params::default());
        let at_centre = prior.response_db(8200.0, 48000.0).unwrap();
        assert!((at_centre + 6.0).abs() < 1e-9, "notch is {at_centre} dB");
        assert!(prior.response_db(2000.0, 48000.0).unwrap().abs() < 0.05);
        assert!(prior.response_db(16_000.0, 48000.0).unwrap().abs() < 0.05);
        assert!(
            prior.response_db(8200.0, 16_000.0).is_err(),
            "notch above Nyquist"
        );

        assert!(Iem711Params::validated(8200.0, -6.0, 6.0).is_ok());
        assert!(Iem711Params::validated(7200.0, -7.0, 6.0).is_ok());
        assert!(Iem711Params::validated(9200.0, -5.0, 6.0).is_ok());
        assert!(Iem711Params::validated(7000.0, -6.0, 6.0).is_err());
        assert!(Iem711Params::validated(9300.0, -6.0, 6.0).is_err());
        assert!(Iem711Params::validated(8200.0, -8.0, 6.0).is_err());
        assert!(Iem711Params::validated(8200.0, -4.0, 6.0).is_err());
        assert!(Iem711Params::validated(8200.0, -6.0, 0.0).is_err());
    }

    #[test]
    fn fec_iem711_rejects_invalid_public_parameters() {
        // `Iem711Params` fields are public, so `validated()` is not the only
        // constructor. Evaluation must reject a zero Q (infinite alpha, a
        // silent -600 dB floor) and a zero/negative/NaN centre or depth rather
        // than returning a finite-looking response.
        use super::fec::{FecPrior, Iem711Params};
        let base = Iem711Params::default();
        let invalid = [
            Iem711Params {
                notch_hz: 0.0,
                ..base
            },
            Iem711Params {
                notch_hz: -8_200.0,
                ..base
            },
            Iem711Params {
                notch_hz: f64::NAN,
                ..base
            },
            Iem711Params {
                depth_db: f64::NAN,
                ..base
            },
            Iem711Params {
                depth_db: f64::INFINITY,
                ..base
            },
            Iem711Params { q: 0.0, ..base },
            Iem711Params { q: -6.0, ..base },
            Iem711Params {
                q: f64::NAN,
                ..base
            },
        ];
        for params in invalid {
            assert!(
                FecPrior::Iem711(params)
                    .response_db(2_000.0, 48_000.0)
                    .is_err(),
                "invalid public params must be rejected: {params:?}"
            );
        }
        // The default (and `validated`) parameters still produce the -6 dB notch.
        let value = FecPrior::Iem711(base)
            .response_db(8_200.0, 48_000.0)
            .expect("default notch is valid");
        assert!((value + 6.0).abs() < 1e-9);
    }

    #[test]
    fn fec_uncertainty_sigma_peaks_follow_the_coupling_model() {
        use super::fec::{FecPrior, Iem711Params};
        assert_eq!(FecPrior::OpenBack.uncertainty_sigma_db(7000.0), 0.0);
        assert!((FecPrior::ClosedBack.uncertainty_sigma_db(7000.0) - 1.5).abs() < 1e-12);
        let iem = FecPrior::Iem711(Iem711Params::default());
        assert!((iem.uncertainty_sigma_db(7000.0) - 2.5).abs() < 1e-12);
        assert_eq!(FecPrior::ClosedBack.uncertainty_sigma_db(1000.0), 0.0);
        assert_eq!(iem.uncertainty_sigma_db(20_000.0), 0.0);
    }

    // ------------------------------------------------------------------
    // Task 2: global QP fit, adaptive knee, minimum-phase FIR
    // ------------------------------------------------------------------

    #[test]
    fn total_sigma_is_the_root_sum_of_squares() {
        use super::global_fit::total_sigma_db;
        let s = total_sigma_db(&[3.0, 1.0], &[4.0, 0.0], &[0.0, 2.0]).unwrap();
        assert_eq!(s, vec![5.0, 5.0_f64.sqrt()]);
        assert!(total_sigma_db(&[1.0], &[1.0, 2.0], &[1.0]).is_none());
    }

    #[test]
    fn global_fit_unconstrained_matches_the_closed_form_solution() {
        use super::global_fit::{GlobalFitConfig, GlobalFitInput, solve_global_qp};
        let cfg = GlobalFitConfig {
            lambda_2: 0.0,
            use_erb_weights: false,
            ..Default::default()
        };
        let raw = [1.0, -2.0, 3.0, 0.0, -1.0];
        let input = GlobalFitInput {
            f_hz: vec![100.0, 200.0, 400.0, 800.0, 1600.0],
            raw_error_db: raw.to_vec(),
            total_sigma_db: vec![0.5; 5],
            anchor_db: vec![0.0; 5],
            q_min_db: vec![-24.0; 5],
            q_max_db: vec![24.0; 5],
        };
        let out = solve_global_qp(&input, &cfg).unwrap();
        assert!(out.converged);
        assert_eq!(
            out.iterations, 1,
            "no box bound is active, so the exact fast path must solve in one pass"
        );
        // lambda_2 = 0 decouples the bins: q_k = (w_k r_k + lambda_0 a_k)/(w_k + lambda_0).
        let w = 1.0 / (0.25 + cfg.sigma_floor_db.powi(2));
        for (k, &r) in raw.iter().enumerate() {
            let want = w * r / (w + cfg.lambda_0);
            assert!(
                (out.q_db[k] - want).abs() < 1e-9,
                "bin {k}: {} != closed form {want}",
                out.q_db[k]
            );
        }
    }

    #[test]
    fn global_fit_weights_follow_the_noise_model() {
        use super::global_fit::{GlobalFitConfig, GlobalFitInput, solve_global_qp};
        let cfg = GlobalFitConfig {
            lambda_0: 2.0,
            lambda_2: 0.0,
            use_erb_weights: false,
            ..Default::default()
        };
        let input = GlobalFitInput {
            f_hz: vec![100.0, 200.0],
            raw_error_db: vec![10.0, 10.0],
            total_sigma_db: vec![0.1, 2.0],
            anchor_db: vec![0.0, 0.0],
            q_min_db: vec![-24.0; 2],
            q_max_db: vec![24.0; 2],
        };
        let out = solve_global_qp(&input, &cfg).unwrap();
        let w_low = 1.0 / (0.1 * 0.1 + cfg.sigma_floor_db.powi(2));
        let w_high = 1.0 / (4.0 + cfg.sigma_floor_db.powi(2));
        let want_low = 10.0 * w_low / (w_low + cfg.lambda_0);
        let want_high = 10.0 * w_high / (w_high + cfg.lambda_0);
        assert!((out.q_db[0] - want_low).abs() < 1e-9);
        assert!((out.q_db[1] - want_high).abs() < 1e-9);
        assert!(
            out.q_db[0] > out.q_db[1] + 5.0,
            "low-sigma bin must track its measurement, got {} vs {}",
            out.q_db[0],
            out.q_db[1]
        );
    }

    #[test]
    fn global_fit_respects_box_bounds_and_leaves_missing_bins_at_the_anchor() {
        use super::global_fit::{GlobalFitConfig, GlobalFitInput, solve_global_qp};
        let cfg = GlobalFitConfig {
            lambda_2: 0.0,
            use_erb_weights: false,
            ..Default::default()
        };
        let input = GlobalFitInput {
            f_hz: vec![100.0, 200.0, 400.0],
            raw_error_db: vec![10.0, f64::NAN, -10.0],
            total_sigma_db: vec![0.5; 3],
            anchor_db: vec![0.0; 3],
            q_min_db: vec![-1.0; 3],
            q_max_db: vec![1.0; 3],
        };
        let out = solve_global_qp(&input, &cfg).unwrap();
        assert!(
            out.converged,
            "ADMM did not converge in {} iterations",
            out.iterations
        );
        assert!((out.q_db[0] - 1.0).abs() < 1e-6, "upper: {}", out.q_db[0]);
        assert!(
            out.q_db[1].abs() < 1e-9,
            "an unmeasured bin must stay at its anchor, got {}",
            out.q_db[1]
        );
        assert!((out.q_db[2] + 1.0).abs() < 1e-6, "lower: {}", out.q_db[2]);
        for (i, &q) in out.q_db.iter().enumerate() {
            assert!((-1.0..=1.0).contains(&q), "bin {i} escaped the box: {q}");
        }
    }

    #[test]
    fn adaptive_knee_has_a_3db_floor_and_follows_the_residual_tail() {
        use super::global_fit::{
            AUTO_TAIL_FACTOR, AUTO_TAIL_QUANTILE, BETA_SMOOTH_OCTAVE, LAMBDA_FLOOR_DB, Policy,
            RESIDUAL_SMOOTH_OCTAVE, deviation, quantile, uniform_log_grid,
        };
        assert_eq!(LAMBDA_FLOOR_DB, 3.0);
        let f = uniform_log_grid(20.0, 20_000.0, 4);
        assert!(f.len() > 30, "grid has only {} bins", f.len());
        let flat = vec![0.0; f.len()];
        assert!((Policy::auto(&f, &flat).lambda_db - 3.0).abs() < 1e-12);
        // A comb the half-octave smoother cannot follow: ~10 dB deviation across
        // the whole axis, so the automatic knee leaves the 3 dB floor.
        let comb: Vec<f64> = (0..f.len())
            .map(|i| if i % 2 == 0 { 10.0 } else { -10.0 })
            .collect();
        let knee = Policy::auto(&f, &comb);
        assert!(
            knee.lambda_db > 10.0,
            "knee stayed at {} dB",
            knee.lambda_db
        );
        let dev = deviation(&f, &comb, RESIDUAL_SMOOTH_OCTAVE, BETA_SMOOTH_OCTAVE);
        let want = (AUTO_TAIL_FACTOR * quantile(&dev, AUTO_TAIL_QUANTILE)).max(LAMBDA_FLOOR_DB);
        assert!((knee.lambda_db - want).abs() < 1e-12);
    }

    #[test]
    fn minimum_phase_fir_is_causal_with_the_requested_magnitude() {
        use super::global_fit::synthesize_minimum_phase_fir;
        let pts = [
            (20.0, 0.0),
            (1000.0, 0.0),
            (2000.0, -3.0),
            (4000.0, -20.0),
            (20_000.0, -20.0),
        ];
        let out = synthesize_minimum_phase_fir(&pts, 48000.0, 256, 256, 0, 0.0, 8.6).unwrap();
        assert!((out.max_boost_db - 0.0).abs() < 1e-12);
        assert!((out.preamp_db - 0.0).abs() < 1e-12);
        let total: f64 = out.ir.iter().map(|x| x * x).sum();
        let late: f64 = out.ir[128..].iter().map(|x| x * x).sum();
        assert!(total > 1e-6, "empty IR");
        assert!(
            late < 1e-6 * total,
            "minimum-phase energy must be causal: late {late} of {total}"
        );
        let peak = out
            .ir
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap()
            .0;
        assert!(peak < 16, "minimum-phase peak at tap {peak}");
        let spec = crate::fft::rfft(&out.ir);
        let bin_hz = 48_000.0 / 256.0;
        let k0 = (375.0_f64 / bin_hz).round() as usize;
        let k1 = (18_750.0_f64 / bin_hz).round() as usize;
        assert!((20.0 * spec[k0].norm().log10()).abs() < 1e-6);
        assert!((20.0 * spec[k1].norm().log10() + 20.0).abs() < 1e-6);
    }

    #[test]
    fn minimum_phase_fir_rejects_malformed_requests() {
        use super::global_fit::synthesize_minimum_phase_fir;
        let pts = [(20.0, 0.0), (20_000.0, 0.0)];
        assert!(synthesize_minimum_phase_fir(&pts, 0.0, 256, 256, 0, 0.0, 8.6).is_err());
        assert!(
            synthesize_minimum_phase_fir(
                &[(20.0, f64::NAN), (20_000.0, 0.0)],
                48000.0,
                256,
                256,
                0,
                0.0,
                8.6
            )
            .is_err()
        );
        assert!(synthesize_minimum_phase_fir(&pts, 48000.0, 255, 256, 0, 0.0, 8.6).is_err());
        assert!(synthesize_minimum_phase_fir(&pts, 48000.0, 256, 257, 0, 0.0, 8.6).is_err());
        assert!(synthesize_minimum_phase_fir(&pts[..1], 48000.0, 256, 256, 0, 0.0, 8.6).is_err());
        // The FFT plan only supports power-of-two lengths. Any even
        // non-power-of-two must be a typed error, never a panic from a
        // `Result`-returning API.
        for n_fft in [12usize, 24, 1000] {
            let err =
                synthesize_minimum_phase_fir(&pts, 48000.0, n_fft, n_fft, 0, 0.0, 8.6).unwrap_err();
            match &err {
                HptfError::InvalidConfig(msg) if msg.contains("power of two") => {}
                other => panic!(
                    "n_fft={n_fft} must be rejected with InvalidConfig(\"power of two\"), got {other:?}"
                ),
            }
        }
    }

    #[test]
    fn minimum_phase_fir_rejects_non_finite_synthesis_scalars() {
        use super::global_fit::synthesize_minimum_phase_fir;
        let pts = [(20.0, 0.0), (20_000.0, 0.0)];
        // A NaN headroom makes `preamp_db` NaN; the bake's preamp undo then
        // multiplies every tap by NaN. A NaN Kaiser beta poisons the tail
        // window. Both are malformed requests, not silently usable filters.
        for headroom_db in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    synthesize_minimum_phase_fir(&pts, 48_000.0, 256, 256, 0, headroom_db, 8.6),
                    Err(HptfError::InvalidConfig(_))
                ),
                "headroom_db = {headroom_db} must be rejected"
            );
        }
        for kaiser_beta in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    synthesize_minimum_phase_fir(&pts, 48_000.0, 256, 256, 0, 0.0, kaiser_beta),
                    Err(HptfError::InvalidConfig(_))
                ),
                "kaiser_beta = {kaiser_beta} must be rejected"
            );
        }
        // A finite headroom remains valid, is reported, and leaves a finite IR.
        let ok = synthesize_minimum_phase_fir(&pts, 48_000.0, 256, 256, 0, -3.0, 8.6).unwrap();
        assert!((ok.preamp_db - -3.0).abs() < 1e-12);
        assert!(ok.ir.iter().all(|tap| tap.is_finite()));
    }

    /// Pre-change convolution, kept as the serial reference: it builds a fresh
    /// `FftPlan` per call. The cached production path must match it bit for bit.
    fn reference_convolve(a: &[f64], b: &[f64]) -> Result<Vec<f64>, HptfError> {
        use crate::fft::FftPlan;
        if a.is_empty() || b.is_empty() {
            return Err(HptfError::EmptySignal("convolution input"));
        }
        if a.iter().chain(b.iter()).any(|value| !value.is_finite()) {
            return Err(HptfError::NonFinite("convolution input"));
        }
        let needed = a.len() + b.len() - 1;
        let fft_size = needed.next_power_of_two().max(2);
        let plan = FftPlan::new(fft_size);
        let mut padded_a = vec![0.0; fft_size];
        let mut padded_b = vec![0.0; fft_size];
        padded_a[..a.len()].copy_from_slice(a);
        padded_b[..b.len()].copy_from_slice(b);
        let mut scratch = vec![Complex::ZERO; fft_size];
        let mut spectrum_a = vec![Complex::ZERO; fft_size / 2 + 1];
        let mut spectrum_b = vec![Complex::ZERO; fft_size / 2 + 1];
        plan.rfft(&padded_a, &mut scratch, &mut spectrum_a);
        plan.rfft(&padded_b, &mut scratch, &mut spectrum_b);
        for (bin_a, bin_b) in spectrum_a.iter_mut().zip(spectrum_b.iter()) {
            *bin_a = bin_a.mul(*bin_b);
        }
        let mut output = vec![0.0; fft_size];
        plan.irfft(&spectrum_a, &mut scratch, &mut output);
        output.truncate(needed);
        Ok(output)
    }

    /// Cache hits must not move a bit: every convolution is compared against
    /// the serial reference above, including a repeat of the large case, which
    /// is the second (cache-hit) call at that plan size.
    #[test]
    fn convolve_matches_the_uncached_reference() {
        clear_plan_cache();
        reset_plan_build_count();
        let small_a = [1.0, -2.0, 3.0, 0.5];
        let small_b = [0.25, -0.5];
        let large_a: Vec<f64> = (0..240_000).map(|i| (i as f64 * 0.017).sin()).collect();
        let large_b: Vec<f64> = (0..240_000)
            .map(|i| 0.5 * (i as f64 * 0.011).cos())
            .collect();
        let cases: [(&[f64], &[f64]); 4] = [
            (&[3.0], &[5.0]),
            (&small_a, &small_b),
            (&large_a, &large_b),
            (&large_a, &large_b),
        ];
        for (index, (a, b)) in cases.iter().enumerate() {
            let expected = reference_convolve(a, b).unwrap();
            let actual = convolve(a, b).unwrap();
            assert_eq!(actual.len(), expected.len(), "length at case {index}");
            for (sample, (new, old)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    new.to_bits(),
                    old.to_bits(),
                    "sample {sample} at case {index}"
                );
            }
        }
    }

    /// The second convolution at the same size must reuse the cached plan.
    #[test]
    fn convolve_reuses_the_cached_plan() {
        clear_plan_cache();
        reset_plan_build_count();
        let a: Vec<f64> = (0..1_024).map(|i| (i as f64 * 0.1).sin()).collect();
        let b: Vec<f64> = (0..1_024).map(|i| (i as f64 * 0.05).cos()).collect();
        let _ = convolve(&a, &b).unwrap();
        assert_eq!(
            plan_build_count(),
            1,
            "the first convolution builds the plan"
        );
        let _ = convolve(&a, &b).unwrap();
        assert_eq!(
            plan_build_count(),
            1,
            "the second convolution must reuse the cached plan"
        );
    }

    /// A measurement builds the convolution and analysis plans once; a repeat
    /// measurement reuses both and reproduces every output bit.
    #[test]
    fn process_measurement_reuses_its_plans() {
        let fs = 48_000.0;
        let profile = synthetic_profile();
        let impulse = profile_impulse_response(&profile, fs, 32_768);
        let (_spec, sweep, inverse) = synthetic_sweep();
        let recording = convolve(&sweep, &impulse).unwrap();
        let config = MeasurementConfig {
            sample_rate: fs,
            fft_size: 32_768,
            ir_length: 16_384,
            pre_roll: 64,
            ..Default::default()
        };

        clear_plan_cache();
        reset_plan_build_count();
        let first = process_measurement(&recording, &inverse, &config).unwrap();
        let builds = plan_build_count();
        assert_eq!(
            builds, 2,
            "a measurement builds the convolution and analysis plans"
        );
        let second = process_measurement(&recording, &inverse, &config).unwrap();
        assert_eq!(
            plan_build_count(),
            builds,
            "a repeated measurement must reuse both cached plans"
        );

        assert_eq!(first.impulse_response.len(), second.impulse_response.len());
        for (sample, (a, b)) in first
            .impulse_response
            .iter()
            .zip(second.impulse_response.iter())
            .enumerate()
        {
            assert_eq!(a.to_bits(), b.to_bits(), "impulse sample {sample}");
        }
        for (bin, (a, b)) in first
            .magnitude_db
            .iter()
            .zip(second.magnitude_db.iter())
            .enumerate()
        {
            assert_eq!(a.to_bits(), b.to_bits(), "magnitude bin {bin}");
        }
        for (bin, (a, b)) in first
            .minimum_phase_rad
            .iter()
            .zip(second.minimum_phase_rad.iter())
            .enumerate()
        {
            assert_eq!(a.to_bits(), b.to_bits(), "minimum-phase bin {bin}");
        }
        for (bin, (a, b)) in first
            .excess_phase_rad
            .iter()
            .zip(second.excess_phase_rad.iter())
            .enumerate()
        {
            assert_eq!(a.to_bits(), b.to_bits(), "excess-phase bin {bin}");
        }
        assert_eq!(first.peak_index, second.peak_index);
        assert_eq!(first.bulk_delay_samples, second.bulk_delay_samples);
    }
}
