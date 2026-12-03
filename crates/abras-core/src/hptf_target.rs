//! Target curves for the Regime-2 HpTF bake: operator knot files, the
//! parameterized target families ported from HyprEQ, and a catalogue of named
//! rig-target recipes.
//!
//! # Knot format
//!
//! The CLI `--hptf-bake --df-target <knots.csv>` action (and the GUI's
//! target-file control) takes a text file of `frequency_hz,level_db` knots and
//! hands the validated `Vec<(f64, f64)>` straight to
//! [`Regime2Config::new`](crate::sofa::Regime2Config::new).
//!
//! One knot per line: two comma-separated decimal fields, `frequency_hz` then
//! `level_db`. Blank lines and lines whose first non-space character is `#` are
//! ignored. The rules enforced here are the same ones
//! `sofa::validate_regime2_curve` applies to the consumer:
//!
//! * at least one knot;
//! * both fields finite (no `NaN`/`inf`);
//! * `frequency_hz > 0`;
//! * frequencies strictly increasing down the file.
//!
//! A single knot is a valid flat target; the Regime-2 evaluator holds it constant.
//!
//! # Parameterized families and the catalogue
//!
//! [`TargetFamily`], [`TargetParams`] and [`evaluate_target`] are a clean-room
//! reimplementation of `HyprEQ/src/target.rs` (HyprEQ v1.0.1, commit
//! `4bc0ceae`): a bass shelf around 105 Hz, an ear-gain high shelf around
//! 2.5 kHz, a log-frequency tilt anchored at 1 kHz, and the optional
//! −1 dB/octave spatial-audio slope (Mülleder et al., AES 2025).
//!
//! [`TARGET_PRESETS`] names the recipes HyprEQ ships in `targets/`: `flat`,
//! `harman-2018`, `beta-2024` and `kb5000-7`, plus the MIT-licensed AutoEq
//! curves vendored under `assets/autoeq/` as `autoeq:*` keys. The vendored
//! bytes are pinned by commit and SHA-256 in per-file sidecars, and
//! `vendored_bytes_match_their_recorded_sha256` fails if a curve is edited.
//! `flat` and the AutoEq recipes embed their curves; `beta-2024` and
//! `kb5000-7` still require the operator's own baseline CSV through
//! `--target-base`. The KB5000_7 curve is measurement data and is never a
//! tracked asset; [`resolve_kb5000_baseline`] looks for the operator's copy.
//!
//! # Importing a target
//!
//! [`import_target_text`] accepts the formats users actually have: AutoEq
//! target CSV (`frequency,raw` header), REW text exports (a `*` header block
//! and a possible phase column), Squiglink CSV, and plain two-column
//! `frequency,level` text with headers and comments. Separators may be comma,
//! tab, semicolon or runs of spaces; frequencies may carry `Hz`, `kHz` or `k`
//! units; a descending file is sorted ascending. Parse failures are typed and
//! name the 1-based line. [`parse_target_curve`] remains the strict
//! comma-separated validator the engine and CLI use.
//!
//! ISO 226:2023 phon compensation is **not** here; it lives in the ISO-226
//! lane's module so the table loader and Formula (1) have one owner.
//!
//! [`peq`] (declared below) is the parametric-EQ representation/export path.
//!
//! # Sabotage
//!
//! Test-only, compiled to `false` in the shipped library:
//!
//! * `ABRAS_SABOTAGE_HPTF_TARGET_REVERSED=1|true` accepts a non-increasing knot
//!   list, so `rejects_non_increasing_frequencies` can be shown red.
//! * `ABRAS_SABOTAGE_TARGET_SLOPE=1|true` drops the spatial family's slope.
//! * `ABRAS_SABOTAGE_TARGET_PARAMS=1|true` drops the three listener trims.
//! * `ABRAS_SABOTAGE_HPTF_TARGET_IMPORT_STRICT=1|true` routes
//!   [`import_target_text`] through the strict comma parser, so the
//!   header/separator/unit import tests can be shown red.
//! * `ABRAS_SABOTAGE_KB5000_RESOLVE_SKIP=1|true` makes the KB5000 discovery
//!   resolver report nothing, so `resolves_the_kb5000_file_from_xdg_data_home`
//!   can be shown red.

use std::fmt;
use std::path::{Path, PathBuf};

// Declared here rather than in `lib.rs` so this lane owns exactly its two files
// (`hptf_target.rs` + `peq.rs`) while other lanes edit the shared module list.
// Promote to `pub mod peq;` in `lib.rs` when that file is next free.
#[path = "peq.rs"]
pub mod peq;

/// One target knot: `(frequency_hz, level_db)`.
pub type TargetKnot = (f64, f64);

/// Why a target-curve text did not parse.
#[derive(Debug, Clone, PartialEq)]
pub enum HptfTargetError {
    /// The input contained no knot lines.
    Empty,
    /// A line did not hold exactly two comma-separated fields.
    FieldCount {
        /// 1-based line number in the input.
        line: usize,
        /// The offending line, trimmed.
        text: String,
    },
    /// A field was not a decimal number.
    NotANumber {
        /// 1-based line number in the input.
        line: usize,
        /// `"frequency_hz"` or `"level_db"`.
        field: &'static str,
        /// The offending field, trimmed.
        text: String,
    },
    /// A frequency parsed but was `NaN` or infinite.
    NonFiniteFrequency {
        /// 1-based line number in the input.
        line: usize,
        /// The parsed value.
        value: f64,
    },
    /// A frequency was zero or negative (`f > 0` is required).
    NonPositiveFrequency {
        /// 1-based line number in the input.
        line: usize,
        /// The parsed value.
        value: f64,
    },
    /// A level parsed but was `NaN` or infinite.
    NonFiniteLevel {
        /// 1-based line number in the input.
        line: usize,
        /// The parsed value.
        value: f64,
    },
    /// Frequencies did not strictly increase down the file.
    NotIncreasing {
        /// 1-based line number in the input.
        line: usize,
        /// The previous knot's frequency.
        previous_hz: f64,
        /// This knot's frequency.
        frequency_hz: f64,
    },
    /// Two rows named the same frequency (checked after sorting an imported
    /// file, so `line` is the later of the two rows in file order).
    DuplicateFrequency {
        /// 1-based line number in the input.
        line: usize,
        /// The frequency both rows named.
        frequency_hz: f64,
    },
}

impl fmt::Display for HptfTargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "target curve has no knots"),
            Self::FieldCount { line, text } => write!(
                f,
                "line {line}: expected two comma-separated fields \
                 `frequency_hz,level_db`, got `{text}`"
            ),
            Self::NotANumber { line, field, text } => {
                write!(f, "line {line}: {field} `{text}` is not a number")
            }
            Self::NonFiniteFrequency { line, value } => {
                write!(f, "line {line}: frequency {value} is not finite")
            }
            Self::NonPositiveFrequency { line, value } => {
                write!(f, "line {line}: frequency {value} Hz must be > 0")
            }
            Self::NonFiniteLevel { line, value } => {
                write!(f, "line {line}: level {value} dB is not finite")
            }
            Self::NotIncreasing {
                line,
                previous_hz,
                frequency_hz,
            } => write!(
                f,
                "line {line}: frequencies must be strictly increasing; \
                 {frequency_hz} Hz follows {previous_hz} Hz"
            ),
            Self::DuplicateFrequency { line, frequency_hz } => write!(
                f,
                "line {line}: frequency {frequency_hz} Hz appears more than once; \
                 a target must name each frequency once"
            ),
        }
    }
}

impl std::error::Error for HptfTargetError {}

/// Parse and validate a `frequency_hz,level_db` knot file.
///
/// Returns the knots in file order, exactly the `Vec<(f64, f64)>` that
/// [`Regime2Config::new`](crate::sofa::Regime2Config::new) takes.
///
/// # Errors
///
/// [`HptfTargetError`] naming the 1-based line and the failed rule.
pub fn parse_target_curve(text: &str) -> Result<Vec<TargetKnot>, HptfTargetError> {
    let allow_reversed = reversed_knots_sabotage();
    let mut knots: Vec<TargetKnot> = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut fields = trimmed.split(',');
        let frequency_text = fields.next().unwrap_or("").trim();
        let level_text = fields.next().unwrap_or("").trim();
        if fields.next().is_some() || frequency_text.is_empty() || level_text.is_empty() {
            return Err(HptfTargetError::FieldCount {
                line,
                text: trimmed.to_string(),
            });
        }
        let frequency_hz: f64 =
            frequency_text
                .parse()
                .map_err(|_| HptfTargetError::NotANumber {
                    line,
                    field: "frequency_hz",
                    text: frequency_text.to_string(),
                })?;
        let level_db: f64 = level_text
            .parse()
            .map_err(|_| HptfTargetError::NotANumber {
                line,
                field: "level_db",
                text: level_text.to_string(),
            })?;
        if !frequency_hz.is_finite() {
            return Err(HptfTargetError::NonFiniteFrequency {
                line,
                value: frequency_hz,
            });
        }
        if frequency_hz <= 0.0 {
            return Err(HptfTargetError::NonPositiveFrequency {
                line,
                value: frequency_hz,
            });
        }
        if !level_db.is_finite() {
            return Err(HptfTargetError::NonFiniteLevel {
                line,
                value: level_db,
            });
        }
        if let Some(&(previous_hz, _)) = knots.last()
            && frequency_hz <= previous_hz
            && !allow_reversed
        {
            return Err(HptfTargetError::NotIncreasing {
                line,
                previous_hz,
                frequency_hz,
            });
        }
        knots.push((frequency_hz, level_db));
    }
    if knots.is_empty() {
        return Err(HptfTargetError::Empty);
    }
    Ok(knots)
}

/// Import a target curve from a user-supplied CSV or text export.
///
/// This is deliberately more permissive than [`parse_target_curve`], which
/// stays the strict engine/CLI validator:
///
/// * **AutoEq target CSV** — a `frequency,raw` header followed by
///   comma-separated rows.
/// * **REW text export** — a `*`/`#` header block, whitespace- or
///   tab-separated rows, and an optional third phase column (ignored).
/// * **Squiglink CSV** — `Frequency,Amplitude` or `freq,raw` headers.
/// * **Plain text** — two `frequency,level` columns with any header/comment
///   style above.
///
/// Separators may be comma, tab, semicolon, or runs of spaces. A frequency may
/// carry a `Hz`, `kHz` or `k` suffix (`1kHz`, `20000Hz`, `20k`); a level may
/// carry a `dB` suffix. Blank lines and lines starting with `#`, `*`, `//` or
/// `;` are comments. One header line before the first data row is skipped when
/// both of its first two fields are words. Columns after the second are
/// ignored, which is what an REW export's phase column needs. Frequencies are
/// sorted ascending, so an export written high-to-low is accepted; an exact
/// duplicate frequency is refused with [`HptfTargetError::DuplicateFrequency`].
///
/// # Errors
///
/// [`HptfTargetError`] naming the 1-based line, the field, and the rule that
/// failed. A malformed data row is never skipped as if it were a header.
pub fn import_target_text(text: &str) -> Result<Vec<TargetKnot>, HptfTargetError> {
    if import_strict_sabotage() {
        return parse_target_curve(text);
    }
    parse_flexible_target(text)
}

/// The lenient parser behind [`import_target_text`]. Embedded catalogue curves
/// use it directly so the import sabotage switch cannot make a shipped curve
/// unreadable.
fn parse_flexible_target(text: &str) -> Result<Vec<TargetKnot>, HptfTargetError> {
    let mut rows: Vec<(usize, f64, f64)> = Vec::new();
    let mut header_seen = false;
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let trimmed = raw.trim_start_matches('\u{feff}').trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with('*')
            || trimmed.starts_with("//")
            || trimmed.starts_with(';')
        {
            continue;
        }
        let fields = split_target_fields(trimmed);
        // `20 Hz -3.0` splits the unit from its number; rejoin it before the
        // header/data decision so a space-separated export with units parses.
        let merged_unit = split_unit_field(&fields);
        let (frequency_text, level_index) = match &merged_unit {
            Some((merged, level_index)) => (merged.as_str(), *level_index),
            None => (fields.first().copied().unwrap_or(""), 1),
        };
        if rows.is_empty() && parse_frequency_hz(frequency_text).is_err() {
            if !header_seen && looks_like_header(&fields) {
                header_seen = true;
                continue;
            }
            return Err(HptfTargetError::NotANumber {
                line,
                field: "frequency_hz",
                text: frequency_text.to_string(),
            });
        }
        // A Squiglink export closes with `key<TAB>value` metadata rows
        // (`overall dB`, `averaging`, `source`, `saved`, `peak`, ...); the
        // first such row terminates the data instead of failing the import.
        if !rows.is_empty()
            && parse_frequency_hz(frequency_text).is_err()
            && is_export_footer_key(frequency_text)
        {
            break;
        }
        if fields.is_empty() {
            return Err(HptfTargetError::FieldCount {
                line,
                text: trimmed.to_string(),
            });
        }
        let Some(level_text) = fields.get(level_index).copied() else {
            return Err(HptfTargetError::FieldCount {
                line,
                text: trimmed.to_string(),
            });
        };
        let frequency_hz =
            parse_frequency_hz(frequency_text).map_err(|()| HptfTargetError::NotANumber {
                line,
                field: "frequency_hz",
                text: frequency_text.to_string(),
            })?;
        let level_db = parse_level_db(level_text).map_err(|()| HptfTargetError::NotANumber {
            line,
            field: "level_db",
            text: level_text.to_string(),
        })?;
        if !frequency_hz.is_finite() {
            return Err(HptfTargetError::NonFiniteFrequency {
                line,
                value: frequency_hz,
            });
        }
        if frequency_hz <= 0.0 {
            return Err(HptfTargetError::NonPositiveFrequency {
                line,
                value: frequency_hz,
            });
        }
        if !level_db.is_finite() {
            return Err(HptfTargetError::NonFiniteLevel {
                line,
                value: level_db,
            });
        }
        rows.push((line, frequency_hz, level_db));
    }
    if rows.is_empty() {
        return Err(HptfTargetError::Empty);
    }
    rows.sort_by(|a, b| a.1.total_cmp(&b.1));
    for pair in rows.windows(2) {
        if pair[0].1 == pair[1].1 {
            return Err(HptfTargetError::DuplicateFrequency {
                line: pair[1].0,
                frequency_hz: pair[1].1,
            });
        }
    }
    Ok(rows
        .into_iter()
        .map(|(_, frequency_hz, level_db)| (frequency_hz, level_db))
        .collect())
}

/// Trim one field and drop the double quotes an Excel/pandas QUOTE_ALL export
/// wraps around every value.
fn clean_target_field(field: &str) -> &str {
    field.trim().trim_matches('"').trim()
}

/// Split one line on its first plausible separator, cleaning each field.
fn split_target_fields(line: &str) -> Vec<&str> {
    if line.contains('\t') {
        line.split('\t').map(clean_target_field).collect()
    } else if line.contains(',') {
        line.split(',').map(clean_target_field).collect()
    } else if line.contains(';') {
        line.split(';').map(clean_target_field).collect()
    } else {
        line.split_whitespace().map(clean_target_field).collect()
    }
}

/// Rejoin a space-separated `20 Hz -3.0` row: a bare unit token directly after
/// the number belongs to the frequency, and the level follows it.
fn split_unit_field(fields: &[&str]) -> Option<(String, usize)> {
    if fields.len() < 3 || fields[0].trim().parse::<f64>().is_err() {
        return None;
    }
    let unit = fields[1].trim().to_ascii_lowercase();
    if !matches!(unit.as_str(), "hz" | "khz" | "k") {
        return None;
    }
    Some((format!("{}{}", fields[0].trim(), fields[1].trim()), 2))
}

/// Metadata keys that close a Squiglink text export after its last data row.
fn is_export_footer_key(text: &str) -> bool {
    matches!(
        text.trim().to_ascii_lowercase().as_str(),
        "overall db"
            | "overall"
            | "decay"
            | "averaging"
            | "smoothing"
            | "source"
            | "saved"
            | "peak"
            | "notes"
            | "comment"
            | "device"
            | "channel"
            | "date"
            | "version"
            | "compensation"
            | "measurement"
    )
}

/// A pre-data line is a header when its first field is a word and its second
/// field is absent, empty, or also a word. `nope,1` is therefore data-shaped
/// and is reported with its line number, not skipped.
fn looks_like_header(fields: &[&str]) -> bool {
    let is_word = |text: &&str| text.chars().any(|c| c.is_ascii_alphabetic());
    fields.first().is_some_and(is_word)
        && (fields.len() == 1
            || fields
                .get(1)
                .is_some_and(|text| text.trim().is_empty() || is_word(text)))
}

/// Parse `20`, `20Hz`, `1kHz` or `20k` as Hz.
fn parse_frequency_hz(text: &str) -> Result<f64, ()> {
    let token = text.trim();
    let lower = token.to_ascii_lowercase();
    for (suffix, scale) in [("khz", 1_000.0), ("hz", 1.0), ("k", 1_000.0)] {
        if let Some(head) = lower.strip_suffix(suffix) {
            let head = head.trim();
            if head.is_empty() {
                return Err(());
            }
            return head
                .parse::<f64>()
                .map(|value| value * scale)
                .map_err(|_| ());
        }
    }
    token.parse().map_err(|_| ())
}

/// Parse `-3.5` or `-3.5dB` as dB.
fn parse_level_db(text: &str) -> Result<f64, ()> {
    let token = text.trim();
    let lower = token.to_ascii_lowercase();
    if let Some(head) = lower.strip_suffix("db") {
        let head = head.trim();
        if head.is_empty() {
            return Err(());
        }
        return head.parse().map_err(|_| ());
    }
    token.parse().map_err(|_| ())
}

/// `ABRAS_SABOTAGE_HPTF_TARGET_IMPORT_STRICT=1|true` routes
/// [`import_target_text`] through the strict comma parser, so the
/// header/separator/unit import tests can be shown red. Test-only.
#[cfg(test)]
fn import_strict_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_HPTF_TARGET_IMPORT_STRICT")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// See the `cfg(test)` definition; the shipped library always imports.
#[cfg(not(test))]
#[inline]
fn import_strict_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_HPTF_TARGET_REVERSED=1|true` accepts a non-increasing knot
/// list, so the rejection test is shown red. Unit-test only: the discriminator
/// is `hptf_target::tests::rejects_non_increasing_frequencies`.
#[cfg(test)]
fn reversed_knots_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_HPTF_TARGET_REVERSED")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// See the `cfg(test)` definition; the shipped library has no reversed-knot path.
#[cfg(not(test))]
#[inline]
fn reversed_knots_sabotage() -> bool {
    false
}

// ---------------------------------------------------------------------------
// Parameterized families (HyprEQ/src/target.rs port)
// ---------------------------------------------------------------------------

/// Selectable target family profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetFamily {
    /// The Harman target family: no extra slope over the baseline.
    Harman,
    /// Diffuse-field family: no extra slope over the baseline.
    DiffuseField,
    /// Diffuse field plus a ~−1.0 dB/octave slope for spatial audio
    /// (Mülleder et al., AES 2025).
    SpatialDiffuseSlope,
}

impl TargetFamily {
    /// Every family, in catalogue order.
    pub const ALL: [Self; 3] = [Self::Harman, Self::DiffuseField, Self::SpatialDiffuseSlope];

    /// The CLI/recipe spelling.
    #[must_use]
    pub fn key(self) -> &'static str {
        match self {
            Self::Harman => "harman",
            Self::DiffuseField => "diffuse",
            Self::SpatialDiffuseSlope => "spatial",
        }
    }

    /// Parse `harman`, `diffuse` or `spatial`, case-insensitively.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "harman" => Some(Self::Harman),
            "diffuse" | "diffuse-field" | "diffuse_field" => Some(Self::DiffuseField),
            "spatial" | "spatial-diffuse-slope" | "spatial_diffuse_slope" => {
                Some(Self::SpatialDiffuseSlope)
            }
            _ => None,
        }
    }

    /// The slope this family adds on top of the baseline, in dB/octave,
    /// anchored at 1 kHz.
    #[must_use]
    pub fn slope_db_per_octave(self) -> f64 {
        match self {
            Self::SpatialDiffuseSlope => -1.0,
            Self::Harman | Self::DiffuseField => 0.0,
        }
    }
}

/// Continuous listener preference modifiers over any baseline target curve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TargetParams {
    /// Bass-shelf gain around 105 Hz (dB).
    pub theta_bass: f64,
    /// Presence / ear-gain high-shelf trim around 2.5 kHz (dB).
    pub theta_mid: f64,
    /// Log-frequency tilt (dB/octave, anchored to 0 dB at 1 kHz).
    pub theta_tilt: f64,
}

impl TargetParams {
    /// The three basis features `[shelf, mid_high_shelf, tilt]` at `f_hz`.
    ///
    /// A finite but non-positive frequency is floored to 1 nHz before the
    /// logarithms: `log2(0)` is `-inf` and IEEE-754 makes `0.0 * -inf` a NaN,
    /// so a baseline row at 0 Hz would poison every knot of the target curve
    /// even when `theta_tilt` was zero. The floor keeps the shelf at its
    /// `f → 0` limit (1), the mid high-shelf at its (0), and the tilt at a large
    /// but finite slope. A non-finite frequency is passed through, not invented.
    #[must_use]
    pub fn features(f_hz: f64) -> [f64; 3] {
        let f = if f_hz.is_finite() {
            f_hz.max(1e-9)
        } else {
            f_hz
        };
        let x_bass = (f / 105.0).powi(2);
        let b = 1.0 / (1.0 + x_bass);
        let x_mid = (f / 2500.0).powi(2);
        let m = x_mid / (1.0 + x_mid);
        let s = (f / 1000.0).log2();
        [b, m, s]
    }

    /// The parameterized deviation from the baseline, in dB. Finite for every
    /// finite frequency.
    #[must_use]
    pub fn delta_db(&self, f_hz: f64) -> f64 {
        if target_params_sabotage() {
            return 0.0;
        }
        let [b, m, s] = Self::features(f_hz);
        self.theta_bass * b + self.theta_mid * m + self.theta_tilt * s
    }

    /// Fill this parameter set from `overrides`, one field at a time: a value
    /// named explicitly (even `0.0`) wins over the recipe's own.
    #[must_use]
    pub fn with_overrides(self, overrides: TargetOverrides) -> Self {
        Self {
            theta_bass: overrides.bass_db.unwrap_or(self.theta_bass),
            theta_mid: overrides.mid_db.unwrap_or(self.theta_mid),
            theta_tilt: overrides.tilt_db.unwrap_or(self.theta_tilt),
        }
    }
}

/// `ABRAS_SABOTAGE_TARGET_PARAMS=1|true` drops the listener trims, so the
/// `params` tests can be shown red. Test-only.
#[cfg(test)]
fn target_params_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_TARGET_PARAMS")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// See the `cfg(test)` definition; the shipped library has no such path.
#[cfg(not(test))]
#[inline]
fn target_params_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_TARGET_SLOPE=1|true` drops the spatial family's slope.
/// Test-only.
#[cfg(test)]
fn target_slope_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_TARGET_SLOPE").ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// See the `cfg(test)` definition; the shipped library has no such path.
#[cfg(not(test))]
#[inline]
fn target_slope_sabotage() -> bool {
    false
}

/// Evaluate `T(f; θ)` over `f_grid` from a baseline curve and a family.
///
/// The baseline is interpolated with the crate PCHIP in `log10(f)`; a baseline
/// with fewer than two knots contributes 0 dB (the HyprEQ rule). The family
/// slope is anchored at 1 kHz, and [`TargetParams::delta_db`] is added at each
/// query.
#[must_use]
pub fn evaluate_target(
    base_pts: &[TargetKnot],
    f_grid: &[f64],
    family: TargetFamily,
    params: TargetParams,
) -> Vec<f64> {
    if base_pts.len() < 2 {
        return f_grid
            .iter()
            .map(|&f| family_slope_db(f, family) + params.delta_db(f))
            .collect();
    }
    let fs: Vec<f64> = base_pts.iter().map(|&(f, _)| f).collect();
    let gs: Vec<f64> = base_pts.iter().map(|&(_, g)| g).collect();
    let base = crate::pchip::Pchip::new(&fs, &gs).eval_grid(f_grid);
    f_grid
        .iter()
        .zip(base)
        .map(|(&f, b)| b + family_slope_db(f, family) + params.delta_db(f))
        .collect()
}

/// The family slope at `f_hz`, in dB, anchored at 1 kHz (`0.0` at `f <= 0`).
fn family_slope_db(f_hz: f64, family: TargetFamily) -> f64 {
    let slope = if target_slope_sabotage() {
        0.0
    } else {
        family.slope_db_per_octave()
    };
    if f_hz > 0.0 && f_hz.is_finite() {
        slope * (f_hz / 1000.0).log2()
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// Named target catalogue (HyprEQ/targets recipes, not curves)
// ---------------------------------------------------------------------------

/// How an embedded baseline curve is stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EmbeddedCurve {
    /// A curve encoded directly as knots (the flat/unity reference, which
    /// encodes no measurement data).
    Knots(&'static [TargetKnot]),
    /// A target curve vendored with the crate and embedded with
    /// `include_bytes!`. The bytes are pinned by upstream commit and SHA-256.
    Csv {
        /// Repo-side file name, for reports.
        file: &'static str,
        /// The embedded bytes.
        bytes: &'static [u8],
        /// SHA-256 of `bytes`, verified by
        /// `vendored_bytes_match_their_recorded_sha256`.
        sha256: &'static str,
        /// Upstream URL at the pinned revision.
        url: &'static str,
    },
}

impl EmbeddedCurve {
    /// The baseline knots this embedded curve holds.
    ///
    /// A vendored CSV is parsed with the lenient importer (it carries an
    /// AutoEq `frequency,raw` header); the import sabotage switch is bypassed
    /// because a shipped curve is not user input.
    fn knots(self) -> Result<Vec<TargetKnot>, TargetResolveError> {
        match self {
            Self::Knots(knots) => Ok(knots.to_vec()),
            Self::Csv { file, bytes, .. } => {
                let text = std::str::from_utf8(bytes).map_err(|error| {
                    TargetResolveError::EmbeddedCurveInvalid {
                        file,
                        reason: format!("not UTF-8: {error}"),
                    }
                })?;
                let knots = parse_flexible_target(text).map_err(|error| {
                    TargetResolveError::EmbeddedCurveInvalid {
                        file,
                        reason: error.to_string(),
                    }
                })?;
                if knots.len() < 2 {
                    return Err(TargetResolveError::BaselineTooShort { knots: knots.len() });
                }
                Ok(knots)
            }
        }
    }
}

/// Where a recipe's baseline curve comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TargetBaseline {
    /// A curve embedded in this crate: the flat/unity reference or a vendored,
    /// permissively licensed AutoEq target curve.
    Embedded(EmbeddedCurve),
    /// A published curve that is measurement data and is therefore not
    /// redistributed: the operator supplies it as a knot file.
    ExternalCsv {
        /// Conventional file name the recipe was written against.
        file: &'static str,
    },
}

/// A named rig-target recipe: published constants over a baseline curve the
/// operator owns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetPreset {
    /// Stable catalogue key (`flat`, `harman-2018`, `beta-2024`, `kb5000-7`).
    pub key: &'static str,
    /// Accepted alternative spellings (case-insensitive, `_` = `-`).
    pub aliases: &'static [&'static str],
    /// Human-readable name for reports.
    pub name: &'static str,
    /// The family the recipe was defined with.
    pub family: TargetFamily,
    /// The shelf/tilt constants the recipe publishes.
    pub params: TargetParams,
    /// HyprEQ `fixture::Fixture` key the target was *defined* on, when stated.
    /// The vocabulary is shared with the KB5000-bridge lane; this module does
    /// not itself enforce measurement/target pairing.
    pub fixture: Option<&'static str>,
    /// Baseline curve source.
    pub baseline: TargetBaseline,
    /// Citation printed in reports.
    pub source: &'static str,
}

/// The flat/unity diffuse-field reference (constant 0 dB).
pub const FLAT_TARGET_KNOTS: &[TargetKnot] = &[(20.0, 0.0), (20_000.0, 0.0)];

/// AutoEq revision the vendored target curves are pinned to.
pub const AUTOEQ_COMMIT: &str = "7ae0f56d53074872b028649617a22bbb4232feb7";

const AUTOEQ_HARMAN_OVER_EAR_2018: &[u8] =
    include_bytes!("../assets/autoeq/harman-over-ear-2018.csv");
const AUTOEQ_HARMAN_OVER_EAR_2018_SHA256: &str =
    "12797010a78a693adeaa3e91f961e88cca3d25abc7883d144369915fc7c18f7c";
const AUTOEQ_HARMAN_OVER_EAR_2018_URL: &str = concat!(
    "https://raw.githubusercontent.com/jaakkopasanen/AutoEq/",
    "7ae0f56d53074872b028649617a22bbb4232feb7",
    "/targets/Harman%20over-ear%202018.csv"
);

const AUTOEQ_HARMAN_OVER_EAR_2018_WITHOUT_BASS: &[u8] =
    include_bytes!("../assets/autoeq/harman-over-ear-2018-without-bass.csv");
const AUTOEQ_HARMAN_OVER_EAR_2018_WITHOUT_BASS_SHA256: &str =
    "108d62ddb7e421db03f7b4a323ab9c6cbb931091aeaac3a7225218a57e00e1fd";
const AUTOEQ_HARMAN_OVER_EAR_2018_WITHOUT_BASS_URL: &str = concat!(
    "https://raw.githubusercontent.com/jaakkopasanen/AutoEq/",
    "7ae0f56d53074872b028649617a22bbb4232feb7",
    "/targets/Harman%20over-ear%202018%20without%20bass.csv"
);

const AUTOEQ_HARMAN_IN_EAR_2019: &[u8] = include_bytes!("../assets/autoeq/harman-in-ear-2019.csv");
const AUTOEQ_HARMAN_IN_EAR_2019_SHA256: &str =
    "9f7acab72e1f7507889a13d4278390089d495ccedcfd3aa48df939a6c7491139";
const AUTOEQ_HARMAN_IN_EAR_2019_URL: &str = concat!(
    "https://raw.githubusercontent.com/jaakkopasanen/AutoEq/",
    "7ae0f56d53074872b028649617a22bbb4232feb7",
    "/targets/Harman%20in-ear%202019.csv"
);

const AUTOEQ_DIFFUSE_FIELD_5128: &[u8] = include_bytes!("../assets/autoeq/diffuse-field-5128.csv");
const AUTOEQ_DIFFUSE_FIELD_5128_SHA256: &str =
    "f906951f4ef7229fee579ca0bb574eec4aeea93f69e1e224ca4f94461836d361";
const AUTOEQ_DIFFUSE_FIELD_5128_URL: &str = concat!(
    "https://raw.githubusercontent.com/jaakkopasanen/AutoEq/",
    "7ae0f56d53074872b028649617a22bbb4232feb7",
    "/targets/Diffuse%20field%205128.csv"
);

const AUTOEQ_DIFFUSE_FIELD_GRAS_KEMAR: &[u8] =
    include_bytes!("../assets/autoeq/diffuse-field-gras-kemar.csv");
const AUTOEQ_DIFFUSE_FIELD_GRAS_KEMAR_SHA256: &str =
    "96b0ea7df98adb2024b1261d131360a74825f75e53fb664644a381ffb55ce426";
const AUTOEQ_DIFFUSE_FIELD_GRAS_KEMAR_URL: &str = concat!(
    "https://raw.githubusercontent.com/jaakkopasanen/AutoEq/",
    "7ae0f56d53074872b028649617a22bbb4232feb7",
    "/targets/Diffuse%20field%20GRAS%20KEMAR.csv"
);

/// The named target recipes, in catalogue order.
///
/// Constants and provenance are from HyprEQ v1.0.1 `targets/` (commit
/// `4bc0ceae`). The HyprEQ published curves are measurement data and are not
/// redistributed, so `harman-2018`, `beta-2024` and `kb5000-7` keep their
/// original contract and need `--target-base <your-copy.csv>`. `flat` embeds a
/// constant reference, and the `autoeq:*` recipes embed MIT-licensed AutoEq
/// curves pinned by commit and SHA-256 (see `assets/autoeq/PROVENANCE.md`).
/// KB5000_7 is never a tracked asset.
pub const TARGET_PRESETS: &[TargetPreset] = &[
    TargetPreset {
        key: "flat",
        aliases: &["unity", "0db", "zero"],
        name: "Flat (unity diffuse-field reference)",
        family: TargetFamily::Harman,
        params: TargetParams {
            theta_bass: 0.0,
            theta_mid: 0.0,
            theta_tilt: 0.0,
        },
        fixture: None,
        baseline: TargetBaseline::Embedded(EmbeddedCurve::Knots(FLAT_TARGET_KNOTS)),
        source: "Constant 0 dB reference; embedded because it encodes no measurement data.",
    },
    TargetPreset {
        key: "harman-2018",
        aliases: &[
            "harman2018",
            "harman_2018",
            "harman-over-ear-2018",
            "harman over-ear 2018",
        ],
        name: "Harman over-ear 2018",
        family: TargetFamily::Harman,
        params: TargetParams {
            theta_bass: 0.0,
            theta_mid: 0.0,
            theta_tilt: 0.0,
        },
        fixture: Some("gras_45ca"),
        baseline: TargetBaseline::ExternalCsv {
            file: "Harman over-ear 2018.csv",
        },
        source: "Harman over-ear target (2018 revision), as distributed in \
                 jaakkopasanen/AutoEq (MIT); the curve is measurement data and is \
                 not embedded here — pass --target-base with your copy, or select \
                 the vendored `autoeq:harman-over-ear-2018` recipe.",
    },
    TargetPreset {
        key: "beta-2024",
        aliases: &[
            "harman-beta-2024",
            "harman_beta_2024",
            "harman-beta-2024-5128",
            "harman_beta_2024_5128",
            "beta2024",
        ],
        name: "Harman Beta 2024 (B&K 5128)",
        family: TargetFamily::DiffuseField,
        params: TargetParams {
            theta_bass: 6.4,
            theta_mid: -1.4,
            theta_tilt: 0.0,
        },
        fixture: Some("bk5128"),
        baseline: TargetBaseline::ExternalCsv {
            file: "bk5128_df.csv",
        },
        source: "Sean Olive, CanJam NYC 2024 pilot, as reported by SoundGuys; \
                 +6.4 dB shelf below 105 Hz and -1.4 dB ear-gain trim above 2.5 kHz \
                 over a B&K 5128 diffuse-field baseline the operator supplies \
                 (HyprEQ targets/README.md, v1.0.1).",
    },
    TargetPreset {
        key: "kb5000-7",
        aliases: &[
            "kb5000_7",
            "kb50007",
            "harman-kb5000-7",
            "harman_kb5000_7",
            "kb5000-7-olive-clark-2025",
        ],
        name: "KB5000_7 (Olive & Clark 2025)",
        family: TargetFamily::Harman,
        params: TargetParams {
            theta_bass: 0.0,
            theta_mid: 0.0,
            theta_tilt: 0.0,
        },
        fixture: Some("gras_kb5000"),
        baseline: TargetBaseline::ExternalCsv {
            file: "kb5000_7.csv",
        },
        source: "Olive & Clark, Express Paper 394, AES 159th Convention (Long \
                 Beach, 2025), eLibrary 23068; the KB5000_7 curve is published as \
                 data by the authors and is not embedded — supply your copy as \
                 --target-base (HyprEQ targets/README.md, v1.0.1).",
    },
    TargetPreset {
        key: "autoeq:harman-over-ear-2018",
        aliases: &[],
        name: "Harman over-ear 2018 (AutoEq)",
        family: TargetFamily::Harman,
        params: TargetParams {
            theta_bass: 0.0,
            theta_mid: 0.0,
            theta_tilt: 0.0,
        },
        fixture: None,
        baseline: TargetBaseline::Embedded(EmbeddedCurve::Csv {
            file: "harman-over-ear-2018.csv",
            bytes: AUTOEQ_HARMAN_OVER_EAR_2018,
            sha256: AUTOEQ_HARMAN_OVER_EAR_2018_SHA256,
            url: AUTOEQ_HARMAN_OVER_EAR_2018_URL,
        }),
        source: "Vendored byte-for-byte from jaakkopasanen/AutoEq at commit \
                 7ae0f56d53074872b028649617a22bbb4232feb7, targets/Harman over-ear \
                 2018.csv (MIT, Copyright (c) 2018-2022 Jaakko Pasanen); see \
                 assets/autoeq/PROVENANCE.md and the per-file .csv.json sidecar.",
    },
    TargetPreset {
        key: "autoeq:harman-over-ear-2018-without-bass",
        aliases: &[],
        name: "Harman over-ear 2018 without bass (AutoEq)",
        family: TargetFamily::Harman,
        params: TargetParams {
            theta_bass: 0.0,
            theta_mid: 0.0,
            theta_tilt: 0.0,
        },
        fixture: None,
        baseline: TargetBaseline::Embedded(EmbeddedCurve::Csv {
            file: "harman-over-ear-2018-without-bass.csv",
            bytes: AUTOEQ_HARMAN_OVER_EAR_2018_WITHOUT_BASS,
            sha256: AUTOEQ_HARMAN_OVER_EAR_2018_WITHOUT_BASS_SHA256,
            url: AUTOEQ_HARMAN_OVER_EAR_2018_WITHOUT_BASS_URL,
        }),
        source: "Vendored byte-for-byte from jaakkopasanen/AutoEq at commit \
                 7ae0f56d53074872b028649617a22bbb4232feb7, targets/Harman over-ear \
                 2018 without bass.csv (MIT, Copyright (c) 2018-2022 Jaakko \
                 Pasanen); see assets/autoeq/PROVENANCE.md.",
    },
    TargetPreset {
        key: "autoeq:harman-in-ear-2019",
        aliases: &[],
        name: "Harman in-ear 2019 (AutoEq)",
        family: TargetFamily::Harman,
        params: TargetParams {
            theta_bass: 0.0,
            theta_mid: 0.0,
            theta_tilt: 0.0,
        },
        fixture: None,
        baseline: TargetBaseline::Embedded(EmbeddedCurve::Csv {
            file: "harman-in-ear-2019.csv",
            bytes: AUTOEQ_HARMAN_IN_EAR_2019,
            sha256: AUTOEQ_HARMAN_IN_EAR_2019_SHA256,
            url: AUTOEQ_HARMAN_IN_EAR_2019_URL,
        }),
        source: "Vendored byte-for-byte from jaakkopasanen/AutoEq at commit \
                 7ae0f56d53074872b028649617a22bbb4232feb7, targets/Harman in-ear \
                 2019.csv (MIT, Copyright (c) 2018-2022 Jaakko Pasanen); see \
                 assets/autoeq/PROVENANCE.md.",
    },
    TargetPreset {
        key: "autoeq:diffuse-field-5128",
        aliases: &[],
        name: "Diffuse field 5128 (AutoEq)",
        family: TargetFamily::DiffuseField,
        params: TargetParams {
            theta_bass: 0.0,
            theta_mid: 0.0,
            theta_tilt: 0.0,
        },
        fixture: Some("bk5128"),
        baseline: TargetBaseline::Embedded(EmbeddedCurve::Csv {
            file: "diffuse-field-5128.csv",
            bytes: AUTOEQ_DIFFUSE_FIELD_5128,
            sha256: AUTOEQ_DIFFUSE_FIELD_5128_SHA256,
            url: AUTOEQ_DIFFUSE_FIELD_5128_URL,
        }),
        source: "Vendored byte-for-byte from jaakkopasanen/AutoEq at commit \
                 7ae0f56d53074872b028649617a22bbb4232feb7, targets/Diffuse field \
                 5128.csv (MIT, Copyright (c) 2018-2022 Jaakko Pasanen); see \
                 assets/autoeq/PROVENANCE.md.",
    },
    TargetPreset {
        key: "autoeq:diffuse-field-gras-kemar",
        aliases: &[],
        name: "Diffuse field GRAS KEMAR (AutoEq)",
        family: TargetFamily::DiffuseField,
        params: TargetParams {
            theta_bass: 0.0,
            theta_mid: 0.0,
            theta_tilt: 0.0,
        },
        fixture: Some("gras_45ca"),
        baseline: TargetBaseline::Embedded(EmbeddedCurve::Csv {
            file: "diffuse-field-gras-kemar.csv",
            bytes: AUTOEQ_DIFFUSE_FIELD_GRAS_KEMAR,
            sha256: AUTOEQ_DIFFUSE_FIELD_GRAS_KEMAR_SHA256,
            url: AUTOEQ_DIFFUSE_FIELD_GRAS_KEMAR_URL,
        }),
        source: "Vendored byte-for-byte from jaakkopasanen/AutoEq at commit \
                 7ae0f56d53074872b028649617a22bbb4232feb7, targets/Diffuse field \
                 GRAS KEMAR.csv (MIT, Copyright (c) 2018-2022 Jaakko Pasanen); see \
                 assets/autoeq/PROVENANCE.md.",
    },
];

/// Normalise a catalogue spelling: trimmed, lower-case, `_` folded to `-`.
fn normalize_preset_key(text: &str) -> String {
    text.trim().to_ascii_lowercase().replace('_', "-")
}

/// Resolve a catalogue name or alias to its recipe. Case-insensitive;
/// underscores and hyphens are interchangeable.
#[must_use]
pub fn target_preset(name: &str) -> Option<&'static TargetPreset> {
    let key = normalize_preset_key(name);
    TARGET_PRESETS.iter().find(|preset| {
        preset.key == key
            || preset
                .aliases
                .iter()
                .any(|alias| normalize_preset_key(alias) == key)
    })
}

/// The catalogue's stable keys, for error messages and `--help`.
#[must_use]
pub fn target_preset_keys() -> Vec<&'static str> {
    TARGET_PRESETS.iter().map(|preset| preset.key).collect()
}

// ---------------------------------------------------------------------------
// KB5000_7 baseline discovery (operator-supplied measurement data)
// ---------------------------------------------------------------------------

/// Conventional file name of the operator's KB5000_7 baseline.
///
/// The published KB5000_7 curve is measurement data (Olive & Clark, AES 2025)
/// and is not redistributed with ABRAS; this file is user data.
pub const KB5000_BASELINE_FILE: &str = "kb5000_7.csv";

/// Environment variable naming the operator's KB5000_7 file directly.
pub const KB5000_CSV_ENV: &str = "ABRAS_KB5000_CSV";

/// Test-only switch that makes discovery report nothing.
pub const SABOTAGE_KB5000_RESOLVE_SKIP: &str = "ABRAS_SABOTAGE_KB5000_RESOLVE_SKIP";

/// Search roots for [`resolve_kb5000_baseline`].
///
/// The roots are explicit so tests can exercise the search policy without
/// mutating process-wide environment variables, and so a caller that already
/// knows its data directories does not have to consult the environment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Kb5000Roots {
    /// Path named by the caller (the GUI field or a CLI flag); wins outright.
    pub explicit: Option<PathBuf>,
    /// `$ABRAS_KB5000_CSV`, when set and non-empty.
    pub env_csv: Option<PathBuf>,
    /// `$XDG_DATA_HOME`, when set to an absolute path (the XDG spec ignores a
    /// relative value).
    pub xdg_data_home: Option<PathBuf>,
    /// `$HOME`, when set and non-empty.
    pub home: Option<PathBuf>,
}

impl Kb5000Roots {
    /// Read the process environment. `explicit` wins over every root.
    #[must_use]
    pub fn from_env(explicit: Option<&Path>) -> Self {
        let env_csv = std::env::var_os(KB5000_CSV_ENV)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from);
        let xdg_data_home = std::env::var_os("XDG_DATA_HOME")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .filter(|path| path.is_absolute());
        let home = std::env::var_os("HOME")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from);
        Self {
            explicit: explicit.map(Path::to_path_buf),
            env_csv,
            xdg_data_home,
            home,
        }
    }

    /// No roots at all: discovery always reports nothing.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// Every candidate path, in search order, de-duplicated:
    ///
    /// 1. the explicit path;
    /// 2. `$ABRAS_KB5000_CSV`;
    /// 3. `$XDG_DATA_HOME/abras/kb5000_7.csv`;
    /// 4. `$HOME/.local/share/abras/kb5000_7.csv`;
    /// 5. `$HOME/.cache/abras/kb5000_7.csv`.
    #[must_use]
    pub fn candidates(&self) -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = Vec::new();
        if let Some(path) = &self.explicit {
            push_unique(&mut paths, path.clone());
        }
        if let Some(path) = &self.env_csv {
            push_unique(&mut paths, path.clone());
        }
        if let Some(root) = &self.xdg_data_home {
            push_unique(&mut paths, root.join("abras").join(KB5000_BASELINE_FILE));
        }
        if let Some(home) = &self.home {
            push_unique(
                &mut paths,
                home.join(".local/share/abras").join(KB5000_BASELINE_FILE),
            );
            push_unique(
                &mut paths,
                home.join(".cache/abras").join(KB5000_BASELINE_FILE),
            );
        }
        paths
    }

    /// The first candidate that is an existing regular file.
    #[must_use]
    pub fn resolve(&self) -> Option<PathBuf> {
        if kb5000_resolve_sabotage() {
            return None;
        }
        self.candidates().into_iter().find(|path| path.is_file())
    }
}

fn push_unique(paths: &mut Vec<PathBuf>, path: PathBuf) {
    if !paths.contains(&path) {
        paths.push(path);
    }
}

/// Resolve the operator's KB5000_7 baseline file.
///
/// `explicit` is the path the operator typed; when it is `None` (or does not
/// exist) the search continues through `$ABRAS_KB5000_CSV`,
/// `$XDG_DATA_HOME/abras/kb5000_7.csv`, `~/.local/share/abras/kb5000_7.csv`
/// and `~/.cache/abras/kb5000_7.csv`. The first existing regular file wins;
/// `None` means no copy is installed. The curve is never embedded and never
/// fabricated — KB5000_7 is user data for personal use.
#[must_use]
pub fn resolve_kb5000_baseline(explicit: Option<&Path>) -> Option<PathBuf> {
    Kb5000Roots::from_env(explicit).resolve()
}

/// Every location [`resolve_kb5000_baseline`] searches, in order, so a missing
/// baseline notice can name all of them.
#[must_use]
pub fn kb5000_baseline_candidates(explicit: Option<&Path>) -> Vec<PathBuf> {
    Kb5000Roots::from_env(explicit).candidates()
}

/// `ABRAS_SABOTAGE_KB5000_RESOLVE_SKIP=1|true` makes discovery report nothing,
/// so `resolves_the_kb5000_file_from_xdg_data_home` can be shown red.
/// Test-only.
#[cfg(test)]
fn kb5000_resolve_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var(SABOTAGE_KB5000_RESOLVE_SKIP).ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// See the `cfg(test)` definition; the shipped library always discovers.
#[cfg(not(test))]
#[inline]
fn kb5000_resolve_sabotage() -> bool {
    false
}

/// Why a named recipe could not produce a baseline curve.
#[derive(Debug, Clone, PartialEq)]
pub enum TargetResolveError {
    /// No catalogue entry matched the requested name.
    UnknownPreset {
        /// The name the caller asked for.
        name: String,
    },
    /// The recipe points at a published curve the caller has not supplied.
    BaselineRequired {
        /// Repo-side name of the recipe.
        preset: &'static str,
        /// Conventional baseline file name.
        file: &'static str,
    },
    /// A supplied baseline held fewer than two usable knots.
    BaselineTooShort {
        /// How many knots were supplied.
        knots: usize,
    },
    /// `--target-base` was supplied for a recipe that embeds its own curve.
    BaselineNotUsed {
        /// Repo-side name of the recipe.
        preset: &'static str,
    },
    /// A curve embedded in the crate did not parse. This is an internal
    /// invariant failure, not a user error.
    EmbeddedCurveInvalid {
        /// Repo-side file name of the embedded curve.
        file: &'static str,
        /// The parse failure.
        reason: String,
    },
}

impl fmt::Display for TargetResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownPreset { name } => write!(
                f,
                "unknown target preset '{name}' (expected one of: {})",
                target_preset_keys().join(", ")
            ),
            Self::BaselineRequired { preset, file } => write!(
                f,
                "target preset '{preset}' needs the operator's baseline curve: pass it \
                 with --target-base (the recipe was written against '{file}'; the \
                 published curve is measurement data and is not embedded)"
            ),
            Self::BaselineTooShort { knots } => write!(
                f,
                "the --target-base curve holds {knots} usable knot(s); a target needs \
                 at least two"
            ),
            Self::BaselineNotUsed { preset } => write!(
                f,
                "target preset '{preset}' embeds its own baseline; --target-base is \
                 not used by this recipe"
            ),
            Self::EmbeddedCurveInvalid { file, reason } => write!(
                f,
                "the target curve embedded from '{file}' is invalid: {reason}"
            ),
        }
    }
}

impl std::error::Error for TargetResolveError {}

impl TargetPreset {
    /// Resolve this recipe's baseline, consuming `supplied` when the recipe
    /// needs an operator curve.
    pub fn resolve_baseline(
        &self,
        supplied: Option<&[TargetKnot]>,
    ) -> Result<Vec<TargetKnot>, TargetResolveError> {
        match self.baseline {
            TargetBaseline::Embedded(curve) => {
                if supplied.is_some() {
                    return Err(TargetResolveError::BaselineNotUsed { preset: self.key });
                }
                curve.knots()
            }
            TargetBaseline::ExternalCsv { file } => match supplied {
                Some(knots) if knots.len() >= 2 => Ok(knots.to_vec()),
                Some(knots) => Err(TargetResolveError::BaselineTooShort { knots: knots.len() }),
                None => Err(TargetResolveError::BaselineRequired {
                    preset: self.key,
                    file,
                }),
            },
        }
    }
}

/// Explicit command-line overrides of a recipe's family and trims.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TargetOverrides {
    /// Family named on the command line (`None` = use the recipe's).
    pub family: Option<TargetFamily>,
    /// Bass-shelf trim in dB (`Some(0.0)` is a decision, not an absence).
    pub bass_db: Option<f64>,
    /// Ear-gain high-shelf trim in dB.
    pub mid_db: Option<f64>,
    /// Tilt in dB/octave.
    pub tilt_db: Option<f64>,
}

impl TargetOverrides {
    /// True when the command line named no family and no trim, so an explicit
    /// knot file can be used unchanged.
    #[must_use]
    pub fn is_noop(&self) -> bool {
        self.family.is_none()
            && self.bass_db.is_none()
            && self.mid_db.is_none()
            && self.tilt_db.is_none()
    }
}

/// A fully resolved target: baseline knots plus the family and trims in force.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetSpec {
    /// The catalogue recipe this spec came from, when it came from one.
    pub preset: Option<&'static TargetPreset>,
    /// Baseline curve in `(frequency_hz, level_db)` knots.
    pub baseline: Vec<TargetKnot>,
    /// Family in force after overrides.
    pub family: TargetFamily,
    /// Trims in force after overrides.
    pub params: TargetParams,
}

impl TargetSpec {
    /// Resolve a catalogue recipe with optional operator baseline and overrides.
    pub fn from_preset(
        preset: &'static TargetPreset,
        supplied_baseline: Option<&[TargetKnot]>,
        overrides: TargetOverrides,
    ) -> Result<Self, TargetResolveError> {
        let baseline = preset.resolve_baseline(supplied_baseline)?;
        Ok(Self {
            preset: Some(preset),
            baseline,
            family: overrides.family.unwrap_or(preset.family),
            params: preset.params.with_overrides(overrides),
        })
    }

    /// Build a spec over an explicit (`--df-target` / `--target-csv`) baseline.
    #[must_use]
    pub fn from_baseline(baseline: Vec<TargetKnot>, overrides: TargetOverrides) -> Self {
        Self {
            preset: None,
            baseline,
            family: overrides.family.unwrap_or(TargetFamily::Harman),
            params: TargetParams::default().with_overrides(overrides),
        }
    }

    /// Evaluate the target in dB on `f_grid`.
    #[must_use]
    pub fn evaluate_db(&self, f_grid: &[f64]) -> Vec<f64> {
        evaluate_target(&self.baseline, f_grid, self.family, self.params)
    }

    /// Evaluate the target as bake-ready knots on a strictly increasing grid.
    #[must_use]
    pub fn evaluate_knots(&self, f_grid: &[f64]) -> Vec<TargetKnot> {
        f_grid
            .iter()
            .copied()
            .zip(self.evaluate_db(f_grid))
            .collect()
    }
}

/// A geometric grid from `f_min_hz` to `f_max_hz` at `bins_per_octave`
/// resolution, endpoints exact; empty for a degenerate span.
///
/// This is the interpolation grid the parameterized target is evaluated on
/// before it reaches [`Regime2Config`](crate::sofa::Regime2Config), so a trim's
/// smooth basis is sampled finely and then PCHIP-interpolated by the bake.
#[must_use]
pub fn log_grid(f_min_hz: f64, f_max_hz: f64, bins_per_octave: usize) -> Vec<f64> {
    if bins_per_octave == 0
        || !f_min_hz.is_finite()
        || !f_max_hz.is_finite()
        || f_min_hz <= 0.0
        || f_max_hz <= f_min_hz
    {
        return Vec::new();
    }
    let intervals = (bins_per_octave as f64 * (f_max_hz / f_min_hz).log2()).ceil() as usize;
    if intervals == 0 {
        return Vec::new();
    }
    let ratio = f_max_hz / f_min_hz;
    let mut grid: Vec<f64> = (0..=intervals)
        .map(|i| f_min_hz * ratio.powf(i as f64 / intervals as f64))
        .collect();
    if let Some(first) = grid.first_mut() {
        *first = f_min_hz;
    }
    if let Some(last) = grid.last_mut() {
        *last = f_max_hz;
    }
    grid
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_a_valid_curve() {
        let knots = parse_target_curve(
            "# diffuse-field target, operator-supplied\n\
             20,-6.0\n\
             \n\
             1000,0.0\n\
             20000,-4.5\n",
        )
        .expect("valid curve");
        assert_eq!(knots, vec![(20.0, -6.0), (1000.0, 0.0), (20000.0, -4.5)]);
    }

    #[test]
    fn accepts_a_single_knot_as_a_flat_target() {
        assert_eq!(
            parse_target_curve("1000,0.0\n").expect("single knot"),
            vec![(1000.0, 0.0)]
        );
    }

    #[test]
    fn rejects_empty_input() {
        for text in ["", "   \n\n", "# only a comment\n"] {
            assert_eq!(
                parse_target_curve(text),
                Err(HptfTargetError::Empty),
                "input {text:?} must be rejected as empty"
            );
        }
    }

    #[test]
    fn rejects_non_finite_values() {
        assert!(matches!(
            parse_target_curve("NaN,0\n"),
            Err(HptfTargetError::NonFiniteFrequency { line: 1, .. })
        ));
        assert!(matches!(
            parse_target_curve("-inf,0\n"),
            Err(HptfTargetError::NonFiniteFrequency { .. })
        ));
        assert!(matches!(
            parse_target_curve("1000,inf\n"),
            Err(HptfTargetError::NonFiniteLevel { line: 1, .. })
        ));
        assert!(matches!(
            parse_target_curve("20,0\n1000,NaN\n"),
            Err(HptfTargetError::NonFiniteLevel { line: 2, .. })
        ));
    }

    #[test]
    fn rejects_non_positive_frequency() {
        assert!(matches!(
            parse_target_curve("0,0\n"),
            Err(HptfTargetError::NonPositiveFrequency { line: 1, .. })
        ));
        assert!(matches!(
            parse_target_curve("-20,-3\n"),
            Err(HptfTargetError::NonPositiveFrequency { line: 1, .. })
        ));
        assert!(matches!(
            parse_target_curve("20,0\n0,1\n"),
            Err(HptfTargetError::NonPositiveFrequency { line: 2, .. })
        ));
    }

    #[test]
    fn rejects_non_increasing_frequencies() {
        let reversed = "20000,-4\n1000,0\n20,-6\n";
        assert!(
            matches!(
                parse_target_curve(reversed),
                Err(HptfTargetError::NotIncreasing {
                    line: 2,
                    previous_hz,
                    frequency_hz,
                }) if previous_hz == 20000.0 && frequency_hz == 1000.0
            ),
            "a reversed list must be rejected, got {:?}",
            parse_target_curve(reversed)
        );
        let duplicate = "1000,0\n1000,1\n";
        assert!(matches!(
            parse_target_curve(duplicate),
            Err(HptfTargetError::NotIncreasing { line: 2, .. })
        ));
    }

    #[test]
    fn rejects_a_line_without_exactly_two_fields() {
        assert!(matches!(
            parse_target_curve("1000\n"),
            Err(HptfTargetError::FieldCount { line: 1, .. })
        ));
        assert!(matches!(
            parse_target_curve("1000,0,1\n"),
            Err(HptfTargetError::FieldCount { line: 1, .. })
        ));
        assert!(matches!(
            parse_target_curve("1000,\n"),
            Err(HptfTargetError::FieldCount { line: 1, .. })
        ));
        assert!(matches!(
            parse_target_curve("frequency_hz,level_db\n"),
            Err(HptfTargetError::NotANumber {
                line: 1,
                field: "frequency_hz",
                ..
            })
        ));
    }

    #[test]
    fn imports_autoeq_target_csv_with_its_header() {
        let knots = import_target_text("frequency,raw\n20.00,-4.25\n20.20,-4.25\n1000.00,0.00\n")
            .expect("AutoEq target CSV");
        assert_eq!(knots, vec![(20.0, -4.25), (20.2, -4.25), (1_000.0, 0.0)]);
    }

    #[test]
    fn imports_rew_text_export_with_comments_spaces_and_a_phase_column() {
        // REW writes a `*` header block, tab- or space-separated rows, and an
        // optional third phase column that the importer ignores.
        let text = "* Frequency response\n\
                    * Measurement: operator sweep\n\
                    20.0\t-6.0\t0.0\n\
                    1000.0 -0.5 12.3\n\
                    20000.0 -4.5 45.0\n";
        let knots = import_target_text(text).expect("REW text export");
        assert_eq!(knots.len(), 3);
        assert_eq!(knots[0], (20.0, -6.0));
        assert!((knots[1].0 - 1_000.0).abs() < 1e-12);
        assert!((knots[1].1 + 0.5).abs() < 1e-12);
        assert!((knots[2].1 + 4.5).abs() < 1e-12);
    }

    #[test]
    fn imports_squiglink_and_plain_headers_with_any_separator() {
        let expected = vec![(20.0, -3.0), (1_000.0, 0.0)];
        for text in [
            "Frequency,Amplitude\n20,-3\n1000,0\n",
            "freq,raw\n20,-3\n1000,0\n",
            "freq;dB\n20;-3\n1000;0\n",
            "freq db\n20 -3\n1000 0\n",
            "20, -3\n1000, 0\n",
        ] {
            assert_eq!(
                import_target_text(text).expect(text),
                expected,
                "input {text:?}"
            );
        }
    }

    #[test]
    fn imports_khz_units_and_sorts_a_descending_export() {
        let knots = import_target_text("20kHz,-4\n1kHz,0dB\n20Hz,-2\n").expect("units");
        assert_eq!(knots, vec![(20.0, -2.0), (1_000.0, 0.0), (20_000.0, -4.0)]);
    }

    #[test]
    fn imports_a_squiglink_export_with_its_metadata_footer() {
        // The real Squiglink text database export closes with key/value
        // metadata (`overall dB`, `decay`, `averaging`, `source`, `saved`,
        // `peak`); those rows end the data instead of failing the import.
        let text = "Frequency\tdB\tUnweighted\n\
                    19.5\t56.6\t\n\
                    20.1\t57.1\t\n\
                    20000\t41.1\t\n\
                    overall dB\t0.0 dB\n\
                    decay\tAverage\n\
                    averaging\tNo Smoothing\n\
                    source\tTotally Made Up\n\
                    \n\
                    saved\t--/-/--, --:-- AM\n\
                    peak\t0.0Hz\n";
        let knots = import_target_text(text).expect("Squiglink export");
        assert_eq!(knots.len(), 3);
        assert_eq!(knots[0], (19.5, 56.6));
        assert_eq!(knots[2], (20_000.0, 41.1));
    }

    #[test]
    fn imports_quoted_csv_fields_from_a_spreadsheet_export() {
        // Excel/pandas QUOTE_ALL wraps every field, including the header.
        let text = "\"frequency\",\"raw\"\n\"20.00\",\"-4.25\"\n\"1000.00\",\"0.00\"\n";
        let knots = import_target_text(text).expect("quoted CSV");
        assert_eq!(knots, vec![(20.0, -4.25), (1_000.0, 0.0)]);
    }

    #[test]
    fn imports_space_separated_rows_that_keep_their_units() {
        // A hand-made text file may keep a space between the number and unit.
        let knots = import_target_text("freq dB\n20 Hz -3.0\n1 kHz 0.5\n20k -4.5\n")
            .expect("space-separated units");
        assert_eq!(knots, vec![(20.0, -3.0), (1_000.0, 0.5), (20_000.0, -4.5)]);
    }

    #[test]
    fn import_errors_name_the_offending_line() {
        // A malformed data row after the header is reported, not silently
        // skipped as if it were another header.
        assert!(matches!(
            import_target_text("frequency,raw\n20,0\nnope,1\n"),
            Err(HptfTargetError::NotANumber {
                line: 3,
                field: "frequency_hz",
                ..
            })
        ));
        assert!(matches!(
            import_target_text("20,0\n20,1\n"),
            Err(HptfTargetError::DuplicateFrequency {
                line: 2,
                frequency_hz,
            }) if frequency_hz == 20.0
        ));
        assert!(matches!(
            import_target_text("20\n"),
            Err(HptfTargetError::FieldCount { line: 1, .. })
        ));
        assert!(matches!(
            import_target_text("frequency,raw\n"),
            Err(HptfTargetError::Empty)
        ));
        assert!(matches!(
            import_target_text("20,0\n1000,NaN\n"),
            Err(HptfTargetError::NonFiniteLevel { line: 2, .. })
        ));
    }

    #[test]
    fn embedded_autoeq_presets_parse_and_differ_from_flat() {
        let grid = log_grid(20.0, 20_000.0, 12);
        let flat = TargetSpec::from_preset(
            target_preset("flat").expect("flat"),
            None,
            TargetOverrides::default(),
        )
        .expect("flat spec")
        .evaluate_db(&grid);
        for key in [
            "autoeq:harman-over-ear-2018",
            "autoeq:harman-over-ear-2018-without-bass",
            "autoeq:harman-in-ear-2019",
            "autoeq:diffuse-field-5128",
            "autoeq:diffuse-field-gras-kemar",
        ] {
            let preset = target_preset(key).unwrap_or_else(|| panic!("missing {key}"));
            let spec = TargetSpec::from_preset(preset, None, TargetOverrides::default())
                .unwrap_or_else(|error| panic!("{key}: {error}"));
            assert!(
                spec.baseline.len() > 100,
                "{key} has only {} knots",
                spec.baseline.len()
            );
            assert!(
                spec.baseline.windows(2).all(|pair| pair[0].0 < pair[1].0),
                "{key} must be sorted and single-valued"
            );
            let db = spec.evaluate_db(&grid);
            assert!(
                db.iter()
                    .zip(&flat)
                    .any(|(value, unity)| (value - unity).abs() > 1.0),
                "{key} must differ from flat: {db:?}"
            );
            let refused = TargetSpec::from_preset(
                preset,
                Some(&[(20.0, 0.0), (20_000.0, 0.0)]),
                TargetOverrides::default(),
            )
            .expect_err("an embedded curve is not replaced by --target-base");
            assert!(matches!(
                refused,
                TargetResolveError::BaselineNotUsed { .. }
            ));
        }
    }

    #[test]
    fn vendored_bytes_match_their_recorded_sha256() {
        use sha2::Digest as _;
        let mut checked = std::collections::BTreeSet::new();
        for preset in TARGET_PRESETS {
            let TargetBaseline::Embedded(EmbeddedCurve::Csv {
                file,
                bytes,
                sha256,
                url,
            }) = preset.baseline
            else {
                continue;
            };
            assert_eq!(
                format!("{:x}", sha2::Sha256::digest(bytes)),
                sha256,
                "{file} does not match its recorded SHA-256"
            );
            assert!(
                url.contains(AUTOEQ_COMMIT),
                "{file}: URL is not pinned to {AUTOEQ_COMMIT}: {url}"
            );
            checked.insert(file);
        }
        assert_eq!(
            checked.len(),
            5,
            "every vendored AutoEq file must be checked: {checked:?}"
        );
    }

    #[test]
    fn resolves_the_kb5000_file_from_xdg_data_home() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "abras-kb5000-resolve-{}-{nanos}",
            std::process::id()
        ));
        let data = root.join("abras");
        std::fs::create_dir_all(&data).expect("temp data dir");
        let file = data.join(KB5000_BASELINE_FILE);
        std::fs::write(&file, "20,0\n1000,-1\n20000,-3\n").expect("temp baseline");

        let roots = Kb5000Roots {
            xdg_data_home: Some(root.clone()),
            ..Kb5000Roots::none()
        };
        let candidates = roots.candidates();
        assert_eq!(candidates, vec![file.clone()], "{candidates:?}");
        assert_eq!(roots.resolve(), Some(file.clone()));

        // An explicit path wins over every discovery root, and a directory is
        // not a baseline file.
        let other = root.join("explicit.csv");
        std::fs::write(&other, "20,0\n20000,-3\n").expect("explicit baseline");
        let explicit = Kb5000Roots {
            explicit: Some(other.clone()),
            ..roots.clone()
        };
        assert_eq!(explicit.resolve(), Some(other));
        let directory = Kb5000Roots {
            explicit: Some(data.clone()),
            ..Kb5000Roots::none()
        };
        assert_eq!(directory.resolve(), None, "a directory is not a file");

        // The documented fallback order is visible even when nothing exists.
        let home = root.join("home");
        let searched = Kb5000Roots {
            env_csv: Some(root.join("env.csv")),
            home: Some(home.clone()),
            ..Kb5000Roots::none()
        }
        .candidates();
        assert_eq!(
            searched,
            vec![
                root.join("env.csv"),
                home.join(".local/share/abras").join(KB5000_BASELINE_FILE),
                home.join(".cache/abras").join(KB5000_BASELINE_FILE),
            ]
        );
        assert_eq!(Kb5000Roots::none().resolve(), None);

        std::fs::remove_dir_all(&root).expect("cleanup");
    }

    #[test]
    fn candidates_put_xdg_data_home_before_the_home_fallbacks() {
        let roots = Kb5000Roots {
            xdg_data_home: Some(PathBuf::from("/data")),
            home: Some(PathBuf::from("/home/operator")),
            ..Kb5000Roots::none()
        };
        assert_eq!(
            roots.candidates(),
            vec![
                PathBuf::from("/data/abras/kb5000_7.csv"),
                PathBuf::from("/home/operator/.local/share/abras/kb5000_7.csv"),
                PathBuf::from("/home/operator/.cache/abras/kb5000_7.csv"),
            ]
        );
    }

    #[test]
    fn params_basis_anchors_match_the_ported_formula() {
        let [b0, m0, _] = TargetParams::features(0.0);
        assert!((b0 - 1.0).abs() < 1e-9, "shelf limit at 0 Hz: {b0}");
        assert!(m0.abs() < 1e-12, "mid shelf vanishes at 0 Hz: {m0}");
        let [_, m_mid, _] = TargetParams::features(2500.0);
        assert!((m_mid - 0.5).abs() < 1e-12, "mid shelf at 2.5 kHz: {m_mid}");
        let [_, m_hi, _] = TargetParams::features(1e9);
        assert!((m_hi - 1.0).abs() < 1e-6, "mid shelf limit: {m_hi}");

        let tilt = TargetParams {
            theta_bass: 0.0,
            theta_mid: 0.0,
            theta_tilt: 3.0,
        };
        assert!(tilt.delta_db(1000.0).abs() < 1e-12, "tilt anchors at 1 kHz");
        assert!(
            (tilt.delta_db(2000.0) - 3.0).abs() < 1e-12,
            "one octave of tilt is one theta, got {}",
            tilt.delta_db(2000.0)
        );

        let p = TargetParams {
            theta_bass: 6.4,
            theta_mid: -1.4,
            theta_tilt: 0.0,
        };
        assert!(
            p.delta_db(0.0).is_finite(),
            "a 0 Hz row must not poison the shelf"
        );
        assert!(
            p.delta_db(f64::NAN).is_nan(),
            "a NaN frequency must stay visible, not be invented"
        );
    }

    #[test]
    fn spatial_family_drops_one_db_per_octave_and_the_others_do_not() {
        let base = [(20.0, 0.0), (20_000.0, 0.0)];
        let grid = [500.0, 1_000.0, 2_000.0, 4_000.0];
        let params = TargetParams::default();
        let spatial = evaluate_target(&base, &grid, TargetFamily::SpatialDiffuseSlope, params);
        for (got, want) in spatial.iter().zip([1.0, 0.0, -1.0, -2.0]) {
            assert!(
                (got - want).abs() < 1e-12,
                "spatial target {spatial:?}, expected +1/0/-1/-2 dB"
            );
        }
        for family in [TargetFamily::Harman, TargetFamily::DiffuseField] {
            let flat = evaluate_target(&base, &grid, family, params);
            assert!(
                flat.iter().all(|v| v.abs() < 1e-12),
                "{family:?} must add no slope, got {flat:?}"
            );
        }
    }

    #[test]
    fn catalogue_resolves_keys_and_aliases() {
        assert_eq!(target_preset("flat").expect("flat").key, "flat");
        assert_eq!(
            target_preset("KB5000_7").expect("alias").key,
            "kb5000-7",
            "case and underscore aliases must resolve"
        );
        assert_eq!(
            target_preset("harman_beta_2024_5128").expect("alias").key,
            "beta-2024"
        );
        assert!(target_preset("not-a-target").is_none());
        assert_eq!(
            target_preset("autoeq:harman-over-ear-2018")
                .expect("vendored AutoEq key")
                .key,
            "autoeq:harman-over-ear-2018"
        );
        assert_eq!(
            target_preset_keys(),
            vec![
                "flat",
                "harman-2018",
                "beta-2024",
                "kb5000-7",
                "autoeq:harman-over-ear-2018",
                "autoeq:harman-over-ear-2018-without-bass",
                "autoeq:harman-in-ear-2019",
                "autoeq:diffuse-field-5128",
                "autoeq:diffuse-field-gras-kemar",
            ]
        );
    }

    #[test]
    fn flat_preset_embeds_unity_and_refuses_a_supplied_baseline() {
        let preset = target_preset("flat").expect("flat");
        let spec =
            TargetSpec::from_preset(preset, None, TargetOverrides::default()).expect("flat spec");
        let grid = log_grid(20.0, 20_000.0, 48);
        assert!(
            spec.evaluate_db(&grid).iter().all(|v| v.abs() < 1e-12),
            "the flat preset must evaluate to 0 dB everywhere"
        );
        let err = TargetSpec::from_preset(
            preset,
            Some(&[(1_000.0, 0.0), (2_000.0, 1.0)]),
            TargetOverrides::default(),
        )
        .expect_err("flat embeds its baseline");
        assert!(matches!(err, TargetResolveError::BaselineNotUsed { .. }));
    }

    #[test]
    fn harman_2018_keeps_its_operator_baseline_contract() {
        // The pre-existing `harman-2018` recipe stays an operator-supplied
        // curve; the vendored AutoEq copy is the separate `autoeq:` recipe, so
        // a `--target-base` invocation cannot start failing or be substituted.
        let preset = target_preset("harman-2018").expect("harman-2018");
        assert!(matches!(
            preset.baseline,
            TargetBaseline::ExternalCsv { .. }
        ));
        let err = TargetSpec::from_preset(preset, None, TargetOverrides::default())
            .expect_err("the 2018 recipe keeps requiring the operator curve");
        assert!(
            err.to_string().contains("Harman over-ear 2018.csv"),
            "the refusal must name the expected file: {err}"
        );
        let two = [(20.0, 0.0), (20_000.0, -4.0)];
        assert!(
            TargetSpec::from_preset(preset, Some(&two), TargetOverrides::default()).is_ok(),
            "the operator's curve must still be accepted"
        );
        let bundled = target_preset("autoeq:harman-over-ear-2018").expect("bundled");
        let spec =
            TargetSpec::from_preset(bundled, None, TargetOverrides::default()).expect("embedded");
        assert!(spec.baseline.len() > 100, "the bundled curve is vendored");
    }

    #[test]
    fn external_recipes_require_the_operator_baseline() {
        let preset = target_preset("kb5000-7").expect("kb5000-7");
        let err = TargetSpec::from_preset(preset, None, TargetOverrides::default())
            .expect_err("the published curve is user data");
        assert!(
            err.to_string().contains("kb5000_7.csv"),
            "the error must name the expected file: {err}"
        );
        let one = [(1_000.0, 0.0)];
        assert!(matches!(
            TargetSpec::from_preset(preset, Some(&one), TargetOverrides::default())
                .expect_err("one knot is not a curve"),
            TargetResolveError::BaselineTooShort { knots: 1 }
        ));
        let two = [(20.0, 0.0), (20_000.0, 0.0)];
        assert!(
            TargetSpec::from_preset(preset, Some(&two), TargetOverrides::default()).is_ok(),
            "two knots are a usable baseline"
        );
    }

    #[test]
    fn beta_2024_recipe_carries_the_published_shelf_constants() {
        let preset = target_preset("beta-2024").expect("beta-2024");
        assert_eq!(preset.family, TargetFamily::DiffuseField);
        assert_eq!(preset.fixture, Some("bk5128"));
        assert_eq!(
            preset.params,
            TargetParams {
                theta_bass: 6.4,
                theta_mid: -1.4,
                theta_tilt: 0.0,
            }
        );
        let base = [(20.0, 0.0), (20_000.0, 0.0)];
        let spec =
            TargetSpec::from_preset(preset, Some(&base), TargetOverrides::default()).expect("spec");
        let db = spec.evaluate_db(&[20.0, 2_500.0, 10_000.0]);
        // The 2.5 kHz ear-gain shelf still contributes -8.96e-5 dB at 20 Hz.
        let x20 = (20.0f64 / 105.0).powi(2);
        let m20 = (20.0f64 / 2500.0).powi(2);
        let want_20 = 6.4 / (1.0 + x20) - 1.4 * (m20 / (1.0 + m20));
        assert!(
            (db[0] - want_20).abs() < 1e-9,
            "20 Hz shelf {} dB, expected {want_20}",
            db[0]
        );
        // Mid basis is exactly 0.5 at 2.5 kHz; the bass shelf still adds
        // 0.01127 dB there. HyprEQ's own basis yields -0.6887302797864566.
        assert!(
            (db[1] - (-0.688_730_279_786_456_6)).abs() < 1e-9,
            "2.5 kHz ear-gain trim {} dB",
            db[1]
        );
        // x = (10000/2500)^2 = 16 -> mid basis 16/17; bass is negligible.
        let want_10k = 6.4 / (1.0 + (10_000.0f64 / 105.0).powi(2)) - 1.4 * (16.0 / 17.0);
        assert!(
            (db[2] - want_10k).abs() < 1e-9,
            "10 kHz trim {} dB, expected {want_10k}",
            db[2]
        );
    }

    #[test]
    fn explicit_overrides_win_over_the_recipe_including_zero() {
        let preset = target_preset("beta-2024").expect("beta-2024");
        let base = [(20.0, 0.0), (20_000.0, 0.0)];
        let overrides = TargetOverrides {
            family: Some(TargetFamily::Harman),
            bass_db: Some(0.0),
            mid_db: Some(0.0),
            tilt_db: None,
        };
        let spec = TargetSpec::from_preset(preset, Some(&base), overrides).expect("override spec");
        assert_eq!(spec.family, TargetFamily::Harman);
        assert_eq!(spec.params, TargetParams::default());
        assert!(
            spec.evaluate_db(&[20.0]).iter().all(|v| v.abs() < 1e-12),
            "explicit 0.0 trims must remove the recipe's shelves"
        );
    }

    #[test]
    fn log_grid_is_strictly_increasing_and_spans_its_endpoints() {
        let grid = log_grid(20.0, 20_000.0, 48);
        assert_eq!(grid.first(), Some(&20.0));
        assert_eq!(grid.last(), Some(&20_000.0));
        assert_eq!(grid.len(), 480, "48 bins/octave over 20 Hz .. 20 kHz");
        assert!(grid.windows(2).all(|w| w[1] > w[0]));
        assert!(log_grid(0.0, 20_000.0, 48).is_empty());
        assert!(log_grid(20_000.0, 20.0, 48).is_empty());
        assert!(log_grid(20.0, 20_000.0, 0).is_empty());
    }
}
