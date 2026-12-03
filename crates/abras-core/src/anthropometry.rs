//! Anthropometric matching against the HUTUBS listener database.
//!
//! [`AnthropometryTable`] parses the official HUTUBS
//! `AntrhopometricMeasures.csv` (sofacoustics.org, 22 KB, 96 listeners) and
//! scores a user's measurement vector against every listener with the
//! definition-aligned weighted z-score from the P2 personalisation plan:
//!
//! ```text
//! z_m      = (value_m - target_m) / sample_sd_m
//! distance = sqrt( sum_m w_m * z_m^2 / sum_m w_m )
//! ```
//!
//! `sample_sd_m` is the sample standard deviation (`n - 1`) of column `m` over
//! every numeric row of the table — **including** the two dummy heads, pp1 and
//! pp96. That convention is not cosmetic: the recorded Golden distances were
//! computed with the dummies in the population, and excluding them moves pp61
//! from 0.762244 to 0.7574. The dummies are excluded from the *candidate list*
//! instead ([`HUTUBS_DUMMY_IDS`]); the three all-NaN rows (pp18, pp79, pp92)
//! drop out because no term can be evaluated for them.
//!
//! ## Units
//!
//! Lengths are centimetres and angles degrees, exactly as the CSV stores them.
//! Callers measuring in millimetres divide by 10 before building a
//! [`MatchProfile`].
//!
//! ## Recorded Golden reproduction (2026-11-29 capture)
//!
//! With [`recorded_capture_profile`] this reproduces the two distances recorded
//! in `docs/handoffs/roadmap-temp-2026-11-28.md`: pp61 = 0.762244 (recorded
//! 0.762) and pp67 = 0.806909 (recorded 0.807). The recorded *list order*
//! (pp52, pp61, pp36, pp67, pp59, pp8) is a curated role list from the capture
//! session, not the distance ranking: the ranking is pp61, pp67, pp66, pp59,
//! pp52, pp36, pp32, pp8. In particular the roadmap's "pp52 dist 0.76" is
//! pp61's distance rounded; pp52's own distance is 0.920216. The contract test
//! `anthropometry_contract.rs` pins both facts with numbers.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::error::{Error, Result};

/// Exact header of the HUTUBS `AntrhopometricMeasures.csv`, in file order.
///
/// `SubjectID` is the first column; every other column is a numeric
/// measurement. `x*` columns are head/skull lengths in cm, `L_d*`/`R_d*` are
/// pinna lengths in cm, and the `theta*` columns are angles in degrees.
pub const HUTUBS_COLUMNS: [&str; 38] = [
    "SubjectID",
    "x1",
    "x2",
    "x3",
    "x4",
    "x5",
    "x6",
    "x7",
    "x8",
    "x9",
    "x12",
    "x14",
    "x16",
    "x17",
    "L_d1",
    "L_d2",
    "L_d3",
    "L_d4",
    "L_d5",
    "L_d6",
    "L_d7",
    "L_d8",
    "L_d9",
    "L_d10",
    "L_theta1",
    "L_theta2",
    "R_d1",
    "R_d2",
    "R_d3",
    "R_d4",
    "R_d5",
    "R_d6",
    "R_d7",
    "R_d8",
    "R_d9",
    "R_d10",
    "R_theta1",
    "R_theta2",
];

/// Subject IDs of the two dummy heads in HUTUBS; never returned as matches.
pub const HUTUBS_DUMMY_IDS: [u32; 2] = [1, 96];

/// One listener row: an ID plus one value per column in `HUTUBS_COLUMNS[1..]`.
#[derive(Debug, Clone)]
pub struct AnthropometryRow {
    /// HUTUBS subject number (`pp<id>` in the SOFA filenames).
    pub subject_id: u32,
    /// Values parallel to `HUTUBS_COLUMNS[1..]`; `NaN` means "not measured".
    values: Vec<f64>,
}

impl AnthropometryRow {
    /// Value of `column` for this listener, or `NaN` when the CSV says `NaN`.
    ///
    /// # Errors
    ///
    /// Fails when `column` is not one of `HUTUBS_COLUMNS[1..]`.
    pub fn value(&self, column: &str) -> Result<f64> {
        Ok(self.values[column_index(column)?])
    }
}

/// Index of a metric column inside a row's `values` (0 is `x1`).
fn column_index(column: &str) -> Result<usize> {
    HUTUBS_COLUMNS
        .iter()
        .skip(1)
        .position(|name| *name == column)
        .ok_or_else(|| Error::msg(format!("anthropometry: unknown column '{column}'")))
}

/// The parsed HUTUBS anthropometric table.
#[derive(Debug, Clone)]
pub struct AnthropometryTable {
    rows: Vec<AnthropometryRow>,
}

impl AnthropometryTable {
    /// Parse the CSV text. The header must be exactly [`HUTUBS_COLUMNS`].
    ///
    /// # Errors
    ///
    /// Fails on a wrong header, a short/long row, a non-numeric cell, an
    /// invalid or duplicate subject ID, or an empty table.
    pub fn parse(text: &str) -> Result<Self> {
        let mut lines = text.lines().filter(|line| !line.trim().is_empty());
        let header_line = lines
            .next()
            .ok_or_else(|| Error::msg("anthropometry CSV: file is empty"))?;
        let header: Vec<&str> = header_line.split(',').map(str::trim).collect();
        if header != HUTUBS_COLUMNS[..] {
            return Err(Error::msg(format!(
                "anthropometry CSV: header is not the HUTUBS header — expected {} columns \
                 ({}..{}), got {} ({}..{})",
                HUTUBS_COLUMNS.len(),
                HUTUBS_COLUMNS[0],
                HUTUBS_COLUMNS[HUTUBS_COLUMNS.len() - 1],
                header.len(),
                header.first().copied().unwrap_or("<none>"),
                header.last().copied().unwrap_or("<none>"),
            )));
        }

        let mut rows = Vec::new();
        let mut seen = BTreeSet::new();
        for (index, line) in lines.enumerate() {
            let line_no = index + 2; // the header is line 1
            let fields: Vec<&str> = line.split(',').collect();
            if fields.len() != HUTUBS_COLUMNS.len() {
                return Err(Error::msg(format!(
                    "anthropometry CSV line {line_no}: expected {} fields, found {}",
                    HUTUBS_COLUMNS.len(),
                    fields.len()
                )));
            }
            let subject_id: u32 = fields[0].trim().parse().map_err(|_| {
                Error::msg(format!(
                    "anthropometry CSV line {line_no}: subject id '{}' is not an integer",
                    fields[0].trim()
                ))
            })?;
            if !seen.insert(subject_id) {
                return Err(Error::msg(format!(
                    "anthropometry CSV line {line_no}: duplicate subject id {subject_id}"
                )));
            }
            let mut values = Vec::with_capacity(HUTUBS_COLUMNS.len() - 1);
            for (column, field) in HUTUBS_COLUMNS.iter().skip(1).zip(&fields[1..]) {
                let value = parse_value(field).map_err(|message| {
                    Error::msg(format!(
                        "anthropometry CSV line {line_no} column '{column}': {message}"
                    ))
                })?;
                values.push(value);
            }
            rows.push(AnthropometryRow { subject_id, values });
        }
        if rows.is_empty() {
            return Err(Error::msg(
                "anthropometry CSV: header only, no listener rows",
            ));
        }
        Ok(Self { rows })
    }

    /// Read and parse the CSV from `path`.
    ///
    /// # Errors
    ///
    /// Propagates the I/O error with the path, then the [`parse`](Self::parse)
    /// validation errors.
    pub fn from_path(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).map_err(|error| {
            Error::msg(format!(
                "anthropometry CSV: cannot read {}: {error}",
                path.display()
            ))
        })?;
        Self::parse(&text)
    }

    /// Number of listener rows in the table.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether the table has no listener rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The row for `subject_id`, if present.
    #[must_use]
    pub fn subject(&self, subject_id: u32) -> Option<&AnthropometryRow> {
        self.rows.iter().find(|row| row.subject_id == subject_id)
    }

    /// Every measured (non-`NaN`) value of `column`, in file order.
    ///
    /// # Errors
    ///
    /// Fails when `column` is not a HUTUBS metric column.
    pub fn column_values(&self, column: &str) -> Result<Vec<f64>> {
        let index = column_index(column)?;
        Ok(self
            .rows
            .iter()
            .map(|row| row.values[index])
            .filter(|value| !value.is_nan())
            .collect())
    }

    /// Sample standard deviation (`n - 1`) of `column` over all measured rows.
    ///
    /// The dummies pp1/pp96 are deliberately part of this population: the
    /// recorded Golden distances were computed with them included.
    ///
    /// # Errors
    ///
    /// Fails when `column` is unknown, has fewer than two measured values, or
    /// is constant.
    pub fn sample_std_dev(&self, column: &str) -> Result<f64> {
        let values = self.column_values(column)?;
        if values.len() < 2 {
            return Err(Error::msg(format!(
                "anthropometry: column '{column}' has {} measured value(s); need at least 2",
                values.len()
            )));
        }
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let variance = values
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>()
            / (n - 1.0);
        if !variance.is_finite() || variance <= 0.0 {
            return Err(Error::msg(format!(
                "anthropometry: column '{column}' is constant; cannot z-score"
            )));
        }
        Ok(variance.sqrt())
    }

    /// Rank the listeners against `profile`, skipping `exclude` and returning
    /// at most `limit` hits, nearest first.
    ///
    /// A listener missing some terms is scored on the terms it has; a listener
    /// with no usable term at all is skipped.
    ///
    /// # Errors
    ///
    /// Fails when a profile column is unknown, or when its population standard
    /// deviation is undefined (see [`sample_std_dev`](Self::sample_std_dev)).
    pub fn rank(
        &self,
        profile: &MatchProfile,
        exclude: &[u32],
        limit: usize,
    ) -> Result<Vec<MatchHit>> {
        let mut terms = Vec::with_capacity(profile.terms.len());
        for term in &profile.terms {
            terms.push(ResolvedTerm {
                index: column_index(term.column)?,
                standard_deviation: self.sample_std_dev(term.column)?,
                target: term.target,
                weight: term.weight,
            });
        }

        let mut hits = Vec::new();
        for row in &self.rows {
            if exclude.contains(&row.subject_id) {
                continue;
            }
            let mut weighted_squares = 0.0;
            let mut weight_sum = 0.0;
            for term in &terms {
                let value = row.values[term.index];
                if value.is_nan() {
                    continue;
                }
                let z = (value - term.target) / term.standard_deviation;
                weighted_squares += term.weight * z * z;
                weight_sum += term.weight;
            }
            if weight_sum > 0.0 {
                hits.push(MatchHit {
                    subject_id: row.subject_id,
                    distance: (weighted_squares / weight_sum).sqrt(),
                });
            }
        }
        hits.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.subject_id.cmp(&b.subject_id))
        });
        hits.truncate(limit);
        Ok(hits)
    }
}

/// A term of a [`MatchProfile`]: one CSV column, its target, and its weight.
#[derive(Debug, Clone, Copy)]
pub struct MatchTerm {
    /// A HUTUBS metric column name (for example `"L_d1"`).
    pub column: &'static str,
    /// The user's value for this column, in the CSV's units (cm or degrees).
    pub target: f64,
    /// Relative importance; must be finite and positive.
    pub weight: f64,
}

/// A weighted set of anthropometric terms to match on.
#[derive(Debug, Clone)]
pub struct MatchProfile {
    terms: Vec<MatchTerm>,
}

impl MatchProfile {
    /// Build a profile from `terms`.
    ///
    /// # Errors
    ///
    /// Fails on an empty term list, a non-finite target, a non-finite or
    /// non-positive weight, or an unknown column name.
    pub fn new(terms: Vec<MatchTerm>) -> Result<Self> {
        if terms.is_empty() {
            return Err(Error::msg(
                "anthropometry: a match profile needs at least one term",
            ));
        }
        for term in &terms {
            if !term.target.is_finite() {
                return Err(Error::msg(format!(
                    "anthropometry: target for '{}' is not finite",
                    term.column
                )));
            }
            if !term.weight.is_finite() || term.weight <= 0.0 {
                return Err(Error::msg(format!(
                    "anthropometry: weight for '{}' must be finite and positive",
                    term.column
                )));
            }
            column_index(term.column)?;
        }
        Ok(Self { terms })
    }

    /// The profile's terms, in scoring order.
    #[must_use]
    pub fn terms(&self) -> &[MatchTerm] {
        &self.terms
    }
}

/// One ranked listener.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchHit {
    /// HUTUBS subject number.
    pub subject_id: u32,
    /// Weighted RMS z-score; lower is closer.
    pub distance: f64,
}

/// A resolved term: column index, population spread, target and weight.
#[derive(Debug, Clone, Copy)]
struct ResolvedTerm {
    index: usize,
    standard_deviation: f64,
    target: f64,
    weight: f64,
}

/// Parse one CSV cell: a finite number, or `NaN`/empty for "not measured".
fn parse_value(field: &str) -> std::result::Result<f64, String> {
    let field = field.trim();
    if field.is_empty() || field.eq_ignore_ascii_case("nan") {
        return Ok(f64::NAN);
    }
    let value: f64 = field
        .parse()
        .map_err(|_| format!("'{field}' is not a number"))?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(format!("'{field}' is not a finite number"))
    }
}

/// The calibrated vector recorded from the 2026-11-29 personal capture, in the
/// definition that reproduces the recorded Golden distances.
///
/// The constants are the capture session's definition-aligned values, not the
/// raw tape readings:
///
/// * `x16` 59.2 cm = 60.0 cm tape minus the 0.8 cm hair allowance;
/// * `x1` 16.2 cm = 16.8 cm tape minus the 0.6 cm the tape overestimates the
///   bony width;
/// * `d3` 1.55/1.58 cm and `d6` 3.25/3.55 cm are the calibrated pinna values
///   (the raw 2-D/3-D `d3` pair straddles the HUTUBS definition);
/// * `d1` 2.09/2.11 cm and `d5` 6.15/5.95 cm are the raw measurements.
///
/// The weights follow the acoustic importance used for the Golden Six: head
/// width and concha height first, then concha width and pinna height, then
/// pinna width. With the all-rows, `n - 1` standard deviation this gives
/// pp61 = 0.762244 and pp67 = 0.806909, matching the recorded 0.762 and 0.807.
#[must_use]
pub fn recorded_capture_profile() -> MatchProfile {
    MatchProfile {
        terms: vec![
            MatchTerm {
                column: "x16",
                target: 59.2,
                weight: 3.0,
            },
            MatchTerm {
                column: "x1",
                target: 16.2,
                weight: 2.5,
            },
            MatchTerm {
                column: "L_d1",
                target: 2.09,
                weight: 3.0,
            },
            MatchTerm {
                column: "R_d1",
                target: 2.11,
                weight: 3.0,
            },
            MatchTerm {
                column: "L_d3",
                target: 1.55,
                weight: 2.0,
            },
            MatchTerm {
                column: "R_d3",
                target: 1.58,
                weight: 2.0,
            },
            MatchTerm {
                column: "L_d5",
                target: 6.15,
                weight: 2.2,
            },
            MatchTerm {
                column: "R_d5",
                target: 5.95,
                weight: 2.2,
            },
            MatchTerm {
                column: "L_d6",
                target: 3.25,
                weight: 1.2,
            },
            MatchTerm {
                column: "R_d6",
                target: 3.55,
                weight: 1.2,
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a valid CSV with `rows` as data lines.
    fn csv(rows: &[String]) -> String {
        let mut text = HUTUBS_COLUMNS.join(",");
        for row in rows {
            text.push('\n');
            text.push_str(row);
        }
        text
    }

    /// One data row: all metrics default to `"0"`, `overrides` replaces cells.
    fn row(subject_id: u32, overrides: &[(&str, &str)]) -> String {
        let mut values = vec!["0"; HUTUBS_COLUMNS.len() - 1];
        for (column, value) in overrides {
            let index = column_index(column).expect("test column exists");
            values[index] = value;
        }
        format!("{subject_id},{}", values.join(","))
    }

    #[test]
    fn parses_rows_and_nan_cells() {
        let text = csv(&[
            row(2, &[("x1", "1.5"), ("L_d1", "2.25")]),
            row(3, &[("x1", "NaN"), ("L_d1", "2.5")]),
        ]);
        let table = AnthropometryTable::parse(&text).expect("valid synthetic CSV");
        assert_eq!(table.len(), 2);
        let second = table.subject(2).expect("pp2 present");
        assert_eq!(second.value("x1").expect("x1"), 1.5);
        assert_eq!(second.value("L_d1").expect("L_d1"), 2.25);
        let third = table.subject(3).expect("pp3 present");
        assert!(third.value("x1").expect("x1").is_nan());
    }

    #[test]
    fn rejects_a_foreign_header() {
        let error = AnthropometryTable::parse("SubjectID,d1\n1,2\n").expect_err("bad header");
        assert!(
            error
                .to_string()
                .contains("header is not the HUTUBS header")
        );
    }

    #[test]
    fn rejects_a_short_row() {
        let text = format!("{}\n1,2,3\n", HUTUBS_COLUMNS.join(","));
        let error = AnthropometryTable::parse(&text).expect_err("short row");
        assert!(error.to_string().contains("expected 38 fields, found 3"));
    }

    #[test]
    fn rejects_a_non_numeric_cell() {
        let text = csv(&[row(2, &[("L_d1", "wide")])]);
        let error = AnthropometryTable::parse(&text).expect_err("bad cell");
        assert!(error.to_string().contains("column 'L_d1'"));
        assert!(error.to_string().contains("is not a number"));
    }

    #[test]
    fn rejects_duplicate_subject_ids() {
        let text = csv(&[row(2, &[]), row(2, &[])]);
        let error = AnthropometryTable::parse(&text).expect_err("duplicate id");
        assert!(error.to_string().contains("duplicate subject id 2"));
    }

    #[test]
    fn sample_std_dev_matches_the_hand_computation() {
        // x1 over rows 1, 2, 3, 4: mean 2.5, sum of squares 5, n-1 = 3.
        let text = csv(&[
            row(2, &[("x1", "1")]),
            row(3, &[("x1", "2")]),
            row(4, &[("x1", "3")]),
            row(5, &[("x1", "4")]),
        ]);
        let table = AnthropometryTable::parse(&text).expect("valid");
        let expected = (5.0_f64 / 3.0).sqrt();
        assert!((table.sample_std_dev("x1").expect("sd") - expected).abs() < 1e-12);
    }

    #[test]
    fn rank_uses_the_weighted_z_score_and_breaks_ties_by_id() {
        // x1: 0, 2, 4 -> mean 2, sample sd 2. x16: 10, 10, 13 -> mean 11,
        // sample var 3, sd sqrt(3). Targets 1 and 11; weights 1 and 3.
        let text = csv(&[
            row(10, &[("x1", "0"), ("x16", "10")]),
            row(11, &[("x1", "2"), ("x16", "10")]),
            row(12, &[("x1", "4"), ("x16", "13")]),
        ]);
        let table = AnthropometryTable::parse(&text).expect("valid");
        let profile = MatchProfile::new(vec![
            MatchTerm {
                column: "x1",
                target: 1.0,
                weight: 1.0,
            },
            MatchTerm {
                column: "x16",
                target: 11.0,
                weight: 3.0,
            },
        ])
        .expect("valid profile");
        let hits = table.rank(&profile, &[], 3).expect("rank");
        assert_eq!(hits.len(), 3);
        // d(10) = d(11) = sqrt((0.25 + 1)/4), d(12) = 1.25.
        let close = (0.3125_f64).sqrt();
        assert!((hits[0].distance - close).abs() < 1e-12);
        assert!((hits[1].distance - close).abs() < 1e-12);
        assert_eq!((hits[0].subject_id, hits[1].subject_id), (10, 11));
        assert!((hits[2].distance - 1.25).abs() < 1e-12);
    }

    #[test]
    fn rank_skips_excluded_dummies_and_unmeasured_rows() {
        let text = csv(&[
            row(1, &[("x1", "1"), ("x16", "10")]),
            row(96, &[("x1", "1"), ("x16", "10")]),
            row(5, &[("x1", "NaN"), ("x16", "12")]),
            row(6, &[("x1", "NaN"), ("x16", "NaN")]),
            row(7, &[("x1", "2"), ("x16", "12")]),
        ]);
        let table = AnthropometryTable::parse(&text).expect("valid");
        let profile = MatchProfile::new(vec![
            MatchTerm {
                column: "x1",
                target: 1.0,
                weight: 1.0,
            },
            MatchTerm {
                column: "x16",
                target: 11.0,
                weight: 1.0,
            },
        ])
        .expect("valid profile");
        let hits = table.rank(&profile, &HUTUBS_DUMMY_IDS, 10).expect("rank");
        // pp1/pp96 are excluded; pp6 has no measurement at all; pp5 is scored
        // on x16 alone (0.866), while pp7 pays for its x1 outlier (1.369).
        assert_eq!(
            hits.iter().map(|hit| hit.subject_id).collect::<Vec<_>>(),
            vec![5, 7]
        );
        assert!((hits[0].distance - 0.866_025_403_784_438_6).abs() < 1e-12);
        assert!((hits[1].distance - 1.369_306_393_762_915_3).abs() < 1e-12);
    }

    #[test]
    fn rank_rejects_a_constant_column() {
        let text = csv(&[row(2, &[("x1", "1")]), row(3, &[("x1", "1")])]);
        let table = AnthropometryTable::parse(&text).expect("valid");
        let profile = MatchProfile::new(vec![MatchTerm {
            column: "x1",
            target: 1.0,
            weight: 1.0,
        }])
        .expect("valid profile");
        let error = table.rank(&profile, &[], 1).expect_err("constant column");
        assert!(error.to_string().contains("is constant"));
    }

    #[test]
    fn profile_validation_names_the_problem() {
        let empty = MatchProfile::new(vec![]).expect_err("empty profile");
        assert!(empty.to_string().contains("at least one term"));
        let bad_weight = MatchProfile::new(vec![MatchTerm {
            column: "x1",
            target: 1.0,
            weight: 0.0,
        }])
        .expect_err("zero weight");
        assert!(bad_weight.to_string().contains("finite and positive"));
        let bad_column = MatchProfile::new(vec![MatchTerm {
            column: "L_pinna",
            target: 1.0,
            weight: 1.0,
        }])
        .expect_err("unknown column");
        assert!(bad_column.to_string().contains("unknown column"));
    }
}
