//! Target and applied-EQ overlay for the Measurement ensemble plot.
//!
//! The default recipe is the engine's: `kb5000_7` is resolved through
//! [`abras_core::hptf_target::target_preset`], exactly like the Easy Mode
//! downstream bridge, and its published baseline is measurement data that is
//! *not* embedded. The operator supplies `kb5000_7.csv`; a missing or unusable
//! copy is a typed notice and no target is ever fabricated. When the operator
//! names no path, [`abras_core::hptf_target::resolve_kb5000_baseline`] searches
//! the documented user locations and the notice lists every one of them.
//!
//! The panel may also draw a bundled `autoeq:*` catalogue curve (openly
//! licensed bytes vendored in `abras-core/assets/autoeq/`), and it imports a
//! user file through
//! [`abras_core::hptf_target::import_target_text`], so AutoEq CSV, REW text
//! exports, Squiglink CSV and plain two-column text all load.
//!
//! The drawn correction is HyprEQ's rule (`target − raw`, README §Regularizing
//! the Correction) passed through the engine bridge's own regularizer,
//! [`abras_core::sofa::kb5000_bridge_regularized_db`] — the same function the
//! SOFA bridge applies to `DF_umin / DF_KB5000min`. The plot therefore cannot
//! drift from the bridge's ±3.5 dB clamp: `ABRAS_SABOTAGE_DTF_NO_CLAMP=1`
//! opens both at once.
//!
//! Sabotage: `ABRAS_SABOTAGE_EQ_TARGET_PLOT_FLAT=1` zeroes the correction so
//! the correction test can be shown red without editing the source. Like every
//! GUI switch it is read once and cached per process.

use std::fmt;
use std::path::{Path, PathBuf};

use abras_core::hptf_target::{self, TargetKnot, TargetOverrides, TargetPreset, TargetSpec};
use abras_core::sofa::kb5000_bridge_regularized_db;

/// Catalogue recipe key, resolved exactly like the engine's downstream EQ.
pub const RECIPE: &str = "kb5000_7";
/// Conventional baseline file name the recipe was written against.
pub const BASELINE_FILE: &str = hptf_target::KB5000_BASELINE_FILE;
/// Legend label for the default target trace.
pub const TARGET_LABEL: &str = "KB5000_7 target";
/// Legend label for the default applied correction.
pub const APPLIED_LABEL: &str = "applied EQ (KB5000_7)";
/// Test-only switch that zeroes the correction.
pub const SABOTAGE_FLAT: &str = "ABRAS_SABOTAGE_EQ_TARGET_PLOT_FLAT";

/// The target and applied-correction curves over the measured grid.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetPlot {
    /// Frequencies shared with the measured curve.
    pub freqs_hz: Vec<f64>,
    /// Target evaluated on [`Self::freqs_hz`], dB.
    pub target_db: Vec<f64>,
    /// `clamp(target − measured, ±KB5000_BRIDGE_CLAMP_DB)`, dB.
    pub applied_db: Vec<f64>,
    /// Largest drawn `|correction|`, dB (0.0 under the sabotage switch).
    pub max_abs_applied_db: f64,
    /// In-plot legend label for the target trace.
    pub target_label: String,
    /// In-plot legend label for the applied correction.
    pub applied_label: String,
}

/// Why no target/EQ overlay can be drawn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TargetPlotError {
    /// No baseline file was named and discovery found none. `searched` lists
    /// every location that was tried, in order.
    MissingBaseline {
        /// Locations that were searched, rendered for display.
        searched: Vec<String>,
    },
    /// The named file could not be read.
    Unreadable {
        /// Path the operator named.
        path: String,
        /// The I/O error.
        reason: String,
    },
    /// The file is not a usable target knot list.
    Invalid {
        /// Path or catalogue key that was judged.
        path: String,
        /// The rule that failed.
        reason: String,
    },
}

impl fmt::Display for TargetPlotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingBaseline { searched } if searched.is_empty() => write!(
                f,
                "KB5000_7 target needs the operator's baseline curve `{BASELINE_FILE}` — \
                 the published curve is measurement data and is not embedded; set its \
                 path in the Measurement ensemble section"
            ),
            Self::MissingBaseline { searched } => write!(
                f,
                "KB5000_7 target needs the operator's baseline curve `{BASELINE_FILE}` — \
                 the published curve is measurement data and is not embedded; no copy \
                 was found in: {}",
                searched.join(", ")
            ),
            Self::Unreadable { path, reason } => write!(
                f,
                "KB5000_7 target: cannot read `{path}`: {reason}; expected the operator's \
                 `{BASELINE_FILE}` knot file"
            ),
            Self::Invalid { path, reason } => write!(
                f,
                "KB5000_7 target: `{path}` is not a usable target curve: {reason}; \
                 expected frequency,level rows or an AutoEq/REW/Squiglink export"
            ),
        }
    }
}

impl std::error::Error for TargetPlotError {}

/// The missing-baseline notice that names every location discovery searched.
#[must_use]
pub fn missing_baseline_after(searched: &[PathBuf]) -> TargetPlotError {
    TargetPlotError::MissingBaseline {
        searched: searched
            .iter()
            .map(|path| path.display().to_string())
            .collect(),
    }
}

/// Evaluate the `KB5000_7` target from operator text on `freqs_hz`.
///
/// The text goes through the core importer, so an AutoEq target CSV, a REW
/// text export, a Squiglink CSV and a plain two-column file all work.
#[cfg(test)]
pub fn target_db_from_text(text: &str, freqs_hz: &[f64]) -> Result<Vec<f64>, TargetPlotError> {
    target_db_from_text_at(text, BASELINE_FILE, freqs_hz)
}

/// Evaluate target text read from `path`; a parse failure names the file the
/// operator actually loaded instead of the conventional baseline name.
pub fn target_db_from_text_at(
    text: &str,
    path: &str,
    freqs_hz: &[f64],
) -> Result<Vec<f64>, TargetPlotError> {
    let knots =
        hptf_target::import_target_text(text).map_err(|error| TargetPlotError::Invalid {
            path: path.to_string(),
            reason: error.to_string(),
        })?;
    target_db_from_knots_at(&knots, path, freqs_hz)
}

/// Evaluate parsed knots read from `path`, naming that path in any refusal.
pub fn target_db_from_knots_at(
    knots: &[TargetKnot],
    path: &str,
    freqs_hz: &[f64],
) -> Result<Vec<f64>, TargetPlotError> {
    let preset = hptf_target::target_preset(RECIPE).ok_or_else(|| TargetPlotError::Invalid {
        path: path.to_string(),
        reason: format!("the target catalogue has no `{RECIPE}` recipe"),
    })?;
    let spec = TargetSpec::from_preset(preset, Some(knots), TargetOverrides::default()).map_err(
        |error| TargetPlotError::Invalid {
            path: path.to_string(),
            reason: error.to_string(),
        },
    )?;
    Ok(spec.evaluate_db(freqs_hz))
}

/// The regularized correction at every point:
/// `Reg_{±KB5000_BRIDGE_CLAMP_DB}(target − measured)`, evaluated by the core
/// bridge's own [`kb5000_bridge_regularized_db`], not a local clamp copy.
///
/// Equal target and measured values give exactly `0.0`; a non-finite point
/// contributes no correction. The sabotage switch zeroes every point so the
/// nonzero-correction test can be shown red; `ABRAS_SABOTAGE_DTF_NO_CLAMP=1`
/// removes the clamp here and in the SOFA bridge together.
#[must_use]
pub fn applied_eq_db(target_db: &[f64], measured_db: &[f64]) -> Vec<f64> {
    let flat = crate::ipc::gui_sabotage(SABOTAGE_FLAT);
    target_db
        .iter()
        .zip(measured_db)
        .map(|(&target, &measured)| {
            if flat || !target.is_finite() || !measured.is_finite() {
                0.0
            } else {
                kb5000_bridge_regularized_db(target - measured)
            }
        })
        .collect()
}

/// Build the default KB5000_7 overlay from baseline text and the measured curve.
#[cfg(test)]
pub fn build(
    text: &str,
    freqs_hz: &[f64],
    measured_db: &[f64],
) -> Result<TargetPlot, TargetPlotError> {
    let target_db = target_db_from_text(text, freqs_hz)?;
    Ok(build_from_target(
        target_db,
        freqs_hz,
        measured_db,
        TARGET_LABEL.to_string(),
        APPLIED_LABEL.to_string(),
    ))
}

/// Assemble a [`TargetPlot`] from an already-evaluated target.
fn build_from_target(
    target_db: Vec<f64>,
    freqs_hz: &[f64],
    measured_db: &[f64],
    target_label: String,
    applied_label: String,
) -> TargetPlot {
    let applied_db = applied_eq_db(&target_db, measured_db);
    let max_abs_applied_db = applied_db
        .iter()
        .copied()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    TargetPlot {
        freqs_hz: freqs_hz.to_vec(),
        target_db,
        applied_db,
        max_abs_applied_db,
        target_label,
        applied_label,
    }
}

/// Build an overlay from a bundled catalogue recipe (an `autoeq:*` curve).
pub fn build_from_preset(
    preset: &'static TargetPreset,
    freqs_hz: &[f64],
    measured_db: &[f64],
) -> Result<TargetPlot, TargetPlotError> {
    let spec =
        TargetSpec::from_preset(preset, None, TargetOverrides::default()).map_err(|error| {
            TargetPlotError::Invalid {
                path: preset.key.to_string(),
                reason: error.to_string(),
            }
        })?;
    Ok(build_from_target(
        spec.evaluate_db(freqs_hz),
        freqs_hz,
        measured_db,
        format!("{} target", preset.name),
        format!("applied EQ ({})", preset.name),
    ))
}

/// Read `path` and build the overlay, refusing a missing or invalid baseline
/// with a typed error instead of drawing a fabricated target.
pub fn load(
    path: &Path,
    freqs_hz: &[f64],
    measured_db: &[f64],
) -> Result<TargetPlot, TargetPlotError> {
    let text = std::fs::read_to_string(path).map_err(|error| TargetPlotError::Unreadable {
        path: path.display().to_string(),
        reason: error.to_string(),
    })?;
    let target_db = target_db_from_text_at(&text, &path.display().to_string(), freqs_hz)?;
    Ok(build_from_target(
        target_db,
        freqs_hz,
        measured_db,
        TARGET_LABEL.to_string(),
        APPLIED_LABEL.to_string(),
    ))
}

/// Resolve and draw the default KB5000_7 overlay from the operator's typed
/// path, or from discovery when the field is empty.
pub fn load_resolved(
    path_text: &str,
    freqs_hz: &[f64],
    measured_db: &[f64],
) -> Result<TargetPlot, TargetPlotError> {
    let typed = path_text.trim();
    if !typed.is_empty() {
        return load(Path::new(typed), freqs_hz, measured_db);
    }
    match hptf_target::resolve_kb5000_baseline(None) {
        Some(path) => load(&path, freqs_hz, measured_db),
        None => Err(missing_baseline_after(
            &hptf_target::kb5000_baseline_candidates(None),
        )),
    }
}

/// Build the overlay for a panel selection: [`RECIPE`] uses the operator's
/// baseline (typed path or discovery), any other key must be a bundled
/// catalogue preset such as `autoeq:harman-over-ear-2018`.
pub fn build_from_selection(
    selection: &str,
    path_text: &str,
    freqs_hz: &[f64],
    measured_db: &[f64],
) -> Result<TargetPlot, TargetPlotError> {
    let key = selection.trim();
    if key.is_empty() || key.eq_ignore_ascii_case(RECIPE) {
        return load_resolved(path_text, freqs_hz, measured_db);
    }
    let preset = hptf_target::target_preset(key).ok_or_else(|| TargetPlotError::Invalid {
        path: key.to_string(),
        reason: format!(
            "unknown target selection; expected `{RECIPE}` or one of: {}",
            bundled_preset_keys().join(", ")
        ),
    })?;
    build_from_preset(preset, freqs_hz, measured_db)
}

/// The bundled `autoeq:*` catalogue keys, in catalogue order.
#[must_use]
pub fn bundled_preset_keys() -> Vec<&'static str> {
    hptf_target::TARGET_PRESETS
        .iter()
        .map(|preset| preset.key)
        .filter(|key| key.starts_with("autoeq:"))
        .collect()
}

/// Label for the panel's target picker.
#[must_use]
pub fn selection_label(selection: &str) -> String {
    let key = selection.trim();
    if key.is_empty() || key.eq_ignore_ascii_case(RECIPE) {
        return "KB5000_7 (operator baseline)".to_string();
    }
    hptf_target::target_preset(key)
        .map_or_else(|| key.to_string(), |preset| preset.name.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use abras_core::sofa::KB5000_BRIDGE_CLAMP_DB;

    /// Knots spanning the plotted band, so PCHIP interpolation is exercised.
    const TARGET_CSV: &str =
        "# operator copy of kb5000_7.csv\n20,-3.0\n1000,0.0\n10000,2.0\n20000,-4.0\n";

    fn flat_measurement(grid: &[f64]) -> Vec<f64> {
        vec![0.0; grid.len()]
    }

    #[test]
    fn the_target_passes_through_its_knots_and_the_correction_is_clamped() {
        let grid = [20.0, 1000.0, 10_000.0, 20_000.0];
        let measured = flat_measurement(&grid);
        let plot = build(TARGET_CSV, &grid, &measured).expect("target");
        assert_eq!(plot.freqs_hz, grid);
        assert_eq!(plot.target_db.len(), grid.len());
        assert_eq!(plot.applied_db.len(), grid.len());
        assert_eq!(plot.target_label, TARGET_LABEL);
        assert_eq!(plot.applied_label, APPLIED_LABEL);
        // PCHIP passes through its knots exactly.
        for (got, want) in plot.target_db.iter().zip([-3.0, 0.0, 2.0, -4.0]) {
            assert!((got - want).abs() < 1e-9, "{got} != {want}");
        }
        // Correction = clamp(target − measured): the −4 dB knot saturates.
        for (got, want) in plot.applied_db.iter().zip([-3.0, 0.0, 2.0, -3.5]) {
            assert!((got - want).abs() < 1e-12, "{got} != {want}");
        }
        assert!((plot.max_abs_applied_db - 3.5).abs() < 1e-12);

        // A target above the measurement by more than the clamp saturates too.
        let low = [-10.0, -10.0, -10.0, -10.0];
        let plot = build(TARGET_CSV, &grid, &low).expect("target");
        for (got, want) in plot.applied_db.iter().zip([3.5, 3.5, 3.5, 3.5]) {
            assert!((got - want).abs() < 1e-12, "{got} != {want}");
        }
    }

    #[test]
    fn equal_measured_and_target_yield_zero_correction() {
        let grid: Vec<f64> = (0..64)
            .map(|i| 20.0 * (1000.0_f64).powf(i as f64 / 63.0))
            .collect();
        let target = target_db_from_text(TARGET_CSV, &grid).expect("target");
        let plot = build(TARGET_CSV, &grid, &target).expect("overlay");
        assert!(
            plot.applied_db.iter().all(|&db| db == 0.0),
            "a measurement equal to the target must need 0.0 dB: {:?}",
            plot.applied_db
        );
        assert_eq!(plot.max_abs_applied_db, 0.0);
    }

    #[test]
    fn a_missing_or_invalid_baseline_is_a_typed_notice_naming_the_file() {
        let missing = load(
            Path::new("/nonexistent/abras/kb5000_7.csv"),
            &[20.0, 20_000.0],
            &[0.0, 0.0],
        )
        .expect_err("no file must not fabricate a target");
        assert!(matches!(missing, TargetPlotError::Unreadable { .. }));
        assert!(missing.to_string().contains("kb5000_7.csv"), "{missing}");

        let empty = build("", &[20.0, 20_000.0], &[0.0, 0.0]).expect_err("empty file");
        assert!(matches!(empty, TargetPlotError::Invalid { .. }));
        assert!(empty.to_string().contains("kb5000_7.csv"), "{empty}");

        // A single-knot external baseline is refused exactly like the engine.
        let short = build("1000,0.0\n", &[20.0, 20_000.0], &[0.0, 0.0]).expect_err("single knot");
        assert!(short.to_string().contains("kb5000_7.csv"), "{short}");

        // The empty-search notice names the same file.
        let notice = missing_baseline_after(&[]).to_string();
        assert!(notice.contains("kb5000_7.csv"), "{notice}");
    }

    #[test]
    fn the_missing_notice_lists_every_searched_location() {
        let searched = [
            PathBuf::from("/home/operator/kb5000_7.csv"),
            PathBuf::from("/data/abras/kb5000_7.csv"),
        ];
        let notice = missing_baseline_after(&searched).to_string();
        assert!(notice.contains("kb5000_7.csv"), "{notice}");
        for path in &searched {
            assert!(
                notice.contains(&path.display().to_string()),
                "the notice must name {}: {notice}",
                path.display()
            );
        }
    }

    #[test]
    fn a_bundled_autoeq_target_draws_without_an_operator_file() {
        let grid: Vec<f64> = (0..48)
            .map(|i| 20.0 * (1000.0_f64).powf(i as f64 / 47.0))
            .collect();
        let measured = flat_measurement(&grid);
        for key in bundled_preset_keys() {
            let plot = build_from_selection(key, "/nonexistent/kb5000_7.csv", &grid, &measured)
                .unwrap_or_else(|error| panic!("{key}: {error}"));
            assert_eq!(plot.target_db.len(), grid.len());
            assert!(
                !plot.target_label.contains("KB5000_7"),
                "{key} must label its own curve: {}",
                plot.target_label
            );
            assert!(
                plot.target_db.iter().any(|&db| db.abs() > 1.0),
                "{key} must draw a non-flat target: {:?}",
                plot.target_db
            );
            assert!(
                plot.max_abs_applied_db <= KB5000_BRIDGE_CLAMP_DB + 1e-12,
                "{key} escaped the clamp: {}",
                plot.max_abs_applied_db
            );
        }
        // The selector's label is the catalogue name, not the raw key.
        assert!(selection_label("autoeq:harman-over-ear-2018").contains("AutoEq"));
        assert_eq!(selection_label(RECIPE), "KB5000_7 (operator baseline)");
        // An unknown selection is typed, not silently drawn as KB5000.
        assert!(matches!(
            build_from_selection("autoeq:not-a-curve", "", &grid, &measured),
            Err(TargetPlotError::Invalid { .. })
        ));
    }

    #[test]
    fn the_importer_accepts_autoeq_and_rew_exports_as_a_kb5000_baseline() {
        let grid = [20.0, 1000.0, 20_000.0];
        let measured = flat_measurement(&grid);
        for text in [
            "frequency,raw\n20,-3\n1000,0\n20000,-4\n",
            "* Frequency response\n20.0\t-3.0\t0.0\n1000.0 0.0 0.0\n20000.0 -4.0 0.0\n",
            "Freq(Hz),SPL(dB)\n20,-3\n1kHz,0\n20k,-4\n",
        ] {
            let plot = build(text, &grid, &measured).expect(text);
            assert!(plot.target_db[1].abs() < 1e-9, "{text:?}");
            assert!(
                (plot.applied_db[2] + 3.5).abs() < 1e-12,
                "20 kHz saturates: {text:?}"
            );
        }
    }

    #[test]
    fn the_real_squiglink_export_imports_as_a_target_curve() {
        // The tracked Squiglink database export ends with `key<TAB>value`
        // metadata rows; the importer must stop at them, not refuse the file.
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/squiglink-b27-l.txt"
        );
        let text = std::fs::read_to_string(path).expect("tracked fixture");
        let knots = hptf_target::import_target_text(&text).expect("Squiglink export");
        assert!(knots.len() > 400, "{} knots", knots.len());
        assert_eq!(knots.first().map(|knot| knot.0), Some(19.5));
        assert_eq!(knots.last().map(|knot| knot.0), Some(20_000.0));
        let grid = [20.0, 1_000.0, 20_000.0];
        let target = target_db_from_text(&text, &grid).expect("evaluated target");
        assert!(target.iter().all(|db| db.is_finite()), "{target:?}");
    }

    #[test]
    fn an_invalid_typed_path_is_named_instead_of_the_default_file() {
        let dir = std::env::temp_dir().join(format!(
            "abras-eq-target-plot-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let file = dir.join("operator-target.txt");
        std::fs::write(&file, "abc,def\n").expect("temp file");
        let error = load(&file, &[20.0, 20_000.0], &[0.0, 0.0]).expect_err("malformed target");
        let notice = error.to_string();
        assert!(
            notice.contains("operator-target.txt"),
            "the refusal must name the file that was read: {notice}"
        );
        assert!(
            !notice.contains(BASELINE_FILE),
            "the refusal must not blame the conventional baseline: {notice}"
        );
        std::fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    #[test]
    fn the_applied_correction_is_the_core_bridge_regularizer() {
        // The plot does not carry a second clamp implementation: every point
        // equals the exported bridge regularizer, so the ±3.5 dB law and its
        // `ABRAS_SABOTAGE_DTF_NO_CLAMP` switch are shared with the SOFA
        // bridge. A ±10 dB request lands exactly on ±3.5 dB; a point inside
        // the clamp passes through untouched.
        let target = [10.0, -10.0, 2.0, -2.0, 0.0];
        let measured = [0.0; 5];
        let applied = applied_eq_db(&target, &measured);
        let want: Vec<f64> = target
            .iter()
            .map(|&requested| kb5000_bridge_regularized_db(requested))
            .collect();
        assert_eq!(applied, want, "the plot must call the bridge regularizer");
        // SABOTAGE: ABRAS_SABOTAGE_DTF_NO_CLAMP=1 returns the raw ±10 dB in
        // `applied`, so the constant below turns this assertion red.
        assert_eq!(applied, vec![3.5, -3.5, 2.0, -2.0, 0.0]);
    }
}
