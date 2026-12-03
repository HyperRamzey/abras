//! The final built-EQ preview: the response of the IR chain that is actually
//! applied, drawn on the same log-frequency axis as the measurement.
//!
//! The editable representation is the AutoEq / Oratory1990 [`ParametricEq`]
//! profile. The audio path is the minimum-phase FIR that
//! [`abras_core::eq_ir::build_eq_ir`] synthesizes from it (HyprEQ's method),
//! convolved with the optional Regime-2 bake `correction_ir` when one has been
//! written. [`EqPreview`] therefore carries two curves:
//!
//! * `editable_db` — the analytic biquad magnitude of the profile, i.e. what the
//!   filter table edits;
//! * `applied_db` — the response of `EqIrChain::combined_ir()`, the exact IR
//!   that [`abras_core::eq_ir::EqConvolver`] convolves on the render path.
//!
//! The preview is never derived from the target curve alone: if the FIR is
//! truncated, tail-faded, or combined with a bake, the drawn curve shows that.
//! That is the difference between "what the profile asked for" and "what the
//! engine will apply", which is the point of showing it.

use crate::hptf_ui::{
    PLOT_F_MAX_HZ, PLOT_F_MIN_HZ, PLOT_POINTS, PlotCurve, db_bounds, db_to_y_norm, freq_to_x_norm,
    log_grid,
};
use abras_core::eq_ir::{EqIrChain, EqIrConfig, EqIrError, build_eq_ir};
use abras_core::hptf::autoeq::ParametricEq;
use std::path::Path;

/// One built-EQ preview on the shared measurement axis.
#[derive(Clone, Debug, PartialEq)]
pub struct EqPreview {
    /// Frequencies, the same grid as [`crate::hptf_ui::plot_curve`].
    pub freqs_hz: Vec<f64>,
    /// Response of the IR chain that is applied (profile IR * bake IR).
    pub applied_db: Vec<f64>,
    /// Analytic response of the editable profile alone.
    pub editable_db: Vec<f64>,
    /// Axis bounds enclosing both curves, from [`db_bounds`].
    pub db_min: f64,
    pub db_max: f64,
    /// Peak boost of the synthesized profile before normalization, dB.
    pub max_boost_db: f64,
    /// Gain folded into the synthesized IR.
    pub preamp_db: f64,
    /// Bake FIR length in taps; `0` when the preview is profile-only.
    pub bake_taps: usize,
}

impl EqPreview {
    /// `true` when a Regime-2 bake is part of the drawn chain.
    #[must_use]
    pub fn includes_bake(&self) -> bool {
        self.bake_taps > 0
    }

    /// Largest `|applied - editable|` over the plotted band, in dB. The two
    /// curves coincide only when the IR reproduces the analytic profile exactly;
    /// the number makes the FIR's residual visible instead of implied.
    #[must_use]
    pub fn applied_minus_editable_peak_db(&self) -> f64 {
        self.applied_db
            .iter()
            .zip(&self.editable_db)
            .map(|(applied, editable)| (applied - editable).abs())
            .fold(0.0_f64, f64::max)
    }

    /// The preview panel's dB line: the measured
    /// [`Self::applied_minus_editable_peak_db`] gap between the applied-IR
    /// curve and the editable PEQ curve, plus the bake length when one is
    /// folded in. The panel renders this exact string, so the number on screen
    /// is the one the core measurement produced, never a separately formatted
    /// copy.
    ///
    /// Sabotage leg: `ABRAS_SABOTAGE_EQ_PREVIEW_LINE=1` prints the gap with one
    /// decimal instead of three, hiding the FIR residual; the panel-text test
    /// reds.
    #[must_use]
    pub fn applied_vs_editable_line(&self) -> String {
        let delta = self.applied_minus_editable_peak_db();
        // SABOTAGE (env-gated, test-only): a one-decimal display hides the
        // residual this line exists to expose.
        let decimals = if crate::ipc::gui_sabotage("ABRAS_SABOTAGE_EQ_PREVIEW_LINE") {
            1
        } else {
            3
        };
        if self.includes_bake() {
            format!(
                "applied IR vs editable PEQ: max |Δ| {delta:.decimals$} dB; bake {} taps folded in",
                self.bake_taps
            )
        } else {
            format!("applied IR vs editable PEQ: max |Δ| {delta:.decimals$} dB")
        }
    }
}

/// Build the preview for `profile` plus an optional bake FIR.
///
/// `bake_ir` is the Regime-2 `correction_ir` from the last bake's sidecar (see
/// [`bake_ir_from_sidecar`]), or `None` for a profile-only chain.
///
/// Sabotage leg: `ABRAS_SABOTAGE_EQ_PREVIEW_FLAT=1` draws a flat unit-impulse
/// response instead of the applied IR, so the "preview is the applied filter"
/// tests red.
pub fn build_preview(
    profile: &ParametricEq,
    bake_ir: Option<&[f64]>,
    sample_rate_hz: f64,
) -> Result<EqPreview, String> {
    // Same config as the render seam (`HptfStage::from_profile`): the profile's
    // own `Preamp:` is the only gain, so this curve is the convolved response.
    let eq_ir = build_eq_ir(profile, sample_rate_hz, &EqIrConfig::render())
        .map_err(|error: EqIrError| error.to_string())?;
    let (chain, bake_taps) = match bake_ir {
        Some(bake) if !bake.is_empty() => (
            EqIrChain::new(eq_ir.clone()).with_bake_ir(bake.to_vec()),
            bake.len(),
        ),
        _ => (EqIrChain::new(eq_ir.clone()), 0),
    };
    let freqs_hz = log_grid(PLOT_F_MIN_HZ, PLOT_F_MAX_HZ, PLOT_POINTS);
    // SABOTAGE (env-gated, test-only): a flat unit-impulse response stands in
    // for the applied IR — the preview of a bypassed EQ. The
    // `preview_is_the_applied_ir_response` and stage-response tests red.
    let applied_db = if crate::ipc::gui_sabotage("ABRAS_SABOTAGE_EQ_PREVIEW_FLAT") {
        vec![0.0; freqs_hz.len()]
    } else {
        chain.response_db(&freqs_hz)
    };
    let editable_db = profile
        .magnitude_db(&freqs_hz, sample_rate_hz)
        .map_err(|error| error.to_string())?;
    let data_min = applied_db
        .iter()
        .chain(&editable_db)
        .copied()
        .fold(f64::INFINITY, f64::min);
    let data_max = applied_db
        .iter()
        .chain(&editable_db)
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let (db_min, db_max) = db_bounds(data_min, data_max);
    Ok(EqPreview {
        freqs_hz,
        applied_db,
        editable_db,
        db_min,
        db_max,
        max_boost_db: eq_ir.max_boost_db,
        preamp_db: eq_ir.preamp_db,
        bake_taps,
    })
}

/// Read the `correction_ir` array from an `abras-hptf-bake/1` sidecar.
///
/// Returns `None` for an empty path, an unreadable or malformed file, a missing
/// key, or a non-finite sample: a preview is not worth fabricating a bake for.
pub fn bake_ir_from_sidecar(path: &Path) -> Option<Vec<f64>> {
    if path.as_os_str().is_empty() {
        return None;
    }
    let text = std::fs::read_to_string(path).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    let array = value.get("correction_ir")?.as_array()?;
    let mut ir = Vec::with_capacity(array.len());
    for sample in array {
        let value = sample.as_f64()?;
        if !value.is_finite() {
            return None;
        }
        ir.push(value);
    }
    (!ir.is_empty()).then_some(ir)
}

/// Draw the applied-IR curve over the measurement plot `plot`.
///
/// `axis` is the measurement curve that [`crate::hptf_ui`] already drew: its
/// dB bounds and the shared log-frequency mapping are reused, so the two curves
/// cannot drift onto different axes. The applied curve is drawn last, over the
/// editable one.
pub fn draw_applied(ui: &mut egui::Ui, plot: egui::Rect, axis: &PlotCurve, preview: &EqPreview) {
    if preview.freqs_hz.len() < 2 || plot.width() <= 0.0 || plot.height() <= 0.0 {
        return;
    }
    let painter = ui.painter_at(egui::Rect::from_min_max(
        egui::pos2(plot.left(), plot.top()),
        egui::pos2(plot.right(), plot.bottom()),
    ));
    let points: Vec<egui::Pos2> = preview
        .freqs_hz
        .iter()
        .zip(&preview.applied_db)
        .map(|(&freq_hz, &db)| {
            egui::pos2(
                plot.left() + freq_to_x_norm(freq_hz) as f32 * plot.width(),
                plot.top() + db_to_y_norm(db, axis.db_min, axis.db_max) as f32 * plot.height(),
            )
        })
        .collect();
    // Amber: distinct from the editable curve's selection colour, readable on
    // the dark plot background.
    painter.add(egui::Shape::line(
        points,
        egui::Stroke::new(1.4_f32, egui::Color32::from_rgb(240, 180, 90)),
    ));
    painter.text(
        egui::pos2(plot.right() - 4.0, plot.top() + 2.0),
        egui::Align2::RIGHT_TOP,
        if preview.includes_bake() {
            "applied IR (EQ * bake)"
        } else {
            "applied IR"
        },
        egui::FontId::proportional(9.0),
        egui::Color32::from_rgb(240, 180, 90),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROFILE: &str = "\
Preamp: -3.0 dB
Filter 1: ON LSC Fc 80 Hz Gain 4.0 dB Q 0.70
Filter 2: ON PK Fc 1200 Hz Gain -5.0 dB Q 1.40
Filter 3: ON HSC Fc 6000 Hz Gain 3.0 dB Q 0.70
";

    fn profile() -> ParametricEq {
        ParametricEq::parse(PROFILE).expect("profile parses")
    }

    #[test]
    fn preview_is_the_applied_ir_response() {
        let profile = profile();
        let preview = build_preview(&profile, None, 48_000.0).expect("preview builds");
        let eq_ir = build_eq_ir(&profile, 48_000.0, &EqIrConfig::render()).expect("IR builds");
        let direct = abras_core::eq_ir::ir_response_db(&eq_ir.ir, 48_000.0, &preview.freqs_hz);
        let worst = preview
            .applied_db
            .iter()
            .zip(&direct)
            .map(|(drawn, measured)| (drawn - measured).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            worst < 1e-9,
            "drawn preview differs from the applied IR by {worst:e} dB"
        );
        // The applied and editable curves share the profile's preamp, so their
        // difference is the FIR residual (small). What must be large is the
        // profile's own span: a flat IR could not pass this.
        let max = preview
            .applied_db
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let min = preview
            .applied_db
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        assert!(
            max - min > 6.0,
            "the test profile must span more than 6 dB, got {:.2} dB",
            max - min
        );
    }

    /// The panel display is the measurement: the dB line carries exactly the
    /// max `|applied - editable|` gap, and names the bake only when one is in
    /// the drawn chain. A regression that formats a different number, drops
    /// the label, or claims a bake on a profile-only preview reds here.
    #[test]
    fn applied_vs_editable_line_is_the_panel_text() {
        let profile = profile();
        let plain = build_preview(&profile, None, 48_000.0).expect("preview builds");
        let expected = plain
            .applied_db
            .iter()
            .zip(&plain.editable_db)
            .map(|(applied, editable)| (applied - editable).abs())
            .fold(0.0_f64, f64::max);
        assert_eq!(
            plain.applied_minus_editable_peak_db().to_bits(),
            expected.to_bits(),
            "the delta method must report the max gap it computes"
        );
        let line = plain.applied_vs_editable_line();
        assert!(
            line.starts_with("applied IR vs editable PEQ: max |Δ| "),
            "panel line keeps the operator's label: {line}"
        );
        assert!(
            line.ends_with(&format!("{expected:.3} dB")),
            "panel line shows the measured {expected:.3} dB: {line}"
        );
        assert!(
            !line.contains("bake"),
            "a profile-only preview must not name a bake: {line}"
        );

        // The bake is both named in the line and visible in its number.
        let bake: Vec<f64> = (0..128)
            .map(|n| 0.85_f64.powi(n) * if n % 3 == 0 { 0.5 } else { -0.2 })
            .collect();
        let baked = build_preview(&profile, Some(&bake), 48_000.0).expect("baked preview");
        assert!(
            baked.applied_minus_editable_peak_db() > plain.applied_minus_editable_peak_db(),
            "the bake must widen the applied-vs-editable gap"
        );
        let baked_line = baked.applied_vs_editable_line();
        assert!(
            baked_line.contains(&format!("bake {} taps folded in", bake.len())),
            "the panel line names the folded bake: {baked_line}"
        );
        assert!(
            baked_line.ends_with(&format!(
                "{:.3} dB; bake {} taps folded in",
                baked.applied_minus_editable_peak_db(),
                bake.len()
            )),
            "the baked line shows its own measured gap: {baked_line}"
        );
    }

    /// End to end across the crate boundary: an impulse rendered through the
    /// production `HptfStage` (the render seam) has the same response as the
    /// curve this module draws. 1e-6 dB is numerical: both sides read the same
    /// FIR, so any larger gap means the preview is not the applied filter.
    #[test]
    fn preview_is_the_response_the_stage_applies() {
        let profile = profile();
        let preview = build_preview(&profile, None, 48_000.0).expect("preview builds");
        let mut stage =
            abras_core::plus::HptfStage::from_profile(PROFILE, 48_000).expect("stage builds");
        const N: usize = 1 << 15;
        let mut l = vec![0.0_f64; N];
        let mut r = vec![0.0_f64; N];
        l[0] = 1.0;
        r[0] = 1.0;
        stage.process(&mut l, &mut r);
        let applied = abras_core::eq_ir::ir_response_db(&l, 48_000.0, &preview.freqs_hz);
        let worst = preview
            .applied_db
            .iter()
            .zip(&applied)
            .map(|(drawn, rendered)| (drawn - rendered).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            worst < 1e-6,
            "the drawn preview differs from the stage's rendered response by {worst:e} dB"
        );
    }

    #[test]
    fn preview_uses_the_measurement_axis() {
        let profile = profile();
        let preview = build_preview(&profile, None, 48_000.0).expect("preview builds");
        let measurement = crate::hptf_ui::plot_curve(&profile).expect("measurement curve");
        assert_eq!(preview.freqs_hz.len(), measurement.freqs_hz.len());
        for (a, b) in preview.freqs_hz.iter().zip(&measurement.freqs_hz) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "preview and measurement grids differ"
            );
        }
        for db in preview.applied_db.iter().chain(&preview.editable_db) {
            assert!(
                *db >= preview.db_min && *db <= preview.db_max,
                "curve sample {db} outside its own axis"
            );
        }
    }

    #[test]
    fn a_bake_changes_the_applied_curve() {
        let profile = profile();
        let bake: Vec<f64> = (0..128)
            .map(|n| 0.85_f64.powi(n) * if n % 3 == 0 { 0.5 } else { -0.2 })
            .collect();
        let plain = build_preview(&profile, None, 48_000.0).expect("plain preview");
        let baked = build_preview(&profile, Some(&bake), 48_000.0).expect("baked preview");
        assert!(!plain.includes_bake());
        assert_eq!(baked.bake_taps, bake.len());
        let worst = plain
            .applied_db
            .iter()
            .zip(&baked.applied_db)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            worst > 0.5,
            "the bake must change the drawn response, largest change {worst:.3} dB"
        );
    }

    #[test]
    fn sidecar_ir_is_validated() {
        let dir = std::env::temp_dir().join(format!(
            "abras-eq-preview-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("bake.hptf.json");
        std::fs::write(
            &path,
            r#"{"schema":"abras-hptf-bake/1","correction_ir":[1.0,0.5,0.25]}"#,
        )
        .expect("write");
        assert_eq!(
            bake_ir_from_sidecar(&path).as_deref(),
            Some(&[1.0, 0.5, 0.25][..])
        );
        std::fs::write(&path, r#"{"correction_ir":[1.0,"bad"]}"#).expect("write");
        assert_eq!(bake_ir_from_sidecar(&path), None, "non-numeric sample");
        std::fs::write(&path, r#"{"schema":"abras-hptf-bake/1"}"#).expect("write");
        assert_eq!(bake_ir_from_sidecar(&path), None, "missing key");
        assert_eq!(bake_ir_from_sidecar(Path::new("")), None, "empty path");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
