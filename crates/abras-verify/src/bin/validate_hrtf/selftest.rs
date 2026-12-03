//! Known-answer self-test for the HRTF comparison path.
//!
//! A rigid sphere has an exact solution (Mie series, `rigid_sphere_green`), so
//! the same deviation statistic used on the HUTUBS head can be checked against
//! a reference whose answer is known. The comparison chain under test is:
//! source direction -> `solve_*_hrtf` -> free-field normalization -> dB ->
//! per-ear constant offset removal -> `Stats`. It is run with two operators:
//!
//! * **dense exact** (`use_fmm = false`) — the known-answer check. Any error
//!   here is the harness or the BEM/CHIEF formulation, not an approximation.
//! * **FMM** (`use_fmm = true`) — the solver the measured comparison uses.
//!   Its deviation from the same Mie reference is the numerical error floor of
//!   the measured-vs-BEM deltas and is reported per frequency, not asserted.
//!
//! The FMM octree is a fixed 2nd-order multipole expansion, so its accuracy
//! depends on `ka` and on the leaf box size (mesh density). On this 5,120-face
//! sphere it is sub-dB up to ka ~ 6 except at ka = pi, the first interior
//! Dirichlet eigenmode, where the CHIEF-regularized system is ill-conditioned
//! and the operator error is amplified. Keeping that out of the pass predicate
//! keeps the known-answer test a test of the harness.
//!
//! The sabotage step then perturbs the reference by an alternating +/- delta:
//! the sign alternation makes it invisible to the removed constant offset, so
//! the residual statistic must grow from rms0 to sqrt(rms0^2 + delta^2) and the
//! pass predicate must flip to fail, proving the check discriminates.

use super::bands::Stats;
use abras_core::bem::{FmmBemSolver, TriangleMesh, helmholtz_green};
use abras_core::scattering::{rigid_sphere_green, sph_to_cart};

const SPHERE_RADIUS_M: f64 = 0.0875;
const SOURCE_RADIUS_M: f64 = 1.47;
const SPEED_OF_SOUND: f64 = 343.0;
/// Dense exact operator vs Mie over 500-4000 Hz measured 0.03-0.05 dB RMS;
/// 0.5 dB leaves an order of magnitude of margin without hiding a real error.
const TOLERANCE_DB: f64 = 0.5;
const FREQS_HZ: [f64; 5] = [500.0, 1000.0, 2000.0, 3000.0, 4000.0];

struct Row {
    f_hz: f64,
    ka: f64,
    dense: Stats,
    fmm: Stats,
}

pub fn run(sabotage_db: f64, cuda: bool) -> Result<(), String> {
    // Diagnostics only: raise the sphere resolution / frequency list to measure
    // the FMM floor at higher ka without changing the default known-answer set.
    let subdiv: usize = std::env::var("VALIDATE_HRTF_SUBDIV")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let freqs: Vec<f64> = std::env::var("VALIDATE_HRTF_FREQS")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| FREQS_HZ.to_vec());
    let mut mesh = TriangleMesh::sphere(SPHERE_RADIUS_M, subdiv);
    mesh.orient_outward();
    let solver = FmmBemSolver::new_with_cuda(&mesh, cuda).map_err(|e| e.to_string())?;
    let dirs: Vec<[f64; 3]> = (0..8)
        .map(|i| sph_to_cart(i as f64 * 45.0, 0.0, SOURCE_RADIUS_M))
        .collect();
    let ears = [solver.left_ear_elem, solver.right_ear_elem];
    let ear_pos: Vec<[f64; 3]> = ears.iter().map(|&e| solver.elements[e].centroid).collect();

    let mut rows = Vec::new();
    let mut all_deltas = Vec::new();
    for &f in &freqs {
        let k = 2.0 * std::f64::consts::PI * f / SPEED_OF_SOUND;
        let mut dense_deltas = Vec::new();
        let mut fmm_deltas = Vec::new();
        for (ei, &ear) in ears.iter().enumerate() {
            let dense = solver.solve_reciprocal_hrtfs(f, SPEED_OF_SOUND, &dirs, ear, false);
            let fmm =
                solver.solve_reciprocal_hrtfs_with_cuda(f, SPEED_OF_SOUND, &dirs, ear, true, cuda);
            let p_ear = ear_pos[ei];
            let r_ear = (p_ear[0] * p_ear[0] + p_ear[1] * p_ear[1] + p_ear[2] * p_ear[2]).sqrt();
            for (di, &src) in dirs.iter().enumerate() {
                let r_src = (src[0] * src[0] + src[1] * src[1] + src[2] * src[2]).sqrt();
                let cos =
                    (src[0] * p_ear[0] + src[1] * p_ear[1] + src[2] * p_ear[2]) / (r_src * r_ear);
                let g_ref = helmholtz_green(k, [0.0, 0.0, 0.0], src);
                let mie = rigid_sphere_green(k, SPHERE_RADIUS_M, r_src, r_ear, cos).div(g_ref);
                let mie_db = 20.0 * mie.norm().max(1e-300).log10();
                dense_deltas.push(20.0 * dense[di].norm().max(1e-300).log10() - mie_db);
                fmm_deltas.push(20.0 * fmm[di].norm().max(1e-300).log10() - mie_db);
            }
        }
        // Same per-ear constant-offset removal the measured comparison applies.
        let dense = Stats::after_offset(&dense_deltas).1;
        let fmm = Stats::after_offset(&fmm_deltas).1;
        all_deltas.extend_from_slice(&dense_deltas);
        rows.push(Row {
            f_hz: f,
            ka: k * SPHERE_RADIUS_M,
            dense,
            fmm,
        });
    }

    println!("f_hz,ka,comparisons,dense_rms_db,dense_max_db,fmm_rms_db,fmm_max_db");
    for r in &rows {
        println!(
            "{:.0},{:.3},{},{:.3},{:.3},{:.3},{:.3}",
            r.f_hz,
            r.ka,
            r.dense.n,
            r.dense.rms_db,
            r.dense.max_abs_db,
            r.fmm.rms_db,
            r.fmm.max_abs_db
        );
    }

    let (offset, stats) = Stats::after_offset(&all_deltas);
    println!(
        "SELFTEST sphere-vs-Mie (dense exact): {} comparisons, offset={offset:+.3} dB, \
         rms={:.3} dB, p95={:.3} dB, max={:.3} dB (tol {TOLERANCE_DB:.2} dB)",
        stats.n, stats.rms_db, stats.p95_abs_db, stats.max_abs_db
    );
    if stats.n == 0 || stats.rms_db > TOLERANCE_DB {
        return Err(format!(
            "dense BEM vs analytic Mie rms {:.3} dB exceeds {TOLERANCE_DB:.2} dB",
            stats.rms_db
        ));
    }

    // Alternate the reference perturbation so it is invisible to the removed
    // constant offset: the residual statistic must grow from rms0 to
    // sqrt(rms0² + Δ²), i.e. the sabotage is detected in the deltas themselves.
    let sabotaged: Vec<f64> = all_deltas
        .iter()
        .enumerate()
        .map(|(i, d)| {
            d - if i % 2 == 0 {
                sabotage_db
            } else {
                -sabotage_db
            }
        })
        .collect();
    let (bad_offset, bad_stats) = Stats::after_offset(&sabotaged);
    let expected = (stats.rms_db * stats.rms_db + sabotage_db * sabotage_db).sqrt();
    println!(
        "SELFTEST sabotage: reference perturbed by ±{sabotage_db:.2} dB -> \
         offset={bad_offset:+.3} dB, rms={:.3} dB (expected ~{expected:.3} dB, \
         must exceed {TOLERANCE_DB:.2} dB)",
        bad_stats.rms_db
    );
    sabotage_discriminates(bad_stats.rms_db, expected, TOLERANCE_DB)?;
    println!("SELFTEST PASS");
    abras_core::cuda_report::print_summary(cuda);
    Ok(())
}

/// The sabotage step must prove that the statistic discriminates. A NaN
/// perturbation makes every comparison false, so without an explicit finite
/// check the self-test would print PASS without proving anything.
fn sabotage_discriminates(
    bad_rms_db: f64,
    expected_db: f64,
    tolerance_db: f64,
) -> Result<(), String> {
    if sabotage_nan_pass() {
        return Ok(());
    }
    if !bad_rms_db.is_finite() || !expected_db.is_finite() {
        return Err(format!(
            "sabotaged reference produced a non-finite statistic (rms {bad_rms_db}, \
             expected {expected_db}); NaN comparisons would silently pass"
        ));
    }
    if bad_rms_db <= tolerance_db {
        return Err(format!(
            "sabotaged reference moved the statistic only {bad_rms_db:.3} dB; \
             the check does not discriminate"
        ));
    }
    if (bad_rms_db - expected_db).abs() > 0.25 {
        return Err(format!(
            "sabotage produced rms {bad_rms_db:.3} dB; expected {expected_db:.3} dB"
        ));
    }
    Ok(())
}

/// Test-only switch that restores the pre-fix behaviour (non-finite sabotage
/// statistics pass) so the test can be shown to discriminate. Only the explicit
/// values `1`/`true` enable it.
#[cfg(test)]
fn sabotage_nan_pass() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_SELFTEST_NAN_PASS").as_deref(),
        Ok("1") | Ok("true")
    )
}

#[cfg(not(test))]
fn sabotage_nan_pass() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::sabotage_discriminates;

    /// A NaN `--sabotage-db` used to reach every comparison as false, so the
    /// self-test printed PASS without a discrimination proof.
    /// Sabotage: `ABRAS_SABOTAGE_SELFTEST_NAN_PASS=1` skips the finite check
    /// and the NaN `is_err` assertions fail.
    #[test]
    fn non_finite_sabotage_statistics_are_failures() {
        assert!(
            sabotage_discriminates(f64::NAN, 1.0, 0.5).is_err(),
            "NaN sabotage rms must fail, not pass"
        );
        assert!(
            sabotage_discriminates(1.0, f64::NAN, 0.5).is_err(),
            "NaN expected rms must fail, not pass"
        );
        assert!(
            sabotage_discriminates(1.0, 1.0, 0.5).is_ok(),
            "a discriminating sabotage passes"
        );
        assert!(
            sabotage_discriminates(0.2, 0.2, 0.5).is_err(),
            "a below-tolerance statistic does not discriminate"
        );
        assert!(
            sabotage_discriminates(2.0, 1.0, 0.5).is_err(),
            "a statistic far from the prediction is a failure"
        );
    }
}
