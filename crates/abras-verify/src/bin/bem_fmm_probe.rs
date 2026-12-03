//! `bem_fmm_probe` — accuracy of the core FMM-BEM operator vs a known answer.
//!
//! Measures the rigid-sphere HRTF error against the analytic Mie series while
//! sweeping the two FMM parameters that are public: the admissibility `theta`
//! and the leaf capacity (`FmmOctree::build`), by replacing the solver's public
//! `octree` field. It also reports the raw operator error of
//! `matvec_fmm` against the exact dense `matvec_exact` on a deterministic
//! complex vector, forward and adjoint, so near-field and far-field error can
//! be separated from GMRES convergence.
//!
//! The FMM multipole order itself is not a parameter: `matvec_fmm` aggregates
//! one dipole moment per node (`bem.rs`, `dip_mom: [Complex; 3]`) and evaluates
//! `grad G . M`; there is no quadrupole term, so an order sweep would require a
//! core edit. The theta/leaf sweep is the available proxy: for a fixed-order
//! multipole the error must fall as the cluster radius shrinks or as more of the
//! interaction is summed directly, and the log-log slope of error vs theta
//! gives the effective order.
//!
//! Output CSV on stdout, one row per sweep point and frequency:
//!
//! ```text
//! sweep,theta,leaf_cap,f_hz,ka,leaf_radius_eq_mm,comparisons,level_db,hrtf_rms_db,hrtf_max_db,matvec_rel_db,matvec_adj_rel_db,matvec_us
//! ```
//!
//! `level_db` is the mean absolute band level of the BEM HRTF relative to the
//! analytic Mie reference (no offset removed): the operator's own level tilt.
//! `hrtf_rms_db`/`hrtf_max_db` are the directional-shape error after removing
//! that mean. `matvec_us` is the median wall time of five `matvec_fmm` calls.
//!
//! Usage:
//! ```text
//! bem_fmm_probe [--subdiv N] [--freqs LIST] [--thetas LIST] [--leaves LIST]
//!                [--dirs N] [--az0 DEG] [--mesh PLY] [--cuda]
//!                [--no-dense] [--dense-only] [--aca] [--aca-budget-gib N]
//! ```
//!
//! `--dirs`/`--az0` set the analytic-sphere HRTF probe grid (default 8
//! azimuths starting at 0°). `--mesh PLY` switches to operator-only mode on an
//! arbitrary BEM mesh: there is no analytic reference, so the probe reports
//! `matvec_fmm` against the exact dense `matvec_exact` on a deterministic
//! complex vector (forward and adjoint) plus their wall times. `--cuda` only
//! accelerates solid-angle assembly during `FmmBemSolver` construction; the
//! dense reference is always the CPU `matvec_exact` because the public CUDA
//! dense path assembles the full `n × n` complex matrix on the host.
//!
//! `--aca` adds the ACA H-matrix to the probe: it prints the pre-build storage
//! estimate (`# aca_estimate`) and, when that estimate is within
//! `--aca-budget-gib` (default 8 GiB) and a dense reference was computed,
//! builds the operator and prints an `aca` CSV row plus `# aca_build` with the
//! actual statistics and the process RSS before/after the build. An
//! over-budget estimate is reported as `decision=refuse` and nothing is
//! allocated. With `--no-dense` only the estimate rows are produced.

#[path = "validate_hrtf/mesh.rs"]
mod mesh;

use abras_core::bem::{
    AcaHMatrix, AcaParams, AdaptiveRemeshParams, BemOperator, FmmBemSolver, FmmOctree, GmresReport,
    TriangleMesh, adaptive_acoustic_remesh_with_budget,
    adaptive_acoustic_remesh_with_sizing_and_budget, helmholtz_green,
};
use abras_core::fft::Complex;
use abras_core::scattering::{rigid_sphere_green, sph_to_cart};
use std::path::{Path, PathBuf};
use std::time::Instant;

const SPHERE_RADIUS_M: f64 = 0.0875;
const SOURCE_RADIUS_M: f64 = 1.47;
const SPEED_OF_SOUND: f64 = 343.0;
const DEFAULT_DIRS: usize = 8;
const GIB: f64 = 1_073_741_824.0;
/// Default ceiling for an in-probe ACA build. The estimate is checked before
/// any factor is allocated; an over-budget candidate is reported and skipped.
const DEFAULT_ACA_BUDGET_GIB: f64 = 8.0;

struct Args {
    subdiv: usize,
    freqs: Vec<f64>,
    thetas: Vec<f64>,
    leaves: Vec<usize>,
    dense: bool,
    dense_only: bool,
    aca: bool,
    aca_budget_gib: f64,
    dirs: usize,
    az0: f64,
    mesh: Option<PathBuf>,
    cuda: bool,
    /// `F0:F1:DF` dense sphere-vs-Mie sweep, e.g. `7200:8800:10`.
    sweep: Option<(f64, f64, f64)>,
    sweep_max_iters: usize,
    sweep_tol: f64,
    /// Sphere region-sizing comparison: `Some(true)` replays the graded-mesh
    /// region field on the sphere, `Some(false)` remeshes with the curvature
    /// field only, `None` leaves the raw subdivided sphere untouched.
    region_sizing: Option<bool>,
    /// Mesh mode: solve with `solve_reciprocal_hrtfs_with_limits` and print
    /// the `GmresReport` (iterations, final true residual) per ear/frequency.
    gmres_report: bool,
    gmres_iters: usize,
    gmres_tol: f64,
    gmres_chief_alpha: Option<f64>,
}

fn defaults() -> Args {
    Args {
        subdiv: 4,
        freqs: vec![500.0, 1000.0, 2000.0, 3000.0, 4000.0, 8000.0, 16000.0],
        thetas: vec![0.05, 0.1, 0.2, 0.35, 0.5, 0.7],
        leaves: vec![8, 16, 32, 64],
        dense: true,
        dense_only: false,
        aca: false,
        aca_budget_gib: DEFAULT_ACA_BUDGET_GIB,
        dirs: DEFAULT_DIRS,
        az0: 0.0,
        mesh: None,
        cuda: false,
        sweep: None,
        sweep_max_iters: abras_core::bem::DEFAULT_BEM_MAX_GMRES_ITERS,
        sweep_tol: 1e-10,
        region_sizing: None,
        gmres_report: false,
        gmres_iters: abras_core::bem::DEFAULT_BEM_MAX_GMRES_ITERS,
        // Matches the production solve path (`solve_reciprocal_hrtfs`, tol 1e-12).
        gmres_tol: 1e-12,
        gmres_chief_alpha: None,
    }
}

fn parse_list<T: std::str::FromStr>(s: &str, what: &str) -> Result<Vec<T>, String> {
    s.split(',')
        .map(|x| {
            x.trim()
                .parse()
                .map_err(|_| format!("{what}: cannot parse {:?}", x.trim()))
        })
        .collect()
}

fn parse_args() -> Result<Args, String> {
    let mut a = defaults();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--subdiv" => a.subdiv = val()?.parse().map_err(|_| "--subdiv must be an integer")?,
            "--freqs" => a.freqs = parse_list(&val()?, "--freqs")?,
            "--thetas" => a.thetas = parse_list(&val()?, "--thetas")?,
            "--leaves" => a.leaves = parse_list(&val()?, "--leaves")?,
            "--no-dense" => a.dense = false,
            "--dense-only" => a.dense_only = true,
            "--aca" => a.aca = true,
            "--aca-budget-gib" => {
                a.aca_budget_gib = val()?
                    .parse()
                    .map_err(|_| "--aca-budget-gib must be a number")?;
                if a.aca_budget_gib <= 0.0 || a.aca_budget_gib.is_nan() {
                    return Err("--aca-budget-gib must be positive".into());
                }
            }
            "--dirs" => {
                a.dirs = val()?
                    .parse()
                    .map_err(|_| "--dirs must be a positive integer")?;
                if a.dirs == 0 {
                    return Err("--dirs must be positive".into());
                }
            }
            "--az0" => a.az0 = val()?.parse().map_err(|_| "--az0 must be a number")?,
            "--mesh" => a.mesh = Some(PathBuf::from(val()?)),
            "--cuda" => a.cuda = true,
            "--sweep" => {
                let s = val()?;
                let parts: Vec<f64> = s
                    .split(':')
                    .map(|x| {
                        x.trim()
                            .parse()
                            .map_err(|_| format!("--sweep: cannot parse {:?}", x.trim()))
                    })
                    .collect::<Result<_, _>>()?;
                if parts.len() != 3 || parts[2] <= 0.0 || parts[1] < parts[0] {
                    return Err("--sweep must be F0:F1:DF with F1 >= F0 and DF > 0".into());
                }
                a.sweep = Some((parts[0], parts[1], parts[2]));
            }
            "--sweep-max-iters" => {
                a.sweep_max_iters = val()?
                    .parse()
                    .map_err(|_| "--sweep-max-iters must be a positive integer")?;
                if a.sweep_max_iters == 0 {
                    return Err("--sweep-max-iters must be positive".into());
                }
            }
            "--sweep-tol" => {
                a.sweep_tol = val()?.parse().map_err(|_| "--sweep-tol must be a number")?;
                if !(a.sweep_tol > 0.0 && a.sweep_tol < 1.0) {
                    return Err("--sweep-tol must be in (0, 1)".into());
                }
            }
            "--region-sizing" => {
                a.region_sizing = Some(match val()?.as_str() {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("--region-sizing must be on|off (got {other:?})")),
                })
            }
            "--gmres-report" => a.gmres_report = true,
            "--gmres-iters" => {
                a.gmres_iters = val()?
                    .parse()
                    .map_err(|_| "--gmres-iters must be a positive integer")?;
                if a.gmres_iters == 0 {
                    return Err("--gmres-iters must be positive".into());
                }
            }
            "--gmres-tol" => {
                a.gmres_tol = val()?.parse().map_err(|_| "--gmres-tol must be a number")?;
                if !(a.gmres_tol > 0.0 && a.gmres_tol < 1.0) {
                    return Err("--gmres-tol must be in (0, 1)".into());
                }
            }
            "--gmres-chief-alpha" => {
                let v: f64 = val()?
                    .parse()
                    .map_err(|_| "--gmres-chief-alpha must be a number")?;
                if !v.is_finite() || v < 0.0 {
                    return Err("--gmres-chief-alpha must be finite and >= 0".into());
                }
                a.gmres_chief_alpha = Some(v);
            }
            "-h" | "--help" => {
                println!(
                    "usage: bem_fmm_probe [--subdiv N] [--freqs LIST] [--thetas LIST] \
                     [--leaves LIST] [--dirs N] [--az0 DEG] [--mesh PLY] [--cuda] \
                     [--no-dense] [--dense-only] [--aca] [--aca-budget-gib N] \
                     [--sweep F0:F1:DF] [--sweep-max-iters N] [--sweep-tol T] \
                     [--region-sizing on|off] [--gmres-report] [--gmres-iters N] \
                     [--gmres-tol T] [--gmres-chief-alpha A]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(a)
}

/// Deterministic pseudo-random complex vector.
fn test_vector(n: usize) -> Vec<Complex> {
    let mut s = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = (s >> 11) as f64 / (1u64 << 53) as f64;
        let v = ((s >> 40) as f64) / (1u64 << 24) as f64;
        Complex::new(2.0 * u - 1.0, 2.0 * v - 1.0)
    };
    (0..n).map(|_| next()).collect()
}

fn rel_db(a: &[Complex], b: &[Complex]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        num += x.sub(*y).norm_sq();
        den += y.norm_sq();
    }
    10.0 * (num.max(1e-300) / den.max(1e-300)).log10()
}

/// Median wall time in microseconds of five forward `matvec_fmm` calls.
fn matvec_us(solver: &FmmBemSolver, k: f64, x: &[Complex]) -> f64 {
    let mut times = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        let y = solver.matvec_fmm(k, x, false);
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        std::hint::black_box(y);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    times[2]
}

/// One `VmRSS`/`VmHWM` field of `/proc/self/status`, in MiB (the kernel
/// reports kB). Returns 0 when the file is unreadable, which only degrades the
/// RSS columns; it never affects the probe.
fn status_mib(key: &str) -> f64 {
    let Ok(s) = std::fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            let kib = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.0);
            return kib / 1024.0;
        }
    }
    0.0
}

fn rss_mib() -> f64 {
    status_mib("VmRSS:")
}

fn hwm_mib() -> f64 {
    status_mib("VmHWM:")
}

/// Report the pre-build ACA storage estimate for the current solver mesh and,
/// when it fits `budget_bytes` and a dense reference is supplied, build the
/// operator and print its actual statistics, build/apply times and RSS.
///
/// The estimate is the strict rank-cap envelope (`AcaHMatrix::estimate_storage`),
/// not the sampled-rank projection `select_operator` budgets against: it walks
/// the cluster tree and charges every admissible block its hard rank cap, so it
/// is wavenumber-independent and conservative in rank but does not include
/// blocks added by a rank-cap split. The `# aca_build` line therefore carries
/// both the estimated and the actual compressed entry count, so a split-heavy
/// mesh is visible.
// Eight arguments mirror the estimate/build inputs one-to-one; bundling them in
// a struct would only rename the same fields at the single call site.
#[allow(clippy::too_many_arguments)]
fn aca_probe(
    tag: &str,
    solver: &FmmBemSolver,
    f: f64,
    k: f64,
    ka: f64,
    x: &[Complex],
    dense: Option<(&[Complex], &[Complex], f64)>,
    budget_bytes: usize,
) {
    let params = AcaParams::default();
    let est = AcaHMatrix::estimate_storage(&solver.elements, &params);
    let fits = est.bytes <= budget_bytes;
    eprintln!(
        "# aca_estimate {tag} f_hz={f:.0} leaves={} blocks={} near_leaf_pairs={} \
         compressed_entries={} near_entries={} bytes={} gib={:.2} budget_gib={:.2} \
         decision={}",
        est.leaves,
        est.blocks,
        est.near_leaf_pairs,
        est.compressed_entries,
        est.near_entries,
        est.bytes,
        est.bytes as f64 / GIB,
        budget_bytes as f64 / GIB,
        if fits { "fit" } else { "refuse" }
    );
    let Some((y_ex, y_ex_adj, dense_ms)) = dense else {
        return;
    };
    if !fits {
        return;
    }
    let rss0 = rss_mib();
    let t0 = Instant::now();
    let op = solver.build_aca_operator(k, &params);
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;
    let rss1 = rss_mib();
    let st = op.stats();
    let t0 = Instant::now();
    let y = op.apply(x, false);
    let aca_ms = t0.elapsed().as_secs_f64() * 1e3;
    let y_adj = op.apply(x, true);
    eprintln!(
        "# aca_build {tag} f_hz={f:.0} build_ms={build_ms:.1} blocks={} \
         near_leaf_pairs={} max_rank={} mean_rank={:.2} compressed_entries={} \
         est_compressed_entries={} rss_before_mib={rss0:.0} rss_after_build_mib={rss1:.0} \
         hwm_mib={:.0}",
        st.blocks,
        st.near_leaf_pairs,
        st.max_rank,
        st.mean_rank,
        st.compressed_entries,
        est.compressed_entries,
        hwm_mib()
    );
    println!(
        "aca,0,{},{f:.0},{ka:.3},{:.3},{:.3},{dense_ms:.1},{aca_ms:.1}",
        params.leaf_cap,
        rel_db(&y, y_ex),
        rel_db(&y_adj, y_ex_adj)
    );
}

/// The self-test statistic: mean level, then RMS over directions after removing
/// that mean. `level_db` is the BEM-vs-Mie band level before any offset removal.
fn hrtf_error(
    solver: &FmmBemSolver,
    f: f64,
    dirs: &[[f64; 3]],
    ears: &[usize; 2],
    ear_pos: &[[f64; 3]; 2],
    use_fmm: bool,
) -> (f64, f64, f64) {
    let k = 2.0 * std::f64::consts::PI * f / SPEED_OF_SOUND;
    let mut deltas = Vec::with_capacity(2 * dirs.len());
    for (ei, &ear) in ears.iter().enumerate() {
        let h = solver.solve_reciprocal_hrtfs(f, SPEED_OF_SOUND, dirs, ear, use_fmm);
        let p = ear_pos[ei];
        let r_ear = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        for (di, &src) in dirs.iter().enumerate() {
            let r_src = (src[0] * src[0] + src[1] * src[1] + src[2] * src[2]).sqrt();
            let cos = (src[0] * p[0] + src[1] * p[1] + src[2] * p[2]) / (r_src * r_ear);
            let g_ref = helmholtz_green(k, [0.0, 0.0, 0.0], src);
            let mie = rigid_sphere_green(k, SPHERE_RADIUS_M, r_src, r_ear, cos).div(g_ref);
            let mie_db = 20.0 * mie.norm().max(1e-300).log10();
            deltas.push(20.0 * h[di].norm().max(1e-300).log10() - mie_db);
        }
    }
    let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
    let rms =
        (deltas.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / deltas.len() as f64).sqrt();
    let max = deltas
        .iter()
        .map(|d| (d - mean).abs())
        .fold(0.0_f64, f64::max);
    (mean, rms, max)
}

fn sphere_dirs(count: usize, az0_deg: f64) -> Vec<[f64; 3]> {
    (0..count)
        .map(|i| {
            sph_to_cart(
                az0_deg + i as f64 * 360.0 / count as f64,
                0.0,
                SOURCE_RADIUS_M,
            )
        })
        .collect()
}

/// Dense sphere-vs-Mie sweep for spurious-mode diagnosis.
///
/// Every point forces the exact dense operator (`accelerate = false`), runs at
/// the production policy cap ([`abras_core::bem::DEFAULT_BEM_MAX_GMRES_ITERS`]) unless
/// `--sweep-max-iters` overrides it, and records the final true relative
/// residual of the returned vector (`GmresReport::final_true_residual`) so a
/// non-converged point is visible instead of being averaged into a shape error.
/// Each frequency runs twice: production auto-CHIEF (`alpha` from
/// [`FmmBemSolver::chief_alpha`]) and an `alpha = 0` control with the CHIEF
/// penalty switched off. A spike that survives at converged residuals in both
/// modes is an operator/mesh resonance; one that appears only with CHIEF is CHIEF
/// leakage.
///
/// `converged` means GMRES terminated on its own estimate criterion before the
/// iteration cap. `res_l`/`res_r` are the final true relative residuals; the
/// estimate-based stopping rule can leave them above a very strict
/// `--sweep-tol`, so both signals are reported and neither is inferred.
/// `az8_db`/`az32_db` are the mean level errors over the ears at the nearest
/// probe directions to 8 and 32 degrees azimuth (NaN when the grid has none).
fn dense_spurious_sweep(solver: &FmmBemSolver, a: &Args, (f0, f1, df): (f64, f64, f64)) {
    let c = SPEED_OF_SOUND;
    let dirs = sphere_dirs(a.dirs, a.az0);
    let ears = [solver.left_ear_elem, solver.right_ear_elem];
    let ear_pos = [
        solver.elements[ears[0]].centroid,
        solver.elements[ears[1]].centroid,
    ];
    let modes: [(&str, Option<f64>); 2] =
        [("dense-chief-auto", None), ("dense-chief-off", Some(0.0))];
    println!(
        "# dense spurious sweep {f0:.0}..{f1:.0} Hz step {df:.1} Hz: exact dense operator, \
         tol={:.1e}, max_iters={}, cuda={}",
        a.sweep_tol, a.sweep_max_iters, a.cuda
    );
    println!(
        "mode,f_hz,ka,iters_l,iters_r,restarts_l,restarts_r,res_l,res_r,converged,\
         comparisons,level_db,rms_db,max_db,az8_db,az32_db"
    );
    let count = ((f1 - f0) / df).round() as usize + 1;
    for i in 0..count {
        let f = f0 + i as f64 * df;
        let k = 2.0 * std::f64::consts::PI * f / c;
        for &(mode, alpha) in &modes {
            let mut deltas = Vec::with_capacity(2 * dirs.len());
            let mut iters = [0usize; 2];
            let mut restarts = [0usize; 2];
            let mut res = [f64::NAN; 2];
            let mut az_vals = [[f64::NAN; 2]; 2];
            let mut converged = true;
            for (ei, &ear) in ears.iter().enumerate() {
                let mut report = GmresReport::default();
                let (h, choice) = solver.solve_reciprocal_hrtfs_with_limits(
                    f,
                    c,
                    &dirs,
                    ear,
                    false,
                    a.sweep_tol,
                    a.sweep_max_iters,
                    alpha,
                    a.cuda,
                    Some(&mut report),
                );
                if choice.operator != BemOperator::DenseExact {
                    eprintln!(
                        "error: sweep solve at {f:.1} Hz did not use the dense operator ({:?})",
                        choice.operator
                    );
                    std::process::exit(1);
                }
                iters[ei] = report.iterations;
                restarts[ei] = report.restart_residuals.len();
                res[ei] = report.final_true_residual.unwrap_or(f64::NAN);
                // The solver stops on its GMRES estimate, not on the true residual, so
                // "terminated before the cap" is the convergence signal; `res` stays a
                // separate quality diagnostic.
                converged &= iters[ei] < a.sweep_max_iters;
                let p = ear_pos[ei];
                let r_ear = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                for (di, &src) in dirs.iter().enumerate() {
                    let r_src = (src[0] * src[0] + src[1] * src[1] + src[2] * src[2]).sqrt();
                    let cos = (src[0] * p[0] + src[1] * p[1] + src[2] * p[2]) / (r_src * r_ear);
                    let g_ref = helmholtz_green(k, [0.0, 0.0, 0.0], src);
                    let mie = rigid_sphere_green(k, SPHERE_RADIUS_M, r_src, r_ear, cos).div(g_ref);
                    let mie_db = 20.0 * mie.norm().max(1e-300).log10();
                    let delta = 20.0 * h[di].norm().max(1e-300).log10() - mie_db;
                    deltas.push(delta);
                    let az = src[1].atan2(src[0]).to_degrees().rem_euclid(360.0);
                    for (slot, target) in [8.0_f64, 32.0].iter().enumerate() {
                        if (az - target).abs() <= 2.0 {
                            az_vals[ei][slot] = delta;
                        }
                    }
                }
            }
            let az_mean = |slot: usize| -> f64 {
                let vals: Vec<f64> = az_vals
                    .iter()
                    .map(|v| v[slot])
                    .filter(|v| v.is_finite())
                    .collect();
                if vals.is_empty() {
                    f64::NAN
                } else {
                    vals.iter().sum::<f64>() / vals.len() as f64
                }
            };
            let (az8, az32) = (az_mean(0), az_mean(1));
            let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
            let rms = (deltas.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>()
                / deltas.len() as f64)
                .sqrt();
            let max = deltas
                .iter()
                .map(|d| (d - mean).abs())
                .fold(0.0_f64, f64::max);
            println!(
                "{mode},{f:.0},{ka:.4},{il},{ir},{rl},{rr},{res_l:.3e},{res_r:.3e},\
                 {conv},{n},{level:.3},{rms:.4},{max:.4},{az8:.3},{az32:.3}",
                ka = k * SPHERE_RADIUS_M,
                il = iters[0],
                ir = iters[1],
                rl = restarts[0],
                rr = restarts[1],
                res_l = res[0],
                res_r = res[1],
                conv = if converged { 1 } else { 0 },
                n = deltas.len(),
                level = mean,
                rms = rms,
                max = max,
            );
        }
    }
}

fn main() {
    let a = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    if let Some(path) = a.mesh.clone() {
        if let Err(e) = run_mesh(&a, &path) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }
    let mut mesh = TriangleMesh::sphere(SPHERE_RADIUS_M, a.subdiv);
    mesh.orient_outward();
    if let Some(with_region) = a.region_sizing {
        // Region-sizing check on a dense-feasible sphere: the same recipe the
        // graded head uses (graded_mesh defaults). `off` remeshes with the
        // curvature field only; `on` replays the pinna/contra/skull field.
        const PINNA_M: f64 = 1.0e-3;
        const PINNA_RADIUS_M: f64 = 15.0e-3;
        const CONTRA_M: f64 = 4.0e-3;
        const CONTRA_RADIUS_M: f64 = 45.0e-3;
        const SKULL_M: f64 = 10.0e-3;
        const H_ACOUSTIC_M: f64 = 14.0e-3;
        const MIN_EDGE_M: f64 = 0.8e-3;
        const MAX_FACES: usize = 25_000;
        const ROUNDS: usize = 5;
        let base = match FmmBemSolver::new(&mesh) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        };
        let ear_l = base.elements[base.left_ear_elem].centroid;
        let ear_r = base.elements[base.right_ear_elem].centroid;
        let dist = |a: [f64; 3], b: [f64; 3]| {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
        };
        let params = AdaptiveRemeshParams {
            min_edge_m: MIN_EDGE_M,
            max_edge_m: H_ACOUSTIC_M.max(SKULL_M),
            rounds: ROUNDS,
            max_faces: MAX_FACES,
            ..AdaptiveRemeshParams::default()
        };
        let faces_in = mesh.faces.len();
        let t0 = Instant::now();
        let (out, budget) = if with_region {
            let region = |p: [f64; 3]| -> Option<f64> {
                let d = dist(p, ear_l).min(dist(p, ear_r));
                Some(if d < PINNA_RADIUS_M {
                    PINNA_M
                } else if d < CONTRA_RADIUS_M {
                    CONTRA_M
                } else {
                    SKULL_M
                })
            };
            eprintln!(
                "# region: pinna {:.2} mm within {:.1} mm of either ear; contra {:.2} mm \
                 within {:.1} mm; skull {:.2} mm; acoustic cap {:.2} mm; min_edge {:.2} mm; \
                 max_faces {}; rounds {}",
                PINNA_M * 1e3,
                PINNA_RADIUS_M * 1e3,
                CONTRA_M * 1e3,
                CONTRA_RADIUS_M * 1e3,
                SKULL_M * 1e3,
                H_ACOUSTIC_M * 1e3,
                MIN_EDGE_M * 1e3,
                MAX_FACES,
                ROUNDS
            );
            adaptive_acoustic_remesh_with_sizing_and_budget(&mesh, H_ACOUSTIC_M, params, &region)
        } else {
            eprintln!(
                "# region: off (curvature field only); acoustic cap {:.2} mm; min_edge \
                 {:.2} mm; max_faces {}; rounds {}",
                H_ACOUSTIC_M * 1e3,
                MIN_EDGE_M * 1e3,
                MAX_FACES,
                ROUNDS
            );
            adaptive_acoustic_remesh_with_budget(&mesh, H_ACOUSTIC_M, params)
        };
        let min_edge = out
            .faces
            .iter()
            .flat_map(|f| {
                let p = |i: usize| out.vertices[i];
                [
                    dist(p(f[0]), p(f[1])),
                    dist(p(f[1]), p(f[2])),
                    dist(p(f[2]), p(f[0])),
                ]
            })
            .fold(f64::INFINITY, f64::min);
        mesh = out;
        eprintln!(
            "# remesh: region_sizing={} faces {} -> {} in {:.1} s, min_edge={:.3} mm, \
             target_met={}",
            if with_region { "on" } else { "off" },
            faces_in,
            mesh.faces.len(),
            t0.elapsed().as_secs_f64(),
            min_edge * 1e3,
            budget.target_met
        );
    }
    let solver = match FmmBemSolver::new(&mesh) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    let n = solver.elements.len();
    let total_area: f64 = solver.elements.iter().map(|e| e.area).sum();
    let area_per_elem = total_area / n as f64;
    let dirs = sphere_dirs(a.dirs, a.az0);
    let ears = [solver.left_ear_elem, solver.right_ear_elem];
    let ear_pos = [
        solver.elements[ears[0]].centroid,
        solver.elements[ears[1]].centroid,
    ];
    if let Some(sweep) = a.sweep {
        dense_spurious_sweep(&solver, &a, sweep);
        return;
    }
    let x = test_vector(n);

    println!(
        "# sphere r={SPHERE_RADIUS_M} m subdiv={} elements={n} mean_element_area={area_per_elem:.3e} m^2",
        a.subdiv
    );
    println!(
        "# probe grid: {} azimuths starting at {:.3}° at elevation 0°, source radius {SOURCE_RADIUS_M} m",
        a.dirs, a.az0
    );
    println!(
        "sweep,theta,leaf_cap,f_hz,ka,leaf_radius_eq_mm,comparisons,level_db,hrtf_rms_db,hrtf_max_db,matvec_rel_db,matvec_adj_rel_db,matvec_us"
    );

    // Dense exact operator: the BEM/discretisation floor at the same mesh.
    if a.dense {
        let aca_budget = (a.aca_budget_gib * GIB) as usize;
        for &f in &a.freqs {
            let k = 2.0 * std::f64::consts::PI * f / SPEED_OF_SOUND;
            let (level, rms, max) = hrtf_error(&solver, f, &dirs, &ears, &ear_pos, false);
            let t0 = std::time::Instant::now();
            let y_ex = solver.matvec_exact(k, &x, false);
            let exact_us = t0.elapsed().as_secs_f64() * 1e6;
            std::hint::black_box(&y_ex);
            println!(
                "dense,0,0,{f:.0},{:.3},0,{},{level:.3},{rms:.4},{max:.4},0,0,{exact_us:.1}",
                k * SPHERE_RADIUS_M,
                2 * dirs.len()
            );
            if a.aca {
                let y_ex_adj = solver.matvec_exact(k, &x, true);
                aca_probe(
                    "sphere",
                    &solver,
                    f,
                    k,
                    k * SPHERE_RADIUS_M,
                    &x,
                    Some((&y_ex, &y_ex_adj, exact_us / 1e3)),
                    aca_budget,
                );
            }
        }
    }

    if a.dense_only {
        return;
    }

    let mut solver = solver;
    for &theta in &a.thetas {
        solver.octree = FmmOctree::build(&solver.elements, 16, theta);
        for &f in &a.freqs {
            let k = 2.0 * std::f64::consts::PI * f / SPEED_OF_SOUND;
            let y_fmm = solver.matvec_fmm(k, &x, false);
            let y_adj = solver.matvec_fmm(k, &x, true);
            let y_ex = solver.matvec_exact(k, &x, false);
            let y_ex_adj = solver.matvec_exact(k, &x, true);
            let (level, rms, max) = hrtf_error(&solver, f, &dirs, &ears, &ear_pos, true);
            println!(
                "theta,{theta},16,{f:.0},{:.3},{:.3},{},{level:.3},{rms:.4},{max:.4},{:.3},{:.3},{:.1}",
                k * SPHERE_RADIUS_M,
                (16.0 * area_per_elem / std::f64::consts::PI).sqrt() * 1e3,
                2 * dirs.len(),
                rel_db(&y_fmm, &y_ex),
                rel_db(&y_adj, &y_ex_adj),
                matvec_us(&solver, k, &x)
            );
        }
    }

    for &leaf in &a.leaves {
        solver.octree = FmmOctree::build(&solver.elements, leaf, 0.35);
        for &f in &a.freqs {
            let k = 2.0 * std::f64::consts::PI * f / SPEED_OF_SOUND;
            let y_fmm = solver.matvec_fmm(k, &x, false);
            let y_adj = solver.matvec_fmm(k, &x, true);
            let y_ex = solver.matvec_exact(k, &x, false);
            let y_ex_adj = solver.matvec_exact(k, &x, true);
            let (level, rms, max) = hrtf_error(&solver, f, &dirs, &ears, &ear_pos, true);
            println!(
                "leaf,0.35,{leaf},{f:.0},{:.3},{:.3},{},{level:.3},{rms:.4},{max:.4},{:.3},{:.3},{:.1}",
                k * SPHERE_RADIUS_M,
                (leaf as f64 * area_per_elem / std::f64::consts::PI).sqrt() * 1e3,
                2 * dirs.len(),
                rel_db(&y_fmm, &y_ex),
                rel_db(&y_adj, &y_ex_adj),
                matvec_us(&solver, k, &x)
            );
        }
    }
}

/// Median wall time of `reps` `matvec_fmm` calls, returning the last result.
fn fmm_matvec_ms(
    solver: &FmmBemSolver,
    k: f64,
    x: &[Complex],
    adjoint: bool,
    reps: usize,
) -> (Vec<Complex>, f64) {
    let reps = reps.max(1);
    let mut times = Vec::with_capacity(reps);
    let mut y = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        y = solver.matvec_fmm(k, x, adjoint);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(&y);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (y, times[reps / 2])
}

/// Operator-only mode on an arbitrary mesh. There is no analytic reference, so
/// the exact dense `matvec_exact` on a deterministic complex vector is the
/// reference. One CPU O(n^2) pass per frequency and direction is the only
/// affordable exact operator at the 113k-element scale: the public CUDA dense
/// path assembles the full `n x n` complex matrix on the host.
fn run_mesh(a: &Args, path: &Path) -> Result<(), String> {
    let mut m = mesh::read_ply(path)?;
    let report = mesh::report(&mut m, SPEED_OF_SOUND);
    let st = report.stats;
    eprintln!(
        "# mesh {}: vertices={} faces={} watertight={} boundary_edges={} mean_edge={:.4} mm \
         max_edge={:.4} mm f_max={:.0} Hz oriented={}",
        path.display(),
        st.vertices,
        st.faces,
        st.is_watertight,
        st.boundary_edges,
        st.mean_edge_m * 1e3,
        st.max_edge_m * 1e3,
        st.max_valid_freq_hz,
        report.oriented
    );
    mesh::require_watertight(&st)?;
    let t0 = Instant::now();
    let mut solver = FmmBemSolver::new_with_cuda(&m, a.cuda).map_err(|e| e.to_string())?;
    eprintln!(
        "# solver: {n} elements, eff_radius={:.4} m, built in {:.1} s (cuda={})",
        solver.eff_radius_m,
        t0.elapsed().as_secs_f64(),
        a.cuda,
        n = solver.elements.len()
    );
    if a.gmres_report {
        let dirs = sphere_dirs(a.dirs, a.az0);
        println!(
            "gmres,ear,f_hz,ka,operator,meets_target,predicted_db,target_db,iterations,\
             max_iters,final_true_residual,restarts,last_estimate"
        );
        for &f in &a.freqs {
            let k = 2.0 * std::f64::consts::PI * f / SPEED_OF_SOUND;
            let ka = k * solver.eff_radius_m;
            for &ear in &[solver.left_ear_elem, solver.right_ear_elem] {
                let mut report = GmresReport::default();
                let (_hrtf, choice) = solver.solve_reciprocal_hrtfs_with_limits(
                    f,
                    SPEED_OF_SOUND,
                    &dirs,
                    ear,
                    true,
                    a.gmres_tol,
                    a.gmres_iters,
                    a.gmres_chief_alpha,
                    a.cuda,
                    Some(&mut report),
                );
                eprintln!(
                    "# gmres_policy ear={ear} f_hz={f:.0} operator={} ka_leaf={:.3} \
                     predicted_db={:.3} target_db={:.3} justification={}",
                    choice.operator.label(),
                    choice.ka_leaf,
                    choice.predicted_operator_error_db,
                    choice.target_operator_error_db,
                    choice.justification
                );
                println!(
                    "gmres,{ear},{f:.0},{ka:.3},{},{},{:.3},{:.3},{},{},{},{},{}",
                    choice.operator.label(),
                    choice.meets_target,
                    choice.predicted_operator_error_db,
                    choice.target_operator_error_db,
                    report.iterations,
                    report.max_iters,
                    report
                        .final_true_residual
                        .map(|r| format!("{r:.3e}"))
                        .unwrap_or_else(|| "none".to_string()),
                    report.restart_residuals.len(),
                    report
                        .estimates
                        .last()
                        .map(|r| format!("{r:.3e}"))
                        .unwrap_or_else(|| "none".to_string()),
                );
            }
        }
        return Ok(());
    }
    let n = solver.elements.len();
    let total_area: f64 = solver.elements.iter().map(|e| e.area).sum();
    let area_per_elem = total_area / n as f64;
    let x = test_vector(n);
    println!(
        "# mesh operator probe: n={n} mean_element_area={area_per_elem:.3e} m^2 ka=k*eff_radius"
    );
    println!(
        "# matvec_rel_db = 10 log10(sum|y_fmm-y_dense|^2 / sum|y_dense|^2); \
         times are ms of the forward matvec (median of 3 for FMM)"
    );
    println!("setting,theta,leaf_cap,f_hz,ka,matvec_rel_db,matvec_adj_rel_db,dense_ms,fmm_ms");
    for &leaf in &a.leaves {
        solver.octree = FmmOctree::build(&solver.elements, leaf, 0.35);
        let a_leaf = solver.octree.max_leaf_radius();
        let ka_leaf: Vec<String> = a
            .freqs
            .iter()
            .map(|&f| {
                let k = 2.0 * std::f64::consts::PI * f / SPEED_OF_SOUND;
                format!("{:.3}", k * a_leaf)
            })
            .collect();
        eprintln!(
            "# octree leaf_cap={leaf} theta=0.35 max_leaf_radius={:.4} mm ka_leaf={}",
            a_leaf * 1e3,
            ka_leaf.join(",")
        );
    }
    let aca_budget = (a.aca_budget_gib * GIB) as usize;
    for &f in &a.freqs {
        let k = 2.0 * std::f64::consts::PI * f / SPEED_OF_SOUND;
        let ka = k * solver.eff_radius_m;
        if !a.dense {
            // Without the dense reference there is no operator error to
            // report; `--aca` still gives the pre-build storage estimate.
            if a.aca {
                aca_probe("mesh", &solver, f, k, ka, &x, None, aca_budget);
            }
            continue;
        }
        let t0 = Instant::now();
        let y_ex = solver.matvec_exact(k, &x, false);
        let dense_ms = t0.elapsed().as_secs_f64() * 1e3;
        let y_ex_adj = solver.matvec_exact(k, &x, true);
        println!("dense,0,0,{f:.0},{ka:.3},0,0,{dense_ms:.1},0");
        if a.aca {
            aca_probe(
                "mesh",
                &solver,
                f,
                k,
                ka,
                &x,
                Some((&y_ex, &y_ex_adj, dense_ms)),
                aca_budget,
            );
        }
        for &theta in &a.thetas {
            for &leaf in &a.leaves {
                solver.octree = FmmOctree::build(&solver.elements, leaf, theta);
                let (y_fmm, fmm_ms) = fmm_matvec_ms(&solver, k, &x, false, 3);
                let (y_adj, _) = fmm_matvec_ms(&solver, k, &x, true, 1);
                println!(
                    "theta,{theta},{leaf},{f:.0},{ka:.3},{:.3},{:.3},{dense_ms:.1},{fmm_ms:.1}",
                    rel_db(&y_fmm, &y_ex),
                    rel_db(&y_adj, &y_ex_adj)
                );
            }
        }
    }
    Ok(())
}
