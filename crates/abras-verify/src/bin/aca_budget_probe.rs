//! `aca_budget_probe` — pre-build ACA storage projection on a large mesh.
//!
//! Answers "what would the ACA H-matrix cost here?" without allocating it.
//! Two projections are reported:
//!
//! - The first CSV block is the strict rank-cap envelope
//!   (`AcaHMatrix::estimate_storage`): every first-admissible block charged
//!   its hard rank cap. It is frequency-independent and conservative on the
//!   measured fixtures (1.54x the built storage on the 2048-element sphere).
//! - Each per-frequency row also reports the sampled-rank projection
//!   (`AcaHMatrix::estimate_storage_sampled`) that `select_operator` actually
//!   budgets against: a deterministic spread of blocks is factorised, and
//!   unsampled blocks of the same size class are charged the largest measured
//!   rank plus a margin. On the 32,768-element head at 2 kHz this is 6.77 GiB
//!   against 16.56 GiB at the cap.
//!
//! It then asks `select_operator` at each requested frequency and prints the
//! recorded choice or refusal.
//!
//! Usage:
//! ```text
//! aca_budget_probe --mesh PLY [--freqs 8000,16000] [--budget-gib N]
//! ```
//!
//! `--mesh` is required and no path is compiled in.

use abras_core::bem::{AcaHMatrix, AcaSampleParams, BemOperatorPolicy, FmmBemSolver};
use std::path::PathBuf;
use std::time::Instant;

#[path = "validate_hrtf/mesh.rs"]
mod mesh;

const SPEED_OF_SOUND: f64 = 343.0;
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

struct Args {
    mesh: PathBuf,
    freqs: Vec<f64>,
    budget_gib: Option<f64>,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        mesh: PathBuf::new(),
        freqs: vec![8000.0, 16000.0],
        budget_gib: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--mesh" => a.mesh = PathBuf::from(val()?),
            "--freqs" => {
                a.freqs = val()?
                    .split(',')
                    .map(|s| {
                        s.trim()
                            .parse()
                            .map_err(|_| format!("--freqs: cannot parse {s:?}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            "--budget-gib" => {
                a.budget_gib = Some(
                    val()?
                        .parse()
                        .map_err(|_| "--budget-gib must be a number".to_string())?,
                )
            }
            "-h" | "--help" => {
                println!(
                    "usage: aca_budget_probe --mesh PLY [--freqs 8000,16000] [--budget-gib N]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if a.mesh.as_os_str().is_empty() {
        return Err(
            "--mesh is required: path to the BEM PLY; no default path is compiled in".to_string(),
        );
    }
    Ok(a)
}

fn main() {
    let a = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    let mut m = match mesh::read_ply(&a.mesh) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    let report = mesh::report(&mut m, SPEED_OF_SOUND);
    eprintln!(
        "# mesh {}: vertices={} faces={} watertight={} max_edge={:.4} mm f_max={:.0} Hz",
        a.mesh.display(),
        report.stats.vertices,
        report.stats.faces,
        report.stats.is_watertight,
        report.stats.max_edge_m * 1e3,
        report.stats.max_valid_freq_hz
    );
    // A budget estimate for an open surface is a budget for a model that is not
    // a BEM model; refuse it like the level-printing harnesses do.
    if let Err(e) = mesh::require_watertight(&report.stats) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
    let solver = match FmmBemSolver::new(&m) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    eprintln!(
        "# solver: {} elements, {} chief points, eff_radius={:.4} m",
        solver.elements.len(),
        solver.chief_points.len(),
        solver.eff_radius_m
    );

    let mut policy = BemOperatorPolicy::default();
    if let Some(g) = a.budget_gib {
        policy.max_aca_bytes = (g * GIB) as usize;
    }
    let n = solver.elements.len();
    let t0 = Instant::now();
    let est = AcaHMatrix::estimate_storage(&solver.elements, &policy.aca);
    let estimate_s = t0.elapsed().as_secs_f64();
    let dense_bytes = n.saturating_mul(n.saturating_sub(1)) * 16;
    println!(
        "n,leaves,blocks,near_pairs,compressed_entries,near_entries,bytes,gib,\
         dense_bytes,estimate_s,budget_bytes"
    );
    println!(
        "{n},{},{},{},{},{},{},{:.6},{dense_bytes},{estimate_s:.3},{}",
        est.leaves,
        est.blocks,
        est.near_leaf_pairs,
        est.compressed_entries,
        est.near_entries,
        est.bytes,
        est.bytes as f64 / GIB,
        policy.max_aca_bytes
    );

    println!(
        "f_hz,operator,meets_target,predicted_db,target_db,ka_leaf,sampled_bytes,\
         sampled_blocks,sampled_at_cap,max_sampled_rank,sampled_estimate_s,justification"
    );
    for &f in &a.freqs {
        let k = 2.0 * std::f64::consts::PI * f / SPEED_OF_SOUND;
        let t0 = Instant::now();
        let sampled = AcaHMatrix::estimate_storage_sampled(
            &solver.elements,
            k,
            &policy.aca,
            &AcaSampleParams::default(),
        );
        let sampled_s = t0.elapsed().as_secs_f64();
        let choice = solver.select_operator(k, &policy);
        let why = choice.justification.replace('"', "'");
        println!(
            "{f},{},{},{:.6},{:.3},{:.6},{},{},{},{},{sampled_s:.3},\"{why}\"",
            choice.operator.label(),
            choice.meets_target,
            choice.predicted_operator_error_db,
            choice.target_operator_error_db,
            choice.ka_leaf,
            sampled.bytes,
            sampled.sampled_blocks,
            sampled.blocks_at_rank_cap,
            sampled.max_sampled_rank
        );
    }
}
