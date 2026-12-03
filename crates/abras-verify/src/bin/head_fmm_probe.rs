//! `head_fmm_probe` — is the head-mesh high-frequency band-level tilt carried
//! by the FMM operator?
//!
//! The HRTF harness reports a BEM band level that rises ~+18 dB from 125 Hz to
//! 16 kHz on the decimated HUTUBS head mesh, while the dense operator on a
//! sphere matches the analytic Mie level to < 0.5 dB. The dense operator is not
//! affordable at 113k elements, so this probe measures the next best thing: the
//! same head solve at several FMM admissibility `theta` values. `theta -> 0`
//! degenerates to the exact direct sum, so if the tilt is FMM-carried it must
//! shrink as theta shrinks.
//!
//! The statistic is the BEM's own band level relative to its 1 kHz level, per
//! ear and direction-averaged, i.e. exactly the tilt the harness reports
//! (`offset_db + mean_db` differences across bands). No reference data is
//! needed; the 1 kHz baseline is solved once at the default theta because the
//! 1 kHz FMM operator error is ~-40 dB.
//!
//! Output CSV on stdout:
//!
//! ```text
//! theta,f_hz,ear,n,mean_level_db,tilt_db,seconds
//! ```
//!
//! Usage:
//! ```text
//! head_fmm_probe --mesh PLY [--freqs LIST] [--thetas LIST] [--dirs N] [--cuda]
//! ```
//!
//! `--mesh` is required and no path is compiled in.

use abras_core::bem::{FmmBemSolver, FmmOctree};
use abras_core::scattering::sph_to_cart;
use std::path::PathBuf;

#[path = "validate_hrtf/mesh.rs"]
mod mesh;

const SPEED_OF_SOUND: f64 = 343.0;
const SOURCE_RADIUS_M: f64 = 1.47;

struct Args {
    mesh: PathBuf,
    freqs: Vec<f64>,
    thetas: Vec<f64>,
    dirs: usize,
    cuda: bool,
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
    let mut a = Args {
        mesh: PathBuf::new(),
        freqs: vec![1000.0, 16000.0],
        thetas: vec![0.2, 0.35, 0.7],
        dirs: 16,
        cuda: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--mesh" => a.mesh = PathBuf::from(val()?),
            "--freqs" => a.freqs = parse_list(&val()?, "--freqs")?,
            "--thetas" => a.thetas = parse_list(&val()?, "--thetas")?,
            "--dirs" => {
                a.dirs = val()?.parse().map_err(|_| "--dirs must be an integer")?;
                if a.dirs == 0 {
                    // An empty grid would average zero directions and report a
                    // 0 dB level (the max(1) divisor), not a measurement.
                    return Err("--dirs must be positive".into());
                }
            }
            "--cuda" => a.cuda = true,
            "-h" | "--help" => {
                println!(
                    "usage: head_fmm_probe --mesh PLY [--freqs LIST] [--thetas LIST] \
                     [--dirs N] [--cuda]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if a.mesh.as_os_str().is_empty() {
        return Err(
            "--mesh is required: path to the BEM PLY; no default path is compiled in\n\
                    usage: head_fmm_probe --mesh PLY [--freqs LIST] [--thetas LIST] \
                    [--dirs N] [--cuda]"
                .to_string(),
        );
    }
    Ok(a)
}

/// Direction-averaged magnitude level of one ear's HRTF, in dB.
fn mean_level(
    solver: &FmmBemSolver,
    f: f64,
    dirs: &[[f64; 3]],
    ear: usize,
    cuda: bool,
) -> (f64, f64) {
    let t0 = std::time::Instant::now();
    let h = solver.solve_reciprocal_hrtfs_with_cuda(f, SPEED_OF_SOUND, dirs, ear, true, cuda);
    let secs = t0.elapsed().as_secs_f64();
    let n = h.len().max(1) as f64;
    let mean = h
        .iter()
        .map(|v| 20.0 * v.norm().max(1e-300).log10())
        .sum::<f64>()
        / n;
    (mean, secs)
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
        "# mesh {}: vertices={} faces={} watertight={} max_edge={:.4} mm f_max={:.0} Hz oriented={}",
        a.mesh.display(),
        report.stats.vertices,
        report.stats.faces,
        report.stats.is_watertight,
        report.stats.max_edge_m * 1e3,
        report.stats.max_valid_freq_hz,
        report.oriented
    );
    // An open mesh still solves numerically, but the result is not a
    // measurement of any physical head; refuse it like `validate_hrtf` does.
    if let Err(e) = mesh::require_watertight(&report.stats) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
    let solver = match FmmBemSolver::new_with_cuda(&m, a.cuda) {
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
    let dirs: Vec<[f64; 3]> = (0..a.dirs)
        .map(|i| sph_to_cart(i as f64 * 360.0 / a.dirs as f64, 0.0, SOURCE_RADIUS_M))
        .collect();
    let ears = [solver.left_ear_elem, solver.right_ear_elem];
    let mut solver = solver;

    let baseline_hz = *a.freqs.first().unwrap_or(&1000.0);
    let high_hz = *a.freqs.last().unwrap_or(&16000.0);

    println!("# tilt_db = mean level at {high_hz:.0} Hz minus mean level at {baseline_hz:.0} Hz");
    println!("theta,f_hz,ear,n,mean_level_db,tilt_db,seconds");

    solver.octree = FmmOctree::build(&solver.elements, 16, 0.35);
    let mut base = [0.0_f64; 2];
    for (ei, &ear) in ears.iter().enumerate() {
        let (lv, secs) = mean_level(&solver, baseline_hz, &dirs, ear, a.cuda);
        base[ei] = lv;
        println!(
            "0.35,{baseline_hz:.0},{ei},{},{lv:.4},0,{secs:.1}",
            dirs.len()
        );
    }

    for &theta in &a.thetas {
        solver.octree = FmmOctree::build(&solver.elements, 16, theta);
        for (ei, &ear) in ears.iter().enumerate() {
            let (lv, secs) = mean_level(&solver, high_hz, &dirs, ear, a.cuda);
            println!(
                "{theta},{high_hz:.0},{ei},{},{lv:.4},{:.4},{secs:.1}",
                dirs.len(),
                lv - base[ei]
            );
        }
    }
    abras_core::cuda_report::print_summary(a.cuda);
}
