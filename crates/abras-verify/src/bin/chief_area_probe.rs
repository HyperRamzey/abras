//! `chief_area_probe` — is the CHIEF penalty over-weighting tiny triangles?
//!
//! On the 2048-element sphere an element is ~3e-4 m^2, while the 113k HUTUBS
//! BEM mesh contains ear-canal triangles near 1e-7 m^2. This probe measures,
//! without solving, how the assembled CHIEF normal-equation weight
//! `w_j = sum_m |C_mj|^2` (with `C_mj = -A_j dG(x_m, y_j)/dn`) distributes over
//! element area, and compares the per-element penalty `alpha * w_j` with the
//! BEM diagonal `0.5`.
//!
//! Outputs:
//! - area distribution and the ear-region / smallest-percentile shares,
//! - per CHIEF row norm and the share carried by tiny elements,
//! - log-log slope of `w_j` against `A_j` (2 means `w ~ A^2`, i.e. tiny
//!   triangles are *under*-weighted; 0 means area-independent),
//! - the per-element penalty ratio `alpha * w_j / 0.5`.
//!
//! Usage:
//! ```text
//! chief_area_probe --mesh PLY [--freqs 8000,16000] [--ear-radius-mm 10]
//! ```
//!
//! `--mesh` is required and no path is compiled in.

use abras_core::bem::{FmmBemSolver, helmholtz_dgreen_dny};
use std::path::PathBuf;

#[path = "validate_hrtf/mesh.rs"]
mod mesh;

const SPEED_OF_SOUND: f64 = 343.0;

struct Args {
    mesh: PathBuf,
    freqs: Vec<f64>,
    ear_radius_m: f64,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        mesh: PathBuf::new(),
        freqs: vec![8000.0, 16000.0],
        ear_radius_m: 10.0e-3,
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
            "--ear-radius-mm" => {
                a.ear_radius_m = val()?
                    .parse::<f64>()
                    .map_err(|_| "--ear-radius-mm must be a number".to_string())?
                    * 1e-3
            }
            "-h" | "--help" => {
                println!(
                    "usage: chief_area_probe --mesh PLY [--freqs 8000,16000] \
                     [--ear-radius-mm 10]"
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

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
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
        "# mesh {}: vertices={} faces={} watertight={} max_edge={:.4} mm",
        a.mesh.display(),
        report.stats.vertices,
        report.stats.faces,
        report.stats.is_watertight,
        report.stats.max_edge_m * 1e3
    );
    // Element-area statistics on an open surface describe a mesh that BEM
    // cannot use; refuse it like the level-printing harnesses do.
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
    let n = solver.elements.len();
    eprintln!(
        "# solver: {n} elements, {} chief points, eff_radius={:.4} m, ears=({}, {})",
        solver.chief_points.len(),
        solver.eff_radius_m,
        solver.left_ear_elem,
        solver.right_ear_elem
    );

    let mut areas: Vec<f64> = solver.elements.iter().map(|e| e.area).collect();
    areas.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    println!("area_m2,min,p1,p10,median,p90,max");
    println!(
        "area_m2,{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
        areas.first().copied().unwrap_or(0.0),
        percentile(&areas, 0.01),
        percentile(&areas, 0.10),
        percentile(&areas, 0.50),
        percentile(&areas, 0.90),
        areas.last().copied().unwrap_or(0.0)
    );
    let tiny_threshold = 1.0e-6;
    let n_tiny = areas.iter().filter(|&&x| x < tiny_threshold).count();
    let area_tiny: f64 = areas.iter().filter(|&&x| x < tiny_threshold).sum();
    let area_total: f64 = areas.iter().sum();
    println!(
        "tiny_area,threshold_m2,count,fraction_count,area_fraction\n\
         tiny_area,{tiny_threshold:.1e},{n_tiny},{:.6},{:.6}",
        n_tiny as f64 / n.max(1) as f64,
        area_tiny / area_total.max(1e-300)
    );

    // Ear-region masks from the ear element centroids.
    let ear_l = solver.elements[solver.left_ear_elem].centroid;
    let ear_r = solver.elements[solver.right_ear_elem].centroid;
    let mut ear_mask = vec![false; n];
    let mut ear_count = 0usize;
    let mut ear_area = 0.0_f64;
    for (j, e) in solver.elements.iter().enumerate() {
        let near =
            dist(e.centroid, ear_l) <= a.ear_radius_m || dist(e.centroid, ear_r) <= a.ear_radius_m;
        if near {
            ear_mask[j] = true;
            ear_count += 1;
            ear_area += e.area;
        }
    }
    println!(
        "ear_region,radius_m,count,count_fraction,area_fraction,left_elem,right_elem\n\
         ear_region,{:.4},{ear_count},{:.6},{:.6},{},{}",
        a.ear_radius_m,
        ear_count as f64 / n.max(1) as f64,
        ear_area / area_total.max(1e-300),
        solver.left_ear_elem,
        solver.right_ear_elem
    );

    // Smallest-1%-area set.
    let n_small = (n / 100).max(1);
    let small_threshold = areas[n_small.min(n) - 1];

    for &f in &a.freqs {
        let k = 2.0 * std::f64::consts::PI * f / SPEED_OF_SOUND;
        let alpha = solver.chief_alpha(k);
        let rows = solver.chief_points.len();
        let mut w = vec![0.0_f64; n];
        let mut row_norms = vec![0.0_f64; rows];
        let mut row_ear_share = vec![0.0_f64; rows];
        let mut row_tiny_share = vec![0.0_f64; rows];
        for (m, &xm) in solver.chief_points.iter().enumerate() {
            for (j, e) in solver.elements.iter().enumerate() {
                let c = helmholtz_dgreen_dny(k, xm, e.centroid, e.normal).scale(-e.area);
                let c2 = c.norm_sq();
                w[j] += c2;
                row_norms[m] += c2;
                if ear_mask[j] {
                    row_ear_share[m] += c2;
                }
                if e.area < tiny_threshold {
                    row_tiny_share[m] += c2;
                }
            }
        }
        println!("f_hz,row,row_norm,ear_share,tiny_share");
        for m in 0..rows {
            println!(
                "{f},{m},{:.6e},{:.6},{:.6}",
                row_norms[m],
                row_ear_share[m] / row_norms[m].max(1e-300),
                row_tiny_share[m] / row_norms[m].max(1e-300)
            );
        }

        // log-log fit w_j ~ A_j^slope over elements with both positive.
        let (mut sx, mut sy, mut sxx, mut sxy, mut syy, mut cnt) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0usize);
        for (j, e) in solver.elements.iter().enumerate() {
            if w[j] > 0.0 && e.area > 0.0 {
                let x = e.area.ln();
                let y = w[j].ln();
                sx += x;
                sy += y;
                sxx += x * x;
                sxy += x * y;
                syy += y * y;
                cnt += 1;
            }
        }
        let cf = cnt.max(1) as f64;
        let var_x = sxx / cf - (sx / cf) * (sx / cf);
        let var_y = syy / cf - (sy / cf) * (sy / cf);
        let cov = sxy / cf - (sx / cf) * (sy / cf);
        let slope = if var_x > 0.0 { cov / var_x } else { 0.0 };
        let pearson = if var_x > 0.0 && var_y > 0.0 {
            cov / (var_x.sqrt() * var_y.sqrt())
        } else {
            0.0
        };

        // Per-element penalty ratio alpha * w_j / 0.5.
        let mut ratios: Vec<f64> = (0..n).map(|j| alpha * w[j] / 0.5).collect();
        ratios.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let ear_ratio: f64 = (0..n)
            .filter(|&j| ear_mask[j])
            .map(|j| alpha * w[j] / 0.5)
            .sum::<f64>()
            / ear_count.max(1) as f64;
        let small_ratio: f64 = (0..n)
            .filter(|&j| solver.elements[j].area <= small_threshold)
            .map(|j| alpha * w[j] / 0.5)
            .sum::<f64>()
            / n_small.max(1) as f64;
        let all_ratio: f64 = ratios.iter().sum::<f64>() / n.max(1) as f64;
        println!(
            "f_hz,alpha,slope_logw_loga,pearson,penalty_ratio_median,penalty_ratio_p99,\
             penalty_ratio_max,penalty_ratio_mean,ear_mean,smallest_1pct_mean,small_area_m2"
        );
        println!(
            "{f},{alpha:.3},{slope:.4},{pearson:.4},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},\
             {:.6e},{:.6e}",
            percentile(&ratios, 0.50),
            percentile(&ratios, 0.99),
            ratios.last().copied().unwrap_or(0.0),
            all_ratio,
            ear_ratio,
            small_ratio,
            small_threshold
        );
    }
}
