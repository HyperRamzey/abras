//! `graded_mesh` — region-graded acoustic remesh of a head PLY.
//!
//! Applies the deterministic region sizing field of
//! [`abras_core::bem::adaptive_acoustic_remesh_with_sizing_and_budget`] to a
//! high-resolution head scan and writes the graded mesh as binary PLY.
//!
//! The field is symmetric in the two ears because one mesh serves both
//! reciprocal ear solves: ears are located by `FmmBemSolver` (the same elements
//! the solver will use), the pinna band within `--pinna-radius-mm` is refined to
//! `--pinna-mm`, the near-side head within `--contra-radius-mm` sits at
//! `--contra-mm`, and the skull/torso beyond sits at `--skull-mm`. Every target
//! is clamped by the remesher into `[min_edge, min(max_edge, h_acoustic)]` and
//! the acoustic bound is a hard cap on every edge.
//!
//! Usage:
//! ```text
//! graded_mesh --mesh IN.ply --out OUT.ply [--max-faces 25000] [--pinna-mm 1.0]
//!             [--contra-mm 4.0] [--skull-mm 10.0] [--pinna-radius-mm 15]
//!             [--contra-radius-mm 45] [--h-acoustic-mm 14] [--min-edge-mm 0.8]
//!             [--rounds 5]
//! ```
//!
//! The defaults are the recipe measured by the
//! `region_sizing_lands_a_graded_head_in_the_15_25k_band` core test: 1 mm pinna,
//! 4 mm near side, 10 mm skull under a 14 mm acoustic cap (a 10 mm field target
//! with a tighter cap gets split by the closing acoustic cleanup, which turns
//! 10 mm edges into ~7 mm).

use abras_core::bem::{
    AdaptiveRemeshParams, FmmBemSolver, TriangleMesh,
    adaptive_acoustic_remesh_with_sizing_and_budget,
};
use abras_core::mesh_io::{PlyFormat, PlyMesh, write_ply_file};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

#[path = "validate_hrtf/mesh.rs"]
mod mesh;

const SPEED_OF_SOUND: f64 = 343.0;

struct Args {
    mesh: PathBuf,
    out: PathBuf,
    max_faces: usize,
    pinna_mm: f64,
    contra_mm: f64,
    skull_mm: f64,
    pinna_radius_mm: f64,
    contra_radius_mm: f64,
    h_acoustic_mm: f64,
    min_edge_mm: f64,
    rounds: usize,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            mesh: PathBuf::new(),
            out: PathBuf::new(),
            max_faces: 25_000,
            pinna_mm: 1.0,
            contra_mm: 4.0,
            skull_mm: 10.0,
            pinna_radius_mm: 15.0,
            contra_radius_mm: 45.0,
            h_acoustic_mm: 14.0,
            min_edge_mm: 0.8,
            rounds: 5,
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--mesh" => a.mesh = PathBuf::from(val()?),
            "--out" => a.out = PathBuf::from(val()?),
            "--max-faces" => a.max_faces = parse_num(&val()?)?,
            "--pinna-mm" => a.pinna_mm = parse_num(&val()?)?,
            "--contra-mm" => a.contra_mm = parse_num(&val()?)?,
            "--skull-mm" => a.skull_mm = parse_num(&val()?)?,
            "--pinna-radius-mm" => a.pinna_radius_mm = parse_num(&val()?)?,
            "--contra-radius-mm" => a.contra_radius_mm = parse_num(&val()?)?,
            "--h-acoustic-mm" => a.h_acoustic_mm = parse_num(&val()?)?,
            "--min-edge-mm" => a.min_edge_mm = parse_num(&val()?)?,
            "--rounds" => a.rounds = parse_num(&val()?)?,
            "-h" | "--help" => {
                return Err(
                    "usage: graded_mesh --mesh IN.ply --out OUT.ply [--max-faces N] \
                     [--pinna-mm F] [--contra-mm F] [--skull-mm F] [--pinna-radius-mm F] \
                     [--contra-radius-mm F] [--h-acoustic-mm F] [--min-edge-mm F] [--rounds N]"
                        .to_string(),
                );
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if !a.mesh.is_file() {
        return Err(format!(
            "--mesh {} does not exist or is not a file",
            a.mesh.display()
        ));
    }
    if a.out.as_os_str().is_empty() {
        return Err("--out is required".to_string());
    }
    Ok(a)
}

fn parse_num<T: std::str::FromStr>(s: &str) -> Result<T, String> {
    s.parse().map_err(|_| format!("cannot parse {s:?}"))
}

fn mesh_area(mesh: &TriangleMesh) -> f64 {
    let mut area = 0.0;
    for &[i, j, k] in &mesh.faces {
        let p0 = mesh.vertices[i];
        let p1 = mesh.vertices[j];
        let p2 = mesh.vertices[k];
        let u = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let v = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let c = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        area += 0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    }
    area
}

fn dist(p: [f64; 3], q: [f64; 3]) -> f64 {
    let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// Unique undirected edge lengths (metres) whose endpoints both satisfy `keep`.
fn edge_lengths_where(mesh: &TriangleMesh, keep: impl Fn([f64; 3]) -> bool) -> Vec<f64> {
    let mut seen: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut out = Vec::new();
    let mut consider = |a: usize, b: usize, out: &mut Vec<f64>| {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        if seen.insert((lo, hi)) && keep(mesh.vertices[lo]) && keep(mesh.vertices[hi]) {
            out.push(dist(mesh.vertices[lo], mesh.vertices[hi]));
        }
    };
    for &[i, j, k] in &mesh.faces {
        consider(i, j, &mut out);
        consider(j, k, &mut out);
        consider(k, i, &mut out);
    }
    out
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

fn main() -> Result<(), String> {
    let a = parse_args()?;

    let mut input = mesh::read_ply(&a.mesh)?;
    let report = mesh::report(&mut input, SPEED_OF_SOUND);
    let st = report.stats;
    println!(
        "# input {}: vertices={} faces={} area={:.4} m2 watertight={} boundary_edges={} \
         mean_edge={:.4} mm max_edge={:.4} mm f_max={:.0} Hz oriented={}",
        a.mesh.display(),
        st.vertices,
        st.faces,
        mesh_area(&input),
        st.is_watertight,
        st.boundary_edges,
        st.mean_edge_m * 1e3,
        st.max_edge_m * 1e3,
        st.max_valid_freq_hz,
        report.oriented
    );
    mesh::require_watertight(&st)?;

    let solver = FmmBemSolver::new(&input).map_err(|e| e.to_string())?;
    let ear_l = solver.elements[solver.left_ear_elem].centroid;
    let ear_r = solver.elements[solver.right_ear_elem].centroid;
    println!(
        "# ears: left elem {} centroid=[{:.4},{:.4},{:.4}], right elem {} centroid=[{:.4},{:.4},{:.4}]",
        solver.left_ear_elem,
        ear_l[0],
        ear_l[1],
        ear_l[2],
        solver.right_ear_elem,
        ear_r[0],
        ear_r[1],
        ear_r[2]
    );

    let pinna_r = a.pinna_radius_mm * 1e-3;
    let contra_r = a.contra_radius_mm * 1e-3;
    let pinna_t = a.pinna_mm * 1e-3;
    let contra_t = a.contra_mm * 1e-3;
    let skull_t = a.skull_mm * 1e-3;
    let ear_dist = |p: [f64; 3]| dist(p, ear_l).min(dist(p, ear_r));
    let region = |p: [f64; 3]| -> Option<f64> {
        let d = ear_dist(p);
        Some(if d < pinna_r {
            pinna_t
        } else if d < contra_r {
            contra_t
        } else {
            skull_t
        })
    };

    let h_acoustic = a.h_acoustic_mm * 1e-3;
    let params = AdaptiveRemeshParams {
        min_edge_m: a.min_edge_mm * 1e-3,
        max_edge_m: h_acoustic.max(skull_t),
        rounds: a.rounds,
        max_faces: a.max_faces,
        ..AdaptiveRemeshParams::default()
    };
    println!(
        "# region: pinna {:.2} mm within {:.1} mm of either ear; contra {:.2} mm within {:.1} mm; \
         skull {:.2} mm; acoustic cap {:.2} mm; min_edge {:.2} mm; max_faces {}; rounds {}",
        a.pinna_mm,
        a.pinna_radius_mm,
        a.contra_mm,
        a.contra_radius_mm,
        a.skull_mm,
        a.h_acoustic_mm,
        a.min_edge_mm,
        a.max_faces,
        a.rounds
    );

    let t0 = Instant::now();
    let (out, budget) =
        adaptive_acoustic_remesh_with_sizing_and_budget(&input, h_acoustic, params, &region);
    let elapsed = t0.elapsed().as_secs_f64();
    let out_stats = out.stats(SPEED_OF_SOUND);
    println!(
        "# remesh: {} -> {} faces in {:.1} s (budget {} faces, target_met={})",
        st.faces, out_stats.faces, elapsed, a.max_faces, budget.target_met
    );
    println!(
        "# graded: vertices={} faces={} area={:.4} m2 watertight={} boundary_edges={} \
         mean_edge={:.4} mm max_edge={:.4} mm f_max={:.0} Hz",
        out_stats.vertices,
        out_stats.faces,
        mesh_area(&out),
        out_stats.is_watertight,
        out_stats.boundary_edges,
        out_stats.mean_edge_m * 1e3,
        out_stats.max_edge_m * 1e3,
        out_stats.max_valid_freq_hz
    );

    let mut pinna = edge_lengths_where(&out, |p| ear_dist(p) < pinna_r);
    let mut near = edge_lengths_where(&out, |p| {
        let d = ear_dist(p);
        d >= pinna_r && d < contra_r
    });
    let mut skull = edge_lengths_where(&out, |p| ear_dist(p) > 0.080);
    println!(
        "# bands: pinna n={} median={:.3} mm, near n={} median={:.3} mm, skull n={} median={:.3} mm",
        pinna.len(),
        median(&mut pinna) * 1e3,
        near.len(),
        median(&mut near) * 1e3,
        skull.len(),
        median(&mut skull) * 1e3
    );

    if !out_stats.is_watertight {
        return Err(format!(
            "graded mesh is not watertight ({} boundary edges); refusing to write it",
            out_stats.boundary_edges
        ));
    }
    let ply = PlyMesh::from_triangle_mesh(&out);
    write_ply_file(&a.out, &ply, PlyFormat::BinaryLittleEndian).map_err(|e| e.to_string())?;
    println!(
        "# wrote {} ({} faces, binary_little_endian)",
        a.out.display(),
        out.faces.len()
    );
    Ok(())
}
