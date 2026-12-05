//! Exact 3D Helmholtz FMM-BEM Solver (`--head-mesh <FILE.obj>`) + Watertight
//! Generalized Winding-Number Conditioning & Isotropic Acoustic Remeshing.
//!
//! Replaces idealized spherical/Snowman head models with exact 3D acoustic wave
//! scattering solved directly on a user's real scanned head & pinnae geometry:
//!
//! 1. **Wavefront `.obj` parser & Procedural Head/Pinna Mesh Generator**
//! 2. **Generalized Winding Numbers** (Jacobson, Kavan & Sorkine-Hornung, ACM SIGGRAPH 2013 —
//!    2024 Test-of-Time Award): exact Van Oosterom–Strackee solid-angle formula turning raw,
//!    open, or noisy photogrammetry scans into provably watertight manifold solids.
//! 3. **Isotropic Acoustic Remeshing**: enforces the strict Helmholtz element-size bound
//!    `h <= lambda_min / 6` (`<= 2.873 mm` at `20 kHz` for `c = 344.8 m/s`).
//! 4. **Octree-accelerated 3D Helmholtz BEM Solver** with two interchangeable
//!    matrix-vector operators: an ACA-compressed H-matrix (Bebendorf, Numer.
//!    Math. 86:565-589, 2000; Helmholtz rank growth in arXiv:2012.14287) for the
//!    production high-frequency path, and a p=1 dipole-only Barnes–Hut octree
//!    far field retained for CUDA kernel parity and explicit forced-operator
//!    diagnostics (the default policy certifies it only inside
//!    `k * a_leaf <= 0.30` and otherwise prefers dense or ACA). Solves the exterior
//!    rigid-boundary Kirchhoff–Helmholtz BIE `(0.5 I - K) p = p_inc` via restarted
//!    GMRES, plus both **physical Neumann reciprocity** and **exact algebraic
//!    adjoint reciprocity** (`A^T q = e_ear`) so all 7.1 virtual speaker directions
//!    are evaluated from ONE solve per frequency. Operator selection is explicit:
//!    [`FmmBemSolver::select_operator`] only uses an accelerated operator whose
//!    measured HRTF error is inside [`BemOperatorPolicy::target_hrtf_error_db`] and
//!    records the choice via [`operator_choice_log`].
//! 5. **Zero-FMA Blackwell (`sm_120`) FMM-BEM CUDA kernel template** audited by
//!    `crate::blackwell::audit_ptx_zero_fma`.

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use crate::atmosphere::AtmosphereCfg;
use crate::error::{Error, Result};
use crate::fft::{Complex, FftPlan};
// One shared causal pre-delay for every excitation path (BEM direct IR, snowman
// direct path, LFE and room reflections), owned by the renderer.
use crate::plus::PRE_DELAY_S;

// ============================================================================
// 1. Vector Helpers & Triangle Surface Mesh (.obj Parser / Writer)
// ============================================================================

#[inline]
pub fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn v3_norm(a: [f64; 3]) -> f64 {
    v3_dot(a, a).sqrt()
}

/// 3D triangle surface mesh (meters, right-handed: `+x` front/nose, `+y` left ear, `+z` up).
#[derive(Debug, Clone)]
pub struct TriangleMesh {
    pub vertices: Vec<[f64; 3]>,
    pub faces: Vec<[usize; 3]>,
}

/// Precomputed constant-element BEM boundary patch.
#[derive(Debug, Clone, Copy)]
pub struct BemElement {
    pub centroid: [f64; 3],
    pub normal: [f64; 3],
    pub area: f64,
    pub max_edge: f64,
}

/// Diagnostic quality summary of an acoustic BEM mesh.
#[derive(Debug, Clone, Copy)]
pub struct BemMeshStats {
    pub vertices: usize,
    pub faces: usize,
    pub max_edge_m: f64,
    pub mean_edge_m: f64,
    pub boundary_edges: usize,
    pub is_watertight: bool,
    pub center_winding: f64,
    pub max_valid_freq_hz: f64,
}

impl TriangleMesh {
    /// Parse a Wavefront `.obj` string into a triangle mesh (supports triangles, quads,
    /// n-gons via fan triangulation, `v/vt/vn` indices, and negative relative indices).
    ///
    /// Automatically rescales meshes authored in millimeters (bounding radius `> 2.0`)
    /// to meters (`* 1e-3`) and recenters to the bounding-box centroid.
    pub fn from_obj_str(src: &str) -> Result<Self> {
        let mut vertices = Vec::new();
        let mut faces = Vec::new();

        for (line_no, raw_line) in src.lines().enumerate() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            match parts.next() {
                Some("v") => {
                    let x: f64 = parts.next().and_then(|s| s.parse().ok()).ok_or_else(|| {
                        Error::msg(format!("OBJ line {}: invalid v.x", line_no + 1))
                    })?;
                    let y: f64 = parts.next().and_then(|s| s.parse().ok()).ok_or_else(|| {
                        Error::msg(format!("OBJ line {}: invalid v.y", line_no + 1))
                    })?;
                    let z: f64 = parts.next().and_then(|s| s.parse().ok()).ok_or_else(|| {
                        Error::msg(format!("OBJ line {}: invalid v.z", line_no + 1))
                    })?;
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        return Err(Error::msg(format!(
                            "OBJ line {}: non-finite vertex coordinate",
                            line_no + 1
                        )));
                    }
                    vertices.push([x, y, z]);
                }
                Some("f") => {
                    let mut poly = Vec::new();
                    for tok in parts {
                        let v_str = tok.split('/').next().unwrap_or("");
                        let idx_raw: isize = v_str.parse().map_err(|_| {
                            Error::msg(format!(
                                "OBJ line {}: invalid face index `{tok}`",
                                line_no + 1
                            ))
                        })?;
                        let idx = if idx_raw > 0 {
                            (idx_raw - 1) as usize
                        } else if idx_raw < 0 {
                            let len = vertices.len() as isize;
                            if len + idx_raw < 0 {
                                return Err(Error::msg(format!(
                                    "OBJ line {}: negative face index out of range",
                                    line_no + 1
                                )));
                            }
                            let base = (len + idx_raw) as usize;
                            // Sabotage (`ABRAS_SABOTAGE_OBJ_RELATIVE_INDEX=1`): shift the
                            // relative reference by one vertex (the classic off-by-one that
                            // maps `-1` to the second-to-last vertex instead of the last), so
                            // the exact-index conformance test turns red. Production builds
                            // compile the switch out.
                            #[cfg(test)]
                            let shift = obj_relative_index_sabotage();
                            #[cfg(not(test))]
                            let shift = false;
                            if shift && base > 0 { base - 1 } else { base }
                        } else {
                            return Err(Error::msg(format!(
                                "OBJ line {}: zero OBJ index invalid",
                                line_no + 1
                            )));
                        };
                        if idx >= vertices.len() {
                            return Err(Error::msg(format!(
                                "OBJ line {}: vertex index {idx} out of bounds ({})",
                                line_no + 1,
                                vertices.len()
                            )));
                        }
                        poly.push(idx);
                    }
                    if poly.len() >= 3 {
                        for k in 1..(poly.len() - 1) {
                            let tri = [poly[0], poly[k], poly[k + 1]];
                            if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                                faces.push(tri);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if vertices.len() < 4 || faces.len() < 4 {
            return Err(Error::msg(
                "OBJ mesh must contain at least 4 vertices and 4 triangles",
            ));
        }

        let mut mesh = Self { vertices, faces };
        mesh.auto_scale_meters();
        Ok(mesh)
    }

    /// Load a Wavefront `.obj` file from disk.
    pub fn from_obj_file(path: &Path) -> Result<Self> {
        let txt = fs::read_to_string(path)
            .map_err(|e| Error::msg(format!("cannot read head mesh `{}`: {e}", path.display())))?;
        Self::from_obj_str(&txt)
    }

    /// Serialize this triangle mesh to a clean Wavefront `.obj` string (in meters).
    pub fn to_obj_string(&self) -> String {
        let mut out = String::with_capacity(self.vertices.len() * 32 + self.faces.len() * 20);
        out.push_str("# abras watertight FMM-BEM acoustic head mesh (meters)\n");
        for v in &self.vertices {
            out.push_str(&format!("v {:.8} {:.8} {:.8}\n", v[0], v[1], v[2]));
        }
        for f in &self.faces {
            out.push_str(&format!("f {} {} {}\n", f[0] + 1, f[1] + 1, f[2] + 1));
        }
        out
    }

    /// Bounding box `(min, max)`.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        for v in &self.vertices {
            for a in 0..3 {
                mn[a] = mn[a].min(v[a]);
                mx[a] = mx[a].max(v[a]);
            }
        }
        (mn, mx)
    }

    /// Automatically convert millimeter-scale scans (`extent > 2.0`) to meters and center at origin.
    pub fn auto_scale_meters(&mut self) {
        let (mn, mx) = self.bounds();
        let diag = v3_norm(v3_sub(mx, mn));
        let scale = if diag > 2.0 { 1e-3 } else { 1.0 };
        let center = v3_scale(v3_add(mn, mx), 0.5);
        for v in &mut self.vertices {
            *v = v3_scale(v3_sub(*v, center), scale);
        }
    }

    /// True when the divergence-theorem signed-volume sum used by
    /// [`Self::orient_outward`] is negative. Only meaningful for a closed surface;
    /// the winding-number repair uses it only as the fallback when the
    /// bounding-box-centre winding is numerically zero.
    fn signed_volume_is_negative(&self) -> bool {
        let mut signed_vol6 = 0.0_f64;
        for &[i, j, k] in &self.faces {
            signed_vol6 += v3_dot(
                self.vertices[i],
                v3_cross(self.vertices[j], self.vertices[k]),
            );
        }
        signed_vol6 < 0.0
    }

    /// Ensure all face windings are outward-facing (positive signed volume) for closed meshes.
    pub fn orient_outward(&mut self) {
        if self.signed_volume_is_negative() {
            for f in &mut self.faces {
                f.swap(1, 2);
            }
        }
    }

    /// Extract constant-element BEM patches (centroids, unit outward normals, areas, max edges).
    pub fn elements(&self) -> Vec<BemElement> {
        let mut elems = Vec::with_capacity(self.faces.len());
        for &[i, j, k] in &self.faces {
            let p0 = self.vertices[i];
            let p1 = self.vertices[j];
            let p2 = self.vertices[k];
            let centroid = v3_scale(v3_add(v3_add(p0, p1), p2), 1.0 / 3.0);
            let e01 = v3_sub(p1, p0);
            let e02 = v3_sub(p2, p0);
            let e12 = v3_sub(p2, p1);
            let cr = v3_cross(e01, e02);
            let norm_cr = v3_norm(cr);
            if norm_cr < 1e-18 {
                continue;
            }
            let area = 0.5 * norm_cr;
            let normal = v3_scale(cr, 1.0 / norm_cr);
            let max_edge = v3_norm(e01).max(v3_norm(e02)).max(v3_norm(e12));
            elems.push(BemElement {
                centroid,
                normal,
                area,
                max_edge,
            });
        }
        elems
    }

    /// Count open boundary edges (edges incident to != 2 faces) and compute mesh quality metrics.
    pub fn stats(&self, c_m_s: f64) -> BemMeshStats {
        let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
        let mut max_edge = 0.0_f64;
        let mut sum_edge = 0.0_f64;
        let mut n_edges = 0usize;
        for &[a, b, c] in &self.faces {
            for &(u, v) in &[(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(key).or_insert(0) += 1;
                let len = v3_norm(v3_sub(self.vertices[u], self.vertices[v]));
                max_edge = max_edge.max(len);
                sum_edge += len;
                n_edges += 1;
            }
        }
        let boundary_edges = edge_counts.values().filter(|&&cnt| cnt != 2).count();
        let (mn, mx) = self.bounds();
        let center = v3_scale(v3_add(mn, mx), 0.5);
        let center_winding = generalized_winding_number(self, center);
        let max_valid_freq_hz = if max_edge > 1e-9 {
            c_m_s / (6.0 * max_edge)
        } else {
            0.0
        };
        BemMeshStats {
            vertices: self.vertices.len(),
            faces: self.faces.len(),
            max_edge_m: max_edge,
            mean_edge_m: if n_edges > 0 {
                sum_edge / (n_edges as f64)
            } else {
                0.0
            },
            boundary_edges,
            // Watertight means a closed 2-manifold: every edge is shared by exactly two
            // faces. `center_winding` is a separate solidity/orientation diagnostic and is
            // legitimately 0 whenever the bounding-box centre lies outside the surface
            // (torus, multi-shell or off-centre reconstruction), so it cannot be part of
            // this predicate.
            is_watertight: boundary_edges == 0,
            center_winding,
            max_valid_freq_hz,
        }
    }

    /// Generate a unit-subdivided rigid sphere mesh of radius `radius_m` (`8 * 4^subdivisions` faces).
    pub fn sphere(radius_m: f64, subdivisions: usize) -> Self {
        let mut vertices = vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let mut faces = vec![
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ];

        for _ in 0..subdivisions {
            let mut mid_cache: HashMap<(usize, usize), usize> = HashMap::new();
            let mut next_faces = Vec::with_capacity(faces.len() * 4);
            for &[a, b, c] in &faces {
                let ab = midpoint_on_unit_sphere(&mut vertices, &mut mid_cache, a, b);
                let bc = midpoint_on_unit_sphere(&mut vertices, &mut mid_cache, b, c);
                let ca = midpoint_on_unit_sphere(&mut vertices, &mut mid_cache, c, a);
                next_faces.push([a, ab, ca]);
                next_faces.push([b, bc, ab]);
                next_faces.push([c, ca, bc]);
                next_faces.push([ab, bc, ca]);
            }
            faces = next_faces;
        }

        for v in &mut vertices {
            *v = v3_scale(*v, radius_m);
        }
        let mut mesh = Self { vertices, faces };
        mesh.orient_outward();
        mesh
    }

    /// Generate a realistic procedural human head + sculpted left/right pinna concha cavities
    /// (meters, `head_radius_m` nominal ~0.0875 m) for testing, CI, and fallback validation.
    pub fn procedural_head_with_pinnae(head_radius_m: f64, subdivisions: usize) -> Self {
        let mut mesh = Self::sphere(1.0, subdivisions);
        for v in &mut mesh.vertices {
            let [ux, uy, uz] = *v;
            // Ellipsoidal human cranium: slightly elongated front-to-back & vertically
            let mut rx = ux * head_radius_m * 1.12;
            let mut ry = uy * head_radius_m * 0.94;
            let mut rz = uz * head_radius_m * 1.18;

            // Nose ridge along +x, slightly below horizontal midline
            let nose_w = (ux.max(0.0)).powi(6) * (-((uz + 0.08) * 3.5).powi(2)).exp();
            rx += 0.018 * nose_w;

            // Sculpted bilateral pinna helix rim + recessed concha cavity around (0, ±1, 0)
            let ear_align = uy.abs();
            if ear_align > 0.72 {
                let d_x = ux + 0.06; // pinna slightly posterior to head center
                let d_z = uz + 0.03;
                let r_pinna = (d_x * d_x + d_z * d_z).sqrt();
                // Concha bowl indentation (r ~ 0..0.14) + outer helix rim protrusion (r ~ 0.16..0.28)
                let concha = -0.011 * (-(r_pinna / 0.11).powi(2)).exp();
                let helix = 0.013 * (-((r_pinna - 0.21) / 0.065).powi(2)).exp();
                let tragus = 0.006 * (-(((d_x - 0.09).powi(2) + d_z * d_z) / 0.004)).exp();
                let radial_disp =
                    (concha + helix + tragus) * ((ear_align - 0.72) / 0.28).clamp(0.0, 1.0);
                ry += uy.signum() * radial_disp;
            }
            // Subtle jaw taper below z < -0.4
            if uz < -0.35 {
                let t = ((-0.35 - uz) / 0.65).clamp(0.0, 1.0);
                ry *= 1.0 - 0.16 * t;
                rz -= 0.008 * t;
            }
            *v = [rx, ry, rz];
        }
        mesh.orient_outward();
        mesh
    }
}

fn midpoint_on_unit_sphere(
    vertices: &mut Vec<[f64; 3]>,
    cache: &mut HashMap<(usize, usize), usize>,
    i: usize,
    j: usize,
) -> usize {
    let key = if i < j { (i, j) } else { (j, i) };
    if let Some(&idx) = cache.get(&key) {
        return idx;
    }
    let m = v3_add(vertices[i], vertices[j]);
    let len = v3_norm(m).max(1e-18);
    let idx = vertices.len();
    vertices.push(v3_scale(m, 1.0 / len));
    cache.insert(key, idx);
    idx
}

// ============================================================================
// 2. Stage 4 Watertight Acoustic Conditioning:
//    Generalized Winding Numbers (Jacobson et al., SIGGRAPH 2013)
//    + Isotropic Acoustic Remeshing (h <= lambda_min / 6)
// ============================================================================

/// Exact Van Oosterom–Strackee (1983) signed solid angle subtended by triangle `(a, b, c)`
/// at query point `p`, divided by `4 * PI` (Generalized Winding Number contribution).
#[inline]
pub fn triangle_solid_angle_winding(p: [f64; 3], v0: [f64; 3], v1: [f64; 3], v2: [f64; 3]) -> f64 {
    let a = v3_sub(v0, p);
    let b = v3_sub(v1, p);
    let c = v3_sub(v2, p);
    let la = v3_norm(a);
    let lb = v3_norm(b);
    let lc = v3_norm(c);
    if la < 1e-15 || lb < 1e-15 || lc < 1e-15 {
        return 0.0;
    }
    let num = v3_dot(a, v3_cross(b, c));
    let den = la * lb * lc + v3_dot(a, b) * lc + v3_dot(b, c) * la + v3_dot(c, a) * lb;
    // Sabotage (`ABRAS_SABOTAGE_WINDING_ON_SURFACE_EPS=1`): subtract a relative
    // epsilon from the denominator, flipping the atan2 branch for coplanar
    // (on-surface) triangles; the on-surface sphere fractions turn red.
    #[cfg(test)]
    let den = if winding_on_surface_eps_sabotage() {
        den - 1.0e-9 * la * lb * lc
    } else {
        den
    };
    (2.0 * num.atan2(den)) / (4.0 * PI)
}

/// Exact **Generalized Winding Number** `w(p)` (Jacobson, Kavan & Sorkine-Hornung,
/// ACM SIGGRAPH 2013 — 2024 Test-of-Time Award).
///
/// Equals `1.0` strictly inside a closed outward-oriented mesh, `0.0` strictly outside,
/// and degrades smoothly across open holes or self-intersections so the `w(p) = 0.5`
/// level set is ALWAYS a 100% watertight manifold solid!
pub fn generalized_winding_number(mesh: &TriangleMesh, p: [f64; 3]) -> f64 {
    let mut sum = 0.0_f64;
    for &[i, j, k] in &mesh.faces {
        sum +=
            triangle_solid_angle_winding(p, mesh.vertices[i], mesh.vertices[j], mesh.vertices[k]);
    }
    #[cfg(test)]
    let sign_flip = winding_sign_flip_sabotage();
    #[cfg(not(test))]
    let sign_flip = false;
    if sign_flip {
        // Sabotage (`ABRAS_SABOTAGE_WINDING_SIGN_FLIP=1`): the pre-fix sign error
        // makes the inside winding -1 and the open-hole repair gate turn red.
        return -sum;
    }
    sum
}

/// Target voxel edge for [`watertight_winding_repair_for_voxel`] on scanned heads.
///
/// Mesh2HRTF recommends sub-millimetre ear detail and ~2 mm head detail; a 2 mm
/// voxel keeps concha-scale (>= 1 cm) cavities open through the winding-number
/// iso-surface, whereas the former fixed 16^3 grid (~21 mm voxels on a 22 cm head)
/// erased the pinna before the BEM solve.
pub const REPAIR_TARGET_VOXEL_M: f64 = 0.002;
/// Hard cap on the winding-number grid (`96^3 = 884,736` samples) so repair stays
/// bounded for head-scale scans.
pub const REPAIR_MAX_GRID: usize = 96;
/// Winding magnitude at the bounding-box centre below which the winding-number repair
/// treats the centre as numerically outside the surface and falls back to the
/// closed-surface signed-volume criterion.
const REPAIR_ORIENT_WINDING_EPS: f64 = 1e-9;

/// Convert any noisy, open, or non-manifold raw photogrammetry mesh into a **100% provably
/// watertight manifold solid** by evaluating the Generalized Winding Number field `w(p)` on
/// a 3D regular grid (`grid_res^3`) and extracting the `w(p) = 0.5` iso-surface via exact
/// Marching Tetrahedra (guaranteed zero ambiguous faces, zero cracks, zero holes!). A
/// globally inward-wound input is re-oriented outward first, so the output always winds
/// outward and the iso-surface is never empty.
pub fn watertight_winding_repair(raw: &TriangleMesh, grid_res: usize) -> TriangleMesh {
    // The winding field is signed: a globally inward-wound input has `w = -1` in its
    // interior, so its `w = 0.5` iso-surface is empty. The repaired solid is always the
    // exterior problem's solid, so re-orient a negative-winding input outward before
    // sampling; the caller's mesh is not mutated.
    //
    // The criterion is the winding number at the bounding-box centre, not the
    // divergence-theorem signed volume: the volume is only meaningful for a closed
    // surface, while an open scan patch offset from the origin can have a negative
    // signed volume (the origin lies on its inner side) even though its winding is
    // correct. Only when the centre winding is numerically zero (a closed non-convex
    // shell such as a torus, whose bbox centre lies outside the surface) is the
    // signed-volume fallback used.
    #[cfg(test)]
    let reorient_sabotage = bem_inward_mesh_sabotage();
    #[cfg(not(test))]
    let reorient_sabotage = false;
    #[cfg(test)]
    let signed_volume_orient = repair_signed_volume_orient_sabotage();
    #[cfg(not(test))]
    let signed_volume_orient = false;
    let oriented_mesh;
    let raw: &TriangleMesh = if reorient_sabotage {
        raw
    } else if signed_volume_orient {
        // Sabotage (`ABRAS_SABOTAGE_REPAIR_SIGNED_VOLUME_ORIENT=1`): the pre-fix
        // signed-volume criterion inverts a correctly wound open patch that is offset
        // from the origin, so `winding_repair_keeps_a_correctly_wound_offset_patch`
        // turns red.
        oriented_mesh = {
            let mut oriented = raw.clone();
            oriented.orient_outward();
            oriented
        };
        &oriented_mesh
    } else {
        let (mn_raw, mx_raw) = raw.bounds();
        let center = v3_scale(v3_add(mn_raw, mx_raw), 0.5);
        let w_center = generalized_winding_number(raw, center);
        let flip = if w_center > REPAIR_ORIENT_WINDING_EPS {
            false
        } else if w_center < -REPAIR_ORIENT_WINDING_EPS {
            true
        } else {
            // Sabotage (`ABRAS_SABOTAGE_REPAIR_NO_SIGNED_VOLUME_FALLBACK=1`): never
            // consult the closed-surface signed volume, so an inward multi-shell whose
            // bbox centre lies in the gap is left inward and repairs to nothing.
            #[cfg(test)]
            let fallback = if repair_no_signed_volume_fallback_sabotage() {
                false
            } else {
                raw.signed_volume_is_negative()
            };
            #[cfg(not(test))]
            let fallback = raw.signed_volume_is_negative();
            fallback
        };
        if flip {
            oriented_mesh = {
                let mut oriented = raw.clone();
                for f in &mut oriented.faces {
                    f.swap(1, 2);
                }
                oriented
            };
            &oriented_mesh
        } else {
            raw
        }
    };

    let n = grid_res.clamp(8, REPAIR_MAX_GRID);
    let (mn_raw, mx_raw) = raw.bounds();
    let span = v3_sub(mx_raw, mn_raw);
    let pad = v3_scale(span, 0.22);
    let mn = v3_sub(mn_raw, pad);
    let mx = v3_add(mx_raw, pad);
    let step = [
        (mx[0] - mn[0]) / ((n - 1) as f64),
        (mx[1] - mn[1]) / ((n - 1) as f64),
        (mx[2] - mn[2]) / ((n - 1) as f64),
    ];

    // Sample Generalized Winding Number on the grid (strictly 0 on the outer boundary
    // guarantees a closed mesh). Every grid point is independent, so the field is
    // assembled in parallel; `par_map_indexed` preserves index order, hence results.
    let field = crate::util::par_map_indexed(n * n * n, |idx| {
        let ix = idx / (n * n);
        let iy = (idx / n) % n;
        let iz = idx % n;
        if ix == 0 || iy == 0 || iz == 0 || ix == n - 1 || iy == n - 1 || iz == n - 1 {
            return 0.0;
        }
        let p = [
            mn[0] + (ix as f64) * step[0],
            mn[1] + (iy as f64) * step[1],
            mn[2] + (iz as f64) * step[2],
        ];
        generalized_winding_number(raw, p)
    });

    // Sabotage (`ABRAS_SABOTAGE_REPAIR_PAD_ORIGIN=1`): extract from the unpadded
    // origin while the samples use the padded one, shifting the whole solid by the
    // 22% pad; the output no longer tracks the input surface.
    #[cfg(test)]
    let extract_origin = if repair_pad_origin_sabotage() {
        mn_raw
    } else {
        mn
    };
    #[cfg(not(test))]
    let extract_origin = mn;
    extract_isosurface_marching_tetrahedra(&field, n, extract_origin, step, 0.5)
}

/// Repair `raw` on a grid whose voxel edge is derived from the mesh extent so the
/// target is [`REPAIR_TARGET_VOXEL_M`] on the longest axis (ceil-rounded so the voxel
/// never exceeds the target), capped at [`REPAIR_MAX_GRID`]. Returns the repaired mesh
/// and the grid resolution used. An input with no vertices or no triangles has no
/// surface to repair and is returned as an empty mesh at the floor resolution `8`,
/// instead of deriving a grid from degenerate bounds.
pub fn watertight_winding_repair_for_voxel(raw: &TriangleMesh) -> (TriangleMesh, usize) {
    // A vertex-less input has `bounds() = ±inf`, which would propagate NaN through the
    // grid steps, and a faces-only mesh would index an empty vertex list while the
    // winding field is sampled. Neither shape has a surface to repair.
    #[cfg(test)]
    let no_guard = repair_empty_no_guard_sabotage();
    #[cfg(not(test))]
    let no_guard = false;
    if !no_guard && (raw.vertices.is_empty() || raw.faces.is_empty()) {
        return (
            TriangleMesh {
                vertices: Vec::new(),
                faces: Vec::new(),
            },
            8,
        );
    }
    let (mn, mx) = raw.bounds();
    let span = v3_sub(mx, mn);
    let longest = span[0].max(span[1]).max(span[2]).max(1e-6);
    // The repair pads every axis by 22% on both sides (1.44x total span).
    let padded = longest * 1.44;
    let ratio = padded / REPAIR_TARGET_VOXEL_M;
    #[cfg(test)]
    let floor_grid = repair_floor_grid_sabotage();
    #[cfg(not(test))]
    let floor_grid = false;
    // Sabotage (`ABRAS_SABOTAGE_REPAIR_FLOOR_GRID=1`): the pre-fix floor rounding puts
    // the voxel above the target whenever the padded extent is not an integer number of
    // target voxels, so `repair_grid_resolution_is_extent_derived_and_capped` turns red.
    let rounded = if floor_grid {
        ratio.floor()
    } else {
        ratio.ceil()
    };
    let derived = (rounded as usize + 1).clamp(8, REPAIR_MAX_GRID);
    #[cfg(test)]
    let fixed_16 = repair_fixed_grid_sabotage();
    #[cfg(not(test))]
    let fixed_16 = false;
    // Sabotage (`ABRAS_SABOTAGE_REPAIR_FIXED_16=1`): the historical fixed 16^3 grid
    // (~21 mm voxels on a 22 cm head) erases the pinna, so the ear-canal
    // preservation gate turns red.
    let n = if fixed_16 { 16 } else { derived };
    (watertight_winding_repair(raw, n), n)
}

/// Exact crack-free Marching Tetrahedra iso-surface extraction (`val >= iso` is inside)
/// from a scalar 3D grid `field` (`n × n × n`) — shared by Generalized Winding Number repair
/// and Stage 3 2DGS/PGSR TSDF fusion!
pub fn extract_isosurface_marching_tetrahedra(
    field: &[f64],
    n: usize,
    origin: [f64; 3],
    step: [f64; 3],
    iso: f64,
) -> TriangleMesh {
    let idx3 = |ix: usize, iy: usize, iz: usize| (ix * n + iy) * n + iz;
    let pos3 = |ix: usize, iy: usize, iz: usize| {
        [
            origin[0] + (ix as f64) * step[0],
            origin[1] + (iy as f64) * step[1],
            origin[2] + (iz as f64) * step[2],
        ]
    };

    // Kuhn 6-tetrahedra cube decomposition (guaranteed consistent across shared cube faces -> watertight!).
    const CUBE_CORNERS: [[usize; 3]; 8] = [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ];
    const TETS: [[usize; 4]; 6] = [
        [0, 5, 1, 6],
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
    ];

    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut faces: Vec<[usize; 3]> = Vec::new();
    let mut edge_vert: HashMap<(usize, usize), usize> = HashMap::new();

    #[allow(clippy::too_many_arguments)]
    fn interp_vertex(
        edge_vert: &mut HashMap<(usize, usize), usize>,
        vertices: &mut Vec<[f64; 3]>,
        iso: f64,
        id_a: usize,
        p_a: [f64; 3],
        v_a: f64,
        id_b: usize,
        p_b: [f64; 3],
        v_b: f64,
    ) -> usize {
        let key = if id_a < id_b {
            (id_a, id_b)
        } else {
            (id_b, id_a)
        };
        if let Some(&vid) = edge_vert.get(&key) {
            return vid;
        }
        let denom = v_b - v_a;
        let t = if denom.abs() > 1e-15 {
            ((iso - v_a) / denom).clamp(1e-6, 1.0 - 1e-6)
        } else {
            0.5
        };
        let p = [
            p_a[0] + t * (p_b[0] - p_a[0]),
            p_a[1] + t * (p_b[1] - p_a[1]),
            p_a[2] + t * (p_b[2] - p_a[2]),
        ];
        let vid = vertices.len();
        vertices.push(p);
        edge_vert.insert(key, vid);
        vid
    }

    for ix in 0..(n - 1) {
        for iy in 0..(n - 1) {
            for iz in 0..(n - 1) {
                let mut gids = [0usize; 8];
                let mut pts = [[0.0_f64; 3]; 8];
                let mut vals = [0.0_f64; 8];
                for c in 0..8 {
                    let cx = ix + CUBE_CORNERS[c][0];
                    let cy = iy + CUBE_CORNERS[c][1];
                    let cz = iz + CUBE_CORNERS[c][2];
                    let id = idx3(cx, cy, cz);
                    gids[c] = id;
                    pts[c] = pos3(cx, cy, cz);
                    vals[c] = field[id];
                }

                for tet in &TETS {
                    let mut inside = [0usize; 4];
                    let mut outside = [0usize; 4];
                    let mut n_in = 0usize;
                    let mut n_out = 0usize;
                    for &c in tet {
                        if vals[c] >= iso {
                            inside[n_in] = c;
                            n_in += 1;
                        } else {
                            outside[n_out] = c;
                            n_out += 1;
                        }
                    }

                    // Helper to emit a triangle oriented so its normal points from inside -> outside.
                    let emit_oriented =
                        |faces: &mut Vec<[usize; 3]>,
                         verts: &[[f64; 3]],
                         i0: usize,
                         i1: usize,
                         i2: usize,
                         ref_out: [f64; 3]| {
                            if i0 == i1 || i1 == i2 || i2 == i0 {
                                return;
                            }
                            let a = verts[i0];
                            let b = verts[i1];
                            let c = verts[i2];
                            let nrm = v3_cross(v3_sub(b, a), v3_sub(c, a));
                            let cen = v3_scale(v3_add(v3_add(a, b), c), 1.0 / 3.0);
                            if v3_dot(nrm, v3_sub(ref_out, cen)) >= 0.0 {
                                faces.push([i0, i1, i2]);
                            } else {
                                faces.push([i0, i2, i1]);
                            }
                        };

                    match n_in {
                        1 => {
                            let a = inside[0];
                            let b0 = outside[0];
                            let b1 = outside[1];
                            let b2 = outside[2];
                            let v0 = interp_vertex(
                                &mut edge_vert,
                                &mut vertices,
                                iso,
                                gids[a],
                                pts[a],
                                vals[a],
                                gids[b0],
                                pts[b0],
                                vals[b0],
                            );
                            let v1 = interp_vertex(
                                &mut edge_vert,
                                &mut vertices,
                                iso,
                                gids[a],
                                pts[a],
                                vals[a],
                                gids[b1],
                                pts[b1],
                                vals[b1],
                            );
                            let v2 = interp_vertex(
                                &mut edge_vert,
                                &mut vertices,
                                iso,
                                gids[a],
                                pts[a],
                                vals[a],
                                gids[b2],
                                pts[b2],
                                vals[b2],
                            );
                            emit_oriented(&mut faces, &vertices, v0, v1, v2, pts[b0]);
                        }
                        3 => {
                            let b = outside[0];
                            let a0 = inside[0];
                            let a1 = inside[1];
                            let a2 = inside[2];
                            let v0 = interp_vertex(
                                &mut edge_vert,
                                &mut vertices,
                                iso,
                                gids[a0],
                                pts[a0],
                                vals[a0],
                                gids[b],
                                pts[b],
                                vals[b],
                            );
                            let v1 = interp_vertex(
                                &mut edge_vert,
                                &mut vertices,
                                iso,
                                gids[a1],
                                pts[a1],
                                vals[a1],
                                gids[b],
                                pts[b],
                                vals[b],
                            );
                            let v2 = interp_vertex(
                                &mut edge_vert,
                                &mut vertices,
                                iso,
                                gids[a2],
                                pts[a2],
                                vals[a2],
                                gids[b],
                                pts[b],
                                vals[b],
                            );
                            emit_oriented(&mut faces, &vertices, v0, v1, v2, pts[b]);
                        }
                        2 => {
                            let a0 = inside[0];
                            let a1 = inside[1];
                            let b0 = outside[0];
                            let b1 = outside[1];
                            let v00 = interp_vertex(
                                &mut edge_vert,
                                &mut vertices,
                                iso,
                                gids[a0],
                                pts[a0],
                                vals[a0],
                                gids[b0],
                                pts[b0],
                                vals[b0],
                            );
                            let v01 = interp_vertex(
                                &mut edge_vert,
                                &mut vertices,
                                iso,
                                gids[a0],
                                pts[a0],
                                vals[a0],
                                gids[b1],
                                pts[b1],
                                vals[b1],
                            );
                            let v10 = interp_vertex(
                                &mut edge_vert,
                                &mut vertices,
                                iso,
                                gids[a1],
                                pts[a1],
                                vals[a1],
                                gids[b0],
                                pts[b0],
                                vals[b0],
                            );
                            let v11 = interp_vertex(
                                &mut edge_vert,
                                &mut vertices,
                                iso,
                                gids[a1],
                                pts[a1],
                                vals[a1],
                                gids[b1],
                                pts[b1],
                                vals[b1],
                            );
                            let ref_out = v3_scale(v3_add(pts[b0], pts[b1]), 0.5);
                            emit_oriented(&mut faces, &vertices, v00, v01, v11, ref_out);
                            emit_oriented(&mut faces, &vertices, v00, v11, v10, ref_out);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let mut mesh = TriangleMesh { vertices, faces };
    mesh.orient_outward();
    mesh
}

/// Face budget and outcome of an acoustic remesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemeshBudgetReport {
    /// Face budget the caller requested.
    pub requested_max_faces: usize,
    /// Face count actually produced.
    pub achieved_faces: usize,
    /// Element bound the caller requested, in metres.
    pub requested_max_edge_m: f64,
    /// Element bound actually enforced while driving subdivision, in metres. Equal to
    /// [`Self::requested_max_edge_m`] for every supported request; the isotropic path's
    /// [`ISOTROPIC_MIN_EDGE_M`] floor raises it for sub-floor requests, which are never
    /// reported as met.
    pub applied_max_edge_m: f64,
    /// Whether every triangle met the **requested** element bound without exceeding the face
    /// budget. A request below the isotropic floor is always `false`; the reason is visible
    /// in [`Self::miss_diagnostic`].
    pub target_met: bool,
}

impl RemeshBudgetReport {
    /// Human-readable target-miss diagnostic, or `None` when the target was met. The message
    /// names the requested and applied bounds, so a floor or budget truncation is never
    /// silent when routed to a log.
    pub fn miss_diagnostic(&self, worst_edge_m: f64) -> Option<String> {
        if self.target_met {
            return None;
        }
        Some(format!(
            "acoustic remesh target miss: requested h_max {:.6e} m, applied bound {:.6e} m, \
             worst edge {:.6e} m, faces {} / budget {}",
            self.requested_max_edge_m,
            self.applied_max_edge_m,
            worst_edge_m,
            self.achieved_faces,
            self.requested_max_faces,
        ))
    }
}

/// Default face budget for acoustic remeshing.
///
/// The uniform-subdivision path ([`isotropic_acoustic_remesh`]) retains this as its ceiling,
/// and the region-adaptive path ([`adaptive_acoustic_remesh`]) uses it as the head-mesh
/// target: a head + pinna surface with ~0.8-1.0 mm elements in the pinna/concha and
/// 6-10 mm elements on the skull/torso lands at 25-35k triangles, which is why the budget
/// replaces the old 16 384-face isotropic ceiling.
pub const DEFAULT_MAX_REMESH_FACES: usize = 35_000;

/// Floor of the isotropic element bound, in metres. Subdivision is never driven below this
/// (a degenerate bound would subdivide until the face budget is exhausted), but the floor is
/// not silent: [`isotropic_acoustic_remesh_with_budget`] echoes the requested and applied
/// bounds in [`RemeshBudgetReport`] and never reports a sub-floor request as met. Prefer
/// [`try_adaptive_acoustic_remesh_with_budget`] for sub-0.1 mm bounds: the adaptive path
/// rejects bounds below 1e-6 m with an explicit error instead of a floor.
pub const ISOTROPIC_MIN_EDGE_M: f64 = 1.0e-4;

/// Largest `k * h_max` (radians per global maximum edge) at which the
/// constant-element collocation BEM still represents a **measured head's**
/// acoustic path difference, not merely a converged discrete solution.
///
/// The discretisation error of the sphere path is measured against its own
/// analytic Mie series on the same mesh, so it has no separate geometric
/// validity bound; a measured head does. On HUTUBS pp1 the 13.3 mm mesh
/// (`k*h = 3.9` at 16 kHz) overshot the simulated HRTF by +9..11 dB
/// (+4.5..+11 dB over the 3.3-3.9 range), while the 8.0 mm graded mesh
/// (`k*h = 2.3` at 16 kHz) stayed within +1.0/+2.5 dB — both with GMRES
/// converged to `1e-12`. Above `k*h = 3` the solve answers the wrong
/// (over-smoothed) geometry, so a measured-head path must refuse or remesh.
pub const MEASURED_HEAD_MAX_KH: f64 = 3.0;

/// Typed refusal for a measured-head mesh that cannot carry a requested band.
#[derive(Debug, Clone, PartialEq)]
pub enum BemMeshRefusal {
    /// `k * h_max` exceeds the permitted `max_k_h` at `f_hz`. The message
    /// carries the mesh edge, the actual metric, and the edge the band needs,
    /// so a caller can remesh to exactly that bound or report the refusal.
    MeasuredHeadUnderResolved {
        /// Highest frequency the caller intends to solve on this mesh.
        f_hz: f64,
        /// Global maximum triangle edge of the mesh, in metres.
        max_edge_m: f64,
        /// `2 pi f / c * max_edge_m`, the collocation validity metric.
        k_h: f64,
        /// The permitted metric (normally [`MEASURED_HEAD_MAX_KH`]).
        max_k_h: f64,
        /// Largest edge that would meet `max_k_h` at `f_hz`, in metres.
        required_max_edge_m: f64,
    },
}

impl std::fmt::Display for BemMeshRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MeasuredHeadUnderResolved {
                f_hz,
                max_edge_m,
                k_h,
                max_k_h,
                required_max_edge_m,
            } => write!(
                f,
                "measured-head mesh is under-resolved at {f_hz:.0} Hz: k*h = {k_h:.2} rad \
                 (max edge {:.3} mm) exceeds {max_k_h:.2}; use a mesh with max edge <= \
                 {:.3} mm. Measured HUTUBS pp1 overshoot at k*h 3.3-3.9 was +4.5 to +11 dB \
                 vs the simulated HRTF even with GMRES converged; the 8.0 mm graded mesh \
                 (k*h 2.3 at 16 kHz) stayed within +1.0/+2.5 dB.",
                max_edge_m * 1e3,
                required_max_edge_m * 1e3
            ),
        }
    }
}

impl std::error::Error for BemMeshRefusal {}

/// Largest edge length that keeps `k * h <= max_k_h` at `f_hz`, in metres.
/// Returns `0.0` for a non-finite or non-positive frequency, speed of sound,
/// or bound; callers treat that as an unsatisfiable request.
pub fn max_edge_for_kh(f_hz: f64, c_m_s: f64, max_k_h: f64) -> f64 {
    if !f_hz.is_finite() || f_hz <= 0.0 {
        return 0.0;
    }
    if !c_m_s.is_finite() || c_m_s <= 0.0 {
        return 0.0;
    }
    if !max_k_h.is_finite() || max_k_h <= 0.0 {
        return 0.0;
    }
    max_k_h * c_m_s / (2.0 * PI * f_hz)
}

/// Refuse a measured-head mesh whose global maximum edge violates
/// `k * h <= max_k_h` at `f_hz`.
///
/// This is the gate a measured-head BEM path calls before solving; the
/// analytical-sphere self-test does not call it. A caller that can remesh
/// should feed `BemMeshRefusal::MeasuredHeadUnderResolved::required_max_edge_m` to
/// [`try_adaptive_acoustic_remesh_with_budget`] and re-check the result.
///
/// Sabotage (tests only): `ABRAS_SABOTAGE_BEM_SKIP_MESH_KH=1` disables the
/// refusal so the coarse-mesh gate test turns red; only an explicit `1`/`true`
/// arms the leg.
pub fn check_measured_head_mesh(
    mesh: &TriangleMesh,
    f_hz: f64,
    c_m_s: f64,
    max_k_h: f64,
) -> std::result::Result<(), BemMeshRefusal> {
    check_measured_head_edge(max_edge_length(mesh), f_hz, c_m_s, max_k_h)
}

/// [`check_measured_head_mesh`] on an already-measured maximum edge.
pub fn check_measured_head_edge(
    max_edge_m: f64,
    f_hz: f64,
    c_m_s: f64,
    max_k_h: f64,
) -> std::result::Result<(), BemMeshRefusal> {
    #[cfg(test)]
    let skip = bem_mesh_kh_sabotage();
    #[cfg(not(test))]
    let skip = false;
    let valid_inputs = f_hz.is_finite()
        && f_hz > 0.0
        && c_m_s.is_finite()
        && c_m_s > 0.0
        && max_k_h.is_finite()
        && max_k_h > 0.0
        && max_edge_m.is_finite()
        && max_edge_m >= 0.0;
    let k_h = 2.0 * PI * f_hz / c_m_s.max(1e-9) * max_edge_m;
    if !skip && (!valid_inputs || k_h > max_k_h) {
        return Err(BemMeshRefusal::MeasuredHeadUnderResolved {
            f_hz,
            max_edge_m,
            k_h,
            max_k_h,
            required_max_edge_m: max_edge_for_kh(f_hz, c_m_s, max_k_h),
        });
    }
    Ok(())
}

/// Longest triangle edge in the mesh, in metres.
fn max_edge_length(mesh: &TriangleMesh) -> f64 {
    mesh.faces
        .iter()
        .map(|&[a, b, c]| {
            let l0 = v3_norm(v3_sub(mesh.vertices[a], mesh.vertices[b]));
            let l1 = v3_norm(v3_sub(mesh.vertices[b], mesh.vertices[c]));
            let l2 = v3_norm(v3_sub(mesh.vertices[c], mesh.vertices[a]));
            l0.max(l1).max(l2)
        })
        .fold(0.0_f64, f64::max)
}

/// Isotropic Acoustic BEM Remeshing targeting the Helmholtz element bound `h <= h_max_m`
/// (e.g. `lambda_min / 6 <= 2.873 mm` at `20 kHz`).
///
/// Repeatedly splits all triangles whose longest edge exceeds the applied bound via conforming
/// red-green / midpoint subdivision (maintaining 100% manifold watertightness!) followed
/// by gentle volume-preserving tangential Laplacian smoothing to eliminate sliver triangles.
///
/// A target miss (round or face budget, or a bound below [`ISOTROPIC_MIN_EDGE_M`]) is routed
/// to stderr with the requested and applied bounds. Callers that want the report in hand
/// should use [`isotropic_acoustic_remesh_with_budget`] (or
/// [`try_adaptive_acoustic_remesh_with_budget`] for strict sub-0.1 mm bounds).
pub fn isotropic_acoustic_remesh(
    mesh: &TriangleMesh,
    h_max_m: f64,
    max_rounds: usize,
) -> TriangleMesh {
    let (out, report) =
        isotropic_acoustic_remesh_with_budget(mesh, h_max_m, max_rounds, DEFAULT_MAX_REMESH_FACES);
    if let Some(message) = report.miss_diagnostic(max_edge_length(&out)) {
        eprintln!("isotropic_acoustic_remesh: {message}");
    }
    out
}

/// Budgeted [`isotropic_acoustic_remesh`]: returns the remeshed surface plus a
/// [`RemeshBudgetReport`] stating the requested and applied element bounds, the requested
/// face budget, the achieved face count, and whether the **requested** `h_max_m` target was
/// met.
///
/// Subdivision is conforming and all-or-nothing per round (every face splits, so one round
/// quadruples the face count). A round that would push the mesh past `max_faces` is not
/// attempted, and the resulting target miss is reported instead of truncated silently.
///
/// Bounds below [`ISOTROPIC_MIN_EDGE_M`] are driven at the floor but never reported as met:
/// `requested_max_edge_m` stays the caller's value, `applied_max_edge_m` names the floor, and
/// `target_met` is computed against the request (so a 9e-5 m edge cannot satisfy a 1e-5 m
/// request). A `+inf` request is vacuously satisfied: no finite edge can exceed it, so it
/// never drives subdivision and `applied_max_edge_m` stays infinite. `NaN` and `-inf` are
/// unsatisfiable and are never reported as met; they are driven at the floor like any other
/// sub-floor request, never silently replaced.
///
/// **Sabotage (tests only).** `ABRAS_SABOTAGE_REMESH_SILENT_FLOOR=1` reinstates the pre-fix
/// behavior of judging `target_met` against the applied floor, so a sub-floor request silently
/// reports "met". Production builds compile the switch out; the F-1 invariant test
/// (`isotropic_sub_floor_request_never_reports_target_met`) is the red leg.
/// Test-only sabotage predicate for the F-1 silent-floor invariant: explicit
/// `1` or `true` opt-in, cached once per process.
///
/// `cfg(test)` is safe: the only consumer of the sabotage leg is the
/// `isotropic_sub_floor_request_never_reports_target_met` test, and nothing
/// sets `ABRAS_SABOTAGE_REMESH_SILENT_FLOOR` at runtime (the red leg is run by
/// launching the test binary with the variable already exported), so a
/// `OnceLock` cannot miss a mid-process toggle. Production builds compile the
/// predicate out, leaving the report branch a constant `false`.
#[cfg(test)]
fn remesh_silent_floor_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(
        || match std::env::var("ABRAS_SABOTAGE_REMESH_SILENT_FLOOR") {
            Ok(v) => v == "1" || v == "true",
            Err(_) => false,
        },
    )
}

pub fn isotropic_acoustic_remesh_with_budget(
    mesh: &TriangleMesh,
    h_max_m: f64,
    max_rounds: usize,
    max_faces: usize,
) -> (TriangleMesh, RemeshBudgetReport) {
    let mut cur = mesh.clone();
    // `+inf` is trivially satisfied by every finite mesh, so it must not drive subdivision.
    // NaN and `-inf` cannot be satisfied by any mesh and cannot be fixed by subdividing;
    // they are driven at the floor but never reported as met.
    let infinite_request = h_max_m == f64::INFINITY;
    let applied = if infinite_request {
        f64::INFINITY
    } else if h_max_m.is_finite() {
        h_max_m.max(ISOTROPIC_MIN_EDGE_M)
    } else {
        ISOTROPIC_MIN_EDGE_M
    };
    let h_limit = applied;
    // The single source of truth for the element bound: any face whose longest edge exceeds
    // `h_limit` violates it. Used both to drive subdivision and to report the final outcome,
    // so a mesh that lands exactly on `max_rounds` is judged by its geometry, not by which
    // branch happened to exit the loop.
    let violates_bound = |m: &TriangleMesh| -> bool {
        m.faces.iter().any(|&[a, b, c]| {
            let l0 = v3_norm(v3_sub(m.vertices[a], m.vertices[b]));
            let l1 = v3_norm(v3_sub(m.vertices[b], m.vertices[c]));
            let l2 = v3_norm(v3_sub(m.vertices[c], m.vertices[a]));
            l0.max(l1).max(l2) > h_limit
        })
    };

    #[cfg(test)]
    let skip_subdivision = remesh_skip_subdivision_sabotage();
    #[cfg(not(test))]
    let skip_subdivision = false;
    #[cfg(test)]
    let ignore_budget = remesh_ignore_budget_sabotage();
    #[cfg(not(test))]
    let ignore_budget = false;
    // Sabotage (`ABRAS_SABOTAGE_REMESH_SKIP_SUBDIVISION=1`): no round runs, so the
    // returned mesh still violates the bound and the lambda/6 gate turns red.
    let rounds = if skip_subdivision { 0 } else { max_rounds };
    let mut converged_on_geometry = false;
    for _ in 0..rounds {
        if !violates_bound(&cur) {
            converged_on_geometry = true;
            break;
        }
        // Sabotage (`ABRAS_SABOTAGE_REMESH_IGNORE_BUDGET=1`): the over-budget round
        // runs anyway, so the hard-ceiling gate turns red.
        if !ignore_budget && cur.faces.len().saturating_mul(4) > max_faces {
            // Refuse the round rather than exceed the budget; the report below records the
            // requested budget, the achieved count, and `target_met = false`.
            break;
        }

        // Conforming 1-to-4 midpoint subdivision on every face (preserves exact 2-manifold topology
        // with zero T-junctions!).
        let mut mid_cache: HashMap<(usize, usize), usize> = HashMap::new();
        let mut next_faces = Vec::with_capacity(cur.faces.len() * 4);
        let mut get_mid = |verts: &mut Vec<[f64; 3]>, u: usize, v: usize| -> usize {
            let key = if u < v { (u, v) } else { (v, u) };
            if let Some(&idx) = mid_cache.get(&key) {
                return idx;
            }
            let p = v3_scale(v3_add(verts[u], verts[v]), 0.5);
            let idx = verts.len();
            verts.push(p);
            mid_cache.insert(key, idx);
            idx
        };

        for &[a, b, c] in &cur.faces {
            let ab = get_mid(&mut cur.vertices, a, b);
            let bc = get_mid(&mut cur.vertices, b, c);
            let ca = get_mid(&mut cur.vertices, c, a);
            next_faces.push([a, ab, ca]);
            next_faces.push([b, bc, ab]);
            next_faces.push([c, ca, bc]);
            next_faces.push([ab, bc, ca]);
        }
        cur.faces = next_faces;

        // Tangential Taubin lambda/mu smoothing pass (eliminates sliver triangles without shrinking).
        taubin_smooth(&mut cur, 0.25, -0.26);
    }

    // Sabotage leg for the F-1 invariant (test-only, compiled out of production builds):
    // `ABRAS_SABOTAGE_REMESH_SILENT_FLOOR=1` reinstates the pre-fix target judgement against
    // the applied floor, so a sub-floor request reports "met" and `miss_diagnostic` stays
    // quiet — the exact silent behavior the invariant test must catch.
    // Explicit `1`/`true` opt-in, cached once per process (see
    // `remesh_silent_floor_sabotage`). The only trigger is launching the test
    // binary with the variable set, so a cached decision is equivalent to the
    // old per-call read and `cfg(test)` keeps it out of production builds.
    #[cfg(test)]
    let silent_floor_sabotage = remesh_silent_floor_sabotage();
    #[cfg(not(test))]
    let silent_floor_sabotage = false;
    #[cfg(test)]
    let exit_path_sabotage = remesh_exit_path_judgement_sabotage();
    #[cfg(not(test))]
    let exit_path_sabotage = false;

    cur.orient_outward();
    let achieved_faces = cur.faces.len();
    let report = RemeshBudgetReport {
        requested_max_faces: max_faces,
        achieved_faces,
        requested_max_edge_m: h_max_m,
        applied_max_edge_m: applied,
        // Derived from the final mesh, not from the loop's exit path: a final subdivision that
        // lands exactly on `max_rounds` can still satisfy the bound. A mesh that entered above
        // budget is reported as not met even if it already satisfies the edge bound, so the
        // counts and the flag never disagree. The comparison is against the *requested* bound:
        // a sub-floor or non-finite request is never met, and the applied bound is in the
        // report for callers that need to explain the gap.
        target_met: if silent_floor_sabotage {
            // Pre-fix behavior (sabotage only): the floored bound was the target.
            !violates_bound(&cur) && achieved_faces <= max_faces
        } else if exit_path_sabotage {
            // Sabotage (`ABRAS_SABOTAGE_REMESH_EXIT_PATH=1`): the pre-fix judgement
            // read the loop's exit path instead of the final geometry, so a mesh that
            // lands exactly on `max_rounds` is reported as a miss.
            converged_on_geometry && achieved_faces <= max_faces
        } else {
            (infinite_request || (h_max_m.is_finite() && h_max_m >= ISOTROPIC_MIN_EDGE_M))
                && !violates_bound(&cur)
                && achieved_faces <= max_faces
        },
    };
    (cur, report)
}

fn taubin_smooth(mesh: &mut TriangleMesh, lambda: f64, mu: f64) {
    let nv = mesh.vertices.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for &[a, b, c] in &mesh.faces {
        adj[a].push(b);
        adj[a].push(c);
        adj[b].push(a);
        adj[b].push(c);
        adj[c].push(a);
        adj[c].push(b);
    }
    for step_w in [lambda, mu] {
        let prev = mesh.vertices.clone();
        for (i, nbrs) in adj.iter().enumerate() {
            if nbrs.is_empty() {
                continue;
            }
            let mut avg = [0.0_f64; 3];
            for &j in nbrs {
                avg = v3_add(avg, prev[j]);
            }
            avg = v3_scale(avg, 1.0 / (nbrs.len() as f64));
            let delta = v3_sub(avg, prev[i]);
            mesh.vertices[i] = v3_add(prev[i], v3_scale(delta, step_w));
        }
    }
}

// ----------------------------------------------------------------------------
// 2b. Curvature-adaptive (feature-sensitive) acoustic remeshing
//
// Primary sources:
//   M. Dunyach, L. Barthe, M. Botsch, "Adaptive Remeshing for Real-Time Mesh
//   Deformation", Computer Graphics Forum 32(1), 2013: replaces the constant
//   target edge length of [BK04] by the curvature sizing field
//   L(x) = sqrt(6 eps / kappa(x) - 3 eps^2) (their Eq. 2, scaled by sqrt(3)/2)
//   and the ODT-weighted tangential relaxation of their Eq. 6.
//   M. Botsch, L. Kobbelt, "A Remeshing Approach to Multiresolution Modeling",
//   SGP 2004: split edges longer than 4/3 L, collapse edges shorter than 4/5 L,
//   flip edges to reduce the squared valence deviation from 6 (interior) / 4
//   (boundary), tangential relaxation, ~5 iterations.
//
// The per-edge target is L(e) = min(L(x1), L(x2)) and the sizing field is
// clamped to [Lmin, Lmax] (Dunyach Sec. 3). The acoustic Helmholtz bound
// h <= lambda_min / 6 enters as an additional upper clamp on L.
// ----------------------------------------------------------------------------

/// Curvature-adaptive acoustic remeshing parameters.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveRemeshParams {
    /// Approximation tolerance `eps` in metres: the maximum geometric deviation of the
    /// remesh from the input surface. `L(x) = sqrt(6 eps / kappa - 3 eps^2)`.
    pub tolerance_m: f64,
    /// Lower clamp `Lmin` of the sizing field (finest allowed edge, e.g. pinna/concha).
    pub min_edge_m: f64,
    /// Upper clamp `Lmax` of the sizing field (coarsest allowed edge, e.g. skull/torso),
    /// further capped by the acoustic bound passed to the remesher.
    pub max_edge_m: f64,
    /// Split/collapse/flip/relax iterations (Botsch & Kobbelt use about 5).
    pub rounds: usize,
    /// Hard face ceiling. Exhausting it is reported (never silently clamped).
    pub max_faces: usize,
    /// Dihedral angle (degrees) above which an edge is a feature. Feature edges and their
    /// endpoints are never collapsed, so cavity rims and creases survive coarsening.
    pub feature_angle_deg: f64,
    /// Curvature radius (metres) below which a region is treated as an anatomical feature
    /// (pinna rim, concha bowl, tragus) and refined to `min_edge_m` regardless of the
    /// global geometric tolerance. The global tolerance alone cannot produce both the
    /// 0.8-1.0 mm pinna band and the 6-10 mm cranium band: a 9 mm curvature radius needs
    /// eps ~ 3e-5 for 0.9 mm edges, while an 87 mm cranium needs eps ~ 1.2e-4 for 8 mm.
    /// The feature scale separates the two regimes. Set to 0 to disable.
    pub feature_scale_m: f64,
}

impl Default for AdaptiveRemeshParams {
    fn default() -> Self {
        Self {
            // 0.137 mm tolerance: on a head-scale surface this hits the 8 mm clamp for the
            // cranium (kappa ~ 11 1/m); sub-feature-scale regions are handled separately
            // by `feature_scale_m`.
            tolerance_m: 1.37e-4,
            min_edge_m: 0.8e-3,
            max_edge_m: 8.0e-3,
            rounds: 5,
            max_faces: DEFAULT_MAX_REMESH_FACES,
            feature_angle_deg: 60.0,
            // Pinna/concha curvature radii measure 4-12 mm on the head fixture, the
            // cranium 87 mm and the torso 100+ mm; 15 mm splits the two regimes.
            feature_scale_m: 15.0e-3,
        }
    }
}

impl AdaptiveRemeshParams {
    /// Validate the sizing band. The fields are public (callers use struct-update literals),
    /// so validation runs at every entry point rather than in a constructor: a constructor
    /// cannot gate a struct literal.
    ///
    /// Rejects non-finite or negative tolerance/feature values, a `min_edge_m` below
    /// [`MIN_ACOUSTIC_EDGE_M`], and `min_edge_m > max_edge_m`.
    pub fn validate(&self) -> Result<()> {
        if !self.tolerance_m.is_finite() || self.tolerance_m < 0.0 {
            return Err(Error::msg(format!(
                "adaptive remesh tolerance_m {} is not a finite non-negative length; \
                 refusing to clamp it silently",
                self.tolerance_m
            )));
        }
        if !self.min_edge_m.is_finite() || self.min_edge_m < MIN_ACOUSTIC_EDGE_M {
            return Err(Error::msg(format!(
                "adaptive remesh min_edge_m {:.6e} m is outside the supported range \
                 [{MIN_ACOUSTIC_EDGE_M:.1e} m, max_edge_m]; refusing to clamp the band silently",
                self.min_edge_m
            )));
        }
        if !self.max_edge_m.is_finite() {
            return Err(Error::msg(format!(
                "adaptive remesh max_edge_m {} is not a finite length; refusing to clamp the \
                 band silently",
                self.max_edge_m
            )));
        }
        if self.min_edge_m > self.max_edge_m {
            return Err(Error::msg(format!(
                "adaptive remesh min_edge_m {:.6e} m > max_edge_m {:.6e} m; refusing to clamp \
                 the band silently",
                self.min_edge_m, self.max_edge_m
            )));
        }
        if !self.feature_scale_m.is_finite() || self.feature_scale_m < 0.0 {
            return Err(Error::msg(format!(
                "adaptive remesh feature_scale_m {} is not a finite non-negative length; \
                 refusing to clamp it silently",
                self.feature_scale_m
            )));
        }
        if !self.feature_angle_deg.is_finite() || !(0.0..=180.0).contains(&self.feature_angle_deg) {
            return Err(Error::msg(format!(
                "adaptive remesh feature_angle_deg {} is outside [0, 180]; refusing to clamp \
                 it silently",
                self.feature_angle_deg
            )));
        }
        Ok(())
    }

    /// [`Self::validate`] plus the effective acoustic ceiling: the sizing floor may not exceed
    /// `min(max_edge_m, h_acoustic_m)`. The old code silently lowered the floor to the ceiling;
    /// this reports the contradiction instead.
    fn validate_for_bound(&self, h_acoustic_m: f64) -> Result<()> {
        self.validate()?;
        let ceiling = self.max_edge_m.min(h_acoustic_m);
        if self.min_edge_m > ceiling {
            return Err(Error::msg(format!(
                "adaptive remesh min_edge_m {:.6e} m exceeds the effective acoustic ceiling \
                 {:.6e} m (max_edge_m {:.6e} m capped by h_acoustic_m {:.6e} m); refusing to \
                 clamp the band silently",
                self.min_edge_m, ceiling, self.max_edge_m, h_acoustic_m
            )));
        }
        Ok(())
    }
}

/// Per-vertex maximum absolute curvature `kappa = H + sqrt(H^2 - K)` (Dunyach Eq. 5),
/// with the cotangent Laplacian `H = ||lap x|| / 2` (Eq. 3), the angle-defect Gaussian
/// curvature `K = (2 pi - sum theta) / A` (Eq. 4) and mixed Voronoi areas (Meyer et al.
/// 2003). Boundary vertices use the half angle deficit and are otherwise treated the same.
fn discrete_max_curvature(mesh: &TriangleMesh) -> Vec<f64> {
    let nv = mesh.vertices.len();
    let mut area = vec![0.0_f64; nv];
    let mut angle_sum = vec![0.0_f64; nv];
    let mut lap = vec![[0.0_f64; 3]; nv];
    let mut edge_count: HashMap<(usize, usize), usize> = HashMap::new();

    for &[i, j, k] in &mesh.faces {
        let p0 = mesh.vertices[i];
        let p1 = mesh.vertices[j];
        let p2 = mesh.vertices[k];
        let e01 = v3_sub(p1, p0);
        let e02 = v3_sub(p2, p0);
        let e12 = v3_sub(p2, p1);
        let cross = v3_cross(e01, e02);
        let twice = v3_norm(cross);
        if twice < 1e-30 {
            continue;
        }
        let tri_area = 0.5 * twice;
        let l01 = v3_dot(e01, e01);
        let l02 = v3_dot(e02, e02);
        let l12 = v3_dot(e12, e12);
        let cot0 = v3_dot(e01, e02) / twice;
        let cot1 = v3_dot(v3_scale(e01, -1.0), e12) / twice;
        let cot2 = v3_dot(v3_scale(e02, -1.0), v3_scale(e12, -1.0)) / twice;

        let ang0 = twice.atan2(v3_dot(e01, e02));
        let ang1 = twice.atan2(v3_dot(v3_scale(e01, -1.0), e12));
        let ang2 = PI - ang0 - ang1;
        angle_sum[i] += ang0;
        angle_sum[j] += ang1;
        angle_sum[k] += ang2;

        // Mixed Voronoi area (Meyer, Desbrun, Schröder & Barr 2003).
        if ang0 < 0.5 * PI && ang1 < 0.5 * PI && ang2 < 0.5 * PI {
            area[i] += (l01 * cot2 + l02 * cot1) / 8.0;
            area[j] += (l01 * cot2 + l12 * cot0) / 8.0;
            area[k] += (l02 * cot1 + l12 * cot0) / 8.0;
        } else if ang0 >= 0.5 * PI {
            area[i] += 0.5 * tri_area;
            area[j] += 0.25 * tri_area;
            area[k] += 0.25 * tri_area;
        } else if ang1 >= 0.5 * PI {
            area[i] += 0.25 * tri_area;
            area[j] += 0.5 * tri_area;
            area[k] += 0.25 * tri_area;
        } else {
            area[i] += 0.25 * tri_area;
            area[j] += 0.25 * tri_area;
            area[k] += 0.5 * tri_area;
        }

        // Cotangent Laplacian: edge (i,j) sees angle k, edge (j,k) sees angle i, etc.
        for &(a, b, w) in &[(i, j, cot2), (j, k, cot0), (k, i, cot1)] {
            let d = v3_scale(v3_sub(mesh.vertices[b], mesh.vertices[a]), w);
            lap[a] = v3_add(lap[a], d);
            lap[b] = v3_sub(lap[b], d);
        }
        for &(a, b) in &[(i, j), (j, k), (k, i)] {
            *edge_count.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }

    let mut boundary = vec![false; nv];
    for (&(a, b), &cnt) in &edge_count {
        if cnt != 2 {
            boundary[a] = true;
            boundary[b] = true;
        }
    }

    let mut kappa = vec![0.0_f64; nv];
    for i in 0..nv {
        if area[i] < 1e-20 {
            continue;
        }
        let full = if boundary[i] { PI } else { 2.0 * PI };
        let h = 0.5 * v3_norm(lap[i]) / (2.0 * area[i]);
        let k = (full - angle_sum[i]) / area[i];
        kappa[i] = h + (h * h - k).max(0.0).sqrt();
    }
    kappa
}

/// Dunyach Eq. 2 sizing value: `L = sqrt(6 eps / kappa - 3 eps^2)` clamped to
/// `[l_min, l_max]`. `kappa -> 0` (flat) yields `l_max`.
/// One-ring averaging of a per-vertex scalar. The discrete curvature of a
/// marching-tetrahedra surface carries high-frequency estimation noise (the far field of a
/// 35 mm sphere measures kappa p90 = 75 1/m against an analytic 28.6 1/m); the coherent
/// part survives averaging while single-vertex spikes do not.
fn average_over_one_ring(mesh: &TriangleMesh, values: &[f64], passes: usize) -> Vec<f64> {
    let mut cur = values.to_vec();
    for _ in 0..passes {
        let mut sum = vec![0.0_f64; cur.len()];
        let mut count = vec![0usize; cur.len()];
        for f in &mesh.faces {
            for k in 0..3 {
                let (i, j, l) = (f[k], f[(k + 1) % 3], f[(k + 2) % 3]);
                sum[i] += cur[j] + cur[l];
                count[i] += 2;
            }
        }
        for i in 0..cur.len() {
            if count[i] > 0 {
                cur[i] = 0.5 * cur[i] + 0.5 * sum[i] / count[i] as f64;
            }
        }
    }
    cur
}

fn sizing_from_curvature(kappa: f64, eps: f64, l_min: f64, l_max: f64) -> f64 {
    if kappa <= 1e-12 {
        return l_max;
    }
    let l2 = 6.0 * eps / kappa - 3.0 * eps * eps;
    if l2 <= 0.0 {
        return l_min;
    }
    l2.sqrt().clamp(l_min, l_max)
}

/// Flat closest-point BVH over the input surface, used both to project relaxed vertices
/// back onto the original geometry and to sample the input sizing field.
struct ClosestPointBvh {
    verts: Vec<[f64; 3]>,
    faces: Vec<[usize; 3]>,
    tris: Vec<usize>,
    nodes: Vec<BvhNode>,
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    min: [f64; 3],
    max: [f64; 3],
    start: usize,
    count: usize,
    left: u32,
    right: u32,
}

fn aabb_dist2(p: [f64; 3], mn: [f64; 3], mx: [f64; 3]) -> f64 {
    let mut d2 = 0.0;
    for a in 0..3 {
        let d = (mn[a] - p[a]).max(p[a] - mx[a]).max(0.0);
        d2 += d * d;
    }
    d2
}

/// Ericson, *Real-Time Collision Detection* (2005), Sec. 5.1.5: closest point on a
/// triangle plus its barycentric coordinates.
fn closest_point_on_triangle(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let ab = v3_sub(b, a);
    let ac = v3_sub(c, a);
    let ap = v3_sub(p, a);
    let d1 = v3_dot(ab, ap);
    let d2 = v3_dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = v3_sub(p, b);
    let d3 = v3_dot(ab, bp);
    let d4 = v3_dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (v3_add(a, v3_scale(ab, v)), [1.0 - v, v, 0.0]);
    }
    let cp = v3_sub(p, c);
    let d5 = v3_dot(ab, cp);
    let d6 = v3_dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (v3_add(a, v3_scale(ac, w)), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (v3_add(b, v3_scale(v3_sub(c, b), w)), [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (
        v3_add(a, v3_add(v3_scale(ab, v), v3_scale(ac, w))),
        [1.0 - v - w, v, w],
    )
}

impl ClosestPointBvh {
    fn build(mesh: &TriangleMesh) -> Self {
        let mut tris: Vec<usize> = (0..mesh.faces.len()).collect();
        let mut nodes = Vec::with_capacity(2 * mesh.faces.len().max(1));
        if !tris.is_empty() {
            build_bvh_node(&mut nodes, &mut tris, &mesh.vertices, &mesh.faces, 0);
        } else {
            nodes.push(BvhNode {
                min: [0.0; 3],
                max: [0.0; 3],
                start: 0,
                count: 0,
                left: 0,
                right: 0,
            });
        }
        Self {
            verts: mesh.vertices.clone(),
            faces: mesh.faces.clone(),
            tris,
            nodes,
        }
    }

    /// Closest input triangle to `p`: `(triangle index, closest point, barycentrics)`.
    fn closest(&self, p: [f64; 3], stack: &mut Vec<u32>) -> (usize, [f64; 3], [f64; 3]) {
        let mut best_d2 = f64::INFINITY;
        let mut best = (0usize, p, [1.0, 0.0, 0.0]);
        stack.clear();
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if aabb_dist2(p, node.min, node.max) >= best_d2 {
                continue;
            }
            if node.count > 0 {
                for &t in &self.tris[node.start..node.start + node.count] {
                    let f = self.faces[t];
                    let (q, bary) = closest_point_on_triangle(
                        p,
                        self.verts[f[0]],
                        self.verts[f[1]],
                        self.verts[f[2]],
                    );
                    let d2 = v3_dot(v3_sub(p, q), v3_sub(p, q));
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best = (t, q, bary);
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        best
    }
}

fn build_bvh_node(
    nodes: &mut Vec<BvhNode>,
    tris: &mut [usize],
    verts: &[[f64; 3]],
    faces: &[[usize; 3]],
    base: usize,
) -> u32 {
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for &t in tris.iter() {
        for &vi in &faces[t] {
            for a in 0..3 {
                mn[a] = mn[a].min(verts[vi][a]);
                mx[a] = mx[a].max(verts[vi][a]);
            }
        }
    }
    let idx = nodes.len() as u32;
    nodes.push(BvhNode {
        min: mn,
        max: mx,
        start: base,
        count: tris.len(),
        left: 0,
        right: 0,
    });
    if tris.len() <= 8 {
        return idx;
    }
    let axis = (0..3)
        .max_by(|&a, &b| (mx[a] - mn[a]).partial_cmp(&(mx[b] - mn[b])).unwrap())
        .unwrap_or(0);
    tris.sort_unstable_by(|&a, &b| {
        let ca =
            (verts[faces[a][0]][axis] + verts[faces[a][1]][axis] + verts[faces[a][2]][axis]) / 3.0;
        let cb =
            (verts[faces[b][0]][axis] + verts[faces[b][1]][axis] + verts[faces[b][2]][axis]) / 3.0;
        ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mid = tris.len() / 2;
    let (lo, hi) = tris.split_at_mut(mid);
    let left = build_bvh_node(nodes, lo, verts, faces, base);
    let right = build_bvh_node(nodes, hi, verts, faces, base + mid);
    nodes[idx as usize].left = left;
    nodes[idx as usize].right = right;
    nodes[idx as usize].count = 0;
    idx
}

/// Working state for the adaptive remesh: vertices carry their sizing value and feature
/// flag; faces are flagged dead instead of removed so indices stay stable within a pass.
struct AdaptiveRemeshWorkspace {
    verts: Vec<[f64; 3]>,
    faces: Vec<[usize; 3]>,
    alive_face: Vec<bool>,
    vsize: Vec<f64>,
    feature_vert: Vec<bool>,
    alive_vert: Vec<bool>,
}

impl AdaptiveRemeshWorkspace {
    fn live_face_count(&self) -> usize {
        self.alive_face.iter().filter(|&&a| a).count()
    }
}

/// Per-vertex incident faces and per-edge incident faces (`edge_key` ordered pairs).
type VertexFaces = Vec<Vec<usize>>;
type EdgeFaces = HashMap<(usize, usize), Vec<usize>>;

fn build_adjacency(
    faces: &[[usize; 3]],
    alive_face: &[bool],
    nv: usize,
) -> (VertexFaces, EdgeFaces) {
    let mut vfaces = vec![Vec::new(); nv];
    let mut edges: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (fi, &[a, b, c]) in faces.iter().enumerate() {
        if !alive_face[fi] {
            continue;
        }
        vfaces[a].push(fi);
        vfaces[b].push(fi);
        vfaces[c].push(fi);
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            edges.entry((u.min(v), u.max(v))).or_default().push(fi);
        }
    }
    (vfaces, edges)
}

fn compact_faces(faces: &mut Vec<[usize; 3]>, alive: &mut Vec<bool>) {
    let mut w = 0usize;
    for r in 0..faces.len() {
        if alive[r] {
            faces[w] = faces[r];
            w += 1;
        }
    }
    faces.truncate(w);
    alive.clear();
    alive.resize(w, true);
}

fn face_normal_area(verts: &[[f64; 3]], f: [usize; 3]) -> ([f64; 3], f64) {
    let c = v3_cross(
        v3_sub(verts[f[1]], verts[f[0]]),
        v3_sub(verts[f[2]], verts[f[0]]),
    );
    let n = v3_norm(c);
    if n < 1e-30 {
        ([0.0; 3], 0.0)
    } else {
        (v3_scale(c, 1.0 / n), 0.5 * n)
    }
}

/// Split the face `[a,b,c]` at its directed edge `(u,v)` by inserting midpoint `m`.
/// Returns the two replacement triangles with the original winding preserved.
fn split_face_at_edge(face: [usize; 3], u: usize, v: usize, m: usize) -> Option<[[usize; 3]; 2]> {
    for p in 0..3 {
        let a = face[p];
        let b = face[(p + 1) % 3];
        let w = face[(p + 2) % 3];
        if a == u && b == v {
            return Some([[u, m, w], [m, v, w]]);
        }
        if a == v && b == u {
            return Some([[v, m, w], [m, u, w]]);
        }
    }
    None
}

fn edge_key(u: usize, v: usize) -> (usize, usize) {
    (u.min(v), u.max(v))
}

impl AdaptiveRemeshWorkspace {
    fn split_long_edges(
        &mut self,
        bvh: &ClosestPointBvh,
        field: &[f64],
        max_faces: usize,
        stack: &mut Vec<u32>,
    ) {
        let (_, edges) = build_adjacency(&self.faces, &self.alive_face, self.verts.len());
        let mut candidates: Vec<(f64, usize, usize)> = edges
            .iter()
            .filter(|(_, fs)| fs.iter().any(|&f| self.alive_face[f]))
            .map(|(&(u, v), _)| {
                let len = v3_norm(v3_sub(self.verts[u], self.verts[v]));
                (len, u, v)
            })
            .filter(|&(len, u, v)| len > (4.0 / 3.0) * self.vsize[u].min(self.vsize[v]))
            .collect();
        // The candidate list comes from `HashMap` iteration, whose order differs per
        // process. Length alone is not a total order on this symmetric fixture (thousands
        // of edges share one length), and under a binding face budget the tie order picks
        // which edges get split. Tie-break on the vertex ids so the remesh is reproducible.
        candidates.sort_unstable_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut live = self.live_face_count();
        for (_, u, v) in candidates {
            if !self.alive_vert[u] || !self.alive_vert[v] {
                continue;
            }
            let Some(fs) = edges.get(&edge_key(u, v)).cloned() else {
                continue;
            };
            if fs.is_empty() || !fs.iter().all(|&f| self.alive_face[f]) {
                continue;
            }
            // A conforming split adds exactly one face per incident triangle.
            if live + fs.len() > max_faces {
                // Budget exhausted: stop splitting. The final geometry is judged by
                // `target_met`, so this is reported, never silently clamped.
                return;
            }
            let mid = v3_scale(v3_add(self.verts[u], self.verts[v]), 0.5);
            let (t, mp, bary) = bvh.closest(mid, stack);
            let l_m = interpolate_at(bvh, field, t, bary);
            let m = self.verts.len();
            self.verts.push(mp);
            self.vsize.push(l_m);
            self.feature_vert.push(false);
            self.alive_vert.push(true);
            let mut added = 0usize;
            for f in fs {
                let face = self.faces[f];
                if let Some(two) = split_face_at_edge(face, u, v, m) {
                    self.alive_face[f] = false;
                    for t in two {
                        self.faces.push(t);
                        self.alive_face.push(true);
                    }
                    added += 1;
                }
            }
            live += added;
        }
    }

    fn mark_features(&mut self, angle_deg: f64) -> HashSet<(usize, usize)> {
        let (_, edges) = build_adjacency(&self.faces, &self.alive_face, self.verts.len());
        let cos_lim = angle_deg.to_radians().cos();
        let mut protected = HashSet::new();
        // Feature status is a property of the current mesh, not of its history: a vertex
        // flagged in an earlier pass (possibly by a transient sliver normal) must be able
        // to collapse once the local triangulation is clean again.
        for f in self.feature_vert.iter_mut() {
            *f = false;
        }
        for (&(u, v), fs) in &edges {
            if fs.len() != 2 {
                continue;
            }
            let (n0, a0) = face_normal_area(&self.verts, self.faces[fs[0]]);
            let (n1, a1) = face_normal_area(&self.verts, self.faces[fs[1]]);
            if a0 < 1e-20 || a1 < 1e-20 {
                continue;
            }
            if v3_dot(n0, n1) < cos_lim {
                protected.insert((u, v));
                self.feature_vert[u] = true;
                self.feature_vert[v] = true;
            }
        }
        protected
    }

    fn collapse_short_edges(
        &mut self,
        bvh: &ClosestPointBvh,
        field: &[f64],
        feature_angle_deg: f64,
        stack: &mut Vec<u32>,
    ) {
        let protected = self.mark_features(feature_angle_deg);
        let (mut vfaces, edges) = build_adjacency(&self.faces, &self.alive_face, self.verts.len());
        let mut candidates: Vec<(f64, usize, usize)> = edges
            .iter()
            .filter(|(_, fs)| fs.len() == 2 && fs.iter().all(|&f| self.alive_face[f]))
            .map(|(&(u, v), _)| {
                let len = v3_norm(v3_sub(self.verts[u], self.verts[v]));
                (len, u, v)
            })
            .filter(|&(len, u, v)| len < (4.0 / 5.0) * self.vsize[u].min(self.vsize[v]))
            .collect();
        // Same determinism requirement as the split pass: replace the random `HashMap`
        // tie order with a total order on `(length, u, v)`.
        candidates.sort_unstable_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        for (_, u, v) in candidates {
            if u == v || !self.alive_vert[u] || !self.alive_vert[v] {
                continue;
            }
            if self.feature_vert[u] || self.feature_vert[v] || protected.contains(&edge_key(u, v)) {
                continue;
            }
            let Some(fs) = edges.get(&edge_key(u, v)) else {
                continue;
            };
            if fs.len() != 2 || !fs.iter().all(|&f| self.alive_face[f]) {
                continue;
            }
            // Link condition: the one-rings of u and v may intersect in exactly the two
            // opposite vertices of the collapsed quad, otherwise the collapse is invalid.
            let nu = one_ring(&self.faces, &self.alive_face, &vfaces, u);
            let nv = one_ring(&self.faces, &self.alive_face, &vfaces, v);
            let shared: Vec<usize> = nu.intersection(&nv).copied().collect();
            let opposite: HashSet<usize> = fs
                .iter()
                .flat_map(|&f| self.faces[f].iter().copied())
                .filter(|&x| x != u && x != v)
                .collect();
            if shared.len() != 2 || shared.iter().copied().collect::<HashSet<_>>() != opposite {
                continue;
            }
            let mid = v3_scale(v3_add(self.verts[u], self.verts[v]), 0.5);
            let (t, mp, bary) = bvh.closest(mid, stack);
            let l_new = interpolate_at(bvh, field, t, bary);
            if !self.collapse_valid(u, v, mp, l_new, &vfaces) {
                continue;
            }
            // Apply: merge v into u, place u at the projected midpoint. The one-ring table
            // is updated in place so later collapses in this pass see the merged topology.
            self.verts[u] = mp;
            self.vsize[u] = l_new;
            self.feature_vert[u] = self.feature_vert[u] || self.feature_vert[v];
            self.alive_vert[v] = false;
            for f in std::mem::take(&mut vfaces[v]) {
                if !self.alive_face[f] || fs.contains(&f) {
                    continue;
                }
                let face = &mut self.faces[f];
                for x in face.iter_mut() {
                    if *x == v {
                        *x = u;
                    }
                }
                vfaces[u].push(f);
            }
            for &f in fs {
                self.alive_face[f] = false;
            }
        }
    }

    /// Reject a collapse that would invert a triangle, create a degenerate one, or stretch
    /// an incident edge past the split threshold of the local sizing field.
    fn collapse_valid(
        &self,
        u: usize,
        v: usize,
        p: [f64; 3],
        l_new: f64,
        vfaces: &[Vec<usize>],
    ) -> bool {
        let mut seen = HashSet::new();
        for w in [u, v] {
            for &f in &vfaces[w] {
                if self.alive_face[f] {
                    seen.insert(f);
                }
            }
        }
        for f in seen {
            let face = self.faces[f];
            if face.contains(&u) && face.contains(&v) {
                continue;
            }
            let old_n = face_normal_area(&self.verts, face);
            if old_n.1 < 1e-20 {
                return false;
            }
            let mut moved = face;
            for x in moved.iter_mut() {
                if *x == v {
                    *x = u;
                }
            }
            let new_verts = |i: usize| if i == u { p } else { self.verts[i] };
            let q0 = new_verts(moved[0]);
            let q1 = new_verts(moved[1]);
            let q2 = new_verts(moved[2]);
            let cross = v3_cross(v3_sub(q1, q0), v3_sub(q2, q0));
            let a2 = v3_norm(cross);
            if a2 < 1e-18 {
                return false;
            }
            if v3_dot(v3_scale(cross, 1.0 / a2), old_n.0) <= 0.0 {
                return false;
            }
            for &(a, b) in &[
                (moved[0], moved[1]),
                (moved[1], moved[2]),
                (moved[2], moved[0]),
            ] {
                let pa = new_verts(a);
                let pb = new_verts(b);
                let len = v3_norm(v3_sub(pa, pb));
                let l_a = if a == u { l_new } else { self.vsize[a] };
                let l_b = if b == u { l_new } else { self.vsize[b] };
                if len > (4.0 / 3.0) * l_a.min(l_b).max(1e-9) * 1.001 {
                    return false;
                }
            }
        }
        true
    }

    /// Flip interior edges whose four-vertex valence square sum strictly decreases.
    ///
    /// After flipping `(u,v) -> (w,x)` the two old faces die: `u` and `v` each lose
    /// one incident face and `w`, `x` each gain the two replacements, so the
    /// post-flip deviations are `val(u)-1`, `val(v)-1`, `val(w)+1`, `val(x)+1`.
    /// The new diagonal is only created when it does not already exist, the two
    /// replacement triangles keep the original winding, and (like
    /// [`Self::collapse_short_edges`]) the flip is refused on a sharp/feature edge.
    fn flip_edges(&mut self, feature_angle_deg: f64) {
        let protected = self.mark_features(feature_angle_deg);
        let (mut vfaces, edges) = build_adjacency(&self.faces, &self.alive_face, self.verts.len());
        let mut candidates: Vec<(usize, usize)> = edges
            .iter()
            .filter(|(_, fs)| fs.len() == 2 && fs.iter().all(|&f| self.alive_face[f]))
            .map(|(&(u, v), _)| (u, v))
            .collect();
        candidates.sort_unstable();
        let mut created: HashSet<(usize, usize)> = HashSet::new();
        #[cfg(test)]
        let sabotage_old = flip_sabotage_old_criterion();
        #[cfg(not(test))]
        let sabotage_old = false;
        #[cfg(test)]
        let sabotage_wx_only = flip_wx_only_refresh_sabotage();
        #[cfg(not(test))]
        let sabotage_wx_only = false;

        for (u, v) in candidates {
            let Some(fs) = edges.get(&edge_key(u, v)) else {
                continue;
            };
            if fs.len() != 2 || !fs.iter().all(|&f| self.alive_face[f]) {
                continue;
            }
            // Same feature guard as `collapse_short_edges`: never flip across a sharp
            // crease or off a feature vertex.
            if !sabotage_old
                && (self.feature_vert[u]
                    || self.feature_vert[v]
                    || protected.contains(&edge_key(u, v)))
            {
                continue;
            }
            let f0 = self.faces[fs[0]];
            let f1 = self.faces[fs[1]];
            let w = *f0.iter().find(|&&x| x != u && x != v).unwrap();
            let x = *f1.iter().find(|&&y| y != u && y != v).unwrap();
            if w == x {
                continue;
            }
            if edges.contains_key(&edge_key(w, x)) || created.contains(&edge_key(w, x)) {
                continue;
            }
            let val = |vi: usize| -> f64 {
                (vfaces[vi].iter().filter(|&&f| self.alive_face[f]).count() as f64) - 6.0
            };
            let before = val(u) * val(u) + val(v) * val(v) + val(w) * val(w) + val(x) * val(x);
            // `u` and `v` each lose one face; `w` and `x` each gain two. The old code
            // compared the unchanged endpoint deviations, so it only ever accepted a
            // flip when `w`/`x` were far below valence 6.
            let after = {
                let vu = val(u) - 1.0;
                let vv = val(v) - 1.0;
                let vw = val(w) + 1.0;
                let vx = val(x) + 1.0;
                vu * vu + vv * vv + vw * vw + vx * vx
            };
            let after = if sabotage_old {
                let vu = val(u);
                let vv = val(v);
                vu * vu
                    + vv * vv
                    + (val(w) + 1.0) * (val(w) + 1.0)
                    + (val(x) + 1.0) * (val(x) + 1.0)
            } else {
                after
            };
            if after >= before - 1e-12 {
                continue;
            }
            // Same orientation as the original pair: (u,v,w) and (v,u,x) -> (u,x,w),(v,w,x).
            let (u, v) = if directed_edge(f0, u, v) {
                (u, v)
            } else {
                (v, u)
            };
            let t0 = [u, x, w];
            let t1 = [v, w, x];
            let n_old = face_normal_area(&self.verts, f0);
            let (n0, a0) = face_normal_area(&self.verts, t0);
            let (n1, a1) = face_normal_area(&self.verts, t1);
            if a0 < 1e-18 || a1 < 1e-18 {
                continue;
            }
            if v3_dot(n0, n_old.0) <= 0.0 || v3_dot(n1, n_old.0) <= 0.0 {
                continue;
            }
            self.alive_face[fs[0]] = false;
            self.alive_face[fs[1]] = false;
            let new0 = self.faces.len();
            for t in [t0, t1] {
                self.faces.push(t);
                self.alive_face.push(true);
            }
            // Refresh the local vertex->faces adjacency so later candidates in this
            // pass see the new incidence; dead faces are filtered by `alive_face`.
            // t0 = [u, x, w] and t1 = [v, w, x]: every core vertex gains its own
            // replacement face, not just the two endpoints that gained two.
            // Sabotage (`ABRAS_SABOTAGE_FLIP_WX_ONLY_REFRESH`) restores the pre-fix
            // w/x-only refresh; `u`/`v` then read one face short for every later
            // candidate in the pass.
            vfaces[w].push(new0);
            vfaces[x].push(new0);
            vfaces[w].push(new0 + 1);
            vfaces[x].push(new0 + 1);
            if !sabotage_wx_only {
                vfaces[u].push(new0);
                vfaces[v].push(new0 + 1);
            }
            created.insert(edge_key(w, x));
        }
    }

    fn relax(&mut self, bvh: &ClosestPointBvh, field: &[f64], stack: &mut Vec<u32>) {
        let (vfaces, _) = build_adjacency(&self.faces, &self.alive_face, self.verts.len());
        let mut normals = vec![[0.0_f64; 3]; self.verts.len()];
        let mut weights: Vec<([f64; 3], f64)> = Vec::with_capacity(self.faces.len());
        for (fi, &f) in self.faces.iter().enumerate() {
            if !self.alive_face[fi] {
                weights.push(([0.0; 3], 0.0));
                continue;
            }
            let (n, a) = face_normal_area(&self.verts, f);
            let b = v3_scale(
                v3_add(v3_add(self.verts[f[0]], self.verts[f[1]]), self.verts[f[2]]),
                1.0 / 3.0,
            );
            let l_b = (self.vsize[f[0]] + self.vsize[f[1]] + self.vsize[f[2]]) / 3.0;
            weights.push((b, a * l_b));
            for &vi in &f {
                normals[vi] = v3_add(normals[vi], v3_scale(n, a));
            }
        }

        let mut new_pos = self.verts.clone();
        let mut new_size = self.vsize.clone();
        for (i, fs) in vfaces.iter().enumerate() {
            // Feature vertices (crease/cavity rims) are locked, as in Vorsatz et al.'s
            // feature-sensitive remeshing: moving them tangentially lets the closest-point
            // projection jump across a rim and flare the cavity mouth.
            if fs.is_empty() || !self.alive_vert[i] || self.feature_vert[i] {
                continue;
            }
            let mut num = [0.0_f64; 3];
            let mut den = 0.0_f64;
            for &fi in fs {
                if !self.alive_face[fi] {
                    continue;
                }
                let (b, w) = weights[fi];
                num = v3_add(num, v3_scale(b, w));
                den += w;
            }
            if den <= 1e-30 {
                continue;
            }
            let c = v3_scale(num, 1.0 / den);
            let n = v3_norm(normals[i]);
            let target = if n > 1e-20 {
                let nn = v3_scale(normals[i], 1.0 / n);
                let d = v3_sub(self.verts[i], c);
                v3_add(c, v3_scale(nn, v3_dot(nn, d)))
            } else {
                c
            };
            let (t, proj, bary) = bvh.closest(target, stack);
            new_pos[i] = proj;
            new_size[i] = interpolate_at(bvh, field, t, bary);
        }
        self.verts = new_pos;
        self.vsize = new_size;
    }
}

/// Test-only sabotage for the edge-flip invariant: restores the pre-fix criterion
/// (unchanged endpoint valences, no feature guard). Explicit `1`/`true` opt-in,
/// cached once per process.
#[cfg(test)]
fn flip_sabotage_old_criterion() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(
        || match std::env::var("ABRAS_SABOTAGE_FLIP_OLD_CRITERION") {
            Ok(v) => v == "1" || v == "true",
            Err(_) => false,
        },
    )
}

/// Test-only sabotage for the flip's adjacency refresh: restores the pre-fix
/// behaviour that pushed the two replacement faces only into `vfaces[w]` and
/// `vfaces[x]`, so `vfaces[u]`/`vfaces[v]` stay one face short for the rest of
/// the pass. Explicit `1`/`true` opt-in, cached once per process.
#[cfg(test)]
fn flip_wx_only_refresh_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(
        || match std::env::var("ABRAS_SABOTAGE_FLIP_WX_ONLY_REFRESH") {
            Ok(v) => v == "1" || v == "true",
            Err(_) => false,
        },
    )
}

fn directed_edge(face: [usize; 3], u: usize, v: usize) -> bool {
    for p in 0..3 {
        if face[p] == u && face[(p + 1) % 3] == v {
            return true;
        }
    }
    false
}

fn one_ring(
    faces: &[[usize; 3]],
    alive: &[bool],
    vfaces: &[Vec<usize>],
    v: usize,
) -> HashSet<usize> {
    let mut s = HashSet::new();
    for &f in &vfaces[v] {
        if !alive[f] {
            continue;
        }
        for &x in &faces[f] {
            if x != v {
                s.insert(x);
            }
        }
    }
    s
}

/// Barycentric interpolation of the per-input-vertex sizing field on triangle `tri`.
fn interpolate_at(bvh: &ClosestPointBvh, field: &[f64], tri: usize, bary: [f64; 3]) -> f64 {
    let f = bvh.faces[tri];
    bary[0] * field[f[0]] + bary[1] * field[f[1]] + bary[2] * field[f[2]]
}

/// Curvature-adaptive acoustic remeshing (Dunyach, Barthe & Botsch 2013, extending
/// Botsch & Kobbelt 2004) under the acoustic element bound `h <= h_acoustic_m`
/// (e.g. `lambda_min / 6`).
///
/// The sizing field is `L(x) = sqrt(6 eps / kappa(x) - 3 eps^2)` clamped to
/// `[min_edge_m, min(max_edge_m, h_acoustic_m)]`, with `kappa` the maximum absolute
/// curvature of the input surface. Every round splits edges longer than `4/3 L(e)`,
/// collapses edges shorter than `4/5 L(e)` (with the per-edge target
/// `L(e) = min(L(x1), L(x2))`), flips edges to reduce the squared valence deviation from
/// 6, and applies the ODT-weighted tangential relaxation projected back onto the input
/// surface. Watertightness is preserved by construction: splits are conforming, collapses
/// satisfy the link condition and are rejected if they invert or stretch a triangle, and
/// flips are rejected when the new diagonal already exists.
pub fn adaptive_acoustic_remesh(
    mesh: &TriangleMesh,
    h_acoustic_m: f64,
    params: AdaptiveRemeshParams,
) -> TriangleMesh {
    adaptive_acoustic_remesh_with_budget(mesh, h_acoustic_m, params).0
}

/// Caller-supplied region sizing for the adaptive remesher: given a point on the
/// input surface, return a target edge length in metres, or `None` to defer to the
/// curvature/feature field.
///
/// The returned target is clamped to the same `[l_min, l_max]` band as the
/// curvature field and the acoustic bound still caps every edge, so a region can
/// refine or coarsen within that band but cannot bypass `h_acoustic_m`. The field
/// is evaluated on the input vertices and barycentrically interpolated for split
/// vertices, so the region boundary is resolved to the input triangle size.
pub type RegionSizingFn<'a> = &'a dyn Fn([f64; 3]) -> Option<f64>;

/// [`adaptive_acoustic_remesh`] with an explicit region sizing field that takes
/// precedence over the curvature field wherever it returns `Some`.
pub fn adaptive_acoustic_remesh_with_sizing(
    mesh: &TriangleMesh,
    h_acoustic_m: f64,
    params: AdaptiveRemeshParams,
    region: RegionSizingFn<'_>,
) -> TriangleMesh {
    adaptive_acoustic_remesh_with_region_and_budget(mesh, h_acoustic_m, params, Some(region)).0
}

/// Smallest acoustic edge bound the remesher accepts, in metres. Below this the
/// target sits at the single-precision PLY coordinate floor (~1e-8 m at head
/// scale) and the sizing field's own `1e-6` numerical clamp would silently
/// change it; both entry points reject it explicitly instead.
pub const MIN_ACOUSTIC_EDGE_M: f64 = 1.0e-6;

fn validate_acoustic_bound(h_acoustic_m: f64) -> Result<()> {
    if !h_acoustic_m.is_finite() || h_acoustic_m < MIN_ACOUSTIC_EDGE_M {
        return Err(Error::msg(format!(
            "acoustic edge bound {h_acoustic_m:.9} m is outside the supported range \
             [{MIN_ACOUSTIC_EDGE_M:.1e} m, inf); refusing to clamp the target silently"
        )));
    }
    Ok(())
}

/// [`adaptive_acoustic_remesh`] with the face budget and outcome reported in a
/// [`RemeshBudgetReport`]. The budget is a hard ceiling: splitting stops when the next
/// split would exceed it, and the honest `target_met = false` outcome is reported instead
/// of shipping a mesh that violates the acoustic bound. Use
/// [`try_adaptive_acoustic_remesh_with_budget`] when a miss must abort the caller.
///
/// The bound is used exactly as given, with no silent minimum, and the sizing band is
/// validated instead of silently clamped. Panics if `h_acoustic_m` is non-finite or below
/// [`MIN_ACOUSTIC_EDGE_M`], if the [`AdaptiveRemeshParams`] band is invalid, or if
/// `min_edge_m` exceeds the effective acoustic ceiling; the `try_` entry point returns those
/// conditions as explicit errors instead.
///
/// A mesh with no vertices or no faces is returned unchanged with a vacuously met
/// [`RemeshBudgetReport`] (there are no edges to violate the bound); it is never a panic.
pub fn adaptive_acoustic_remesh_with_budget(
    mesh: &TriangleMesh,
    h_acoustic_m: f64,
    params: AdaptiveRemeshParams,
) -> (TriangleMesh, RemeshBudgetReport) {
    adaptive_acoustic_remesh_with_region_and_budget(mesh, h_acoustic_m, params, None)
}

/// [`adaptive_acoustic_remesh_with_sizing`] with the face budget and outcome
/// reported in a [`RemeshBudgetReport`].
pub fn adaptive_acoustic_remesh_with_sizing_and_budget(
    mesh: &TriangleMesh,
    h_acoustic_m: f64,
    params: AdaptiveRemeshParams,
    region: RegionSizingFn<'_>,
) -> (TriangleMesh, RemeshBudgetReport) {
    adaptive_acoustic_remesh_with_region_and_budget(mesh, h_acoustic_m, params, Some(region))
}

fn adaptive_acoustic_remesh_with_region_and_budget(
    mesh: &TriangleMesh,
    h_acoustic_m: f64,
    params: AdaptiveRemeshParams,
    region: Option<RegionSizingFn<'_>>,
) -> (TriangleMesh, RemeshBudgetReport) {
    if let Err(e) = validate_acoustic_bound(h_acoustic_m) {
        panic!("{e}");
    }
    if let Err(e) = params.validate_for_bound(h_acoustic_m) {
        panic!("{e}");
    }
    // A mesh with no triangles has no edges to drive or violate; the curvature median
    // below would index an empty vector for a vertex-less mesh. Documented contract:
    // return the input unchanged with a vacuously met report.
    if mesh.vertices.is_empty() || mesh.faces.is_empty() {
        return (
            mesh.clone(),
            RemeshBudgetReport {
                requested_max_faces: params.max_faces,
                achieved_faces: mesh.faces.len(),
                requested_max_edge_m: h_acoustic_m,
                applied_max_edge_m: h_acoustic_m,
                target_met: true,
            },
        );
    }
    let h_acoustic = h_acoustic_m;
    let l_max = params.max_edge_m.min(h_acoustic);
    let l_min = params.min_edge_m;
    let eps = params.tolerance_m;
    // Sabotage (`ABRAS_SABOTAGE_ADAPTIVE_IGNORE_BUDGET=1`): lift the face cap handed to
    // the split pass, so the remesher overshoots `params.max_faces` and the hard-budget
    // conformance test (`adaptive_remesh_budget_miss_is_an_explicit_error_never_a_clamp`)
    // turns red. Production builds compile the switch out.
    #[cfg(test)]
    let split_budget = if adaptive_ignore_budget_sabotage() {
        usize::MAX
    } else {
        params.max_faces
    };
    #[cfg(not(test))]
    let split_budget = params.max_faces;

    // Botsch & Kobbelt's remeshing operates on a smooth base surface ("the base surface
    // that is to be remeshed does not contain high frequencies", SGP 2004 Sec. 4). A TSDF
    // marching-tetrahedra mesh is faceted at the voxel scale, and the raw cotangent
    // curvature of that faceting swamps the anatomical curvature (~500 1/m instead of
    // 1/R = 28.6 1/m on a 35 mm sphere). Estimate the field on a lightly Taubin-smoothed
    // copy; the projection target below is still the unmodified input surface.
    //
    // The pre-pass must smooth over a fixed *world* radius: Taubin's diffusion length
    // after n iterations is ~sqrt(n) * edge, so a fixed iteration count smooths an 8 mm-
    // edge head over ~25 mm (erasing the pinna) while barely smoothing a 0.9 mm-edge TSDF
    // mesh. A 4.5 mm radius (capped at 20 iterations) suppresses the sub-voxel jitter of a
    // marching-tetrahedra surface and leaves the 4-25 mm ear sculpt intact.
    let mean_edge = mesh.stats(344.8).mean_edge_m.max(1e-9);
    let smooth_iters = ((4.5e-3 / mean_edge).powi(2)).round().clamp(0.0, 20.0) as usize;
    let mut smoothed = mesh.clone();
    for _ in 0..smooth_iters {
        taubin_smooth(&mut smoothed, 0.5, -0.53);
    }
    let kappa = discrete_max_curvature(&smoothed);
    // The feature test uses coherent curvature, not the raw per-vertex estimate, and it is
    // relative to the mesh's own median: a TSDF surface's curvature noise reaches ~90 1/m
    // on a 35 mm sphere (analytic 28.6), so an absolute threshold would flag the whole far
    // field as "feature" and block every collapse. The pinna/concha of a head sits 5-15x
    // above the cranium's median; a smooth object with no such outliers simply gets no
    // feature refinement.
    let kappa_feature = average_over_one_ring(&smoothed, &kappa, 2);
    let mut kappa_sorted = kappa_feature.clone();
    kappa_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let kappa_median = kappa_sorted[kappa_sorted.len() / 2];
    let feature_kappa = if params.feature_scale_m > 0.0 {
        (1.0 / params.feature_scale_m).max(3.0 * kappa_median)
    } else {
        f64::INFINITY
    };
    let field: Vec<f64> = kappa
        .iter()
        .zip(&kappa_feature)
        .enumerate()
        .map(|(i, (&k, &kf))| {
            // A caller region overrides the curvature/feature field outright; the
            // acoustic bound is already folded into `l_max`, so this can only move the
            // target inside the admissible band.
            if let Some(region) = region
                && let Some(t) = region(mesh.vertices[i])
            {
                return t.clamp(l_min, l_max);
            }
            if kf > feature_kappa {
                l_min
            } else {
                sizing_from_curvature(k, eps, l_min, l_max)
            }
        })
        .collect();

    let bvh = ClosestPointBvh::build(mesh);
    let mut ws = AdaptiveRemeshWorkspace {
        verts: mesh.vertices.clone(),
        faces: mesh.faces.clone(),
        alive_face: vec![true; mesh.faces.len()],
        vsize: field.clone(),
        feature_vert: vec![false; mesh.vertices.len()],
        alive_vert: vec![true; mesh.vertices.len()],
    };
    let mut stack: Vec<u32> = Vec::with_capacity(64);
    for _ in 0..params.rounds {
        ws.split_long_edges(&bvh, &field, split_budget, &mut stack);
        compact_faces(&mut ws.faces, &mut ws.alive_face);
        ws.collapse_short_edges(&bvh, &field, params.feature_angle_deg, &mut stack);
        compact_faces(&mut ws.faces, &mut ws.alive_face);
        ws.flip_edges(params.feature_angle_deg);
        compact_faces(&mut ws.faces, &mut ws.alive_face);
        ws.relax(&bvh, &field, &mut stack);
    }
    // Closing cleanup. The loop ends with a relaxation, so nothing removes the sub-0.8 L
    // slivers that projection can leave behind, and relaxation can lengthen an edge past
    // the acoustic bound. The split threshold is 4/3 L, so cap the field at 3/4 h, then
    // split until the bound holds: splitting one edge also creates the two "height" edges
    // to the opposite vertices, which can themselves still exceed h, so a single pass is
    // not enough.
    ws.collapse_short_edges(&bvh, &field, params.feature_angle_deg, &mut stack);
    compact_faces(&mut ws.faces, &mut ws.alive_face);
    for v in ws.vsize.iter_mut() {
        *v = v.min(0.75 * h_acoustic);
    }
    // How far the worst edge exceeds either the acoustic bound or its local split
    // threshold (4/3 of the smaller endpoint vsize). Both must come down to 1.
    let over_threshold = |ws: &AdaptiveRemeshWorkspace| -> f64 {
        ws.faces
            .iter()
            .flat_map(|f| [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])])
            .map(|(a, b)| {
                let len = v3_norm(v3_sub(ws.verts[a], ws.verts[b]));
                let local = (4.0 / 3.0) * ws.vsize[a].min(ws.vsize[b]).max(1e-9);
                (len / h_acoustic).max(len / local)
            })
            .fold(0.0_f64, f64::max)
    };
    for _ in 0..6 {
        let before = ws.live_face_count();
        ws.split_long_edges(&bvh, &field, split_budget, &mut stack);
        compact_faces(&mut ws.faces, &mut ws.alive_face);
        if over_threshold(&ws) <= 1.0 || ws.live_face_count() == before {
            break;
        }
    }

    // Drop vertices no longer referenced by any face.
    let mut used = vec![false; ws.verts.len()];
    for f in &ws.faces {
        for &i in f {
            used[i] = true;
        }
    }
    let mut remap = vec![usize::MAX; ws.verts.len()];
    let mut vertices = Vec::with_capacity(ws.faces.len());
    for (i, &u) in used.iter().enumerate() {
        if u {
            remap[i] = vertices.len();
            vertices.push(ws.verts[i]);
        }
    }
    let faces: Vec<[usize; 3]> = ws
        .faces
        .iter()
        .map(|f| [remap[f[0]], remap[f[1]], remap[f[2]]])
        .collect();
    let mut out = TriangleMesh { vertices, faces };
    out.orient_outward();

    let violates_bound = out.faces.iter().any(|&[a, b, c]| {
        let l0 = v3_norm(v3_sub(out.vertices[a], out.vertices[b]));
        let l1 = v3_norm(v3_sub(out.vertices[b], out.vertices[c]));
        let l2 = v3_norm(v3_sub(out.vertices[c], out.vertices[a]));
        l0.max(l1).max(l2) > h_acoustic
    });
    let achieved_faces = out.faces.len();
    let report = RemeshBudgetReport {
        requested_max_faces: params.max_faces,
        achieved_faces,
        requested_max_edge_m: h_acoustic_m,
        // The adaptive path validates and applies the acoustic bound exactly as given; only
        // the sizing band is bounded (to the validated min_edge_m / max_edge_m values).
        applied_max_edge_m: h_acoustic_m,
        target_met: !violates_bound && achieved_faces <= params.max_faces,
    };
    (out, report)
}

/// [`adaptive_acoustic_remesh_with_budget`] returning an explicit error (with the measured
/// face count and worst edge) when the acoustic element bound could not be met within the
/// round and face budget. Never silently clamps the target or the sizing band: an out-of-range
/// bound or an invalid/min-above-ceiling band is rejected before any work, and the miss
/// message reports the requested value. An empty mesh (no vertices or no faces) is rejected
/// with an explicit error instead of the panicking entry point's documented no-op.
pub fn try_adaptive_acoustic_remesh_with_budget(
    mesh: &TriangleMesh,
    h_acoustic_m: f64,
    params: AdaptiveRemeshParams,
) -> Result<(TriangleMesh, RemeshBudgetReport)> {
    validate_acoustic_bound(h_acoustic_m)?;
    params.validate_for_bound(h_acoustic_m)?;
    if mesh.vertices.is_empty() || mesh.faces.is_empty() {
        return Err(Error::msg(
            "adaptive acoustic remesh requires a mesh with triangles: the input has no \
             triangles to remesh",
        ));
    }
    let (out, report) = adaptive_acoustic_remesh_with_budget(mesh, h_acoustic_m, params);
    if report.target_met {
        return Ok((out, report));
    }
    let worst = max_edge_length(&out);
    Err(Error::msg(format!(
        "adaptive acoustic remesh did not meet the element bound: worst edge {:.6} m > \
         h_max {:.6} m after {} rounds (faces achieved {} / budget {}, input {} faces)",
        worst,
        h_acoustic_m,
        params.rounds,
        report.achieved_faces,
        report.requested_max_faces,
        mesh.faces.len(),
    )))
}

/// Free-field 3D Helmholtz Green's function `G(x, y) = exp(-i k r) / (4 pi r)`.
#[inline]
pub fn helmholtz_green(k: f64, x: [f64; 3], y: [f64; 3]) -> Complex {
    let r = v3_norm(v3_sub(x, y)).max(1e-12);
    let inv = 1.0 / (4.0 * PI * r);
    let kr = k * r;
    Complex::new(kr.cos() * inv, -kr.sin() * inv)
}

/// Normal derivative of 3D Helmholtz Green's function `dG(x, y)/dn_y`.
#[inline]
pub fn helmholtz_dgreen_dny(k: f64, x: [f64; 3], y: [f64; 3], ny: [f64; 3]) -> Complex {
    let d = v3_sub(y, x);
    let r = v3_norm(d).max(1e-12);
    let dn = v3_dot(d, ny) / r;
    let inv = dn / (4.0 * PI * r * r);
    let kr = k * r;
    let e = Complex::new(kr.cos(), -kr.sin());
    // (-i k r - 1) * e * inv
    Complex::new(-1.0, -kr).mul(e).scale(inv)
}

/// Static Laplace normal derivative `dG_0(x, y)/dn_y = -((y - x) . n_y) / (4 pi r^3)`
/// used for the exact closed-surface solid-angle diagonal identity.
#[inline]
fn laplace_dgreen_dny(x: [f64; 3], y: [f64; 3], ny: [f64; 3]) -> f64 {
    let d = v3_sub(y, x);
    let r = v3_norm(d).max(1e-12);
    -v3_dot(d, ny) / (4.0 * PI * r * r * r)
}

/// Exact closed-surface static solid-angle diagonal, CPU reference:
/// `A_ii = 1 + sum_{j != i} K0_ij * A_j` with each row summed over ascending `j`.
fn solid_angle_diag_cpu(elements: &[BemElement]) -> Vec<f64> {
    crate::util::par_map_indexed(elements.len(), |i| {
        let xi = elements[i].centroid;
        let mut k0_sum = 0.0_f64;
        for (j, ej) in elements.iter().enumerate() {
            if i == j {
                continue;
            }
            k0_sum += laplace_dgreen_dny(xi, ej.centroid, ej.normal) * ej.area;
        }
        1.0 + k0_sum
    })
}

/// Zero-FMA GPU assembly of the same diagonal (`abras_bem_solid_angle_diag`).
#[cfg(feature = "cuda")]
fn solid_angle_diag_on_cuda(
    rt: &abras_cuda::AbrasCudaRuntime,
    elements: &[BemElement],
) -> std::result::Result<Vec<f64>, String> {
    let n = elements.len();
    let mut cen = Vec::with_capacity(3 * n);
    let mut nrm = Vec::with_capacity(3 * n);
    let mut area = Vec::with_capacity(n);
    for e in elements {
        cen.extend_from_slice(&e.centroid);
        nrm.extend_from_slice(&e.normal);
        area.push(e.area);
    }
    rt.bem_solid_angle_diag(&cen, &nrm, &area)
}

/// One adjoint far-field bucket entry: `(target i, scalar.re, scalar.im, d.x, d.y, d.z)`.
#[cfg(feature = "cuda")]
type AdjNodeEntry = (i32, f64, f64, f64, f64, f64);

/// One FMM interaction visit for a single target, in CPU `matvec_fmm_dipole_p1` DFS order.
#[cfg(feature = "cuda")]
enum FmmInteraction {
    /// Admissible well-separated cluster: node id, `center - x_target`, distance.
    Far { node: usize, d: [f64; 3], dist: f64 },
    /// Leaf source element and the exact CPU double-layer coefficient.
    Near { j: usize, coeff: Complex },
}

/// Enumerate one target's FMM interactions in exactly the CPU `matvec_fmm_dipole_p1` DFS order:
/// an admissible node (`dist > 1e-9 && radius/dist < theta && children.len() > 1`) yields
/// one far visit, a leaf yields near visits over its source indices (skipping the target
/// itself), anything else is descended with a LIFO stack.
#[cfg(feature = "cuda")]
fn walk_fmm_interactions(
    octree: &FmmOctree,
    elements: &[BemElement],
    k: f64,
    i: usize,
    xi: [f64; 3],
    on_visit: &mut impl FnMut(FmmInteraction),
) {
    let mut stack = Vec::with_capacity(64);
    stack.push(0usize);
    while let Some(nid) = stack.pop() {
        let node = &octree.nodes[nid];
        let d = v3_sub(node.center, xi);
        let dist = v3_norm(d);
        if dist > 1e-9 && (node.radius / dist) < octree.theta && node.children.len() > 1 {
            on_visit(FmmInteraction::Far { node: nid, d, dist });
        } else if node.children.is_empty() {
            for &j in &node.indices {
                if i == j {
                    continue;
                }
                let ej = &elements[j];
                let coeff = helmholtz_dgreen_dny(k, xi, ej.centroid, ej.normal).scale(-ej.area);
                on_visit(FmmInteraction::Near { j, coeff });
            }
        } else {
            for &ch in &node.children {
                stack.push(ch);
            }
        }
    }
}

/// Flatten per-key bucket lists into `(offsets, values)`, preserving bucket order.
#[cfg(feature = "cuda")]
fn flatten_indexed<T: Copy>(buckets: &[Vec<T>]) -> (Vec<i32>, Vec<T>) {
    let mut offsets = Vec::with_capacity(buckets.len() + 1);
    let mut flat = Vec::new();
    offsets.push(0i32);
    for bucket in buckets {
        flat.extend_from_slice(bucket);
        offsets.push(flat.len() as i32);
    }
    (offsets, flat)
}

/// Octree node for FMM acceleration of the 3D Helmholtz BEM double-layer operator.
#[derive(Debug, Clone)]
struct OctreeNode {
    center: [f64; 3],
    radius: f64,
    /// Element indices owned by a leaf; empty for internal nodes (FMM near field).
    indices: Vec<usize>,
    /// Every element contained in this node, leaf or internal. The ACA H-matrix
    /// needs the full source-cluster set for an internal admissible block.
    all_indices: Vec<usize>,
    /// Child node ids (empty for leaves).
    children: Vec<usize>,
}

/// 3D octree over BEM surface patches.
///
/// The tree itself is generic. When used by [`FmmBemSolver::matvec_fmm_dipole_p1`] the
/// admissibility test is `radius / dist < theta` and the far field is the
/// **p = 1 dipole only** expansion `grad G(x, c) . M` with a three-component
/// moment `M = sum_j -A_j x_j n_j`; there is no quadrupole term. This is a
/// Barnes–Hut / single-dipole approximation, not a full Helmholtz multipole
/// expansion, and it is retained for CUDA kernel parity and explicit
/// forced-operator diagnostics; the default policy certifies it only inside
/// `k * a_leaf <= 0.30` and prefers dense or ACA elsewhere.
/// Measured on the exact 2048-element sphere at 16 kHz (`theta` 0.35, leaf 16):
/// HRTF-shape RMS error 8.34 dB against the analytic Mie series, versus the exact
/// dense operator's discretisation floor of 0.69 dB. [`FmmBemSolver::select_operator`]
/// therefore rejects it above the measured `k * a_leaf <= 0.30` bound; the
/// high-frequency operator is the ACA H-matrix ([`AcaHMatrix`]).
///
/// The ACA cluster tree built by [`AcaHMatrix`] stores the full element set of
/// every node in [`OctreeNode::all_indices`]; the FMM far-field path only uses
/// the leaf-only [`OctreeNode::indices`].
#[derive(Debug, Clone)]
pub struct FmmOctree {
    nodes: Vec<OctreeNode>,
    theta: f64,
}

impl FmmOctree {
    pub fn build(elems: &[BemElement], leaf_cap: usize, theta: f64) -> Self {
        let mut nodes = Vec::new();
        let all: Vec<usize> = (0..elems.len()).collect();
        build_octree_node(elems, all, leaf_cap.max(8), &mut nodes);
        Self { nodes, theta }
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Largest bounding-sphere radius among the leaves. Used to report
    /// `k * a_leaf`, the parameter that controls the p=1 FMM error.
    pub fn max_leaf_radius(&self) -> f64 {
        self.nodes
            .iter()
            .filter(|n| n.children.is_empty())
            .map(|n| n.radius)
            .fold(0.0_f64, f64::max)
    }
}

fn build_octree_node(
    elems: &[BemElement],
    indices: Vec<usize>,
    leaf_cap: usize,
    nodes: &mut Vec<OctreeNode>,
) -> usize {
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for &id in &indices {
        let c = elems[id].centroid;
        for a in 0..3 {
            mn[a] = mn[a].min(c[a]);
            mx[a] = mx[a].max(c[a]);
        }
    }
    let center = v3_scale(v3_add(mn, mx), 0.5);
    let mut radius = 0.0_f64;
    for &id in &indices {
        radius = radius.max(v3_norm(v3_sub(elems[id].centroid, center)));
    }

    let my_idx = nodes.len();
    nodes.push(OctreeNode {
        center,
        radius,
        indices: Vec::new(),
        all_indices: indices.clone(),
        children: Vec::new(),
    });

    if indices.len() <= leaf_cap || radius < 1e-6 {
        nodes[my_idx].indices = indices;
        return my_idx;
    }

    let mut octants: [Vec<usize>; 8] = Default::default();
    for id in indices {
        let c = elems[id].centroid;
        let bit = ((c[0] >= center[0]) as usize)
            | (((c[1] >= center[1]) as usize) << 1)
            | (((c[2] >= center[2]) as usize) << 2);
        octants[bit].push(id);
    }

    let mut children = Vec::new();
    for bucket in octants {
        if !bucket.is_empty() {
            let child_idx = build_octree_node(elems, bucket, leaf_cap, nodes);
            children.push(child_idx);
        }
    }
    nodes[my_idx].children = children;
    my_idx
}

// ---------------------------------------------------------------------------
// Degree-p multipole Helmholtz FMM (Cartesian Taylor expansion)
// ---------------------------------------------------------------------------
//
// Every sum below is finite and exact up to the polynomial truncation; no
// asymptotic or p=1 dipole approximation is involved:
//
//   G(x,y)    = exp(-i k |x-y|) / (4 pi |x-y|)
//   w_j       = A_j x_j n_j                                   (double-layer weight)
//   M_c[a]    = sum_{j in c} (-(x_j - c))^a w_j               (P2M, 3-vector)
//   M_p[a]    = sum_{b<=a} C(a,b) (-(c_ch - c_p))^{a-b} M_ch[b]     (M2M)
//   L_t[g]    = sum_a (1/a!) M_s[a] . T_{a+g}(c_t - c_s)      (M2L)
//   L_ch[g]   = sum_{a>=g} L_p[a] (c_ch - c_p)^{a-g} / (a-g)!       (L2L)
//   y_i      += sum_g (1/g!) L_leaf[g] (x_i - c_leaf)^g       (L2P)
//
// with T_d = d^d grad G and near leaves plus the exact solid-angle diagonal
// summed directly. The translation kernels are generated exactly from a
// multivariate formal power series for |v + h|^2 (the square root recurrence)
// and the closed-form univariate Taylor coefficients of exp(-i k u)/(4 pi u):
//
//   T_d[i] = (d+e_i)! * [h^{d+e_i}] G(|v+h|).
//
// The adjoint applies the transposed stages in reverse order (L2P^T, L2L^T,
// M2L^T, M2M^T, P2M^T) reusing the identical coefficient tables, so it is the
// exact algebraic transpose of the forward operator, not a separately derived
// approximation.

/// Multi-index tables for the degree-`p` Cartesian Taylor multipole expansion.
///
/// Indices are stored degree-major (all `|a| = 0`, then `|a| = 1`, ...) so a
/// lower index is always componentwise <= a higher-degree multi-index, which
/// the M2M / L2L recurrences rely on. `high` is the scalar power-series index
/// set (`|a| <= 2p+1`), one degree beyond the kernel derivatives we consume.
#[derive(Debug, Clone)]
struct FmmDegreeTables {
    p: usize,
    low: Vec<[usize; 3]>,
    high: Vec<[usize; 3]>,
    low_pos: Vec<u32>,
    high_pos: Vec<u32>,
    low_fact: Vec<f64>,
    fact_dense: Vec<f64>,
}

#[inline]
fn fmm_pack(a: [usize; 3], dim: usize) -> usize {
    (a[0] * dim + a[1]) * dim + a[2]
}

/// All multi-indices with `|a| <= max_degree`, ordered by total degree.
fn fmm_monomials(max_degree: usize) -> Vec<[usize; 3]> {
    let mut out = Vec::new();
    for deg in 0..=max_degree {
        for a in 0..=deg {
            for b in 0..=deg - a {
                out.push([a, b, deg - a - b]);
            }
        }
    }
    out
}

impl FmmDegreeTables {
    fn new(p: usize) -> Self {
        let p = p.max(1);
        let low = fmm_monomials(p);
        let high = fmm_monomials(2 * p + 1);
        let mut fact = vec![1.0f64; 2 * p + 3];
        for i in 1..fact.len() {
            fact[i] = fact[i - 1] * i as f64;
        }
        let mut low_pos = vec![u32::MAX; (p + 1) * (p + 1) * (p + 1)];
        for (i, a) in low.iter().enumerate() {
            low_pos[fmm_pack(*a, p + 1)] = i as u32;
        }
        let hd = 2 * p + 2;
        let mut high_pos = vec![u32::MAX; hd * hd * hd];
        for (i, a) in high.iter().enumerate() {
            high_pos[fmm_pack(*a, hd)] = i as u32;
        }
        let low_fact = low
            .iter()
            .map(|a| fact[a[0]] * fact[a[1]] * fact[a[2]])
            .collect();
        let mut fact_dense = vec![0.0; (p + 1) * (p + 1) * (p + 1)];
        for a in 0..=p {
            for b in 0..=p {
                for c in 0..=p {
                    fact_dense[fmm_pack([a, b, c], p + 1)] = fact[a] * fact[b] * fact[c];
                }
            }
        }
        Self {
            p,
            low,
            high,
            low_pos,
            high_pos,
            low_fact,
            fact_dense,
        }
    }

    #[inline]
    fn low_index(&self, a: [usize; 3]) -> usize {
        self.low_pos[fmm_pack(a, self.p + 1)] as usize
    }

    #[inline]
    fn high_index(&self, a: [usize; 3]) -> usize {
        self.high_pos[fmm_pack(a, 2 * self.p + 2)] as usize
    }

    /// `C(a,b) = a! / (b! (a-b)!)` for componentwise `b <= a`.
    #[inline]
    fn binom3(&self, a: [usize; 3], b: [usize; 3]) -> f64 {
        let e = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        self.low_fact[self.low_index(a)]
            / (self.low_fact[self.low_index(b)] * self.fact_dense[fmm_pack(e, self.p + 1)])
    }

    #[inline]
    fn fact3(&self, e: [usize; 3]) -> f64 {
        self.fact_dense[fmm_pack(e, self.p + 1)]
    }
}

#[inline]
fn fmm_pow3(v: [f64; 3], e: [usize; 3]) -> f64 {
    v[0].powi(e[0] as i32) * v[1].powi(e[1] as i32) * v[2].powi(e[2] as i32)
}

#[inline]
fn cvec3_dot(a: [Complex; 3], b: [Complex; 3]) -> Complex {
    a[0].mul(b[0]).add(a[1].mul(b[1])).add(a[2].mul(b[2]))
}

#[inline]
fn cvec3_add_scaled(dst: &mut [Complex; 3], src: [Complex; 3], s: f64) {
    dst[0] = dst[0].add(src[0].scale(s));
    dst[1] = dst[1].add(src[1].scale(s));
    dst[2] = dst[2].add(src[2].scale(s));
}

#[inline]
fn cvec3_add_mul(dst: &mut [Complex; 3], src: [Complex; 3], s: Complex) {
    dst[0] = dst[0].add(src[0].mul(s));
    dst[1] = dst[1].add(src[1].mul(s));
    dst[2] = dst[2].add(src[2].mul(s));
}

/// Exact Taylor coefficients `T_d = d^d grad G(v)` of the Helmholtz kernel
/// about `v`, for every `|d| <= 2p`, indexed in `tables.high` order. Entries of
/// degree `2p+1` are zero (they exist only to evaluate `T_d`).
fn fmm_kernel_taylor(v: [f64; 3], k: f64, t: &FmmDegreeTables) -> Vec<[Complex; 3]> {
    let p = t.p;
    let dmax = 2 * p + 1;
    let nser = t.high.len();
    let u0 = v3_norm(v).max(1e-300);
    let mut fact = vec![1.0f64; dmax + 2];
    for i in 1..fact.len() {
        fact[i] = fact[i - 1] * i as f64;
    }

    // t(h) = |v + h|^2 as a plain multivariate polynomial.
    let mut tcoef = vec![Complex::ZERO; nser];
    tcoef[0] = Complex::new(u0 * u0, 0.0);
    for (i, vi) in v.iter().enumerate() {
        let mut e = [0usize; 3];
        e[i] = 1;
        tcoef[t.high_index(e)] = Complex::new(2.0 * vi, 0.0);
        e[i] = 2;
        tcoef[t.high_index(e)] = Complex::ONE;
    }

    // r = sqrt(t) by the multivariate square-root recurrence:
    // r_0 = u0,  r_g = (t_g - sum_{0 < b < g} r_b r_{g-b}) / (2 r_0).
    let mut r = vec![Complex::ZERO; nser];
    r[0] = Complex::new(u0, 0.0);
    for gi in 1..nser {
        let g = t.high[gi];
        let mut s = tcoef[gi];
        for bi in 1..gi {
            let b = t.high[bi];
            if b[0] <= g[0] && b[1] <= g[1] && b[2] <= g[2] {
                let idx = t.high_index([g[0] - b[0], g[1] - b[1], g[2] - b[2]]);
                s = s.sub(r[bi].mul(r[idx]));
            }
        }
        r[gi] = s.scale(1.0 / (2.0 * u0));
    }

    // Closed-form univariate Taylor coefficients of exp(-i k u) / (4 pi u):
    // G_n = e^{-i k u0}/(4 pi) sum_{q=0..n} (-1)^{n-q} u0^{-(n-q+1)} (-i k)^q / q!.
    let eik = Complex::new((k * u0).cos(), -(k * u0).sin());
    let ibase = Complex::new(0.0, -k);
    let mut g1d = Vec::with_capacity(dmax + 1);
    for n in 0..=dmax {
        let mut s = Complex::ZERO;
        let mut pw = Complex::ONE;
        for (q, &fq) in fact.iter().enumerate().take(n + 1) {
            let m = n - q;
            let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
            let c = sign / (fq * u0.powi(m as i32 + 1));
            s = s.add(pw.scale(c));
            pw = pw.mul(ibase);
        }
        g1d.push(eik.mul(s).scale(1.0 / (4.0 * std::f64::consts::PI)));
    }

    // F(h) = G(|v+h|) by Horner in w = r - u0 (w_0 = 0). `high` is degree-major,
    // so the monomials with total degree <= a limit form a prefix; this prunes the
    // dense convolution from nser^2 to sum_d K(d) K(D-d) products.
    let mut prefix = vec![0usize; dmax + 1];
    {
        let mut idx = 0;
        for (deg, pfx) in prefix.iter_mut().enumerate() {
            while idx < nser && t.high[idx][0] + t.high[idx][1] + t.high[idx][2] == deg {
                idx += 1;
            }
            *pfx = idx;
        }
    }
    let mut w = r;
    w[0] = Complex::ZERO;
    let mut f = vec![Complex::ZERO; nser];
    f[0] = g1d[dmax];
    for n in (0..dmax).rev() {
        let mut next = vec![Complex::ZERO; nser];
        for (gi, &fg) in f.iter().enumerate() {
            if fg.re == 0.0 && fg.im == 0.0 {
                continue;
            }
            let g = t.high[gi];
            let gdeg = g[0] + g[1] + g[2];
            let lim = prefix[dmax - gdeg];
            for (bi, &wb) in w.iter().enumerate().take(lim).skip(1) {
                if wb.re == 0.0 && wb.im == 0.0 {
                    continue;
                }
                let b = t.high[bi];
                let si = t.high_index([g[0] + b[0], g[1] + b[1], g[2] + b[2]]);
                next[si] = next[si].add(fg.mul(wb));
            }
        }
        next[0] = next[0].add(g1d[n]);
        f = next;
    }

    let mut out = vec![[Complex::ZERO; 3]; nser];
    for (gi, &g) in t.high.iter().enumerate() {
        if g[0] + g[1] + g[2] > 2 * p {
            continue;
        }
        for i in 0..3 {
            let mut gg = g;
            gg[i] += 1;
            let idx = t.high_index(gg);
            let fac = fact[gg[0]] * fact[gg[1]] * fact[gg[2]];
            out[gi][i] = f[idx].scale(fac);
        }
    }
    out
}

/// One admissible target/source leaf-cluster interaction plus its precomputed
/// kernel-derivative tensor.
#[derive(Debug, Clone)]
struct FmmPair {
    target: u32,
    source: u32,
    kernel: Vec<[Complex; 3]>,
}

/// Geometry-translation plan for one `(octree, k, degree)` triple. The expensive
/// kernel tensors and M2M / L2L coefficient lists are built once per solve and
/// reused by every GMRES iteration through [`FmmBemSolver::fmm_plan`].
#[derive(Debug, Clone)]
struct FmmMultipolePlan {
    tables: FmmDegreeTables,
    pairs: Vec<FmmPair>,
    near: Vec<(u32, u32)>,
    /// Per child node: `(parent_moment_index, child_moment_index, coef)` with
    /// `M_parent[a] += coef * M_child[b]`.
    m2m: Vec<Vec<(u32, u32, f64)>>,
    /// Per child node: `(child_local_index, parent_local_index, coef)` with
    /// `L_child[g] += coef * L_parent[a]`.
    l2l: Vec<Vec<(u32, u32, f64)>>,
}

/// Dual-tree traversal: partition every leaf-pair into admissible M2L pairs and
/// near leaf pairs. Both cluster radii enter the multipole acceptance criterion,
/// `(radius_target + radius_source) / dist < theta`: bounding only the source
/// cluster overstates the separation and was the F8 audit defect. An internal
/// source node is usable because its multipole has absorbed its subtree (M2M);
/// an internal target node is usable because the local expansion is pushed down
/// before evaluation (L2L).
fn fmm_collect_pairs(
    nodes: &[OctreeNode],
    theta: f64,
    t: usize,
    s: usize,
    pairs: &mut Vec<FmmPair>,
    near: &mut Vec<(u32, u32)>,
) {
    let nt = &nodes[t];
    let ns = &nodes[s];
    let dist = v3_norm(v3_sub(nt.center, ns.center));
    if dist > 1e-9 && (ns.radius + nt.radius) / dist < theta {
        pairs.push(FmmPair {
            target: t as u32,
            source: s as u32,
            kernel: Vec::new(),
        });
        return;
    }
    let t_leaf = nt.children.is_empty();
    let s_leaf = ns.children.is_empty();
    if t_leaf && s_leaf {
        near.push((t as u32, s as u32));
    } else if s_leaf || (!t_leaf && nt.radius >= ns.radius) {
        for &c in &nt.children {
            fmm_collect_pairs(nodes, theta, c, s, pairs, near);
        }
    } else {
        for &c in &ns.children {
            fmm_collect_pairs(nodes, theta, t, c, pairs, near);
        }
    }
}

impl FmmMultipolePlan {
    fn build(solver: &FmmBemSolver, k: f64, p: usize) -> Self {
        let tables = FmmDegreeTables::new(p);
        let nodes = &solver.octree.nodes;
        let nn = nodes.len();
        let mut pairs = Vec::new();
        let mut near = Vec::new();
        fmm_collect_pairs(nodes, solver.octree.theta, 0, 0, &mut pairs, &mut near);
        for pair in &mut pairs {
            let v = v3_sub(
                nodes[pair.target as usize].center,
                nodes[pair.source as usize].center,
            );
            pair.kernel = fmm_kernel_taylor(v, k, &tables);
        }
        let mut m2m = vec![Vec::new(); nn];
        let mut l2l = vec![Vec::new(); nn];
        for node in nodes.iter() {
            for &ch in &node.children {
                let d = v3_sub(nodes[ch].center, node.center);
                for (ai, &a) in tables.low.iter().enumerate() {
                    for (bi, &b) in tables.low.iter().enumerate() {
                        if b[0] <= a[0] && b[1] <= a[1] && b[2] <= a[2] {
                            let e = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                            let de = fmm_pow3(d, e);
                            let sign = if (e[0] + e[1] + e[2]) % 2 == 0 {
                                1.0
                            } else {
                                -1.0
                            };
                            m2m[ch].push((ai as u32, bi as u32, sign * tables.binom3(a, b) * de));
                            l2l[ch].push((bi as u32, ai as u32, de / tables.fact3(e)));
                        }
                    }
                }
            }
        }
        Self {
            tables,
            pairs,
            near,
            m2m,
            l2l,
        }
    }
}

/// Test-only sabotage for the multipole accuracy test: forcing every degree back
/// to the old p=1 model must make `fmm_multipole_matches_dense_and_converges_with_degree`
/// fail. Explicit `1`/`true` opt-in (not presence-sensitive), cached once.
#[cfg(test)]
fn fmm_sabotage_p1_only() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| match std::env::var("ABRAS_SABOTAGE_FMM_P1_ONLY") {
        Ok(v) => v == "1" || v == "true",
        Err(_) => false,
    })
}

/// Test-only sabotage for the multipole dispatch in
/// [`FmmBemSolver::matvec_selected`]: force `FmmMultipole` back to the p=1
/// operator, so the fixture-gated operator test's against-dense accuracy gate
/// turns red. Explicit `1`/`true` opt-in (not presence-sensitive), cached once.
#[cfg(test)]
fn fmm_multipole_as_p1_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_FMM_MULTIPOLE_AS_P1")
                .ok()
                .as_deref(),
        )
    })
}

#[derive(Clone)]
struct FmmPlanCache {
    k_bits: u64,
    p: usize,
    plan: std::sync::Arc<FmmMultipolePlan>,
}

/// The cached plan holds thousands of kernel tensors; printing them through
/// [`FmmBemSolver`]'s derived `Debug` would be unusable, so only the key is shown.
impl std::fmt::Debug for FmmPlanCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FmmPlanCache")
            .field("k_bits", &self.k_bits)
            .field("p", &self.p)
            .field("pairs", &self.plan.pairs.len())
            .finish()
    }
}

/// FMM-BEM Helmholtz Acoustic Solver operating on any watertight `TriangleMesh`,
/// with Schenck (JASA 1968) CHIEF interior-point collocation regularization to
/// eliminate exterior non-uniqueness spikes at interior Dirichlet eigenfrequencies
/// (`ka = pi, 4.493, 5.763, ...`) while preserving exact algebraic reciprocity.
#[derive(Debug, Clone)]
pub struct FmmBemSolver {
    pub elements: Vec<BemElement>,
    pub solid_angle_diag: Vec<f64>,
    pub octree: FmmOctree,
    pub left_ear_elem: usize,
    pub right_ear_elem: usize,
    /// Strictly interior CHIEF collocation points (`generalized_winding_number >= 0.85`).
    pub chief_points: Vec<[f64; 3]>,
    /// Effective spherical radius `sqrt(area / (4 pi))` in meters.
    pub eff_radius_m: f64,
    /// Global maximum triangle edge of the assembled elements, in meters. The
    /// measured-head validity gate ([`Self::check_measured_head_resolution`])
    /// uses this instead of re-scanning the caller's mesh.
    pub max_edge_m: f64,
    /// True when `solid_angle_diag` was assembled by the CUDA kernel rather than the
    /// CPU `par_map_indexed` loop. A caller that must prove the GPU path ran checks
    /// this instead of inferring it from a successful solve.
    pub solid_angle_diag_on_gpu: bool,
    /// Multipole degree used by [`Self::matvec_fmm`] (default 3; clamped to >= 1).
    pub fmm_degree: usize,
    /// Last built multipole translation plan, keyed by `(k, degree)`. Shared by
    /// clones so a GMRES solve builds the translation tensors exactly once.
    fmm_plan_cache: std::sync::Arc<std::sync::Mutex<Option<FmmPlanCache>>>,
}

impl FmmBemSolver {
    /// Construct an FMM-BEM solver directly from an in-memory `TriangleMesh`
    /// (zero disk I/O — Stage 4 VRAM/memory handoff!). The mesh must be watertight:
    /// every edge shared by exactly two faces. An open mesh is rejected with an
    /// error because the solid-angle diagonal uses the closed-surface identity
    /// `A_ii = 1 + sum_{j != i} K0_ij A_j`, which is invalid for a surface with
    /// boundary edges. Solid-angle assembly runs on the CPU; use
    /// [`Self::new_with_cuda`] to opt into the GPU assembly.
    pub fn new(mesh: &TriangleMesh) -> Result<Self> {
        Self::new_with_cuda(mesh, false)
    }

    /// Construct an FMM-BEM solver, optionally offloading the O(n²) static solid-angle
    /// diagonal to the GPU. `use_cuda` is opt-in (the `--cuda` flag); when it is false, or
    /// when no live CUDA runtime is available, the deterministic CPU assembly runs.
    ///
    /// The mesh is validated as a closed 2-manifold (0 boundary edges, see
    /// [`TriangleMesh::stats`]); an open mesh is rejected before any assembly. A
    /// watertight mesh whose faces wind inward is re-oriented outward before assembly
    /// (the exterior problem requires outward normals); the caller's mesh is not
    /// modified.
    pub fn new_with_cuda(mesh: &TriangleMesh, use_cuda: bool) -> Result<Self> {
        // A non-finite coordinate survives the topological watertight check: a
        // NaN edge length still has exactly two incident faces, and `f64::max`
        // ignores NaN, so `stats` reports a closed mesh. It then poisons every
        // element normal/area, the solid-angle diagonal and the whole solve
        // without an error. Refuse it at the constructor, which is the documented
        // validation point, instead of returning NaN HRTFs.
        #[cfg(test)]
        let allow_nonfinite = bem_allow_nonfinite_vertex_sabotage();
        #[cfg(not(test))]
        let allow_nonfinite = false;
        if !allow_nonfinite {
            for (i, v) in mesh.vertices.iter().enumerate() {
                if !v.iter().all(|c| c.is_finite()) {
                    return Err(Error::msg(format!(
                        "BEM mesh vertex {i} is not finite: {v:?}"
                    )));
                }
            }
        }
        // The exterior acoustic problem requires normals that point out of the
        // scatterer: both the jump relation `(0.5 I - K)` and the closed-surface
        // solid-angle identity flip sign with the winding. A globally inward-wound (but
        // closed) scan export is the same surface with every normal reversed, so
        // re-orient it before anything is assembled; `orient_outward` leaves an
        // already-outward mesh untouched and the caller's mesh is not mutated.
        #[cfg(test)]
        let reorient_sabotage = bem_inward_mesh_sabotage();
        #[cfg(not(test))]
        let reorient_sabotage = false;
        let oriented_mesh;
        let mesh: &TriangleMesh = if reorient_sabotage {
            mesh
        } else {
            oriented_mesh = {
                let mut oriented = mesh.clone();
                oriented.orient_outward();
                oriented
            };
            &oriented_mesh
        };

        // Watertightness is a hard precondition of the closed-surface solid-angle
        // identity. Reject any edge not shared by exactly two faces (O(n)).
        // `stats`' sound-speed argument only scales `max_valid_freq_hz`, which is
        // not consumed here; 343 m/s is the reference speed.
        let stats = mesh.stats(343.0);
        // Sabotage (`ABRAS_SABOTAGE_BEM_ALLOW_OPEN_MESH=1`): accept an open mesh, so
        // `fmm_bem_solver_rejects_an_open_mesh` turns red. Production builds compile the
        // switch out.
        #[cfg(test)]
        let allow_open = bem_allow_open_mesh_sabotage();
        #[cfg(not(test))]
        let allow_open = false;
        if !stats.is_watertight && !allow_open {
            return Err(Error::msg(format!(
                "BEM mesh is not watertight: {} boundary edge(s) (every edge must be \
                 shared by exactly two faces)",
                stats.boundary_edges
            )));
        }
        let elements = mesh.elements();
        if elements.len() < 4 {
            return Err(Error::msg("BEM mesh has fewer than 4 valid triangles"));
        }
        #[cfg(feature = "cuda")]
        let n = elements.len();
        // Exact closed-surface static solid-angle diagonal: A_ii = 1 + sum_{j != i} K0_ij * A_j.
        // The GPU kernel reproduces the CPU per-row ascending-j sum (zero-FMA ordered
        // multiply/add) to ~1 ULP; any failure falls back to the CPU `par_map_indexed`
        // assembly. Only an explicit `use_cuda` opt-in touches the GPU.
        #[cfg(feature = "cuda")]
        let (solid_angle_diag, solid_angle_diag_on_gpu) = if use_cuda {
            match crate::blackwell::shared_cuda_runtime() {
                Some(rt) => match solid_angle_diag_on_cuda(&rt, &elements) {
                    Ok(diag) if diag.len() == n => {
                        crate::cuda_report::record_gpu(
                            "bem-solid-angle",
                            format!("n={n} elements"),
                        );
                        (diag, true)
                    }
                    Ok(diag) => {
                        crate::cuda_report::record_cpu_fallback(
                            "bem-solid-angle",
                            format!("GPU returned {} of {n} diagonals", diag.len()),
                        );
                        (solid_angle_diag_cpu(&elements), false)
                    }
                    Err(e) => {
                        crate::cuda_report::record_cpu_fallback("bem-solid-angle", e);
                        (solid_angle_diag_cpu(&elements), false)
                    }
                },
                None => {
                    crate::cuda_report::record_cpu_fallback(
                        "bem-solid-angle",
                        "CUDA runtime unavailable",
                    );
                    (solid_angle_diag_cpu(&elements), false)
                }
            }
        } else {
            (solid_angle_diag_cpu(&elements), false)
        };
        #[cfg(not(feature = "cuda"))]
        let (solid_angle_diag, solid_angle_diag_on_gpu) = {
            let _ = use_cuda;
            (solid_angle_diag_cpu(&elements), false)
        };

        // Locate anatomical left (+y) and right (-y) ear-canal-entrance elements:
        // the recessed concha-floor triangle that Mesh2HRTF uses as the blocked-ear
        // canal microphone, not the lateral helix rim.
        let left_ear_elem = find_ear_element(mesh, &elements, 1.0);
        let right_ear_elem = find_ear_element(mesh, &elements, -1.0);

        // Compute area-weighted center & effective spherical radius for CHIEF placement.
        let mut total_area = 0.0_f64;
        let mut center = [0.0_f64; 3];
        for e in &elements {
            total_area += e.area;
            center = v3_add(center, v3_scale(e.centroid, e.area));
        }
        if total_area > 1e-12 {
            center = v3_scale(center, 1.0 / total_area);
        }
        let eff_radius_m = (total_area / (4.0 * PI)).sqrt().max(1e-3);
        let max_edge_m = elements.iter().map(|e| e.max_edge).fold(0.0_f64, f64::max);

        // Select asymmetric interior CHIEF points verified strictly inside the closed mesh.
        // Twelve points (Schenck 1968 recommends oversampling the interior) keep the
        // augmented system well conditioned at the first interior Dirichlet eigenmode;
        // six were too few to meet the gate's ka = pi suppression bound.
        const CHIEF_OFFSETS: [[f64; 3]; 12] = [
            [0.0, 0.0, 0.0],
            [0.23, 0.11, -0.07],
            [-0.19, 0.21, 0.13],
            [0.07, -0.25, 0.17],
            [-0.13, -0.17, -0.23],
            [0.17, -0.09, 0.27],
            [0.29, 0.05, 0.02],
            [0.02, 0.31, -0.05],
            [-0.27, 0.03, 0.18],
            [0.11, 0.27, 0.09],
            [-0.05, -0.29, 0.14],
            [0.19, 0.12, -0.27],
        ];
        let mut chief_points = Vec::new();
        for off in CHIEF_OFFSETS {
            let pt = v3_add(center, v3_scale(off, eff_radius_m));
            if generalized_winding_number(mesh, pt) >= 0.85 {
                chief_points.push(pt);
            }
        }

        let octree = FmmOctree::build(&elements, 16, 0.35);

        Ok(Self {
            elements,
            solid_angle_diag,
            octree,
            left_ear_elem,
            right_ear_elem,
            chief_points,
            eff_radius_m,
            max_edge_m,
            solid_angle_diag_on_gpu,
            fmm_degree: 3,
            fmm_plan_cache: std::sync::Arc::new(std::sync::Mutex::new(None)),
        })
    }

    /// Global maximum triangle edge this solver was assembled on, in meters.
    pub fn max_edge_m(&self) -> f64 {
        self.max_edge_m
    }

    /// Refuse a solve on this measured-head mesh when `k*h_max` exceeds
    /// `max_k_h` at `f_hz` (normally [`MEASURED_HEAD_MAX_KH`]). Equivalent to
    /// [`check_measured_head_mesh`] on the assembled edges; the analytical
    /// sphere path does not call it.
    pub fn check_measured_head_resolution(
        &self,
        f_hz: f64,
        c_m_s: f64,
        max_k_h: f64,
    ) -> std::result::Result<(), BemMeshRefusal> {
        check_measured_head_edge(self.max_edge_m, f_hz, c_m_s, max_k_h)
    }

    /// CHIEF regularization weight `alpha` for wavenumber `k`.
    /// Active above `ka >= 2.5` (below the first interior Dirichlet eigenmode `ka = pi`),
    /// where `M = A + alpha * C^H C` uniquely pins the exterior solution without affecting
    /// low-frequency acoustics.
    #[inline]
    pub fn chief_alpha(&self, k: f64) -> f64 {
        if !self.chief_points.is_empty() && k * self.eff_radius_m >= 2.5 {
            0.5
        } else {
            0.0
        }
    }

    /// Assemble the `M x N` interior CHIEF collocation matrix `C_{m, j} = -A_j * dG(x_m, y_j)/dn_y`.
    fn chief_matrix(&self, k: f64) -> Vec<Vec<Complex>> {
        self.chief_points
            .iter()
            .map(|&xm| {
                self.elements
                    .iter()
                    .map(|ej| helmholtz_dgreen_dny(k, xm, ej.centroid, ej.normal).scale(-ej.area))
                    .collect()
            })
            .collect()
    }

    /// Evaluate the interior CHIEF residual `||C p - g_int|| / ||g_int||` for a surface pressure `p`.
    pub fn chief_interior_residual(&self, k: f64, p: &[Complex], r_src: [f64; 3]) -> f64 {
        if self.chief_points.is_empty() {
            return 0.0;
        }
        let c_mat = self.chief_matrix(k);
        let mut num_sq = 0.0_f64;
        let mut den_sq = 0.0_f64;
        for (m, &xm) in self.chief_points.iter().enumerate() {
            let mut cp = Complex::ZERO;
            for (j, &pj) in p.iter().enumerate() {
                cp = cp.add(c_mat[m][j].mul(pj));
            }
            let g_int = helmholtz_green(k, xm, r_src);
            num_sq += cp.sub(g_int).norm_sq();
            den_sq += g_int.norm_sq();
        }
        (num_sq / den_sq.max(1e-30)).sqrt()
    }

    /// Exact dense matrix-vector product `y = (0.5 I - K) x` (or adjoint `A^T x` when `adjoint = true`).
    pub fn matvec_exact(&self, k: f64, x: &[Complex], adjoint: bool) -> Vec<Complex> {
        let n = self.elements.len();
        let mut y = vec![Complex::ZERO; n];
        if !adjoint {
            for i in 0..n {
                let xi = self.elements[i].centroid;
                let mut acc = x[i].scale(self.solid_angle_diag[i]);
                for (j, ej) in self.elements.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let coeff = helmholtz_dgreen_dny(k, xi, ej.centroid, ej.normal).scale(-ej.area);
                    acc = acc.add(coeff.mul(x[j]));
                }
                y[i] = acc;
            }
        } else {
            for i in 0..n {
                y[i] = x[i].scale(self.solid_angle_diag[i]);
            }
            for (i, element) in self.elements.iter().enumerate() {
                let xi = element.centroid;
                let xi_val = x[i];
                for (j, ej) in self.elements.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let coeff = helmholtz_dgreen_dny(k, xi, ej.centroid, ej.normal).scale(-ej.area);
                    y[j] = y[j].add(coeff.mul(xi_val));
                }
            }
        }
        y
    }

    /// Execute dense exact Helmholtz BEM matrix-vector product `y = (0.5 I - K) x` (forward
    /// or adjoint transpose) on a live NVIDIA GPU via `bem_matvec.cu` (zero-FMA FP64).
    ///
    /// The operator is built through [`Self::dense_operator_on_cuda`], so both the
    /// device-assembled and host-assembled paths record a `"bem-dense"` stage line:
    /// a dense application can never look like it never touched the GPU.
    #[cfg(feature = "cuda")]
    pub fn matvec_exact_on_cuda(
        &self,
        rt: &abras_cuda::AbrasCudaRuntime,
        k: f64,
        x: &[Complex],
        adjoint: bool,
    ) -> std::result::Result<Vec<Complex>, String> {
        let mut op = self.dense_operator_on_cuda(rt, k, adjoint)?;
        let x_re: Vec<f64> = x.iter().map(|c| c.re).collect();
        let x_im: Vec<f64> = x.iter().map(|c| c.im).collect();
        let (yr, yi) = op.apply(&x_re, &x_im)?;
        Ok(yr
            .into_iter()
            .zip(yi)
            .map(|(r, im)| Complex::new(r, im))
            .collect())
    }

    /// Build the dense `BemOperatorKind::Dense` device operator for one solve.
    ///
    /// `ABRAS_BEM_DEVICE_ASSEMBLY=1` opts into the W2-E device assembly
    /// (`abras_cuda::bem_assemble`): the host ships only `(cen, nrm, area, diag)`
    /// — 64 B/element plus the wavenumber — and the kernel fills both `n x n`
    /// complex matrices on the device, bit-identically to [`Self::dense_matrix`].
    /// It is off by default; the shell path is the documented `matvec_exact`
    /// contract. Any plan rejection (reduction envelope, malformed arrays, kernel
    /// load failure) is recorded and falls back to host assembly, so a device
    /// failure can never silently change the operator.
    ///
    /// Both paths record a `"bem-dense"` GPU stage line from this call site
    /// (`abras-cuda` cannot depend on `abras-core`'s report): `device-assembled`
    /// for the W2-E kernel, `host-assembled ... uploaded to device` for the host
    /// fill. Sabotage (`ABRAS_SABOTAGE_BEM_DENSE_STAGE_SILENT=1`, test builds
    /// only) suppresses the host-fill record, so the dense parity test turns red.
    #[cfg(feature = "cuda")]
    fn dense_operator_on_cuda(
        &self,
        rt: &abras_cuda::AbrasCudaRuntime,
        k: f64,
        adjoint: bool,
    ) -> std::result::Result<abras_cuda::CudaBemOperator, String> {
        if bem_device_assembly_enabled() {
            let plan = self.cuda_dense_assembly_plan(k, adjoint);
            match rt.bem_dense_operator_assembled(&plan) {
                Ok(op) => {
                    crate::cuda_report::record_gpu(
                        "bem-dense",
                        format!("device-assembled n={} adjoint={adjoint}", plan.n),
                    );
                    return Ok(op);
                }
                Err(e) => {
                    crate::cuda_report::record_cpu_fallback(
                        "bem-dense",
                        format!("device assembly failed: {e}; host assembly used"),
                    );
                }
            }
        }
        let (mat_re, mat_im) = self.dense_matrix(k, adjoint);
        let n = self.elements.len();
        let op = rt.bem_dense_operator(&mat_re, &mat_im, n)?;
        // The host-filled operator still executes on the device; record the stage so
        // the CUDA report distinguishes "host assembly uploaded" from "never used".
        #[cfg(test)]
        let silent = bem_dense_stage_silent_sabotage();
        #[cfg(not(test))]
        let silent = false;
        if !silent {
            crate::cuda_report::record_gpu(
                "bem-dense",
                format!("host-assembled n={n} adjoint={adjoint} uploaded to device"),
            );
        }
        Ok(op)
    }

    /// Host plan for the opt-in device dense assembly: the element arrays the
    /// kernel needs plus the exact solid-angle diagonal.
    #[cfg(feature = "cuda")]
    fn cuda_dense_assembly_plan(
        &self,
        k: f64,
        adjoint: bool,
    ) -> abras_cuda::bem_assemble::BemDenseAssemblyPlan {
        let n = self.elements.len();
        let mut cen = Vec::with_capacity(3 * n);
        let mut nrm = Vec::with_capacity(3 * n);
        let mut area = Vec::with_capacity(n);
        for e in &self.elements {
            cen.extend_from_slice(&e.centroid);
            nrm.extend_from_slice(&e.normal);
            area.push(e.area);
        }
        abras_cuda::bem_assemble::BemDenseAssemblyPlan {
            n,
            k,
            adjoint,
            diag: self.solid_angle_diag.clone(),
            cen,
            nrm,
            area,
        }
    }

    /// Assemble the row-major complex dense matrix `A` (or `A^T`) once. This is the
    /// only `O(n^2)` host work in the explicit CUDA path; it happens at operator
    /// construction, never per GMRES iteration.
    #[cfg(feature = "cuda")]
    fn dense_matrix(&self, k: f64, adjoint: bool) -> (Vec<f64>, Vec<f64>) {
        let n = self.elements.len();
        let mut mat_re = vec![0.0_f64; n * n];
        let mut mat_im = vec![0.0_f64; n * n];
        for i in 0..n {
            mat_re[i * n + i] = self.solid_angle_diag[i];
            let xi = self.elements[i].centroid;
            for (j, ej) in self.elements.iter().enumerate() {
                if i == j {
                    continue;
                }
                let coeff = helmholtz_dgreen_dny(k, xi, ej.centroid, ej.normal).scale(-ej.area);
                let idx = if !adjoint { i * n + j } else { j * n + i };
                mat_re[idx] = coeff.re;
                mat_im[idx] = coeff.im;
            }
        }
        (mat_re, mat_im)
    }

    /// Exact BEM matrix-vector product with optional CUDA GPU offload (`bem_matvec.cu`),
    /// falling back bit-identically to [`Self::matvec_exact`] on CPU-only hosts.
    ///
    /// A requested offload (`use_cuda = true`) is never silent: the GPU dispatch is
    /// recorded under `"bem-matvec"`, and a fallback records the reason it ran on
    /// the CPU. `use_cuda = false` records nothing, because no offload was
    /// requested. Sabotage (`ABRAS_SABOTAGE_BEM_MATVEC_SILENT_FALLBACK=1`, test
    /// builds only) restores the pre-fix silent fallback, so
    /// `matvec_exact_with_cuda_records_its_fallback` turns red.
    pub fn matvec_exact_with_cuda(
        &self,
        k: f64,
        x: &[Complex],
        adjoint: bool,
        use_cuda: bool,
    ) -> Vec<Complex> {
        #[cfg(feature = "cuda")]
        if use_cuda {
            // Test-only forced failure: makes the fallback deterministic on a
            // healthy GPU, so the recording is exercised on every host.
            #[cfg(test)]
            let forced = BEM_MATVEC_FORCE_CUDA_ERROR.with(std::cell::Cell::get);
            #[cfg(not(test))]
            let forced = false;
            let outcome: std::result::Result<Vec<Complex>, String> = if forced {
                Err("synthetic CUDA matvec failure (test-only forced error)".to_string())
            } else if let Some(rt) = crate::blackwell::shared_cuda_runtime() {
                self.matvec_exact_on_cuda(&rt, k, x, adjoint)
            } else {
                Err("CUDA runtime unavailable".to_string())
            };
            match outcome {
                Ok(y) => {
                    crate::cuda_report::record_gpu(
                        "bem-matvec",
                        format!(
                            "dense-exact matvec n={} adjoint={adjoint} (GPU)",
                            self.elements.len()
                        ),
                    );
                    return y;
                }
                Err(reason) => {
                    #[cfg(test)]
                    let silent = bem_matvec_silent_fallback_sabotage();
                    #[cfg(not(test))]
                    let silent = false;
                    if !silent {
                        crate::cuda_report::record_cpu_fallback(
                            "bem-matvec",
                            format!("{reason}; CPU matvec_exact used"),
                        );
                    }
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        if use_cuda {
            #[cfg(test)]
            let silent = bem_matvec_silent_fallback_sabotage();
            #[cfg(not(test))]
            let silent = false;
            if !silent {
                crate::cuda_report::record_cpu_fallback(
                    "bem-matvec",
                    "CUDA feature not compiled in; CPU matvec_exact used",
                );
            }
        }
        self.matvec_exact(k, x, adjoint)
    }

    /// Return the cached translation plan for `(k, degree)`, building it on first use.
    fn fmm_plan(&self, k: f64, p: usize) -> std::sync::Arc<FmmMultipolePlan> {
        let key = k.to_bits();
        let mut guard = match self.fmm_plan_cache.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(cache) = guard.as_ref()
            && cache.k_bits == key
            && cache.p == p
        {
            return cache.plan.clone();
        }
        let plan = std::sync::Arc::new(FmmMultipolePlan::build(self, k, p));
        *guard = Some(FmmPlanCache {
            k_bits: key,
            p,
            plan: plan.clone(),
        });
        plan
    }

    /// Forward multipole FMM application: P2M, M2M, M2L, L2L, L2P plus the exact
    /// near field and solid-angle diagonal.
    fn fmm_multipole_apply_forward(
        &self,
        plan: &FmmMultipolePlan,
        k: f64,
        x: &[Complex],
    ) -> Vec<Complex> {
        let nodes = &self.octree.nodes;
        let t = &plan.tables;
        let p = t.p;
        let kl = t.low.len();
        let nn = nodes.len();
        let n = self.elements.len();

        // P2M: M_c[a] = sum_j (-(x_j - c))^a A_j x_j n_j.
        let mut moments = vec![[Complex::ZERO; 3]; nn * kl];
        for (nid, node) in nodes.iter().enumerate() {
            if !node.children.is_empty() {
                continue;
            }
            let base = nid * kl;
            for &j in &node.indices {
                let ej = &self.elements[j];
                let d = v3_sub(ej.centroid, node.center);
                let px: Vec<f64> = (0..=p).map(|a| d[0].powi(a as i32)).collect();
                let py: Vec<f64> = (0..=p).map(|a| d[1].powi(a as i32)).collect();
                let pz: Vec<f64> = (0..=p).map(|a| d[2].powi(a as i32)).collect();
                let w = [
                    x[j].scale(ej.area * ej.normal[0]),
                    x[j].scale(ej.area * ej.normal[1]),
                    x[j].scale(ej.area * ej.normal[2]),
                ];
                for (gi, g) in t.low.iter().enumerate() {
                    let mut pw = px[g[0]] * py[g[1]] * pz[g[2]];
                    if (g[0] + g[1] + g[2]) % 2 == 1 {
                        pw = -pw;
                    }
                    cvec3_add_scaled(&mut moments[base + gi], w, pw);
                }
            }
        }

        // M2M upward pass (children have larger pre-order ids than their parent).
        for nid in (0..nn).rev() {
            let node = &nodes[nid];
            for &ch in &node.children {
                let pb = nid * kl;
                let cb = ch * kl;
                for &(out, inp, coef) in &plan.m2m[ch] {
                    let v = moments[cb + inp as usize];
                    cvec3_add_scaled(&mut moments[pb + out as usize], v, coef);
                }
            }
        }

        // M2L: L_t[g] = sum_a (1/a!) M_s[a] . T_{a+g}(c_t - c_s).
        let mut local = vec![Complex::ZERO; nn * kl];
        for pair in &plan.pairs {
            let mb = pair.source as usize * kl;
            let lb = pair.target as usize * kl;
            for (gi, g) in t.low.iter().enumerate() {
                let mut acc = Complex::ZERO;
                for (ai, a) in t.low.iter().enumerate() {
                    let hi = t.high_index([a[0] + g[0], a[1] + g[1], a[2] + g[2]]);
                    let dot = cvec3_dot(moments[mb + ai], pair.kernel[hi]);
                    acc = acc.add(dot.scale(1.0 / t.low_fact[ai]));
                }
                local[lb + gi] = local[lb + gi].add(acc);
            }
        }

        // L2L downward pass (parent ids precede child ids).
        for (nid, node) in nodes.iter().enumerate() {
            for &ch in &node.children {
                let pb = nid * kl;
                let cb = ch * kl;
                for &(out, inp, coef) in &plan.l2l[ch] {
                    let v = local[pb + inp as usize];
                    local[cb + out as usize] = local[cb + out as usize].add(v.scale(coef));
                }
            }
        }

        // Diagonal + L2P.
        let mut y = vec![Complex::ZERO; n];
        for (i, yi) in y.iter_mut().enumerate() {
            *yi = x[i].scale(self.solid_angle_diag[i]);
        }
        for (nid, node) in nodes.iter().enumerate() {
            if !node.children.is_empty() {
                continue;
            }
            let lb = nid * kl;
            for &i in &node.indices {
                let s = v3_sub(self.elements[i].centroid, node.center);
                let px: Vec<f64> = (0..=p).map(|a| s[0].powi(a as i32)).collect();
                let py: Vec<f64> = (0..=p).map(|a| s[1].powi(a as i32)).collect();
                let pz: Vec<f64> = (0..=p).map(|a| s[2].powi(a as i32)).collect();
                let mut acc = Complex::ZERO;
                for (gi, g) in t.low.iter().enumerate() {
                    let pw = px[g[0]] * py[g[1]] * pz[g[2]] / t.low_fact[gi];
                    acc = acc.add(local[lb + gi].scale(pw));
                }
                y[i] = y[i].add(acc);
            }
        }

        // Exact near field over the leaf interaction pairs.
        for &(tn, sn) in &plan.near {
            for &i in &nodes[tn as usize].indices {
                let xi = self.elements[i].centroid;
                for &j in &nodes[sn as usize].indices {
                    if i == j {
                        continue;
                    }
                    let ej = &self.elements[j];
                    let coeff = helmholtz_dgreen_dny(k, xi, ej.centroid, ej.normal).scale(-ej.area);
                    y[i] = y[i].add(coeff.mul(x[j]));
                }
            }
        }
        y
    }

    /// Exact algebraic transpose of [`Self::fmm_multipole_apply_forward`]: the
    /// transposed stages are applied in reverse order with the same coefficient
    /// tables, which is the bilinear-adjoint identity
    /// `<x, A y> == <A^T x, y>` up to floating-point summation order.
    fn fmm_multipole_apply_adjoint(
        &self,
        plan: &FmmMultipolePlan,
        k: f64,
        x: &[Complex],
    ) -> Vec<Complex> {
        let nodes = &self.octree.nodes;
        let t = &plan.tables;
        let p = t.p;
        let kl = t.low.len();
        let nn = nodes.len();
        let n = self.elements.len();

        let mut y = vec![Complex::ZERO; n];
        for (i, yi) in y.iter_mut().enumerate() {
            *yi = x[i].scale(self.solid_angle_diag[i]);
        }

        // Near-field transpose: y[j] += K_ij x[i].
        for &(tn, sn) in &plan.near {
            for &i in &nodes[tn as usize].indices {
                let xi = self.elements[i].centroid;
                for &j in &nodes[sn as usize].indices {
                    if i == j {
                        continue;
                    }
                    let ej = &self.elements[j];
                    let coeff = helmholtz_dgreen_dny(k, xi, ej.centroid, ej.normal).scale(-ej.area);
                    y[j] = y[j].add(coeff.mul(x[i]));
                }
            }
        }

        // L2P^T: L_leaf[g] = sum_i x_i s_i^g / g!.
        let mut local = vec![Complex::ZERO; nn * kl];
        for (nid, node) in nodes.iter().enumerate() {
            if !node.children.is_empty() {
                continue;
            }
            let lb = nid * kl;
            for &i in &node.indices {
                let s = v3_sub(self.elements[i].centroid, node.center);
                let px: Vec<f64> = (0..=p).map(|a| s[0].powi(a as i32)).collect();
                let py: Vec<f64> = (0..=p).map(|a| s[1].powi(a as i32)).collect();
                let pz: Vec<f64> = (0..=p).map(|a| s[2].powi(a as i32)).collect();
                for (gi, g) in t.low.iter().enumerate() {
                    let pw = px[g[0]] * py[g[1]] * pz[g[2]] / t.low_fact[gi];
                    local[lb + gi] = local[lb + gi].add(x[i].scale(pw));
                }
            }
        }

        // L2L^T: children before parents.
        for nid in (0..nn).rev() {
            for &ch in &nodes[nid].children {
                let pb = nid * kl;
                let cb = ch * kl;
                for &(out, inp, coef) in &plan.l2l[ch] {
                    let v = local[cb + out as usize];
                    local[pb + inp as usize] = local[pb + inp as usize].add(v.scale(coef));
                }
            }
        }

        // M2L^T: Mhat_s[a] += sum_g (1/a!) T_{a+g} . Lhat_t[g].
        let mut mhat = vec![[Complex::ZERO; 3]; nn * kl];
        for pair in &plan.pairs {
            let lb = pair.target as usize * kl;
            let mb = pair.source as usize * kl;
            for (ai, a) in t.low.iter().enumerate() {
                let mut acc = [Complex::ZERO; 3];
                for (gi, g) in t.low.iter().enumerate() {
                    let hi = t.high_index([a[0] + g[0], a[1] + g[1], a[2] + g[2]]);
                    cvec3_add_mul(&mut acc, pair.kernel[hi], local[lb + gi]);
                }
                cvec3_add_scaled(&mut mhat[mb + ai], acc, 1.0 / t.low_fact[ai]);
            }
        }

        // M2M^T: parents before children.
        for (nid, node) in nodes.iter().enumerate() {
            for &ch in &node.children {
                let pb = nid * kl;
                let cb = ch * kl;
                for &(out, inp, coef) in &plan.m2m[ch] {
                    let v = mhat[pb + out as usize];
                    cvec3_add_scaled(&mut mhat[cb + inp as usize], v, coef);
                }
            }
        }

        // P2M^T: y[j] += A_j n_j . sum_a (-delta_j)^a Mhat_leaf[a].
        for (nid, node) in nodes.iter().enumerate() {
            if !node.children.is_empty() {
                continue;
            }
            let base = nid * kl;
            for &j in &node.indices {
                let ej = &self.elements[j];
                let d = v3_sub(ej.centroid, node.center);
                let px: Vec<f64> = (0..=p).map(|a| d[0].powi(a as i32)).collect();
                let py: Vec<f64> = (0..=p).map(|a| d[1].powi(a as i32)).collect();
                let pz: Vec<f64> = (0..=p).map(|a| d[2].powi(a as i32)).collect();
                let mut acc = [Complex::ZERO; 3];
                for (gi, g) in t.low.iter().enumerate() {
                    let mut pw = px[g[0]] * py[g[1]] * pz[g[2]];
                    if (g[0] + g[1] + g[2]) % 2 == 1 {
                        pw = -pw;
                    }
                    cvec3_add_scaled(&mut acc, mhat[base + gi], pw);
                }
                let dot = acc[0]
                    .scale(ej.normal[0])
                    .add(acc[1].scale(ej.normal[1]))
                    .add(acc[2].scale(ej.normal[2]));
                y[j] = y[j].add(dot.scale(ej.area));
            }
        }
        y
    }

    /// Degree-`p` multipole Helmholtz FMM matrix-vector product
    /// `y = (0.5 I - K) x` (forward) or `y = (0.5 I - K)^T x` (adjoint).
    ///
    /// The expansion, translation kernels and transpose construction are
    /// documented on [`FmmDegreeTables`] / [`fmm_kernel_taylor`]. `degree` is
    /// clamped to at least 1; degree 3 is the default and the minimum certified
    /// by the accuracy tests below. The geometry plan is cached per `(k, degree)`
    /// inside the solver, so only the first call at a new wavenumber pays the
    /// kernel-tensor build.
    ///
    /// Accuracy (measured, 128-element sphere, leaf cap 8, `theta` 0.35 with the
    /// two-radius multipole MAC, relative L2 against [`Self::matvec_exact`] at
    /// `k a = 0.5 / 1.5 / 3.0`): degree 3 `2.7e-4 / 3.0e-4 / 8.1e-4`, degree 6
    /// `6.6e-6 / 7.0e-6 / 8.6e-6`. The documented budget is relative L2 `< 2e-3`
    /// over that band at degree >= 3; the test also asserts degree 6 is strictly
    /// more accurate than degree 3 and that the error grows as `theta` is loosened.
    pub fn matvec_fmm_with_degree(
        &self,
        k: f64,
        x: &[Complex],
        adjoint: bool,
        degree: usize,
    ) -> Vec<Complex> {
        let p = degree.max(1);
        #[cfg(test)]
        let p = if fmm_sabotage_p1_only() { 1 } else { p };
        let plan = self.fmm_plan(k, p);
        if adjoint {
            self.fmm_multipole_apply_adjoint(&plan, k, x)
        } else {
            self.fmm_multipole_apply_forward(&plan, k, x)
        }
    }

    /// Multipole FMM matrix-vector product at the solver's configured degree
    /// ([`Self::fmm_degree`], default 3). Forward or exact algebraic transpose.
    pub fn matvec_fmm(&self, k: f64, x: &[Complex], adjoint: bool) -> Vec<Complex> {
        self.matvec_fmm_with_degree(k, x, adjoint, self.fmm_degree)
    }

    /// Apply one selected non-ACA operator. This is the single dispatch point
    /// shared by the GMRES loop and the operator tests, so the policy's recorded
    /// choice and the arithmetic it runs cannot drift apart.
    ///
    /// Sabotage (tests only): `ABRAS_SABOTAGE_BEM_FMM_MULTIPOLE_AS_P1=1` forces
    /// [`BemOperator::FmmMultipole`] back to the p=1 operator, so a test that
    /// gates multipole accuracy against the exact dense operator turns red.
    fn matvec_selected(
        &self,
        operator: BemOperator,
        k: f64,
        x: &[Complex],
        adjoint: bool,
    ) -> Vec<Complex> {
        match operator {
            BemOperator::DenseExact => self.matvec_exact(k, x, adjoint),
            BemOperator::AcaHMatrix => {
                unreachable!("the ACA operator is built and applied by the caller")
            }
            BemOperator::FmmDipoleP1 => self.matvec_fmm_dipole_p1(k, x, adjoint),
            BemOperator::FmmMultipole => {
                #[cfg(test)]
                if fmm_multipole_as_p1_sabotage() {
                    return self.matvec_fmm_dipole_p1(k, x, adjoint);
                }
                self.matvec_fmm(k, x, adjoint)
            }
        }
    }

    /// Drop the cached multipole translation plan. Call after mutating
    /// [`Self::octree`]; the plan depends on the tree geometry, not just `(k, degree)`.
    pub fn clear_fmm_plan_cache(&self) {
        match self.fmm_plan_cache.lock() {
            Ok(mut guard) => *guard = None,
            Err(poisoned) => *poisoned.into_inner() = None,
        }
    }

    /// Test-only diagnostics for the cached plan: `(admissible pairs, near leaf
    /// pairs, octree nodes)`. Used by the multipole tests to prove the far field
    /// is non-empty and to report the measured interaction counts.
    #[cfg(test)]
    pub fn fmm_plan_stats(&self, k: f64, degree: usize) -> (usize, usize, usize) {
        let plan = self.fmm_plan(k, degree.max(1));
        (plan.pairs.len(), plan.near.len(), self.octree.node_count())
    }

    /// Octree-accelerated matrix-vector product `y = (0.5 I - K) x` (forward or adjoint)
    /// using a **p = 1, dipole-only** far field.
    ///
    /// Upward pass: one three-component dipole moment per node,
    /// `M_c = sum_{j in leaf} (-A_j x_j) n_j`, aggregated to the root. Far-field
    /// admissible clusters are evaluated as `grad G(x_i, c) . M_c`; there is no
    /// quadrupole, octupole, or spherical-harmonic translation term. Near-field
    /// leaves and the exact solid-angle diagonal are summed directly.
    ///
    /// Accuracy (measured, exact 2048-element sphere, `theta` 0.35, leaf 16,
    /// analytic Mie reference): HRTF-shape RMS error 0.059 dB at 500 Hz
    /// (`k a_leaf` 0.141), 0.245 dB at 1 kHz (0.282), 6.55 dB at 2 kHz (0.565),
    /// and 8.34 dB at 16 kHz (4.52), versus the exact dense operator's 0.69 dB at
    /// 16 kHz. The p=1 operator is therefore only certified below
    /// `k a_leaf <= 0.30`; [`Self::select_operator`] uses [`AcaHMatrix`] above that.
    /// Retained as the CUDA parity operator: [`BemOperator::FmmDipoleP1`] dispatches
    /// here and `build_cuda_fmm_plan` mirrors this exact arithmetic on the device.
    /// The multipole operator is [`Self::matvec_fmm`].
    pub fn matvec_fmm_dipole_p1(&self, k: f64, x: &[Complex], adjoint: bool) -> Vec<Complex> {
        let n = self.elements.len();
        if n <= 192 {
            return self.matvec_exact(k, x, adjoint);
        }
        if adjoint {
            // Exact transpose of the octree M2P interaction list preserves algebraic reciprocity!
            return self.matvec_fmm_adjoint(k, x);
        }

        let num_nodes = self.octree.nodes.len();
        // Per-node complex vector dipole moment: sum_{j in node} (-A_j * x_j) * n_j
        let mut dip_mom = vec![[Complex::ZERO; 3]; num_nodes];
        // Upward pass (P2M + M2M)
        for node_id in (0..num_nodes).rev() {
            let node = &self.octree.nodes[node_id];
            let mut m = [Complex::ZERO; 3];
            if node.children.is_empty() {
                for &j in &node.indices {
                    let w = x[j].scale(-self.elements[j].area);
                    let nj = self.elements[j].normal;
                    m[0] = m[0].add(w.scale(nj[0]));
                    m[1] = m[1].add(w.scale(nj[1]));
                    m[2] = m[2].add(w.scale(nj[2]));
                }
            } else {
                for &ch in &node.children {
                    for a in 0..3 {
                        m[a] = m[a].add(dip_mom[ch][a]);
                    }
                }
            }
            dip_mom[node_id] = m;
        }

        // Downward evaluation per target element
        let mut y = vec![Complex::ZERO; n];
        let mut stack = Vec::with_capacity(64);
        for i in 0..n {
            let xi = self.elements[i].centroid;
            let mut acc = x[i].scale(self.solid_angle_diag[i]);
            stack.clear();
            stack.push(0usize);
            while let Some(nid) = stack.pop() {
                let node = &self.octree.nodes[nid];
                let d = v3_sub(node.center, xi);
                let dist = v3_norm(d);
                if dist > 1e-9
                    && (node.radius / dist) < self.octree.theta
                    && node.children.len() > 1
                {
                    // Far-field admissible cluster: evaluate gradient of G(xi, center) dotted with dipole moment!
                    let kr = k * dist;
                    let e = Complex::new(kr.cos(), -kr.sin());
                    let scalar = Complex::new(-1.0, -kr)
                        .mul(e)
                        .scale(1.0 / (4.0 * PI * dist * dist * dist));
                    let dot_m = dip_mom[nid][0]
                        .scale(d[0])
                        .add(dip_mom[nid][1].scale(d[1]))
                        .add(dip_mom[nid][2].scale(d[2]));
                    acc = acc.add(scalar.mul(dot_m));
                } else if node.children.is_empty() {
                    for &j in &node.indices {
                        if i == j {
                            continue;
                        }
                        let ej = &self.elements[j];
                        let coeff =
                            helmholtz_dgreen_dny(k, xi, ej.centroid, ej.normal).scale(-ej.area);
                        acc = acc.add(coeff.mul(x[j]));
                    }
                } else {
                    for &ch in &node.children {
                        stack.push(ch);
                    }
                }
            }
            y[i] = acc;
        }
        y
    }

    /// Exact algebraic transpose of `matvec_fmm_dipole_p1` (`A_fmm^T * x`): the same octree,
    /// admissibility rule, dipole moments and far-cluster scalars are accumulated
    /// into the transposed slots, so the forward and adjoint approximations are
    /// transposes of one another by construction (not two independent truncations).
    fn matvec_fmm_adjoint(&self, k: f64, x: &[Complex]) -> Vec<Complex> {
        let n = self.elements.len();
        let num_nodes = self.octree.nodes.len();
        let mut y = vec![Complex::ZERO; n];
        for i in 0..n {
            y[i] = x[i].scale(self.solid_angle_diag[i]);
        }
        let mut node_adj_grad = vec![[Complex::ZERO; 3]; num_nodes];
        let mut stack = Vec::with_capacity(64);
        for (i, element) in self.elements.iter().enumerate() {
            let xi = element.centroid;
            let xi_val = x[i];
            stack.clear();
            stack.push(0usize);
            while let Some(nid) = stack.pop() {
                let node = &self.octree.nodes[nid];
                let d = v3_sub(node.center, xi);
                let dist = v3_norm(d);
                if dist > 1e-9
                    && (node.radius / dist) < self.octree.theta
                    && node.children.len() > 1
                {
                    let kr = k * dist;
                    let e = Complex::new(kr.cos(), -kr.sin());
                    let scalar = Complex::new(-1.0, -kr)
                        .mul(e)
                        .scale(1.0 / (4.0 * PI * dist * dist * dist))
                        .mul(xi_val);
                    for a in 0..3 {
                        node_adj_grad[nid][a] = node_adj_grad[nid][a].add(scalar.scale(d[a]));
                    }
                } else if node.children.is_empty() {
                    for &j in &node.indices {
                        if i == j {
                            continue;
                        }
                        let ej = &self.elements[j];
                        let coeff =
                            helmholtz_dgreen_dny(k, xi, ej.centroid, ej.normal).scale(-ej.area);
                        y[j] = y[j].add(coeff.mul(xi_val));
                    }
                } else {
                    for &ch in &node.children {
                        stack.push(ch);
                    }
                }
            }
        }
        // Downward push of adjoint local field (L2L + L2P)
        for nid in 0..num_nodes {
            let g = node_adj_grad[nid];
            let node = &self.octree.nodes[nid];
            if node.children.is_empty() {
                for &j in &node.indices {
                    let ej = &self.elements[j];
                    let contrib = g[0]
                        .scale(ej.normal[0])
                        .add(g[1].scale(ej.normal[1]))
                        .add(g[2].scale(ej.normal[2]))
                        .scale(-ej.area);
                    y[j] = y[j].add(contrib);
                }
            } else {
                for &ch in &node.children {
                    for a in 0..3 {
                        node_adj_grad[ch][a] = node_adj_grad[ch][a].add(g[a]);
                    }
                }
            }
        }
        y
    }

    /// Build the host-side FMM interaction plan for one `(k, adjoint)` solve.
    ///
    /// The octree, admissibility test, leaf rule, dipole moments, near coefficients and
    /// far cluster scalars are identical to [`Self::matvec_fmm_dipole_p1`] / [`Self::matvec_fmm_adjoint`];
    /// only the per-iteration arithmetic moves to the device. For the adjoint everything is
    /// bucketed per node / per source in ascending target order, which is the order in which
    /// the CPU adjoint outer loop accumulates each destination. Below 193 elements the CPU
    /// matvec returns the exact dense operator, so the solve seam builds the dense device
    /// operator instead of calling this function.
    #[cfg(feature = "cuda")]
    fn build_cuda_fmm_plan(&self, k: f64, adjoint: bool) -> abras_cuda::BemFmmPlan {
        let n = self.elements.len();
        let nodes = &self.octree.nodes;
        let node_count = nodes.len();

        // Depth levels (root first). Node ids are pre-order, so every child is deeper.
        let mut levels: Vec<Vec<i32>> = Vec::new();
        let mut frontier: Vec<usize> = vec![0];
        while !frontier.is_empty() {
            levels.push(frontier.iter().map(|&x| x as i32).collect());
            let mut next = Vec::new();
            for &nid in &frontier {
                next.extend(nodes[nid].children.iter().copied());
            }
            frontier = next;
        }
        let max_level = levels.len().saturating_sub(1);
        let mut level_offsets = Vec::with_capacity(levels.len() + 1);
        let mut level_nodes = Vec::with_capacity(node_count);
        level_offsets.push(0i32);
        for level in &levels {
            level_nodes.extend_from_slice(level);
            level_offsets.push(level_nodes.len() as i32);
        }

        // Flattened octree adjacency + leaf source lists (CPU insertion order).
        let mut child_start = Vec::with_capacity(node_count + 1);
        let mut children = Vec::new();
        let mut leaf_start = Vec::with_capacity(node_count + 1);
        let mut leaf_src = Vec::new();
        let mut src_leaf = vec![-1i32; n];
        for (nid, node) in nodes.iter().enumerate() {
            child_start.push(children.len() as i32);
            children.extend(node.children.iter().map(|&c| c as i32));
            leaf_start.push(leaf_src.len() as i32);
            if node.children.is_empty() {
                for &j in &node.indices {
                    leaf_src.push(j as i32);
                    src_leaf[j] = nid as i32;
                }
            }
        }
        child_start.push(children.len() as i32);
        leaf_start.push(leaf_src.len() as i32);

        let mut src_scale = Vec::with_capacity(n);
        let mut src_nx = Vec::with_capacity(n);
        let mut src_ny = Vec::with_capacity(n);
        let mut src_nz = Vec::with_capacity(n);
        for e in &self.elements {
            src_scale.push(-e.area);
            src_nx.push(e.normal[0]);
            src_ny.push(e.normal[1]);
            src_nz.push(e.normal[2]);
        }

        let mut plan = abras_cuda::BemFmmPlan {
            n,
            node_count,
            max_level,
            diag: self.solid_angle_diag.clone(),
            src_scale,
            src_nx,
            src_ny,
            src_nz,
            src_leaf,
            child_start,
            children,
            leaf_start,
            leaf_src,
            level_offsets,
            level_nodes,
            ..Default::default()
        };

        if !adjoint {
            let mut fwd_start = Vec::with_capacity(n + 1);
            let mut fwd_kind = Vec::new();
            let mut fwd_index = Vec::new();
            let mut fwd_a = Vec::new();
            let mut fwd_b = Vec::new();
            let mut fwd_dx = Vec::new();
            let mut fwd_dy = Vec::new();
            let mut fwd_dz = Vec::new();
            fwd_start.push(0i32);
            for i in 0..n {
                let xi = self.elements[i].centroid;
                walk_fmm_interactions(&self.octree, &self.elements, k, i, xi, &mut |visit| {
                    match visit {
                        FmmInteraction::Far { node, d, dist } => {
                            let kr = k * dist;
                            let e = Complex::new(kr.cos(), -kr.sin());
                            let scalar = Complex::new(-1.0, -kr)
                                .mul(e)
                                .scale(1.0 / (4.0 * PI * dist * dist * dist));
                            fwd_kind.push(1);
                            fwd_index.push(node as i32);
                            fwd_a.push(scalar.re);
                            fwd_b.push(scalar.im);
                            fwd_dx.push(d[0]);
                            fwd_dy.push(d[1]);
                            fwd_dz.push(d[2]);
                        }
                        FmmInteraction::Near { j, coeff } => {
                            fwd_kind.push(0);
                            fwd_index.push(j as i32);
                            fwd_a.push(coeff.re);
                            fwd_b.push(coeff.im);
                            fwd_dx.push(0.0);
                            fwd_dy.push(0.0);
                            fwd_dz.push(0.0);
                        }
                    }
                });
                fwd_start.push(fwd_kind.len() as i32);
            }
            plan.fwd_start = fwd_start;
            plan.fwd_kind = fwd_kind;
            plan.fwd_index = fwd_index;
            plan.fwd_a = fwd_a;
            plan.fwd_b = fwd_b;
            plan.fwd_dx = fwd_dx;
            plan.fwd_dy = fwd_dy;
            plan.fwd_dz = fwd_dz;
        } else {
            // Adjacent near / far lists bucketed by destination. Targets are visited in
            // ascending order, so each bucket ends up in the CPU accumulation order.
            let mut src_buckets: Vec<Vec<(i32, f64, f64)>> = vec![Vec::new(); n];
            let mut node_buckets: Vec<Vec<AdjNodeEntry>> = vec![Vec::new(); node_count];
            for i in 0..n {
                let xi = self.elements[i].centroid;
                walk_fmm_interactions(&self.octree, &self.elements, k, i, xi, &mut |visit| {
                    match visit {
                        FmmInteraction::Far { node, d, dist } => {
                            let kr = k * dist;
                            let e = Complex::new(kr.cos(), -kr.sin());
                            let scalar = Complex::new(-1.0, -kr)
                                .mul(e)
                                .scale(1.0 / (4.0 * PI * dist * dist * dist));
                            node_buckets[node]
                                .push((i as i32, scalar.re, scalar.im, d[0], d[1], d[2]));
                        }
                        FmmInteraction::Near { j, coeff } => {
                            src_buckets[j].push((i as i32, coeff.re, coeff.im));
                        }
                    }
                });
            }
            let (adj_src_start, src_flat) = flatten_indexed(&src_buckets);
            let (adj_node_start, node_flat) = flatten_indexed(&node_buckets);
            plan.adj_src_start = adj_src_start;
            plan.adj_src_i = src_flat.iter().map(|e| e.0).collect();
            plan.adj_src_cr = src_flat.iter().map(|e| e.1).collect();
            plan.adj_src_ci = src_flat.iter().map(|e| e.2).collect();
            plan.adj_node_start = adj_node_start;
            plan.adj_node_i = node_flat.iter().map(|e| e.0).collect();
            plan.adj_node_sr = node_flat.iter().map(|e| e.1).collect();
            plan.adj_node_si = node_flat.iter().map(|e| e.2).collect();
            plan.adj_node_dx = node_flat.iter().map(|e| e.3).collect();
            plan.adj_node_dy = node_flat.iter().map(|e| e.4).collect();
            plan.adj_node_dz = node_flat.iter().map(|e| e.5).collect();
        }
        plan
    }

    /// Solve `(0.5 I - K) x = rhs` (or `A^T x = rhs`) using Diagonal-Preconditioned
    /// Restarted Complex GMRES, optionally adding the Hermitian CHIEF penalty
    /// `alpha * C^H C` (forward) or its exact algebraic transpose `alpha * C^T conj(C)`
    /// (adjoint).
    ///
    /// `use_fmm = false` forces the exact dense reference operator. `use_fmm = true`
    /// **permits** an accelerated operator and lets [`Self::select_operator`] choose
    /// dense, ACA H-matrix, or p=1 FMM by the measured error budget; the choice never
    /// silently exceeds the policy target. The chosen operator is appended to
    /// [`operator_choice_log`].
    pub fn solve_gmres(
        &self,
        k: f64,
        rhs: &[Complex],
        adjoint: bool,
        use_fmm: bool,
        tol: f64,
        max_iters: usize,
    ) -> Vec<Complex> {
        self.solve_gmres_with_chief(k, rhs, adjoint, use_fmm, tol, max_iters, 0.0, &[])
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_gmres_with_chief(
        &self,
        k: f64,
        rhs: &[Complex],
        adjoint: bool,
        use_fmm: bool,
        tol: f64,
        max_iters: usize,
        chief_alpha: f64,
        chief_mat: &[Vec<Complex>],
    ) -> Vec<Complex> {
        self.solve_gmres_with_chief_cuda(
            k,
            rhs,
            adjoint,
            use_fmm,
            tol,
            max_iters,
            chief_alpha,
            chief_mat,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_gmres_with_chief_cuda(
        &self,
        k: f64,
        rhs: &[Complex],
        adjoint: bool,
        use_fmm: bool,
        tol: f64,
        max_iters: usize,
        chief_alpha: f64,
        chief_mat: &[Vec<Complex>],
        use_cuda: bool,
    ) -> Vec<Complex> {
        self.solve_gmres_with_chief_cuda_impl(
            k,
            rhs,
            adjoint,
            use_fmm,
            tol,
            max_iters,
            chief_alpha,
            chief_mat,
            use_cuda,
            &BemOperatorPolicy::default(),
            None,
            None,
        )
        .0
    }

    /// Core GMRES solve returning the operator choice it used. `forced` selects a
    /// diagnostic operator regardless of policy; production passes `None`.
    #[allow(clippy::too_many_arguments)]
    fn solve_gmres_with_chief_cuda_impl(
        &self,
        k: f64,
        rhs: &[Complex],
        adjoint: bool,
        use_fmm: bool,
        tol: f64,
        max_iters: usize,
        chief_alpha: f64,
        chief_mat: &[Vec<Complex>],
        use_cuda: bool,
        policy: &BemOperatorPolicy,
        forced: Option<BemOperator>,
        report: Option<&mut GmresReport>,
    ) -> (Vec<Complex>, BemOperatorChoice) {
        let n = rhs.len();
        let mut report = report;
        if let Some(rep) = report.as_deref_mut() {
            rep.max_iters = max_iters;
            rep.tol = tol;
        }
        let inv_diag: Vec<f64> = self
            .solid_angle_diag
            .iter()
            .map(|&d| if d.abs() > 1e-9 { 1.0 / d } else { 2.0 })
            .collect();

        let choice = match forced {
            Some(operator) => self.operator_choice_for(k, operator, policy),
            None if use_fmm => self.select_operator(k, policy),
            None => self.dense_operator_choice(k, policy),
        };
        // Record every solve, accelerated or dense, so a caller can always audit
        // which operator ran and the measured/estimated error behind it.
        record_operator_choice(&choice);
        // The ACA operator is built once per solve and reused by every GMRES
        // iteration. Its CUDA plan carries the same block factors and exact near-field
        // coefficients, so a `--cuda` request runs the ACA kernels on the device; a
        // device build failure is reported as a CPU fallback rather than silently
        // switching to the dense/FMM kernel.
        let aca_op = if choice.operator == BemOperator::AcaHMatrix {
            Some(self.build_aca_operator(k, &policy.aca))
        } else {
            None
        };

        // Preconditioner: scalar Jacobi by default; block Jacobi (exact
        // within-leaf near-field blocks, CHIEF diagonal included) when the
        // policy asks for it and the ACA operator is the one being applied.
        let precond = match (policy.preconditioner, aca_op.as_ref()) {
            (BemPreconditioner::BlockJacobi, Some(op)) => {
                #[cfg(test)]
                let identity =
                    BLOCK_JACOBI_IDENTITY_SABOTAGE.load(std::sync::atomic::Ordering::Relaxed);
                #[cfg(not(test))]
                let identity = false;
                Precond::Block(BlockJacobi::build(
                    op,
                    chief_mat,
                    chief_alpha,
                    identity,
                    adjoint,
                ))
            }
            _ => Precond::Diagonal(inv_diag.clone()),
        };

        // Build the cached zero-FMA CUDA operator ONCE for this `(solver, k, adjoint)`
        // solve: the dense matrix, the FMM interaction plan, or the ACA factors and
        // lists are uploaded here and every GMRES iteration only ships the `2n` vector
        // components. The device operator is the same one the policy selected on the CPU.
        #[cfg(feature = "cuda")]
        let mut cuda_op: Option<abras_cuda::CudaBemOperator> = if use_cuda {
            #[cfg(test)]
            let small_mesh_fallback = !bem_fmm_small_mesh_sabotage();
            #[cfg(not(test))]
            let small_mesh_fallback = true;
            // No device multipole kernel exists. Record the host fallback
            // explicitly instead of mirroring a different (p=1) octree on the
            // device and silently diverging from the operator the policy chose.
            let built = if choice.operator == BemOperator::FmmMultipole {
                crate::cuda_report::record_cpu_fallback(
                    "bem-matvec",
                    "no CUDA multipole kernel; host FMM runs",
                );
                None
            } else {
                crate::blackwell::shared_cuda_runtime().map(|rt| match choice.operator {
                    BemOperator::FmmMultipole => {
                        unreachable!("multipole has no device kernel; guarded above")
                    }
                    BemOperator::AcaHMatrix => {
                        let plan = aca_op
                            .as_ref()
                            .expect("ACA operator must be built for the selected operator")
                            .build_cuda_plan(adjoint);
                        rt.bem_aca_operator(&plan)
                    }
                    BemOperator::FmmDipoleP1 if n <= 192 && small_mesh_fallback => {
                        // `matvec_fmm_dipole_p1` returns the exact dense operator at
                        // this size; the device must mirror that fallback instead of
                        // running an octree approximation the CPU never applies.
                        self.dense_operator_on_cuda(rt.as_ref(), k, adjoint)
                    }
                    BemOperator::FmmDipoleP1 => {
                        let plan = self.build_cuda_fmm_plan(k, adjoint);
                        rt.bem_fmm_operator(&plan, adjoint)
                    }
                    BemOperator::DenseExact => self.dense_operator_on_cuda(rt.as_ref(), k, adjoint),
                })
            };
            let stage = if choice.operator == BemOperator::AcaHMatrix {
                "bem-aca"
            } else {
                "bem-matvec"
            };
            match built {
                Some(Ok(op)) => Some(op),
                Some(Err(e)) => {
                    crate::cuda_report::record_cpu_fallback(stage, e);
                    None
                }
                None => {
                    crate::cuda_report::record_cpu_fallback(stage, "CUDA runtime unavailable");
                    None
                }
            }
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        {
            let _ = use_cuda;
        }

        // Device-resident GMRES (`CUDA_PERF_PLAN` §3 Part A): x, r, w, the operator
        // output and the whole Arnoldi basis stay on the device; only dot products,
        // squared norms and the h column cross PCIe per iteration. Eligibility:
        //   - a device-resident operator was built for this `(solver, k, adjoint)`;
        //   - the preconditioner is the scalar diagonal. Block Jacobi keeps the host
        //     loop unchanged, because its per-block LU factors are host state that a
        //     device solve cannot apply;
        //   - the operator is not the ACA H-matrix. That solve carries a documented
        //     BIT-EXACT CPU/GPU contract (`cuda_aca_solve_records_the_gpu_kernel_...`),
        //     and a device MGS reduction necessarily changes the summation
        //     association, so the host loop remains the only bit-exact implementation;
        //   - the iteration cap is positive (a zero cap needs no solve);
        //   - the engine is opted in with `ABRAS_BEM_DEVICE_GMRES=1`. It is off by
        //     default because it does not beat the host loop on the measured GPU
        //     (`cuda_bem_parity_tests::cuda_device_gmres_benchmark`): the fused
        //     single-CTA MGS is FP64-bound, and the host loop runs the same applies
        //     while doing MGS on every CPU core.
        #[cfg(feature = "cuda")]
        let device_gmres: Option<abras_cuda::GpuGmresResult> = {
            // The sabotage helper exists only in test builds; the false twin keeps
            // the eligibility expression identical in a cuda release build.
            #[cfg(test)]
            let any_precond = bem_gmres_eligible_any_precond_sabotage();
            #[cfg(not(test))]
            let any_precond = false;
            // Whole-gate and iteration-cap sabotage switches exist only in test
            // builds; the false twins keep the eligibility expression identical in
            // a cuda release build.
            #[cfg(test)]
            let any_eligible = bem_gmres_eligibility_sabotage();
            #[cfg(not(test))]
            let any_eligible = false;
            #[cfg(test)]
            let zero_cap_eligible = bem_gmres_eligible_zero_cap_sabotage();
            #[cfg(not(test))]
            let zero_cap_eligible = false;
            let eligible = any_eligible
                || ((max_iters > 0 || zero_cap_eligible)
                    && (any_precond
                        || matches!(policy.preconditioner, BemPreconditioner::Diagonal))
                    && choice.operator != BemOperator::AcaHMatrix
                    && !bem_force_host_gmres()
                    && bem_device_gmres_enabled());
            match (eligible, cuda_op.as_mut()) {
                (true, Some(op)) => {
                    let rhs_re: Vec<f64> = rhs.iter().map(|c| c.re).collect();
                    let rhs_im: Vec<f64> = rhs.iter().map(|c| c.im).collect();
                    let chief_re: Vec<Vec<f64>> = chief_mat
                        .iter()
                        .map(|row| row.iter().map(|c| c.re).collect())
                        .collect();
                    let chief_im: Vec<Vec<f64>> = chief_mat
                        .iter()
                        .map(|row| row.iter().map(|c| c.im).collect())
                        .collect();
                    let chief = if chief_alpha > 0.0 && !chief_mat.is_empty() {
                        Some(abras_cuda::GpuChiefMatrix {
                            re: &chief_re,
                            im: &chief_im,
                            adjoint,
                        })
                    } else {
                        None
                    };
                    let sabotage = if bem_device_gmres_sabotage() {
                        abras_cuda::GpuGmresSabotage::DropFirstUpdateTerm
                    } else {
                        abras_cuda::GpuGmresSabotage::None
                    };
                    // Same restart expression as the host loop below.
                    let device_restart = max_iters.clamp(8, policy.gmres_restart.max(8));
                    #[cfg(test)]
                    let forced_error = BEM_DEVICE_GMRES_FORCE_ERROR.with(|c| c.get());
                    #[cfg(not(test))]
                    let forced_error = false;
                    let attempt = if forced_error {
                        Err("forced device GMRES failure (test-only)".to_string())
                    } else {
                        // Counted before the entry point runs: a zero-cap call is
                        // rejected inside `bem_gmres_solve`, so a wrongly admitted
                        // solve must still be visible as an attempt.
                        #[cfg(test)]
                        note_bem_device_gmres_attempt();
                        op.bem_gmres_solve(
                            &rhs_re,
                            &rhs_im,
                            &inv_diag,
                            chief_alpha,
                            chief,
                            tol,
                            max_iters,
                            device_restart,
                            sabotage,
                        )
                    };
                    match attempt {
                        Ok(res) => {
                            note_bem_device_gmres_solve();
                            crate::cuda_report::record_gpu(
                                "bem-matvec",
                                format!(
                                    "n={n}, operator={} (GPU device GMRES, {} iters, \
                                     final ||r||/||rhs||={:.3e})",
                                    choice.operator.label(),
                                    res.iterations,
                                    res.final_unpreconditioned_residual
                                ),
                            );
                            Some(res)
                        }
                        Err(e) => {
                            #[cfg(test)]
                            let silent = bem_matvec_silent_fallback_sabotage();
                            #[cfg(not(test))]
                            let silent = false;
                            if !silent {
                                crate::cuda_report::record_cpu_fallback("bem-matvec", e);
                            }
                            None
                        }
                    }
                }
                _ => None,
            }
        };

        // A successful device solve completes the whole GMRES loop above, so the host
        // loop below is skipped entirely. The report fields carry the same semantics
        // the host loop records; the loud gate uses the device-measured raw residual.
        #[cfg(feature = "cuda")]
        if let Some(res) = device_gmres {
            let final_true_residual = res.final_true_residual;
            let final_unpreconditioned_residual = res.final_unpreconditioned_residual;
            let total_iters = res.iterations;
            if let Some(rep) = report.as_deref_mut() {
                rep.iterations = res.iterations;
                rep.estimates = res.estimates;
                rep.restart_residuals = res.restart_residuals;
                rep.final_true_residual = Some(final_true_residual);
                rep.final_unpreconditioned_residual = Some(final_unpreconditioned_residual);
            }
            if bem_gmres_loud_gate(final_unpreconditioned_residual) {
                if final_unpreconditioned_residual.is_finite() {
                    eprintln!(
                        "BEM GMRES NOT CONVERGED: final ||r||/||b||={final_unpreconditioned_residual:.3e} > \
                         {BEM_GMRES_LOUD_RESIDUAL:.1e} after {total_iters}/{max_iters} iterations \
                         (operator={}, n={n}, k={k:.6}, adjoint={adjoint}, \
                         preconditioned residual={final_true_residual:.3e})",
                        choice.operator.label()
                    );
                } else {
                    eprintln!(
                        "BEM GMRES NOT CONVERGED: final ||r||/||b|| is not finite \
                         ({final_unpreconditioned_residual}) after {total_iters}/{max_iters} iterations \
                         (operator={}, n={n}, k={k:.6}, adjoint={adjoint}, \
                         preconditioned residual={final_true_residual:.3e})",
                        choice.operator.label()
                    );
                }
            }
            let x: Vec<Complex> = res
                .x_re
                .iter()
                .zip(&res.x_im)
                .map(|(&re, &im)| Complex::new(re, im))
                .collect();
            return (x, choice);
        }

        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        // `apply_precond = false` returns the raw operator application, used for
        // the final unpreconditioned true residual that the loud gate reports.
        let mut matvec = |v: &[Complex], apply_precond: bool| -> Vec<Complex> {
            #[cfg(feature = "cuda")]
            let gpu_raw: Option<Vec<Complex>> = cuda_op.as_mut().and_then(|op| {
                let x_re: Vec<f64> = v.iter().map(|c| c.re).collect();
                let x_im: Vec<f64> = v.iter().map(|c| c.im).collect();
                // Test-only forced failure: exercises the failure-stage recording
                // on a healthy device.
                #[cfg(test)]
                let applied = if BEM_ACA_APPLY_FORCE_ERROR.with(std::cell::Cell::get)
                    && choice.operator == BemOperator::AcaHMatrix
                {
                    Err("synthetic ACA apply failure (test-only forced error)".to_string())
                } else {
                    op.apply(&x_re, &x_im)
                };
                #[cfg(not(test))]
                let applied = op.apply(&x_re, &x_im);
                match applied {
                    Ok((yr, yi)) => {
                        let detail = if choice.operator == BemOperator::AcaHMatrix {
                            format!(
                                "kernel=abras_bem_aca_apply ({}), n={n}, blocks={}",
                                if adjoint { "adjoint" } else { "forward" },
                                aca_op.as_ref().map(|o| o.stats().blocks).unwrap_or(0)
                            )
                        } else {
                            format!("n={n}, operator={} (GPU)", choice.operator.label())
                        };
                        crate::cuda_report::record_gpu(
                            gpu_matvec_stage(choice.operator, false),
                            detail,
                        );
                        Some(
                            yr.into_iter()
                                .zip(yi)
                                .map(|(r, im)| Complex::new(r, im))
                                .collect(),
                        )
                    }
                    Err(e) => {
                        // The failure path reports under the same stage selector as
                        // the success path: a failed ACA apply is an ACA fallback,
                        // never a generic dense matvec fallback.
                        crate::cuda_report::record_cpu_fallback(
                            gpu_matvec_stage(choice.operator, true),
                            e,
                        );
                        None
                    }
                }
            });
            #[cfg(not(feature = "cuda"))]
            let gpu_raw: Option<Vec<Complex>> = None;

            let mut raw = match gpu_raw {
                Some(y) => y,
                None => match choice.operator {
                    BemOperator::AcaHMatrix => aca_op
                        .as_ref()
                        .expect("ACA operator must be built for the selected operator")
                        .apply(v, adjoint),
                    operator => self.matvec_selected(operator, k, v, adjoint),
                },
            };
            if chief_alpha > 0.0 && !chief_mat.is_empty() {
                if !adjoint {
                    // Forward: add alpha * C^H (C v)
                    for row in chief_mat {
                        let mut cv = Complex::ZERO;
                        for (j, &cij) in row.iter().enumerate() {
                            cv = cv.add(cij.mul(v[j]));
                        }
                        let w = cv.scale(chief_alpha);
                        for (j, &cij) in row.iter().enumerate() {
                            raw[j] = raw[j].add(cij.conj().mul(w));
                        }
                    }
                } else {
                    // Exact algebraic transpose: (C^H C)^T v = C^T (conj(C) v)
                    for row in chief_mat {
                        let mut ccv = Complex::ZERO;
                        for (j, &cij) in row.iter().enumerate() {
                            ccv = ccv.add(cij.conj().mul(v[j]));
                        }
                        let w = ccv.scale(chief_alpha);
                        for (j, &cij) in row.iter().enumerate() {
                            raw[j] = raw[j].add(cij.mul(w));
                        }
                    }
                }
            }
            if apply_precond {
                precond.apply(&raw)
            } else {
                raw
            }
        };

        let b: Vec<Complex> = precond.apply(rhs);
        let b_norm = cvec_norm(&b).max(1e-30);
        let mut x = b.clone(); // Initial guess: preconditioned RHS

        let restart = max_iters.clamp(8, policy.gmres_restart.max(8));
        let mut total_iters = 0usize;

        while total_iters < max_iters {
            let ax = matvec(&x, true);
            let r: Vec<Complex> = b.iter().zip(&ax).map(|(&bi, &ai)| bi.sub(ai)).collect();
            let beta = cvec_norm(&r);
            if let Some(rep) = report.as_deref_mut() {
                rep.restart_residuals.push(beta / b_norm);
            }
            if beta / b_norm <= tol {
                break;
            }

            let m = restart.min(max_iters - total_iters);
            let mut v_basis: Vec<Vec<Complex>> = Vec::with_capacity(m + 1);
            v_basis.push(r.iter().map(|&c| c.scale(1.0 / beta)).collect());

            let mut h_mat = vec![vec![Complex::ZERO; m]; m + 1];
            let mut cs = vec![Complex::ZERO; m];
            let mut sn = vec![Complex::ZERO; m];
            let mut g_vec = vec![Complex::ZERO; m + 1];
            g_vec[0] = Complex::new(beta, 0.0);

            let mut k_done = 0usize;
            for j in 0..m {
                total_iters += 1;
                let mut w = matvec(&v_basis[j], true);
                // Modified Gram-Schmidt orthogonalization
                for i in 0..=j {
                    let hij = cvec_dot_conj(&v_basis[i], &w);
                    h_mat[i][j] = hij;
                    for t in 0..n {
                        w[t] = w[t].sub(hij.mul(v_basis[i][t]));
                    }
                }
                let h_next = cvec_norm(&w);
                h_mat[j + 1][j] = Complex::new(h_next, 0.0);
                if h_next > 1e-15 {
                    v_basis.push(w.iter().map(|&c| c.scale(1.0 / h_next)).collect());
                } else {
                    v_basis.push(vec![Complex::ZERO; n]);
                }

                // Apply previous Givens rotations
                for i in 0..j {
                    let tmp = cs[i]
                        .conj()
                        .mul(h_mat[i][j])
                        .add(sn[i].conj().mul(h_mat[i + 1][j]));
                    h_mat[i + 1][j] = sn[i]
                        .scale(-1.0)
                        .mul(h_mat[i][j])
                        .add(cs[i].mul(h_mat[i + 1][j]));
                    h_mat[i][j] = tmp;
                }

                // New Givens rotation eliminating h_mat[j+1][j]
                let a = h_mat[j][j];
                let b_val = h_mat[j + 1][j];
                let r_norm = (a.norm_sq() + b_val.norm_sq()).sqrt();
                if r_norm > 1e-30 {
                    cs[j] = a.scale(1.0 / r_norm);
                    sn[j] = b_val.scale(1.0 / r_norm);
                    h_mat[j][j] = Complex::new(r_norm, 0.0);
                    h_mat[j + 1][j] = Complex::ZERO;
                    let tmp_g = cs[j]
                        .conj()
                        .mul(g_vec[j])
                        .add(sn[j].conj().mul(g_vec[j + 1]));
                    g_vec[j + 1] = sn[j].scale(-1.0).mul(g_vec[j]).add(cs[j].mul(g_vec[j + 1]));
                    g_vec[j] = tmp_g;
                }

                k_done = j + 1;
                if let Some(rep) = report.as_deref_mut() {
                    rep.estimates.push(g_vec[j + 1].norm() / b_norm);
                }
                if g_vec[j + 1].norm() / b_norm <= tol || h_next <= 1e-15 {
                    break;
                }
            }

            // Back-substitution for upper-triangular R y = g
            let mut y_sol = vec![Complex::ZERO; k_done];
            for i in (0..k_done).rev() {
                let mut s = g_vec[i];
                for j in (i + 1)..k_done {
                    s = s.sub(h_mat[i][j].mul(y_sol[j]));
                }
                let diag = h_mat[i][i];
                if diag.norm_sq() > 1e-30 {
                    y_sol[i] = c_div(s, diag);
                }
            }

            for j in 0..k_done {
                let yj = y_sol[j];
                for t in 0..n {
                    x[t] = x[t].add(v_basis[j][t].mul(yj));
                }
            }
            if g_vec[k_done].norm() / b_norm <= tol {
                break;
            }
        }
        // Unconditional final residual: the returned vector's true ||r||/||b|| is
        // measured with one extra matvec even when the cap cut the last restart
        // short, so a non-converged solve is never silent. This is the value the
        // loud gate below and `GmresReport::final_true_residual` report.
        let ax_final = matvec(&x, true);
        let r_final: Vec<Complex> = b
            .iter()
            .zip(&ax_final)
            .map(|(&bi, &ai)| bi.sub(ai))
            .collect();
        let final_true_residual = cvec_norm(&r_final) / b_norm;
        // The loud gate reports the residual of the ORIGINAL system: one extra
        // raw operator application (no preconditioner), normalized by ||rhs||.
        let ax_raw = matvec(&x, false);
        let rhs_norm = cvec_norm(rhs).max(1e-30);
        let r_raw: Vec<Complex> = rhs
            .iter()
            .zip(&ax_raw)
            .map(|(&bi, &ai)| bi.sub(ai))
            .collect();
        let final_unpreconditioned_residual = cvec_norm(&r_raw) / rhs_norm;
        if bem_gmres_loud_gate(final_unpreconditioned_residual) {
            if final_unpreconditioned_residual.is_finite() {
                eprintln!(
                    "BEM GMRES NOT CONVERGED: final ||r||/||b||={final_unpreconditioned_residual:.3e} > \
                     {BEM_GMRES_LOUD_RESIDUAL:.1e} after {total_iters}/{max_iters} iterations \
                     (operator={}, n={n}, k={k:.6}, adjoint={adjoint}, \
                     preconditioned residual={final_true_residual:.3e})",
                    choice.operator.label()
                );
            } else {
                eprintln!(
                    "BEM GMRES NOT CONVERGED: final ||r||/||b|| is not finite \
                     ({final_unpreconditioned_residual}) after {total_iters}/{max_iters} iterations \
                     (operator={}, n={n}, k={k:.6}, adjoint={adjoint}, \
                     preconditioned residual={final_true_residual:.3e})",
                    choice.operator.label()
                );
            }
        }
        if let Some(rep) = report {
            rep.iterations = total_iters;
            rep.final_true_residual = Some(final_true_residual);
            rep.final_unpreconditioned_residual = Some(final_unpreconditioned_residual);
        }
        (x, choice)
    }

    /// Direct forward BEM solve: evaluate complex free-field-normalized HRTF
    /// `H(r_src -> ear_elem; f)` for a single source position `r_src`, with automatic
    /// CHIEF interior-point regularization above `ka >= 2.5`.
    pub fn solve_direct_hrtf(
        &self,
        f_hz: f64,
        c_m_s: f64,
        r_src: [f64; 3],
        ear_elem: usize,
        use_fmm: bool,
    ) -> Complex {
        if f_hz <= 1e-6 {
            return Complex::ONE;
        }
        let k = 2.0 * PI * f_hz / c_m_s;
        let alpha = self.chief_alpha(k);
        let chief_mat = if alpha > 0.0 {
            self.chief_matrix(k)
        } else {
            Vec::new()
        };
        let mut rhs: Vec<Complex> = self
            .elements
            .iter()
            .map(|e| helmholtz_green(k, e.centroid, r_src))
            .collect();
        if alpha > 0.0 {
            for (m, &xm) in self.chief_points.iter().enumerate() {
                let g_int = helmholtz_green(k, xm, r_src).scale(alpha);
                for (j, &cmj) in chief_mat[m].iter().enumerate() {
                    rhs[j] = rhs[j].add(cmj.conj().mul(g_int));
                }
            }
        }
        let p = self.solve_gmres_with_chief(
            k,
            &rhs,
            false,
            use_fmm,
            1e-12,
            DEFAULT_BEM_MAX_GMRES_ITERS,
            alpha,
            &chief_mat,
        );
        let g_ref = helmholtz_green(k, [0.0, 0.0, 0.0], r_src);
        c_div(p[ear_elem], g_ref)
    }

    /// **Gumerov (JASA 2006 / 2010) Reciprocal Adjoint Solve**: solve ONCE per frequency
    /// (`M^T q = e_ear`, including exact CHIEF adjoint when `ka >= 2.5`) for `ear_elem`,
    /// then evaluate complex HRTFs for ALL source positions `sources` simultaneously via
    /// `H(r_s) = (q^T g_surf + alpha * (conj(C) q)^T g_int) / G(0, r_s)`!
    pub fn solve_reciprocal_hrtfs(
        &self,
        f_hz: f64,
        c_m_s: f64,
        sources: &[[f64; 3]],
        ear_elem: usize,
        use_fmm: bool,
    ) -> Vec<Complex> {
        self.solve_reciprocal_hrtfs_with_cuda(f_hz, c_m_s, sources, ear_elem, use_fmm, false)
    }

    /// Reciprocal adjoint BEM solve with optional zero-FMA CUDA GPU offload (`bem_matvec.cu`).
    /// `use_fmm = true` permits a policy-selected accelerator (see [`Self::select_operator`]);
    /// `false` forces the exact dense reference.
    pub fn solve_reciprocal_hrtfs_with_cuda(
        &self,
        f_hz: f64,
        c_m_s: f64,
        sources: &[[f64; 3]],
        ear_elem: usize,
        use_fmm: bool,
        use_cuda: bool,
    ) -> Vec<Complex> {
        self.solve_reciprocal_hrtfs_with_policy(
            f_hz,
            c_m_s,
            sources,
            ear_elem,
            &BemOperatorPolicy::default(),
            use_fmm,
            use_cuda,
        )
        .0
    }

    /// Reciprocal adjoint BEM solve under an explicit operator policy, returning
    /// both the complex HRTFs and the [`BemOperatorChoice`] the solve used. This is
    /// the public entry point for callers that need to inspect or log the operator
    /// (and its measured justification) alongside the result.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_reciprocal_hrtfs_with_policy(
        &self,
        f_hz: f64,
        c_m_s: f64,
        sources: &[[f64; 3]],
        ear_elem: usize,
        policy: &BemOperatorPolicy,
        accelerate: bool,
        use_cuda: bool,
    ) -> (Vec<Complex>, BemOperatorChoice) {
        self.solve_reciprocal_hrtfs_impl(
            f_hz,
            c_m_s,
            sources,
            ear_elem,
            accelerate,
            policy,
            None,
            use_cuda,
            1e-12,
            policy.max_gmres_iters,
            None,
            None,
        )
    }

    /// Reciprocal adjoint solve with explicit GMRES limits and an optional CHIEF
    /// weight override, filling `report` with the per-restart true relative residual
    /// and per-iteration GMRES estimate. Diagnostic entry point: `max_iters` above
    /// the production 120 gives a converged reference, and
    /// `chief_alpha_override = Some(0.0)` switches the CHIEF penalty off for a
    /// control run. Production code uses the policy entry points.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_reciprocal_hrtfs_with_limits(
        &self,
        f_hz: f64,
        c_m_s: f64,
        sources: &[[f64; 3]],
        ear_elem: usize,
        accelerate: bool,
        tol: f64,
        max_iters: usize,
        chief_alpha_override: Option<f64>,
        use_cuda: bool,
        report: Option<&mut GmresReport>,
    ) -> (Vec<Complex>, BemOperatorChoice) {
        self.solve_reciprocal_hrtfs_with_policy_limits(
            f_hz,
            c_m_s,
            sources,
            ear_elem,
            accelerate,
            &BemOperatorPolicy::default(),
            tol,
            max_iters,
            chief_alpha_override,
            use_cuda,
            report,
        )
    }

    /// [`Self::solve_reciprocal_hrtfs_with_limits`] under an explicit operator
    /// policy, so a diagnostic can widen the inner GMRES restart
    /// ([`BemOperatorPolicy::gmres_restart`]) or change the ACA budget without
    /// editing the solver.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_reciprocal_hrtfs_with_policy_limits(
        &self,
        f_hz: f64,
        c_m_s: f64,
        sources: &[[f64; 3]],
        ear_elem: usize,
        accelerate: bool,
        policy: &BemOperatorPolicy,
        tol: f64,
        max_iters: usize,
        chief_alpha_override: Option<f64>,
        use_cuda: bool,
        report: Option<&mut GmresReport>,
    ) -> (Vec<Complex>, BemOperatorChoice) {
        self.solve_reciprocal_hrtfs_impl(
            f_hz,
            c_m_s,
            sources,
            ear_elem,
            accelerate,
            policy,
            None,
            use_cuda,
            tol,
            max_iters,
            chief_alpha_override,
            report,
        )
    }

    /// Reciprocal adjoint BEM solve with a caller-forced operator, for diagnostics
    /// and sabotage tests. Production code must use the policy entry points; a
    /// forced operator is recorded with its measured error and is never silently
    /// substituted.
    pub fn solve_reciprocal_hrtfs_with_operator(
        &self,
        f_hz: f64,
        c_m_s: f64,
        sources: &[[f64; 3]],
        ear_elem: usize,
        operator: BemOperator,
        use_cuda: bool,
    ) -> Vec<Complex> {
        self.solve_reciprocal_hrtfs_impl(
            f_hz,
            c_m_s,
            sources,
            ear_elem,
            true,
            &BemOperatorPolicy::default(),
            Some(operator),
            use_cuda,
            1e-12,
            DEFAULT_BEM_MAX_GMRES_ITERS,
            None,
            None,
        )
        .0
    }

    /// [`Self::solve_reciprocal_hrtfs_with_operator`] with an explicit GMRES
    /// cap, restart policy, CHIEF override and report. The forced operator is
    /// still recorded with its measured error, and the loud final-residual gate
    /// still fires. Diagnostics use this so a forced-operator run honours
    /// `--max-iters`/`--restart` instead of silently stopping at the default
    /// 500-iteration cap.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_reciprocal_hrtfs_with_operator_limits(
        &self,
        f_hz: f64,
        c_m_s: f64,
        sources: &[[f64; 3]],
        ear_elem: usize,
        operator: BemOperator,
        accelerate: bool,
        policy: &BemOperatorPolicy,
        tol: f64,
        max_iters: usize,
        chief_alpha_override: Option<f64>,
        use_cuda: bool,
        report: Option<&mut GmresReport>,
    ) -> (Vec<Complex>, BemOperatorChoice) {
        self.solve_reciprocal_hrtfs_impl(
            f_hz,
            c_m_s,
            sources,
            ear_elem,
            accelerate,
            policy,
            Some(operator),
            use_cuda,
            tol,
            max_iters,
            chief_alpha_override,
            report,
        )
    }

    /// W2-E-2 device projection for [`Self::solve_reciprocal_hrtfs_impl`]:
    /// `H(r_s) = c_div(sum_j q_j G(y_j,r_s) + sum_m w_m G(x_m,r_s), G(0,r_s))`
    /// evaluated by `kernels/bem_rhs.cu` (block per source, fixed tree reduction,
    /// CHIEF weights on the device). Every shape/envelope rejection is an `Err`
    /// the caller records as a CPU fallback; the host loop stays the reference.
    #[cfg(feature = "cuda")]
    fn device_reciprocal_projection(
        &self,
        k: f64,
        alpha: f64,
        chief_mat: &[Vec<Complex>],
        q: &[Complex],
        sources: &[[f64; 3]],
    ) -> std::result::Result<Vec<Complex>, String> {
        let gpu = abras_cuda::bem_rhs::BemRhsGpu::shared()?;
        let n = self.elements.len();
        if q.len() != n {
            return Err(format!("q has {} entries, expected n = {n}", q.len()));
        }
        let mut centroids = Vec::with_capacity(3 * n);
        for e in &self.elements {
            centroids.extend_from_slice(&e.centroid);
        }
        let mut src = Vec::with_capacity(3 * sources.len());
        for s in sources {
            src.extend_from_slice(s);
        }
        let q_re: Vec<f64> = q.iter().map(|c| c.re).collect();
        let q_im: Vec<f64> = q.iter().map(|c| c.im).collect();
        // Test-only red leg: skip the CHIEF terms the host reference keeps.
        let drop_chief = bem_device_rhs_drop_chief_sabotage();
        let chief_owned = if alpha > 0.0 && !chief_mat.is_empty() && !drop_chief {
            let nc = chief_mat.len();
            if self.chief_points.len() != nc {
                return Err(format!(
                    "chief matrix has {nc} rows but the solver has {} CHIEF points",
                    self.chief_points.len()
                ));
            }
            let mut points = Vec::with_capacity(3 * nc);
            for p in &self.chief_points {
                points.extend_from_slice(p);
            }
            let mut mat_re = Vec::with_capacity(nc * n);
            let mut mat_im = Vec::with_capacity(nc * n);
            for row in chief_mat {
                if row.len() != n {
                    return Err(format!(
                        "chief row has {} entries, expected n = {n}",
                        row.len()
                    ));
                }
                for c in row {
                    mat_re.push(c.re);
                    mat_im.push(c.im);
                }
            }
            Some((points, mat_re, mat_im))
        } else {
            None
        };
        let chief = chief_owned.as_ref().map(|(points, mat_re, mat_im)| {
            abras_cuda::bem_rhs::BemChiefArgs {
                points,
                mat_re,
                mat_im,
                alpha,
            }
        });
        let args = abras_cuda::bem_rhs::BemRhsArgs {
            n,
            centroids: &centroids,
            k,
            q_re: &q_re,
            q_im: &q_im,
            chief,
            sources: &src,
        };
        let (re, im) = gpu.project(&args)?;
        Ok(re
            .into_iter()
            .zip(im)
            .map(|(re, im)| Complex::new(re, im))
            .collect())
    }

    // Scoped allow: this internal entry point threads the public solve parameters
    // (plane-wave sources, ear element, operator policy/override, CUDA switch, GMRES
    // tolerance and iteration cap, CHIEF override, report sink) straight through to
    // one shared implementation. A parameter struct would only mirror the public
    // `solve_*` entry points and their defaults, so keep the flat pass-through.
    #[allow(clippy::too_many_arguments)]
    fn solve_reciprocal_hrtfs_impl(
        &self,
        f_hz: f64,
        c_m_s: f64,
        sources: &[[f64; 3]],
        ear_elem: usize,
        accelerate: bool,
        policy: &BemOperatorPolicy,
        forced: Option<BemOperator>,
        use_cuda: bool,
        tol: f64,
        max_iters: usize,
        chief_alpha_override: Option<f64>,
        report: Option<&mut GmresReport>,
    ) -> (Vec<Complex>, BemOperatorChoice) {
        let k = 2.0 * PI * f_hz / c_m_s;
        if f_hz <= 1e-6 {
            return (
                vec![Complex::ONE; sources.len()],
                self.dense_operator_choice(k, policy),
            );
        }
        let alpha = chief_alpha_override.unwrap_or_else(|| self.chief_alpha(k));
        let chief_mat = if alpha > 0.0 {
            self.chief_matrix(k)
        } else {
            Vec::new()
        };
        let mut e_vec = vec![Complex::ZERO; self.elements.len()];
        e_vec[ear_elem] = Complex::ONE;
        let (q, choice) = self.solve_gmres_with_chief_cuda_impl(
            k, &e_vec, true, accelerate, tol, max_iters, alpha, &chief_mat, use_cuda, policy,
            forced, report,
        );

        // W2-E-2: the device projection is opt-in (`ABRAS_BEM_DEVICE_RHS=1`); the
        // host loop below is the reference and the fallback.
        #[cfg(feature = "cuda")]
        let device_hrtfs: Option<Vec<Complex>> = if use_cuda && bem_device_rhs_enabled() {
            match self.device_reciprocal_projection(k, alpha, &chief_mat, &q, sources) {
                Ok(hrtfs) => {
                    note_bem_device_rhs_projection();
                    crate::cuda_report::record_gpu(
                        "bem-rhs",
                        format!(
                            "n={}, sources={}, chief={}",
                            self.elements.len(),
                            sources.len(),
                            if alpha > 0.0 {
                                self.chief_points.len()
                            } else {
                                0
                            }
                        ),
                    );
                    Some(hrtfs)
                }
                Err(e) => {
                    crate::cuda_report::record_cpu_fallback("bem-rhs", e);
                    None
                }
            }
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let device_hrtfs: Option<Vec<Complex>> = None;

        let hrtfs = match device_hrtfs {
            Some(hrtfs) => hrtfs,
            None => {
                // Precompute CHIEF adjoint weights w_m = alpha * sum_j conj(C_{m,j}) * q_j once per frequency.
                let chief_weights: Vec<Complex> = if alpha > 0.0 {
                    chief_mat
                        .iter()
                        .map(|row| {
                            let mut acc = Complex::ZERO;
                            for (j, &cmj) in row.iter().enumerate() {
                                acc = acc.add(cmj.conj().mul(q[j]));
                            }
                            acc.scale(alpha)
                        })
                        .collect()
                } else {
                    Vec::new()
                };

                sources
                    .iter()
                    .map(|&r_src| {
                        let mut acc = Complex::ZERO;
                        for (j, ej) in self.elements.iter().enumerate() {
                            acc = acc.add(q[j].mul(helmholtz_green(k, ej.centroid, r_src)));
                        }
                        for (m, &xm) in self.chief_points.iter().enumerate() {
                            if let Some(&wm) = chief_weights.get(m) {
                                acc = acc.add(wm.mul(helmholtz_green(k, xm, r_src)));
                            }
                        }
                        let g_ref = helmholtz_green(k, [0.0, 0.0, 0.0], r_src);
                        c_div(acc, g_ref)
                    })
                    .collect()
            }
        };
        (hrtfs, choice)
    }

    /// Documented minimum `ir_len` of the binaural synthesizers, in samples.
    ///
    /// The closing cosine taper is `fade = (ir_len / 6).max(8)` samples wide, so
    /// any `ir_len < 8` makes the `ir_len - fade` index underflow (debug panic,
    /// release out-of-bounds). Requests below this minimum are clamped up to it
    /// instead of panicking; callers that need exactly `ir_len` samples must ask
    /// for at least this many.
    pub const MIN_BINAURAL_IR_LEN: usize = 8;

    /// Synthesize individualized bilateral FIR HRTF impulse responses `(ir_l, ir_r)` of length
    /// `ir_len` for all `sources` (e.g. 7.1 virtual speakers) using BEM reciprocity +
    /// atmospheric air absorption (`AtmosphereCfg`)!
    ///
    /// `ir_len` is clamped to at least [`Self::MIN_BINAURAL_IR_LEN`] (8 samples)
    /// before synthesis, so a too-short request returns 8-sample IRs rather than
    /// panicking or writing out of bounds.
    ///
    /// Each anchor frequency is solved with the operator the policy certifies for that
    /// wavenumber ([`Self::select_operator`]): exact dense when affordable, otherwise the
    /// ACA H-matrix, with the p=1 dipole FMM only inside its measured-safe `k * a_leaf`
    /// range. Complex log-magnitude + unwrapped phase are interpolated across all FFT bins
    /// for real-time-viable desktop/CLI rendering with authentic head & pinna diffraction
    /// notches.
    pub fn synthesize_binaural_irs(
        &self,
        sources: &[[f64; 3]],
        sample_rate: u32,
        ir_len: usize,
        atm: &AtmosphereCfg,
    ) -> Vec<(Vec<f64>, Vec<f64>)> {
        self.synthesize_binaural_irs_with_cuda(sources, sample_rate, ir_len, atm, false)
    }

    /// Same as [`Self::synthesize_binaural_irs`] with optional zero-FMA CUDA GPU offload (`bem_matvec.cu`).
    /// `ir_len` is clamped to at least [`Self::MIN_BINAURAL_IR_LEN`].
    pub fn synthesize_binaural_irs_with_cuda(
        &self,
        sources: &[[f64; 3]],
        sample_rate: u32,
        ir_len: usize,
        atm: &AtmosphereCfg,
        use_cuda: bool,
    ) -> Vec<(Vec<f64>, Vec<f64>)> {
        // The last-15% cosine taper below uses `fade = (ir_len / 6).max(8)`;
        // `ir_len < fade` would underflow `ir_len - fade`. Clamp up, documented.
        let ir_len = ir_len.max(Self::MIN_BINAURAL_IR_LEN);
        let n_fft = ir_len.next_power_of_two().max(256);
        let n_bins = n_fft / 2 + 1;
        let fs = sample_rate as f64;
        let c = atm.speed_of_sound_m_s();

        // Acoustic BEM anchor frequencies (28 log-spaced anchors from 80 Hz up to min(16 kHz, nyq)).
        let anchor_f = bem_anchor_frequencies(fs);

        let n_src = sources.len();
        let mut h_l_anch = vec![vec![Complex::ONE; anchor_f.len()]; n_src];
        let mut h_r_anch = vec![vec![Complex::ONE; anchor_f.len()]; n_src];

        for (fi, &f_hz) in anchor_f.iter().enumerate() {
            if fi == 0 {
                continue;
            }
            let hl = self.solve_reciprocal_hrtfs_with_cuda(
                f_hz,
                c,
                sources,
                self.left_ear_elem,
                true,
                use_cuda,
            );
            let hr = self.solve_reciprocal_hrtfs_with_cuda(
                f_hz,
                c,
                sources,
                self.right_ear_elem,
                true,
                use_cuda,
            );
            for s in 0..n_src {
                h_l_anch[s][fi] = hl[s];
                h_r_anch[s][fi] = hr[s];
            }
        }

        let plan = FftPlan::new(n_fft);
        // The BEM direct IR must land on the SAME causal reference as the snowman
        // direct path, the LFE and every room reflection. `plus::PRE_DELAY_S` with the
        // renderer's integer-sample rounding is that reference; the old
        // `n_fft / 8` delay put the direct sound at 2048/4096 samples (42.7/85.3 ms
        // at 48 kHz) while the LFE and room stayed at 48 samples.
        let pre_delay_samples = (PRE_DELAY_S * fs).round().max(1.0) as usize;
        let pre_delay_s = (pre_delay_samples as f64) / fs;
        let mut out = Vec::with_capacity(n_src);

        for s in 0..n_src {
            let dist = v3_norm(sources[s]);
            // Interpolate log-magnitude + unwrapped phase, never a Cartesian Re/Im
            // chord: between 28 log-spaced anchors a chord across a large phase step
            // (contralateral ITD at 8–16 kHz) collapses the magnitude into phantom notches.
            let (log_mag_l, phase_l) = log_magnitude_unwrapped_phase(&h_l_anch[s]);
            let (log_mag_r, phase_r) = log_magnitude_unwrapped_phase(&h_r_anch[s]);
            let mut spec_l = vec![Complex::ZERO; n_fft];
            let mut spec_r = vec![Complex::ZERO; n_fft];

            for bin in 0..n_bins {
                let f = (bin as f64) * fs / (n_fft as f64);
                let air_atten = 10.0_f64.powf(-atm.alpha_db_per_m(f) * dist / 20.0);
                let phase_shift = -2.0 * PI * f * pre_delay_s;
                let rot =
                    Complex::new(phase_shift.cos() * air_atten, phase_shift.sin() * air_atten);

                let hl =
                    interp_log_mag_unwrapped_phase(&anchor_f, &log_mag_l, &phase_l, f).mul(rot);
                let hr =
                    interp_log_mag_unwrapped_phase(&anchor_f, &log_mag_r, &phase_r, f).mul(rot);
                spec_l[bin] = hl;
                spec_r[bin] = hr;
                if bin > 0 && bin < n_fft / 2 {
                    spec_l[n_fft - bin] = hl.conj();
                    spec_r[n_fft - bin] = hr.conj();
                }
            }

            plan.inverse(&mut spec_l);
            plan.inverse(&mut spec_r);
            let mut ir_l: Vec<f64> = spec_l[..ir_len].iter().map(|c| c.re).collect();
            let mut ir_r: Vec<f64> = spec_r[..ir_len].iter().map(|c| c.re).collect();

            // Smooth cosine taper on last 15% of IR to avoid truncation clicks
            let fade = (ir_len / 6).max(8);
            for i in 0..fade {
                let w = 0.5 * (1.0 + (PI * (i as f64) / (fade as f64)).cos());
                let idx = ir_len - fade + i;
                ir_l[idx] *= w;
                ir_r[idx] *= w;
            }
            out.push((ir_l, ir_r));
        }
        out
    }
}

// ============================================================================
// 3b. ACA H-matrix operator, selection policy and measured-error audit
// ============================================================================

/// Parameters for the ACA H-matrix approximation of the double-layer operator.
///
/// Sources: M. Bebendorf, "Approximation of boundary element matrices",
/// *Numerische Mathematik* 86, 565-589 (2000), DOI 10.1007/PL00005410; the
/// partial-pivoting ACA is restated as Algorithm 1 in arXiv:2012.14287 (Helmholtz
/// BEM H-matrices) and arXiv:2502.03886 (ACA-GP). Admissibility follows the
/// symmetric bounding-box criterion `eta * dist(t, s) > max(diam t, diam s)` of
/// arXiv:2012.14287 Eq. (5), written for bounding spheres as
/// `dist(c_t, c_s) > eta * (r_t + r_s)`. The numerical rank of a Helmholtz
/// admissible block grows linearly with the wavenumber (arXiv:2012.14287 Sec. 3.1),
/// so `max_rank` is explicit and an unconverged block is split, never truncated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcaParams {
    /// Relative per-block Frobenius tolerance (Bebendorf's epsilon).
    pub tolerance: f64,
    /// Hard rank cap; an unconverged block is split instead of stored.
    pub max_rank: usize,
    /// Element capacity of a cluster-tree leaf.
    pub leaf_cap: usize,
    /// Strong admissibility parameter: the distance between bounding spheres
    /// must exceed `eta * (r_target + r_source)`.
    pub eta: f64,
}

impl Default for AcaParams {
    fn default() -> Self {
        Self {
            // Well below the 1.5 dB HRTF target; the measured operator error is
            // reported by the `aca_operator_band_report` measurement test.
            tolerance: 1.0e-4,
            max_rank: 64,
            // On the 2048-element sphere this gives 56 leaves, 0.87x total
            // storage (U/V plus near field), and a ~20 ms matvec versus
            // ~125 ms dense at 16 kHz. Smaller leaves (32) explode the near
            // field to 44k leaf pairs and lose both compression and speed; a
            // 256 cap halves storage at 8192 elements but makes the matvec
            // 2.4x slower (345 ms vs 143 ms).
            leaf_cap: 64,
            eta: 1.0,
        }
    }
}

/// Per-operator statistics of a built [`AcaHMatrix`].
#[derive(Debug, Clone, Copy, Default)]
pub struct AcaStats {
    /// Number of low-rank admissible blocks.
    pub blocks: usize,
    /// Number of exact leaf-to-leaf block pairs.
    pub near_leaf_pairs: usize,
    pub max_rank: usize,
    pub mean_rank: f64,
    /// Stored complex entries in U and V: `rank * (rows + cols)` summed.
    pub compressed_entries: usize,
    /// Entries of the full off-diagonal operator: `n * (n - 1)`.
    pub dense_entries: usize,
    /// Number of cluster-tree leaves.
    pub leaves: usize,
}

/// Pre-build storage estimate for an [`AcaHMatrix`], computed from the cluster
/// tree and admissibility predicate before any factor entry is allocated.
///
/// Both constructors start from the same first-admissible block structure and
/// charge the near field as exact leaf pairs. They differ in how the low-rank
/// factor rank is charged:
///
/// - [`AcaHMatrix::estimate_storage`] is the worst-case walk: every admissible
///   block is charged the hard cap `min(params.max_rank, rows, cols)`. On the
///   measured fixtures that over-charges by 1.54x (2048-element sphere, 16 kHz)
///   to 3.1x (32,768-element head at 2 kHz: 16.56 GiB projected vs 5.30 GiB
///   built) because ACA converges well below the cap (max rank 32 against a cap
///   of 64 on the sphere).
/// - [`AcaHMatrix::estimate_storage_sampled`] factorises a deterministic
///   spread of blocks per source-size class with the same partial-pivoting ACA
///   the build uses, and charges unsampled blocks in the class the largest
///   measured rank plus [`AcaSampleParams::rank_slack`]. Classes with no sample
///   (or a sample that needed a split at the cap) keep the rank-cap charge, so
///   an unsampled class is never cheaper than the worst case. Operator
///   selection uses this projection; the worst-case walk remains available for
///   callers that need a strict upper envelope.
///
/// Neither walk is a strict bound: a split block's children are not in the
/// traversal, and the sampled rank is measured on a subset. The default
/// `max_aca_bytes` budget keeps enough headroom over the measured projection
/// ratios that a split cannot turn an admissible mesh into a refusal.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AcaStorageEstimate {
    pub leaves: usize,
    pub blocks: usize,
    pub near_leaf_pairs: usize,
    /// `sum rank * (rows + cols)` over admissible blocks.
    pub compressed_entries: usize,
    /// `sum rows * cols` over exact near-field leaf pairs, i.e. the entries the
    /// CUDA plan materialises as exact coefficients (the plan skips the
    /// diagonal, so this is an upper bound).
    pub near_entries: usize,
    /// `16 * (compressed_entries + near_entries)`: complex `f64` storage.
    pub bytes: usize,
    /// Number of admissible blocks actually factorised to measure their rank.
    /// Zero for the worst-case walk.
    pub sampled_blocks: usize,
    /// Admissible block *visits* charged the hard rank cap because their size
    /// class had no sample. The sampled charge walk descends the families
    /// `build` splits, so this can exceed `blocks` (which counts
    /// first-admissible descriptor pairs).
    pub blocks_at_rank_cap: usize,
    /// Largest rank observed among the sampled blocks (0 for the worst-case
    /// walk).
    pub max_sampled_rank: usize,
    /// `true` when every block was charged its rank cap (the worst-case walk).
    pub worst_case_ranks: bool,
}

/// Sampling controls for [`AcaHMatrix::estimate_storage_sampled`].
///
/// The defaults were calibrated on the tracked sphere fixtures (2048 and 8192
/// elements at 16 kHz) and the 32,768-element procedural head at 2 kHz; see
/// `estimate_storage_sampled` for the measured projection ratios.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcaSampleParams {
    /// Blocks factorised per source-size class (`floor(log2(cols))`).
    pub samples_per_class: usize,
    /// Hard ceiling on sampled blocks across all classes.
    pub max_sample_blocks: usize,
    /// Hard ceiling on complex entries evaluated by the sampler, charged as
    /// `min(max_rank, rows, cols) * (rows + cols)` before each candidate.
    /// Classes the budget cannot reach keep the rank-cap charge.
    pub max_sample_entries: usize,
    /// Fractional slack added to the largest measured rank of a class before
    /// it is charged to that class's unsampled blocks: `ceil(slack * rank)`.
    pub rank_slack: f64,
    /// Floor on the added slack, in rank units.
    pub min_rank_slack: usize,
}

impl Default for AcaSampleParams {
    fn default() -> Self {
        Self {
            samples_per_class: 3,
            max_sample_blocks: 192,
            max_sample_entries: 24_000_000,
            rank_slack: 0.15,
            min_rank_slack: 2,
        }
    }
}

/// Headroom the sampled-rank projection must leave under
/// [`BemOperatorPolicy::max_aca_bytes`].
///
/// The sampled projection is not a strict bound: on the measured fixtures it
/// lands at 1.15x the built storage (2048- and 8192-element spheres, 16 kHz)
/// and 1.27x (32,768-element procedural head, 2 kHz). Requiring 1.5x the
/// projection to fit the budget keeps the allocation guard an upper bound
/// within that measured error envelope while still admitting the
/// capture-scale mesh (6.77 GiB projected x 1.5 = 10.2 GiB < the 16 GiB
/// default). The rank-cap walk is already a conservative envelope and is
/// checked without this multiplier.
pub const ACA_SAMPLED_BUDGET_HEADROOM: f64 = 1.5;

#[derive(Debug, Clone)]
struct AcaBlock {
    target_leaf: usize,
    source_node: usize,
    rank: usize,
    /// Column-major `rank x rows` target factors.
    u: Vec<Complex>,
    /// Column-major `rank x cols` source factors.
    v: Vec<Complex>,
}

/// ACA-compressed H-matrix representation of the constant-element
/// double-layer operator `K_ij = -A_j dG(x_i, y_j)/dn_y` (`i != j`).
///
/// Built once for a fixed `(mesh, k)`, then applied forward or as its exact
/// algebraic transpose. Admissible target-leaf/source-cluster blocks are
/// compressed by partial-pivoting ACA; remaining leaf pairs and the exact
/// solid-angle diagonal are evaluated directly. A block whose ACA rank would
/// exceed [`AcaParams::max_rank`] is split, so the approximation is never
/// silently truncated at the rank cap.
///
/// Measured on the exact 2048-element sphere at 16 kHz with
/// [`AcaParams::default`]: forward matvec relative error 7.4e-5 (-82.6 dB)
/// against [`FmmBemSolver::matvec_exact`], adjoint error 7.4e-5, 840 compressed
/// blocks, max rank 32, 3.66M total stored complex entries (U/V plus exact near
/// field) versus 4.19M dense (0.87x), ~0.2 s build, ~20 ms matvec versus
/// ~125 ms dense. The operator-attributable HRTF error at 16 kHz is 0.0018 dB
/// RMS ([`ACA_MEASURED_HRTF_ERROR_DB`]). On the 512-element procedural head at
/// 8 kHz the matvec error is 2.4e-5 (-92.4 dB).
///
/// Scaling at 8192 elements / 16 kHz (same parameters): 11,736 blocks, max
/// rank 24, total storage 40.5M entries versus 67.1M dense (0.60x), 2.0 s
/// build, 143 ms matvec versus 1935 ms dense (13.5x), relative error 2.8e-5.
/// This is the measured basis for the 15k-25k-element production claim; larger
/// meshes are an extrapolation of the same `O(n log n)` block structure.
#[derive(Debug, Clone)]
pub struct AcaHMatrix {
    n: usize,
    k: f64,
    elements: Vec<BemElement>,
    solid_angle_diag: Vec<f64>,
    nodes: Vec<OctreeNode>,
    blocks: Vec<AcaBlock>,
    /// Exact (target leaf, source leaf) pairs.
    near: Vec<(usize, usize)>,
    stats: AcaStats,
}

/// Cluster tree and block structure shared by the two pre-build storage walks.
///
/// `admissible` holds the first-admissible `(target leaf, source node)` pair of
/// each traversal branch, in the same order `build` visits them; `near` holds
/// the exact leaf-to-leaf pairs. The rank is not known here: each estimator
/// charges these blocks differently. Blocks whose rank cap is zero (possible
/// only with `AcaParams::max_rank == 0`) are descended into exactly as `build`
/// does when `aca_factor_block` returns `None`.
struct AcaBuildWalk {
    nodes: Vec<OctreeNode>,
    admissible: Vec<(usize, usize)>,
    near: Vec<(usize, usize)>,
    leaves: Vec<usize>,
}

impl AcaBuildWalk {
    fn new(elements: &[BemElement], params: &AcaParams) -> Self {
        if elements.is_empty() {
            return Self {
                nodes: Vec::new(),
                admissible: Vec::new(),
                near: Vec::new(),
                leaves: Vec::new(),
            };
        }
        let mut nodes = Vec::new();
        let all: Vec<usize> = (0..elements.len()).collect();
        build_octree_node(elements, all, params.leaf_cap.max(8), &mut nodes);
        let leaf_ids: Vec<usize> = (0..nodes.len())
            .filter(|&id| nodes[id].children.is_empty())
            .collect();
        let mut admissible = Vec::new();
        let mut near = Vec::new();
        let mut stack: Vec<(usize, usize)> = Vec::new();
        for &t in &leaf_ids {
            stack.clear();
            stack.push((t, 0usize));
            while let Some((t, s)) = stack.pop() {
                let rows = nodes[t].indices.len();
                if aca_admissible(&nodes[t], &nodes[s], aca_eta(params)) {
                    let cols = nodes[s].all_indices.len();
                    if params.max_rank.min(rows).min(cols) > 0 {
                        admissible.push((t, s));
                        continue;
                    }
                }
                if nodes[s].children.is_empty() {
                    near.push((t, s));
                } else {
                    for &ch in &nodes[s].children {
                        stack.push((t, ch));
                    }
                }
            }
        }
        Self {
            nodes,
            admissible,
            near,
            leaves: leaf_ids,
        }
    }
}

impl AcaHMatrix {
    /// Build the compression for wavenumber `k`.
    pub fn build(
        elements: &[BemElement],
        solid_angle_diag: &[f64],
        k: f64,
        params: &AcaParams,
    ) -> Self {
        Self::build_with_sabotage(elements, solid_angle_diag, k, params, false)
    }

    /// `sabotage_pivot` is a test-only ablation: it replaces the partial-pivot
    /// row and column choices with the block's first row and first column.
    /// Production always passes false.
    fn build_with_sabotage(
        elements: &[BemElement],
        solid_angle_diag: &[f64],
        k: f64,
        params: &AcaParams,
        sabotage_pivot: bool,
    ) -> Self {
        let n = elements.len();
        assert_eq!(solid_angle_diag.len(), n, "ACA: diagonal length mismatch");
        let mut nodes = Vec::new();
        let all: Vec<usize> = (0..n).collect();
        let root = build_octree_node(elements, all, params.leaf_cap.max(8), &mut nodes);
        debug_assert_eq!(root, 0);

        let mut blocks = Vec::new();
        let mut near = Vec::new();
        let mut stack: Vec<(usize, usize)> = Vec::new();
        let leaf_ids: Vec<usize> = (0..nodes.len())
            .filter(|&id| nodes[id].children.is_empty())
            .collect();

        for &t in &leaf_ids {
            stack.clear();
            stack.push((t, 0usize));
            while let Some((t, s)) = stack.pop() {
                if aca_admissible(&nodes[t], &nodes[s], aca_eta(params))
                    && let Some((u, v, rank)) = aca_factor_block(
                        elements,
                        k,
                        &nodes[t].indices,
                        &nodes[s].all_indices,
                        params,
                        sabotage_pivot,
                    )
                {
                    blocks.push(AcaBlock {
                        target_leaf: t,
                        source_node: s,
                        rank,
                        u,
                        v,
                    });
                    continue;
                }
                if nodes[s].children.is_empty() {
                    near.push((t, s));
                } else {
                    for &ch in &nodes[s].children {
                        stack.push((t, ch));
                    }
                }
            }
        }

        let dense_entries = n.saturating_mul(n.saturating_sub(1));
        let compressed_entries: usize = blocks
            .iter()
            .map(|b| {
                b.rank
                    * (nodes[b.target_leaf].indices.len() + nodes[b.source_node].all_indices.len())
            })
            .sum();
        let ranks: Vec<usize> = blocks.iter().map(|b| b.rank).collect();
        let stats = AcaStats {
            blocks: blocks.len(),
            near_leaf_pairs: near.len(),
            max_rank: ranks.iter().copied().max().unwrap_or(0),
            mean_rank: if ranks.is_empty() {
                0.0
            } else {
                ranks.iter().sum::<usize>() as f64 / ranks.len() as f64
            },
            compressed_entries,
            dense_entries,
            leaves: leaf_ids.len(),
        };
        Self {
            n,
            k,
            elements: elements.to_vec(),
            solid_angle_diag: solid_angle_diag.to_vec(),
            nodes,
            blocks,
            near,
            stats,
        }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn stats(&self) -> AcaStats {
        self.stats
    }

    /// Estimate the storage [`Self::build`] would allocate for this mesh
    /// without evaluating a single ACA entry: build the same cluster tree and
    /// walk the same admissibility predicate and traversal, but charge every
    /// admissible block its hard rank cap instead of factorising it. This is
    /// the worst-case rank-cap projection; operator selection uses
    /// [`Self::estimate_storage_sampled`] instead.
    pub fn estimate_storage(elements: &[BemElement], params: &AcaParams) -> AcaStorageEstimate {
        let walk = AcaBuildWalk::new(elements, params);
        let compressed_entries: usize = walk
            .admissible
            .iter()
            .map(|&(t, s)| {
                let rows = walk.nodes[t].indices.len();
                let cols = walk.nodes[s].all_indices.len();
                params.max_rank.min(rows).min(cols) * (rows + cols)
            })
            .sum();
        let near_entries: usize = walk
            .near
            .iter()
            .map(|&(t, s)| walk.nodes[t].indices.len() * walk.nodes[s].indices.len())
            .sum();
        AcaStorageEstimate {
            leaves: walk.leaves.len(),
            blocks: walk.admissible.len(),
            near_leaf_pairs: walk.near.len(),
            compressed_entries,
            near_entries,
            bytes: 16 * (compressed_entries + near_entries),
            sampled_blocks: 0,
            blocks_at_rank_cap: walk.admissible.len(),
            max_sampled_rank: 0,
            worst_case_ranks: true,
        }
    }

    /// Sampled-rank storage projection for the ACA build at wavenumber `k`.
    ///
    /// The admissible blocks are grouped by `(rows, cols)` binary size class
    /// (`floor(log2)` of the target-leaf and source-cluster element counts).
    /// A deterministic spread of up to [`AcaSampleParams::samples_per_class`]
    /// blocks per class is factorised with the same partial-pivoting ACA
    /// [`Self::build`] runs, and unsampled blocks in that class are charged the
    /// largest measured rank plus the `rank_slack`/`min_rank_slack` margin,
    /// clamped to the hard rank cap.
    ///
    /// Two block families are not rank-sampled because [`aca_factor_block`]
    /// never accepts them: a block with a one-element target leaf or a
    /// one-element source cluster is exactly rank 1 but its residual increment
    /// never falls below `tolerance * ||UV||`, so `build` splits it. The charge
    /// walk reproduces that decision structurally: a split with an internal
    /// source node descends into its children, and a split at a source leaf
    /// becomes an exact near-field pair. Classes with no usable sample (the
    /// sampling budget was exhausted) keep the rank-cap charge, so an
    /// unsampled class never looks cheaper than the worst-case walk.
    ///
    /// Sampling is deterministic for a fixed `(mesh, k, params, sample)`: the
    /// picks are evenly spread through the class's build visit order. The
    /// sampler releases each factor pair immediately, so its peak allocation is
    /// one block's factors, and it evaluates at most
    /// [`AcaSampleParams::max_sample_entries`] complex entries.
    ///
    /// Measured with the default [`AcaSampleParams`] (2026-12-04):
    ///
    /// - 2048-element sphere, 16 kHz: 67.1 MB projected against 58.5 MB built
    ///   (1.15x); the rank cap projects 89.8 MB (1.54x).
    /// - 8192-element sphere, 16 kHz: 744 MB projected against 648 MB built
    ///   (1.15x); 105 blocks sampled, none left at the rank cap.
    /// - 32,768-element procedural head, 2 kHz: 6.77 GiB projected against the
    ///   measured 5.31 GiB release build (1.27x); the rank cap projects
    ///   16.56 GiB, which the 16 GiB default budget refused. 192 blocks sampled
    ///   in 0.34 s of a debug build; this projection is what lets selection
    ///   certify ACA on the capture-scale mesh.
    ///
    /// Selection requires [`ACA_SAMPLED_BUDGET_HEADROOM`] times the projection
    /// to fit [`BemOperatorPolicy::max_aca_bytes`], so even a projection off by
    /// the measured 1.27x cannot allocate past the budget.
    pub fn estimate_storage_sampled(
        elements: &[BemElement],
        k: f64,
        params: &AcaParams,
        sample: &AcaSampleParams,
    ) -> AcaStorageEstimate {
        #[cfg(test)]
        let force_worst = aca_sample_worst_case_sabotage();
        #[cfg(not(test))]
        let force_worst = false;
        if force_worst || sample.max_sample_blocks == 0 || sample.samples_per_class == 0 {
            return Self::estimate_storage(elements, params);
        }
        let walk = AcaBuildWalk::new(elements, params);
        if walk.admissible.is_empty() {
            return Self::estimate_storage(elements, params);
        }

        // Rank-sample the blocks `build` would actually factorise: blocks with
        // a one-element target leaf or source cluster are always split by
        // `aca_factor_block`, so they carry no rank information and are handled
        // structurally in the charge walk below.
        let class_of = |t: usize, s: usize| -> (u32, u32) {
            (
                walk.nodes[t].indices.len().max(1).ilog2(),
                walk.nodes[s].all_indices.len().max(1).ilog2(),
            )
        };
        let mut classes: std::collections::BTreeMap<(u32, u32), Vec<usize>> =
            std::collections::BTreeMap::new();
        for (slot, &(t, s)) in walk.admissible.iter().enumerate() {
            let rows = walk.nodes[t].indices.len();
            let cols = walk.nodes[s].all_indices.len();
            if rows > 1 && cols > 1 {
                classes.entry(class_of(t, s)).or_default().push(slot);
            }
        }

        // Largest source clusters first, so the sampling budget reaches the
        // classes that dominate the compressed storage before the small ones.
        let mut class_order: Vec<(u32, u32)> = classes.keys().copied().collect();
        class_order.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(b.0.cmp(&a.0)));
        let mut class_rank: std::collections::BTreeMap<(u32, u32), Option<usize>> =
            std::collections::BTreeMap::new();
        let mut sampled_entries = 0usize;
        let mut sampled_blocks = 0usize;
        let mut max_sampled_rank = 0usize;
        'classes: for class in class_order {
            let slots = &classes[&class];
            let take = sample.samples_per_class.min(slots.len());
            let picks: Vec<usize> = if take >= slots.len() {
                (0..slots.len()).collect()
            } else {
                (0..take)
                    .map(|j| j * (slots.len() - 1) / (take - 1).max(1))
                    .collect()
            };
            let mut class_best: Option<usize> = None;
            let mut class_split = false;
            let mut class_sampled = false;
            for &pos in &picks {
                if sampled_blocks >= sample.max_sample_blocks {
                    break 'classes;
                }
                let (t, s) = walk.admissible[slots[pos]];
                let rows = walk.nodes[t].indices.len();
                let cols = walk.nodes[s].all_indices.len();
                let cap = params.max_rank.min(rows).min(cols);
                let worst_cost = cap.saturating_mul(rows + cols);
                if sampled_entries.saturating_add(worst_cost) > sample.max_sample_entries {
                    continue;
                }
                match aca_factor_block(
                    elements,
                    k,
                    &walk.nodes[t].indices,
                    &walk.nodes[s].all_indices,
                    params,
                    false,
                ) {
                    Some((u, v, rank)) => {
                        sampled_entries += rank.saturating_mul(rows + cols);
                        sampled_blocks += 1;
                        class_sampled = true;
                        max_sampled_rank = max_sampled_rank.max(rank);
                        class_best = Some(class_best.map_or(rank, |b| b.max(rank)));
                        // Only the rank is needed here; release the factors so
                        // the sampler never holds more than one block.
                        drop(u);
                        drop(v);
                    }
                    None => {
                        // A genuine split at the cap inside a class that other
                        // samples represent: the charge walk must descend this
                        // family, matching build.
                        sampled_entries = sampled_entries.saturating_add(worst_cost);
                        sampled_blocks += 1;
                        class_sampled = true;
                        class_split = true;
                    }
                }
            }
            if class_sampled {
                class_rank.insert(class, if class_split { None } else { class_best });
            }
        }

        #[cfg(test)]
        let underreport = aca_sample_underreport_sabotage();
        #[cfg(not(test))]
        let underreport = false;
        // Charge the build traversal exactly: accept a block at the sampled
        // rank of its class, descend a family whose rank is unknown or whose
        // factorisation `build` would reject, and account the near pairs the
        // descent actually creates.
        let mut compressed_entries = 0usize;
        let mut near_entries = 0usize;
        let mut near_leaf_pairs = 0usize;
        let mut blocks_at_rank_cap = 0usize;
        let mut stack: Vec<(usize, usize)> = Vec::new();
        for &t in &walk.leaves {
            stack.clear();
            stack.push((t, 0usize));
            while let Some((t, s)) = stack.pop() {
                let rows = walk.nodes[t].indices.len();
                let cols = walk.nodes[s].all_indices.len();
                let cap = params.max_rank.min(rows).min(cols);
                if aca_admissible(&walk.nodes[t], &walk.nodes[s], aca_eta(params))
                    && cap > 0
                    && rows > 1
                    && cols > 1
                {
                    match class_rank.get(&class_of(t, s)) {
                        Some(Some(max_rank)) => {
                            let charge = if underreport {
                                1.min(cap)
                            } else {
                                let slack = ((sample.rank_slack * *max_rank as f64).ceil()
                                    as usize)
                                    .max(sample.min_rank_slack);
                                (*max_rank).saturating_add(slack).min(cap)
                            };
                            compressed_entries = compressed_entries
                                .saturating_add(charge.saturating_mul(rows + cols));
                            continue;
                        }
                        Some(None) => {
                            // Measured split at the cap: descend like `build`.
                        }
                        None => {
                            // No sample for this class: the rank cap, as the
                            // worst-case walk charges.
                            let charge = if underreport { 1.min(cap) } else { cap };
                            compressed_entries = compressed_entries
                                .saturating_add(charge.saturating_mul(rows + cols));
                            blocks_at_rank_cap += 1;
                            continue;
                        }
                    }
                }
                if walk.nodes[s].children.is_empty() {
                    near_leaf_pairs += 1;
                    near_entries = near_entries.saturating_add(rows * walk.nodes[s].indices.len());
                } else {
                    for &ch in &walk.nodes[s].children {
                        stack.push((t, ch));
                    }
                }
            }
        }
        AcaStorageEstimate {
            leaves: walk.leaves.len(),
            blocks: walk.admissible.len(),
            near_leaf_pairs,
            compressed_entries,
            near_entries,
            bytes: 16 * (compressed_entries + near_entries),
            sampled_blocks,
            blocks_at_rank_cap,
            max_sampled_rank,
            worst_case_ranks: false,
        }
    }

    /// Apply the compressed operator `(0.5 I - K)` (`adjoint = false`) or its
    /// exact algebraic transpose (`adjoint = true`).
    pub fn apply(&self, x: &[Complex], adjoint: bool) -> Vec<Complex> {
        assert_eq!(
            x.len(),
            self.n,
            "ACA apply: vector length must equal element count"
        );
        let mut y = vec![Complex::ZERO; self.n];
        for (yi, (&xi, &d)) in y.iter_mut().zip(x.iter().zip(&self.solid_angle_diag)) {
            *yi = xi.scale(d);
        }
        let mut w = vec![Complex::ZERO; self.stats.max_rank.max(1)];
        for b in &self.blocks {
            let t_idx = &self.nodes[b.target_leaf].indices;
            let s_idx = &self.nodes[b.source_node].all_indices;
            if !adjoint {
                for (l, wl) in w.iter_mut().enumerate().take(b.rank) {
                    let v = &b.v[l * s_idx.len()..(l + 1) * s_idx.len()];
                    let mut acc = Complex::ZERO;
                    for (c, &j) in s_idx.iter().enumerate() {
                        acc = acc.add(v[c].mul(x[j]));
                    }
                    *wl = acc;
                }
                for (r, &i) in t_idx.iter().enumerate() {
                    let mut acc = y[i];
                    for (l, &wl) in w.iter().enumerate().take(b.rank) {
                        acc = acc.add(b.u[l * t_idx.len() + r].mul(wl));
                    }
                    y[i] = acc;
                }
            } else {
                for (l, wl) in w.iter_mut().enumerate().take(b.rank) {
                    let u = &b.u[l * t_idx.len()..(l + 1) * t_idx.len()];
                    let mut acc = Complex::ZERO;
                    for (r, &i) in t_idx.iter().enumerate() {
                        acc = acc.add(u[r].mul(x[i]));
                    }
                    *wl = acc;
                }
                for (c, &j) in s_idx.iter().enumerate() {
                    let mut acc = y[j];
                    for (l, &wl) in w.iter().enumerate().take(b.rank) {
                        acc = acc.add(b.v[l * s_idx.len() + c].mul(wl));
                    }
                    y[j] = acc;
                }
            }
        }
        for &(t, s) in &self.near {
            let t_idx = &self.nodes[t].indices;
            let s_idx = &self.nodes[s].indices;
            if !adjoint {
                for &i in t_idx {
                    for &j in s_idx {
                        if i == j {
                            continue;
                        }
                        let coeff = aca_entry(&self.elements, self.k, i, j);
                        y[i] = y[i].add(coeff.mul(x[j]));
                    }
                }
            } else {
                for &i in t_idx {
                    for &j in s_idx {
                        if i == j {
                            continue;
                        }
                        let coeff = aca_entry(&self.elements, self.k, i, j);
                        y[j] = y[j].add(coeff.mul(x[i]));
                    }
                }
            }
        }
        y
    }

    /// Build the host-side CUDA plan for one orientation of this operator.
    ///
    /// Every list is emitted in exactly the order [`Self::apply`] visits it: blocks in
    /// storage order and, within a block, rank terms ascending; near entries in
    /// `(near pair, target row, source column)` order, skipping `i == j`. The factors
    /// and exact near coefficients are the same values the CPU path uses, so the
    /// device arithmetic can reproduce `apply` bit for bit.
    #[cfg(feature = "cuda")]
    pub fn build_cuda_plan(&self, adjoint: bool) -> abras_cuda::BemAcaPlan {
        self.build_cuda_plan_with_sabotage(adjoint, None)
    }

    /// Test-only ablation for the bit-exactness harness: `sabotage_skip_block` drops
    /// one block from the device plan (its rank becomes 0 and no output element walks
    /// it), which must make the CPU/GPU `to_bits()` comparison fail. Production always
    /// calls [`Self::build_cuda_plan`].
    #[cfg(feature = "cuda")]
    pub fn build_cuda_plan_with_sabotage(
        &self,
        adjoint: bool,
        sabotage_skip_block: Option<usize>,
    ) -> abras_cuda::BemAcaPlan {
        let n = self.n;
        let block_count = self.blocks.len();
        let mut w_rank = Vec::with_capacity(block_count);
        let mut w_factor_off = Vec::with_capacity(block_count);
        let mut w_index_start = Vec::with_capacity(block_count + 1);
        let mut w_index: Vec<i32> = Vec::new();
        let mut w_factor_re: Vec<f64> = Vec::new();
        let mut w_factor_im: Vec<f64> = Vec::new();
        let mut w_value_off = Vec::with_capacity(block_count);
        let mut w_value_len = 0usize;
        let mut apply_factor_off = Vec::with_capacity(block_count);
        let mut apply_factor_re: Vec<f64> = Vec::new();
        let mut apply_factor_im: Vec<f64> = Vec::new();
        let mut apply_stride = Vec::with_capacity(block_count);

        for (bi, b) in self.blocks.iter().enumerate() {
            let t_idx = &self.nodes[b.target_leaf].indices;
            let s_idx = &self.nodes[b.source_node].all_indices;
            // Forward reduces V over the source cluster and applies U to the target
            // leaf; the adjoint swaps the roles exactly as `apply` does.
            let (w_factor, w_idx, apply_factor, apply_len) = if adjoint {
                (&b.u, t_idx, &b.v, s_idx.len())
            } else {
                (&b.v, s_idx, &b.u, t_idx.len())
            };
            if sabotage_skip_block == Some(bi) {
                w_rank.push(0);
                w_factor_off.push(w_factor_re.len() as i32);
                w_index_start.push(w_index.len() as i32);
                w_value_off.push(w_value_len as i32);
                apply_factor_off.push(apply_factor_re.len() as i32);
                apply_stride.push(1);
                continue;
            }
            w_rank.push(b.rank as i32);
            w_factor_off.push(w_factor_re.len() as i32);
            for c in w_factor {
                w_factor_re.push(c.re);
                w_factor_im.push(c.im);
            }
            w_index_start.push(w_index.len() as i32);
            w_index.extend(w_idx.iter().map(|&j| j as i32));
            w_value_off.push(w_value_len as i32);
            w_value_len += b.rank;
            apply_factor_off.push(apply_factor_re.len() as i32);
            for c in apply_factor {
                apply_factor_re.push(c.re);
                apply_factor_im.push(c.im);
            }
            apply_stride.push(apply_len as i32);
        }
        w_index_start.push(w_index.len() as i32);

        // Per-output-element block list, appended in block storage order. Rows of one
        // block are contiguous in `apply`, so this is the exact per-element sequence.
        let mut block_entries: Vec<Vec<(i32, i32, i32, i32)>> = vec![Vec::new(); n];
        for (bi, b) in self.blocks.iter().enumerate() {
            if sabotage_skip_block == Some(bi) {
                continue;
            }
            let rank = b.rank as i32;
            let w_off = w_value_off[bi];
            let stride = apply_stride[bi];
            let base = apply_factor_off[bi];
            if adjoint {
                for (c, &j) in self.nodes[b.source_node].all_indices.iter().enumerate() {
                    block_entries[j].push((rank, base + c as i32, stride, w_off));
                }
            } else {
                for (r, &i) in self.nodes[b.target_leaf].indices.iter().enumerate() {
                    block_entries[i].push((rank, base + r as i32, stride, w_off));
                }
            }
        }
        let mut entry_start = Vec::with_capacity(n + 1);
        let mut entry_rank = Vec::new();
        let mut entry_factor = Vec::new();
        let mut entry_stride = Vec::new();
        let mut entry_w = Vec::new();
        entry_start.push(0);
        for list in &block_entries {
            for &(rank, factor, stride, w_off) in list {
                entry_rank.push(rank);
                entry_factor.push(factor);
                entry_stride.push(stride);
                entry_w.push(w_off);
            }
            entry_start.push(entry_rank.len() as i32);
        }

        // Exact near-field entries in `apply` order: pair storage order, then target
        // row ascending, then source column ascending, skipping the diagonal.
        let mut near_entries: Vec<Vec<(i32, f64, f64)>> = vec![Vec::new(); n];
        for &(t, s) in &self.near {
            let t_idx = &self.nodes[t].indices;
            let s_idx = &self.nodes[s].indices;
            for &i in t_idx {
                for &j in s_idx {
                    if i == j {
                        continue;
                    }
                    let coeff = aca_entry(&self.elements, self.k, i, j);
                    if adjoint {
                        near_entries[j].push((i as i32, coeff.re, coeff.im));
                    } else {
                        near_entries[i].push((j as i32, coeff.re, coeff.im));
                    }
                }
            }
        }
        let mut near_start = Vec::with_capacity(n + 1);
        let mut near_index = Vec::new();
        let mut near_cr = Vec::new();
        let mut near_ci = Vec::new();
        near_start.push(0);
        for list in &near_entries {
            for &(index, cr, ci) in list {
                near_index.push(index);
                near_cr.push(cr);
                near_ci.push(ci);
            }
            near_start.push(near_index.len() as i32);
        }

        abras_cuda::BemAcaPlan {
            n,
            adjoint,
            diag: self.solid_angle_diag.clone(),
            block_count,
            w_rank,
            w_factor_off,
            w_index_start,
            w_index,
            w_factor_re,
            w_factor_im,
            w_value_off,
            w_value_len,
            entry_start,
            entry_rank,
            entry_factor,
            entry_stride,
            entry_w,
            apply_factor_re,
            apply_factor_im,
            near_start,
            near_index,
            near_cr,
            near_ci,
        }
    }
}

/// One leaf block of the block-Jacobi preconditioner: the leaf's element
/// indices and the row-major LU factorization of its diagonal near-field block.
struct PrecondBlock {
    idx: Vec<usize>,
    lu: Vec<Complex>,
    piv: Vec<usize>,
}

/// Block-Jacobi preconditioner built from the exact diagonal near-field blocks
/// of an [`AcaHMatrix`]. Every `(t, t)` leaf pair is stored in
/// [`AcaHMatrix::near`] and evaluated entry-by-entry with [`aca_entry`], so the
/// within-leaf block is exact; the far-field ACA blocks and all off-leaf
/// coupling are omitted. The CHIEF penalty enters only through its diagonal,
/// `alpha * sum_c |C[c][i]|^2` (the dense `alpha C^H C` off-diagonal coupling is
/// not represented). For an adjoint solve the diagonal blocks are transposed
/// (`A[j][i]` in row `i`, column `j`), matching the transposed near-field
/// operator the GMRES iteration applies.
struct BlockJacobi {
    blocks: Vec<PrecondBlock>,
}

impl BlockJacobi {
    fn build(
        aca: &AcaHMatrix,
        chief_mat: &[Vec<Complex>],
        chief_alpha: f64,
        identity: bool,
        adjoint: bool,
    ) -> Self {
        // Test-only sabotage: building the forward block for an adjoint solve must
        // raise the measured GMRES iteration count of the adjoint preconditioner test.
        #[cfg(test)]
        let adjoint = if BLOCK_JACOBI_WRONG_ADJOINT_SABOTAGE
            .load(std::sync::atomic::Ordering::Relaxed)
            || block_jacobi_wrong_adjoint_sabotage()
        {
            false
        } else {
            adjoint
        };
        let mut blocks = Vec::new();
        for node in &aca.nodes {
            if !node.children.is_empty() || node.indices.is_empty() {
                continue;
            }
            let idx = node.indices.clone();
            let m = idx.len();
            let mut lu = vec![Complex::ZERO; m * m];
            if identity {
                // Test-only ablation: a no-op preconditioner must not reduce the
                // iteration count, which is what the sabotage assertion checks.
                for (r, slot) in lu.iter_mut().enumerate() {
                    if r % (m + 1) == 0 {
                        *slot = Complex::new(1.0, 0.0);
                    }
                }
            } else {
                for (r, &i) in idx.iter().enumerate() {
                    for (c, &j) in idx.iter().enumerate() {
                        lu[r * m + c] = if i == j {
                            Complex::new(aca.solid_angle_diag[i], 0.0)
                        } else if adjoint {
                            // The adjoint operator's diagonal block is the transpose
                            // of the forward block: row i, column j holds A[j][i].
                            aca_entry(&aca.elements, aca.k, j, i)
                        } else {
                            aca_entry(&aca.elements, aca.k, i, j)
                        };
                    }
                }
                if chief_alpha != 0.0 && !chief_mat.is_empty() {
                    let mut diag = vec![0.0_f64; m];
                    for row in chief_mat {
                        for (r, &i) in idx.iter().enumerate() {
                            diag[r] += row[i].norm_sq();
                        }
                    }
                    for (r, d) in diag.iter().enumerate() {
                        lu[r * m + r] = lu[r * m + r].add(Complex::new(chief_alpha * d, 0.0));
                    }
                }
            }
            let piv = lu_factor(&mut lu, m);
            blocks.push(PrecondBlock { idx, lu, piv });
        }
        Self { blocks }
    }

    fn apply(&self, v: &[Complex]) -> Vec<Complex> {
        let mut out = v.to_vec();
        let mut xb: Vec<Complex> = Vec::new();
        for b in &self.blocks {
            let m = b.idx.len();
            xb.clear();
            xb.extend(b.idx.iter().map(|&i| v[i]));
            lu_solve(&b.lu, &b.piv, m, &mut xb);
            for (r, &i) in b.idx.iter().enumerate() {
                out[i] = xb[r];
            }
        }
        out
    }
}

/// Test-only sabotage for the block-Jacobi reduction assertion: when set, the
/// blocks are replaced by identity so the preconditioner is a no-op. Production
/// builds never read it.
#[cfg(test)]
static BLOCK_JACOBI_IDENTITY_SABOTAGE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Test-only sabotage for the adjoint block-Jacobi assertion: when set, the
/// blocks are built from the forward operator even for an adjoint solve.
#[cfg(test)]
static BLOCK_JACOBI_WRONG_ADJOINT_SABOTAGE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Process-wide arm for the same sabotage (explicit `1`/`true`, cached once):
/// launching the test binary with the variable set makes both comparison runs
/// use forward blocks, reproducing the pre-fix state.
#[cfg(test)]
fn block_jacobi_wrong_adjoint_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(
        || match std::env::var("ABRAS_SABOTAGE_BLOCK_JACOBI_WRONG_ADJOINT") {
            Ok(v) => v == "1" || v == "true",
            Err(_) => false,
        },
    )
}

enum Precond {
    Diagonal(Vec<f64>),
    Block(BlockJacobi),
}

impl Precond {
    fn apply(&self, v: &[Complex]) -> Vec<Complex> {
        match self {
            Precond::Diagonal(d) => v.iter().enumerate().map(|(i, &c)| c.scale(d[i])).collect(),
            Precond::Block(b) => b.apply(v),
        }
    }
}

/// Test-only sabotage for the LU pivot recording: when set, `lu_factor` keeps
/// the pre-fix running-permutation `piv.swap(k, p)` instead of recording the
/// swap target, so [`lu_solve`] replays each swap twice and the solve is
/// wrong. Production builds never read it.
#[cfg(test)]
fn lu_final_pivot_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_LU_FINAL_PIVOT")
                .ok()
                .as_deref(),
        )
    })
}

/// Records the row exchanged with row `k` at elimination step `k`.
/// `piv[k] = p` lets [`lu_solve`] replay the elimination swaps exactly; the
/// sabotage leg restores the old running-permutation recording.
#[inline]
fn record_lu_pivot(piv: &mut [usize], k: usize, p: usize) {
    #[cfg(test)]
    {
        if lu_final_pivot_sabotage() {
            piv.swap(k, p);
            return;
        }
    }
    piv[k] = p;
}

/// In-place LU with partial pivoting on a row-major `m x m` complex matrix.
/// Returns `piv[k]`, the row exchanged with row `k` at elimination step `k`.
fn lu_factor(a: &mut [Complex], m: usize) -> Vec<usize> {
    let mut piv: Vec<usize> = (0..m).collect();
    for k in 0..m {
        let mut p = k;
        let mut best = a[k * m + k].norm_sq();
        for r in (k + 1)..m {
            let v = a[r * m + k].norm_sq();
            if v > best {
                best = v;
                p = r;
            }
        }
        if p != k {
            for c in 0..m {
                a.swap(k * m + c, p * m + c);
            }
            record_lu_pivot(&mut piv, k, p);
        }
        let d = a[k * m + k];
        if d.norm_sq() <= 1e-300 {
            continue;
        }
        for r in (k + 1)..m {
            let f = c_div(a[r * m + k], d);
            a[r * m + k] = f;
            for c in (k + 1)..m {
                let t = a[k * m + c].mul(f);
                a[r * m + c] = a[r * m + c].sub(t);
            }
        }
    }
    piv
}

/// Solve `(P A) x = P b` in place using the factors from [`lu_factor`]:
/// replay the recorded elimination swaps on `b`, then substitute.
fn lu_solve(lu: &[Complex], piv: &[usize], m: usize, b: &mut [Complex]) {
    for (k, &p) in piv.iter().enumerate() {
        if p != k {
            b.swap(k, p);
        }
    }
    for r in 0..m {
        let mut s = b[r];
        for c in 0..r {
            s = s.sub(lu[r * m + c].mul(b[c]));
        }
        b[r] = s;
    }
    for r in (0..m).rev() {
        let mut s = b[r];
        for c in (r + 1)..m {
            s = s.sub(lu[r * m + c].mul(b[c]));
        }
        let d = lu[r * m + r];
        b[r] = if d.norm_sq() > 1e-300 {
            c_div(s, d)
        } else {
            Complex::ZERO
        };
    }
}

/// One exact entry of the double-layer operator (`i != j`).
#[inline]
fn aca_entry(elements: &[BemElement], k: f64, i: usize, j: usize) -> Complex {
    let ej = &elements[j];
    helmholtz_dgreen_dny(k, elements[i].centroid, ej.centroid, ej.normal).scale(-ej.area)
}

/// Strong admissibility between two bounding spheres.
#[inline]
fn aca_admissible(t: &OctreeNode, s: &OctreeNode, eta: f64) -> bool {
    let d = v3_norm(v3_sub(t.center, s.center));
    d > 1e-12 && d > eta * (t.radius + s.radius)
}

/// Effective admissibility parameter for [`aca_admissible`]. Sabotage
/// (`ABRAS_SABOTAGE_ACA_IGNORE_ETA=1`) pins it to the default 1.0, so the
/// caller's eta cannot change the cluster tree and the eta sweep turns red.
#[inline]
fn aca_eta(params: &AcaParams) -> f64 {
    #[cfg(test)]
    if aca_ignore_eta_sabotage() {
        return 1.0;
    }
    params.eta
}

/// Partial-pivoting ACA on the dense block `rows x cols`.
///
/// Returns column-major `U` (`rank x rows`) and `V` (`rank x cols`) with
/// `K(rows, cols) ~= U V^T`, or `None` if the block does not reach
/// [`AcaParams::tolerance`] within [`AcaParams::max_rank`]; the caller then
/// splits the block. The stopping rule is the standard ACA increment test
/// `||u_k|| ||v_k|| <= tol * ||U V^T||_F` (Algorithm 1 of arXiv:2012.14287).
///
/// Pivot rows and columns are never reused. A rank-1 term reproduces its pivot
/// row exactly, so reselecting that row yields an all-zero residual row and a
/// zero pivot; without this rule a 17x2 block stopped at rank 1 with 28%
/// relative error instead of its exact rank 2. A row whose residual vanishes
/// is skipped in favour of an unused row; production accepts a block only when
/// the increment test actually fires.
fn aca_factor_block(
    elements: &[BemElement],
    k: f64,
    rows: &[usize],
    cols: &[usize],
    params: &AcaParams,
    sabotage_pivot: bool,
) -> Option<(Vec<Complex>, Vec<Complex>, usize)> {
    let m = rows.len();
    let n = cols.len();
    if m == 0 || n == 0 {
        return None;
    }
    let max_rank = params.max_rank.min(m).min(n);
    if max_rank == 0 {
        return None;
    }
    // Sabotage (`ABRAS_SABOTAGE_ACA_IGNORE_TOLERANCE=1`): use the historical fixed
    // 1e-4 for every block, so the caller's tolerance has no effect and the
    // tolerance-ordering test turns red.
    #[cfg(test)]
    let tol = if aca_ignore_tolerance_sabotage() {
        1.0e-4
    } else {
        params.tolerance.max(0.0)
    };
    #[cfg(not(test))]
    let tol = params.tolerance.max(0.0);
    let mut u_cols: Vec<Vec<Complex>> = Vec::with_capacity(max_rank);
    let mut v_cols: Vec<Vec<Complex>> = Vec::with_capacity(max_rank);
    let mut frob_sq = 0.0_f64;
    let mut converged = false;
    // A pivot row reproduced by the current rank-1 term has an exactly zero
    // residual row, so the same row must never be selected twice. Tracking the
    // used rows and columns is what makes the partial-pivot choice terminate
    // with a genuine residual test instead of a zero pivot (the bug that made
    // a block with a 17x2 shape stop at rank 1 with 28% error).
    let mut used_rows = vec![false; m];
    let mut used_cols = vec![false; n];
    let mut pivot_row = 0usize;

    'rank: for _ in 0..max_rank {
        // Residual row at a fresh pivot row and the pivot-column choice.
        let (a, pj) = loop {
            if pivot_row >= m {
                break 'rank;
            }
            let pi = rows[pivot_row];
            let mut a = vec![Complex::ZERO; n];
            for (cj, &j) in cols.iter().enumerate() {
                a[cj] = aca_entry(elements, k, pi, j);
            }
            for (l, v) in v_cols.iter().enumerate() {
                let u = u_cols[l][pivot_row];
                if u.re != 0.0 || u.im != 0.0 {
                    for (cj, aj) in a.iter_mut().enumerate() {
                        *aj = aj.sub(u.mul(v[cj]));
                    }
                }
            }
            if sabotage_pivot {
                break (a, 0);
            }
            // Pivot column: largest residual entry among still-unused columns.
            let mut best = usize::MAX;
            let mut best_sq = -1.0_f64;
            for (cj, aj) in a.iter().enumerate() {
                if used_cols[cj] {
                    continue;
                }
                let m2 = aj.norm_sq();
                if m2 > best_sq {
                    best_sq = m2;
                    best = cj;
                }
            }
            if best == usize::MAX {
                break 'rank;
            }
            if !best_sq.is_finite() || best_sq <= 0.0 {
                // This row is already represented; use a different pivot row.
                used_rows[pivot_row] = true;
                match (0..m).find(|&r| !used_rows[r]) {
                    Some(r) => {
                        pivot_row = r;
                        continue;
                    }
                    None => break 'rank,
                }
            }
            break (a, best);
        };
        let pivot = a[pj];
        let pivot_sq = pivot.norm_sq();
        if !pivot_sq.is_finite() || pivot_sq <= 0.0 {
            // Only the sabotage ablation can get here (it reuses row/column 0);
            // the production path skips a vanished row above.
            break;
        }
        let mut v = Vec::with_capacity(n);
        for &aj in &a {
            v.push(aj.div(pivot));
        }

        // Residual column at the pivot column.
        let pj_global = cols[pj];
        let mut b = vec![Complex::ZERO; m];
        for (ri, &i) in rows.iter().enumerate() {
            b[ri] = aca_entry(elements, k, i, pj_global);
        }
        for (l, u) in u_cols.iter().enumerate() {
            let vp = v_cols[l][pj];
            if vp.re != 0.0 || vp.im != 0.0 {
                for (ri, bi) in b.iter_mut().enumerate() {
                    *bi = bi.sub(vp.mul(u[ri]));
                }
            }
        }
        let u = b;

        let un: f64 = u.iter().map(|c| c.norm_sq()).sum::<f64>().sqrt();
        let vn: f64 = v.iter().map(|c| c.norm_sq()).sum::<f64>().sqrt();
        let cross = un * vn;
        if !cross.is_finite() {
            return None;
        }
        frob_sq += cross * cross;
        u_cols.push(u);
        v_cols.push(v);
        used_rows[pivot_row] = true;
        used_cols[pj] = true;

        if cross <= tol * frob_sq.sqrt().max(1e-300) {
            converged = true;
            break;
        }
        if sabotage_pivot {
            continue;
        }
        // Next pivot row: largest entry of the new U column among unused rows.
        let mut best = usize::MAX;
        let mut best_sq = -1.0_f64;
        for (ri, ui) in u_cols.last().expect("just pushed").iter().enumerate() {
            if used_rows[ri] {
                continue;
            }
            let m2 = ui.norm_sq();
            if m2 > best_sq {
                best_sq = m2;
                best = ri;
            }
        }
        match best {
            usize::MAX => break,
            r => pivot_row = r,
        }
    }

    let rank = u_cols.len();
    if rank == 0 {
        return None;
    }
    // Sabotage (`ABRAS_SABOTAGE_ACA_TRUNCATE_AT_CAP=1`): store a block that hit the
    // rank cap without meeting the tolerance, so the split-not-truncate test turns
    // red instead of the block being split into exact leaf pairs.
    #[cfg(test)]
    let truncate_at_cap = aca_truncate_at_cap_sabotage();
    #[cfg(not(test))]
    let truncate_at_cap = false;
    // Production accepts only a block that actually met the tolerance; a
    // truncated factorisation is never silently stored. The sabotage ablation
    // keeps whatever it has, so the pivot-choice effect is visible in the
    // approximation error instead of being masked by splitting.
    if !converged && !sabotage_pivot && !truncate_at_cap {
        return None;
    }
    let mut u_flat = vec![Complex::ZERO; rank * m];
    let mut v_flat = vec![Complex::ZERO; rank * n];
    for l in 0..rank {
        u_flat[l * m..(l + 1) * m].copy_from_slice(&u_cols[l]);
        v_flat[l * n..(l + 1) * n].copy_from_slice(&v_cols[l]);
    }
    Some((u_flat, v_flat, rank))
}

/// Which matrix-vector operator a BEM solve used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BemOperator {
    /// Exact dense `O(n^2)` double-layer operator ([`FmmBemSolver::matvec_exact`]).
    DenseExact,
    /// ACA-compressed H-matrix operator ([`AcaHMatrix`]).
    AcaHMatrix,
    /// Octree p=1 dipole-only far field ([`FmmBemSolver::matvec_fmm_dipole_p1`]).
    FmmDipoleP1,
    /// Degree-[`FmmBemSolver::fmm_degree`] (default 3) multipole far field
    /// ([`FmmBemSolver::matvec_fmm`]) with exact near field and solid-angle
    /// diagonal. CPU only: there is no device multipole kernel, so a CUDA
    /// request records a CPU fallback instead of silently substituting p=1.
    FmmMultipole,
}

impl BemOperator {
    pub fn label(self) -> &'static str {
        match self {
            Self::DenseExact => "dense-exact",
            Self::AcaHMatrix => "aca-hmatrix",
            Self::FmmDipoleP1 => "fmm-p1-dipole",
            Self::FmmMultipole => "fmm-multipole",
        }
    }
}

/// Stage name under which one GPU matvec outcome is recorded: the ACA kernel has
/// its own stage so a failed ACA apply can never be misfiled as a generic dense
/// matvec. Both the success and the failure path of the GMRES matvec closure use
/// this one selector, so they cannot disagree.
///
/// Sabotage (`ABRAS_SABOTAGE_BEM_ACA_FAILURE_MISSTAGE=1`, test builds only):
/// restore the pre-fix behavior for the failure path — a failed ACA apply is
/// recorded under `"bem-matvec"` — so
/// `failed_aca_apply_is_recorded_under_the_aca_stage` turns red.
#[cfg(any(feature = "cuda", test))]
fn gpu_matvec_stage(operator: BemOperator, failed: bool) -> &'static str {
    // Used on every cfg path: in release builds the failure path intentionally
    // shares the success stage, and in test builds the sabotage branch reads it.
    let _ = failed;
    #[cfg(test)]
    if failed && operator == BemOperator::AcaHMatrix && bem_aca_failure_misstage_sabotage() {
        return "bem-matvec";
    }
    match operator {
        BemOperator::AcaHMatrix => "bem-aca",
        _ => "bem-matvec",
    }
}

/// Default HRTF-shape error target for operator selection (roadmap target
/// `<= 1-1.5 dB` to 16 kHz). This is the operator's own error against the exact
/// dense operator; the dense operator's discretisation floor is separate.
///
/// On the 2048-element sphere used by the harness that floor is 0.69 dB at
/// 16 kHz but 3.01 dB at 8 kHz: the 8 kHz sphere is under-resolved
/// (`h ~ 10.4 mm` against `lambda/6 = 7.2 mm`), so the absolute vs-Mie error
/// there exceeds 1.5 dB for every operator, dense included. The 16 kHz
/// absolute error is 0.69 dB with the policy-selected ACA operator.
pub const DEFAULT_BEM_HRTF_TARGET_DB: f64 = 1.5;

/// Default GMRES iteration cap for production BEM solves (previously the literal
/// `120`). A difficult but convergent solve must not be cut off mid-restart, so
/// the cap is raised; it is paired with the unconditional final-true-residual
/// measurement in [`FmmBemSolver::solve_gmres`], which prints
/// [`BEM_GMRES_LOUD_RESIDUAL`]-style failures to stderr and records the value in
/// [`GmresReport::final_true_residual`], so a larger cap never hides a
/// non-converged result.
pub const DEFAULT_BEM_MAX_GMRES_ITERS: usize = 500;

/// Loud-failure threshold on the final true `||r||/||b||` of a GMRES solve.
/// Above this the solve prints a `BEM GMRES NOT CONVERGED` line to stderr. The
/// solve still returns its vector (the entry points are infallible), but a
/// non-converged result is never silent, and the measured value is always
/// available in [`GmresReport::final_true_residual`].
pub const BEM_GMRES_LOUD_RESIDUAL: f64 = 1.0e-4;

/// Whether a final unpreconditioned residual must be reported loudly.
///
/// A non-finite residual (NaN or infinity from a non-finite operator
/// coefficient, mesh coordinate or wavenumber) fails every `>`/`<=` comparison
/// in GMRES, so a bare `residual > threshold` silently accepts the worst
/// possible non-convergence. Non-finite is always a loud failure; the threshold
/// only decides between finite residuals.
#[inline]
fn bem_gmres_loud_gate(residual: f64) -> bool {
    #[cfg(test)]
    let ignore_non_finite = bem_gmres_loud_gate_nan_sabotage();
    #[cfg(not(test))]
    let ignore_non_finite = false;
    if ignore_non_finite {
        return residual > BEM_GMRES_LOUD_RESIDUAL;
    }
    !residual.is_finite() || residual > BEM_GMRES_LOUD_RESIDUAL
}

/// Default inner restart length of the restarted complex GMRES. The restart
/// bounds the Krylov basis at `n * restart` complex vectors (`16 * n * restart`
/// bytes: 158 MB at the 19,798-element graded HUTUBS mesh, 904 MB at the
/// 113k-element legacy mesh), so it is a memory knob, not a convergence knob.
///
/// Measured on the 19,798-element graded HUTUBS mesh at 8 kHz (ACA, GPU): the
/// historical restart of 32 stagnates at `||r||/||b|| = 0.173` after 500
/// iterations, while 500 converges in 395 iterations to `6.6e-13`. The stall is
/// restarted-GMRES stagnation, so the default carries the measured-convergent
/// restart; an over-cap solve is still caught by the unconditional final
/// residual gate rather than returned silently.
pub const DEFAULT_BEM_GMRES_RESTART: usize = 500;

/// Measured operator-attributable HRTF-shape error of the ACA H-matrix on the
/// exact 2048-element sphere at 16 kHz, relative to the exact dense operator:
/// mean 0.00045 dB, RMS 0.00179 dB, max 0.00433 dB over 16 ear-direction pairs
/// (`aca_hrtf_delta_vs_dense_16k`). 0.005 dB is that maximum rounded up.
/// Updated only from a run of that measurement.
pub const ACA_MEASURED_HRTF_ERROR_DB: f64 = 0.005;

/// Measured p=1 dipole FMM HRTF-shape error at 16 kHz (`theta` 0.35, leaf 16,
/// exact sphere, analytic Mie reference).
pub const FMM_MEASURED_HRTF_ERROR_DB: f64 = 8.34;

/// Largest `k * a_leaf` at which the p=1 dipole FMM measured HRTF error stays
/// at or below [`FMM_SAFE_HRTF_ERROR_DB`] (0.141 -> 0.059 dB at 500 Hz,
/// 0.282 -> 0.245 dB at 1 kHz on the exact sphere sweep).
pub const FMM_SAFE_KA_LEAF: f64 = 0.30;

/// Conservative measured error bound for the p=1 FMM inside
/// [`FMM_SAFE_KA_LEAF`].
pub const FMM_SAFE_HRTF_ERROR_DB: f64 = 0.25;

/// Largest `k * a_leaf` covered by the measured multipole sphere HRTF sweep
/// (the exact 2048-element sphere at 4 kHz, `k * a_leaf` 1.087).
///
/// The sweep's 8 kHz sample (`k * a_leaf` 2.173) converged (both solves at
/// `1e-8`) but measured 4.14 dB, and the 16 kHz sample (4.346) measured
/// 7.43 dB with its multipole GMRES leg hitting the 300-iteration cap
/// (unpreconditioned residual 0.87): degree-3 truncation is out of its band
/// there, so both samples are reported by the measurement test but
/// deliberately left uncertified.
pub const FMM_MULTIPOLE_MAX_KA_LEAF: f64 = 1.087;

/// Measured maximum sphere HRTF-shape RMS error of the degree-3 multipole
/// operator over the converged [`FMM_MULTIPOLE_MAX_KA_LEAF`] samples
/// (0.0003 dB at 500 Hz, 0.0013 dB at 1 kHz, 0.031 dB at 2 kHz, 0.111 dB at
/// 4 kHz; multipole vs exact dense, both solved to `1e-8`).
pub const FMM_MULTIPOLE_MEASURED_HRTF_ERROR_DB: f64 = 0.12;

/// Which far-field FMM operator the policy selects when neither the exact dense
/// operator nor the ACA H-matrix is certified/affordable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BemFmmOperator {
    /// p=1 dipole Barnes-Hut operator. Retained as the CUDA parity operator and
    /// as the parity leg in the multipole tests; certified only for
    /// `k * a_leaf <= FMM_SAFE_KA_LEAF`. Default: it is the measured-cheap
    /// operator in that band (2.0M vs 64.2M estimated complex MACs per matvec
    /// on the 2048-element sphere at `ka = 3.0`), and both meet the HRTF
    /// target there, so the multipole is opt-in until a cost benchmark justifies
    /// otherwise.
    #[default]
    DipoleP1,
    /// Degree-3 multipole operator. Certified up to `FMM_MULTIPOLE_MAX_KA_LEAF`
    /// (wider than p=1's band) but CPU only.
    Multipole,
}

/// Inner-GMRES preconditioner choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BemPreconditioner {
    /// Scalar Jacobi: scale by the reciprocal solid-angle diagonal.
    Diagonal,
    /// Block Jacobi from the exact diagonal near-field blocks of the ACA
    /// operator: one dense complex LU per octree leaf. The CHIEF penalty enters
    /// only through its diagonal (`alpha * sum_c |C[c][i]|^2`); the dense
    /// off-diagonal `alpha C^H C` coupling is not represented in the blocks.
    BlockJacobi,
}

/// Operator-selection policy. When no accelerated operator can be certified
/// against [`Self::target_hrtf_error_db`] the selection falls back to the exact
/// dense operator (if the mesh fits the dense cap) and otherwise records an
/// explicit `meets_target = false` choice. The policy-driven solve entry points
/// remain infallible; callers that must not run an uncertified operator or an
/// unbounded solve use [`FmmBemSolver::plan_reciprocal_hrtfs`], which refuses
/// both before any operator is built.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BemOperatorPolicy {
    pub target_hrtf_error_db: f64,
    /// Largest mesh for which the exact dense operator is considered affordable.
    /// `n^2` complex entries: 4096 elements is ~268 MB per assembled matrix.
    pub max_dense_elements: usize,
    /// Below this `k * a_eff` the exact dense operator is preferred when affordable.
    /// At 16 kHz a 2048-element sphere has `k a = 25.6`, while 500 Hz has 0.8.
    pub dense_max_ka: f64,
    pub aca: AcaParams,
    /// Hard ceiling on the host memory the ACA H-matrix may allocate, in bytes.
    /// [`FmmBemSolver::select_operator`] checks it against
    /// [`AcaHMatrix::estimate_storage_sampled`] before the build and refuses an
    /// over-budget ACA candidate instead of attempting the allocation. The
    /// sampled projection measures the ACA rank on a deterministic spread of
    /// blocks; the worst-case [`AcaHMatrix::estimate_storage`] rank cap is kept
    /// as the fallback for unsampled classes and as the strict envelope.
    ///
    /// Default 16 GiB: the measured 8192-element sphere stores 40.5M complex
    /// entries (648 MB), the `O(n log n)` extrapolation to the claimed
    /// 15k-25k-element production range is ~2.4 GB, and the measured
    /// projection keeps that range admissible with several times headroom. The
    /// 32,768-element capture-scale head projected 16.56 GiB under the rank cap
    /// but 5.30 GiB measured, so the sampled projection admits it while the
    /// 113k HUTUBS mesh (whose 0.6x-dense extrapolation is ~120 GB) stays
    /// refused.
    pub max_aca_bytes: usize,
    /// `k * a_leaf` ceiling for the measured-safe p=1 dipole FMM.
    pub fmm_max_ka_leaf: f64,
    /// FMM far-field operator used whenever the selection needs an FMM.
    /// [`BemFmmOperator::DipoleP1`] (default) keeps the measured-cheap p=1
    /// parity operator and its [`FMM_SAFE_KA_LEAF`] certification;
    /// [`BemFmmOperator::Multipole`] selects [`FmmBemSolver::matvec_fmm`],
    /// certified over the wider [`FMM_MULTIPOLE_MAX_KA_LEAF`] band at a
    /// measured higher per-matvec cost.
    pub fmm_operator: BemFmmOperator,
    /// GMRES iteration cap used by the policy-driven solves. Raising it never
    /// relaxes convergence: the final true residual is always measured and a
    /// miss above [`BEM_GMRES_LOUD_RESIDUAL`] is reported loudly.
    pub max_gmres_iters: usize,
    /// Inner-GMRES preconditioner. Default [`BemPreconditioner::Diagonal`], the
    /// historical scalar Jacobi; `BlockJacobi` is a measured cost knob and
    /// falls back to the diagonal for non-ACA operators.
    pub preconditioner: BemPreconditioner,
    /// Inner GMRES restart length (basis vectors kept before a restart). Capped
    /// by `max_gmres_iters`. The default is the measured-convergent restart for
    /// the graded HUTUBS mesh (see [`DEFAULT_BEM_GMRES_RESTART`]); the historical
    /// 32 stagnates there, and the final true-residual gate is what keeps a
    /// short restart honest, so this is not a convergence relaxation.
    pub gmres_restart: usize,
}

impl Default for BemOperatorPolicy {
    fn default() -> Self {
        Self {
            target_hrtf_error_db: DEFAULT_BEM_HRTF_TARGET_DB,
            max_dense_elements: 4096,
            dense_max_ka: 2.5,
            aca: AcaParams::default(),
            max_aca_bytes: 16 * 1024 * 1024 * 1024,
            fmm_max_ka_leaf: FMM_SAFE_KA_LEAF,
            fmm_operator: BemFmmOperator::default(),
            max_gmres_iters: DEFAULT_BEM_MAX_GMRES_ITERS,
            preconditioner: BemPreconditioner::Diagonal,
            gmres_restart: DEFAULT_BEM_GMRES_RESTART,
        }
    }
}

/// Convergence report for one diagonal-preconditioned restarted GMRES solve.
///
/// Filled only by [`FmmBemSolver::solve_reciprocal_hrtfs_with_limits`]; the
/// production entry points pass no report and allocate nothing for it. The
/// true relative residual is evaluated once per restart (`restart_residuals`);
/// the GMRES estimate `|g_{j+1}| / ||b||` is recorded after every inner
/// iteration (`estimates`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GmresReport {
    pub iterations: usize,
    pub max_iters: usize,
    pub tol: f64,
    pub restart_residuals: Vec<f64>,
    pub estimates: Vec<f64>,
    /// True `||r||/||b||` of the returned vector, measured with one extra
    /// matvec after the loop terminates. Unlike `restart_residuals`, this is
    /// always the residual of the final iterate, including a solve that hit
    /// `max_iters` mid-restart. Above [`BEM_GMRES_LOUD_RESIDUAL`] the solve
    /// also prints a `BEM GMRES NOT CONVERGED` line to stderr.
    pub final_true_residual: Option<f64>,
    /// True `||r||/||b||` of the ORIGINAL (unpreconditioned) system for the
    /// returned vector: `||rhs - A x|| / ||rhs||`, measured with one extra raw
    /// operator application. This is the value the loud gate reports; the
    /// preconditioned value stays in [`Self::final_true_residual`].
    pub final_unpreconditioned_residual: Option<f64>,
}

/// The operator chosen for one `(solver, k)` solve, with its measured/estimated
/// error bound and the reason the choice was made.
#[derive(Debug, Clone, PartialEq)]
pub struct BemOperatorChoice {
    pub operator: BemOperator,
    pub wavenumber: f64,
    /// `k *` the largest FMM octree leaf radius.
    pub ka_leaf: f64,
    /// Measured/estimated HRTF-shape error of this operator against the exact
    /// dense operator, in dB.
    pub predicted_operator_error_db: f64,
    pub target_operator_error_db: f64,
    pub meets_target: bool,
    pub justification: String,
}

const BEM_OPERATOR_LOG_CAP: usize = 4096;
static BEM_OPERATOR_LOG: OnceLock<Mutex<Vec<BemOperatorChoice>>> = OnceLock::new();

/// Estimated cost of one policy-driven reciprocal HRTF solve, computed by
/// [`FmmBemSolver::plan_reciprocal_hrtfs`] before any operator is built or any
/// GMRES iteration runs.
#[derive(Debug, Clone, PartialEq)]
pub struct BemSolvePlan {
    /// The operator the policy selected, with its measured/estimated HRTF error.
    pub choice: BemOperatorChoice,
    /// Number of BEM unknowns (surface elements) in the solve.
    pub unknowns: usize,
    /// Number of reciprocal adjoint solves the caller plans (one per ear).
    pub ears: usize,
    /// GMRES iteration cap the policy-driven solve will use.
    pub max_gmres_iters: usize,
    /// Estimated complex multiply-adds for one operator application: exact
    /// `n^2` for the dense operator, the ACA storage projection for the
    /// H-matrix, and a kernel-free octree walk for the p=1 FMM.
    pub matvec_macs: u128,
    /// `ears * (max_gmres_iters + restarts + 2) * matvec_macs`, where
    /// `restarts = ceil(max_gmres_iters / effective_restart)` (0 when the cap is
    /// 0): one residual application per GMRES restart, up to `max_gmres_iters`
    /// inner iterations, and the two final true-residual measurements per ear.
    /// The `+3` shortcut is exact only for a single restart; a policy with
    /// `gmres_restart < max_gmres_iters` pays one residual matvec per restart.
    pub total_macs: u128,
}

/// Caller-supplied pre-solve limits for
/// [`FmmBemSolver::plan_reciprocal_hrtfs`]. The default is permissive
/// (`max_total_macs = u128::MAX`, certification not required), so a plan is a
/// pure measurement unless a caller opts into a refusal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BemSolveBudget {
    /// Hard ceiling on [`BemSolvePlan::total_macs`].
    pub max_total_macs: u128,
    /// Refuse a plan whose operator is not certified against the policy target
    /// (`BemOperatorChoice::meets_target == false`).
    pub require_certified_operator: bool,
}

impl Default for BemSolveBudget {
    fn default() -> Self {
        Self {
            max_total_macs: u128::MAX,
            require_certified_operator: false,
        }
    }
}

/// Why [`FmmBemSolver::plan_reciprocal_hrtfs`] refused a solve before building
/// an operator or running an iteration.
#[derive(Debug, Clone, PartialEq)]
pub enum BemPlanRefusal {
    /// The selected operator's measured/estimated HRTF error exceeds the
    /// policy target, and the budget requires a certified operator.
    UncertifiedOperator { choice: BemOperatorChoice },
    /// The estimated work exceeds [`BemSolveBudget::max_total_macs`].
    BudgetExceeded {
        plan: Box<BemSolvePlan>,
        max_total_macs: u128,
    },
}

impl std::fmt::Display for BemPlanRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UncertifiedOperator { choice } => write!(
                f,
                "operator {} is not certified: estimated HRTF error {:.2} dB exceeds the \
                 {:.2} dB target ({})",
                choice.operator.label(),
                choice.predicted_operator_error_db,
                choice.target_operator_error_db,
                choice.justification
            ),
            Self::BudgetExceeded {
                plan,
                max_total_macs,
            } => write!(
                f,
                "estimated solve work {} complex MACs (n={}, {} ear(s) x {} iterations, \
                 {} MACs per matvec) exceeds the {} MAC budget",
                plan.total_macs,
                plan.unknowns,
                plan.ears,
                plan.max_gmres_iters,
                plan.matvec_macs,
                max_total_macs
            ),
        }
    }
}

impl std::error::Error for BemPlanRefusal {}

fn operator_log() -> &'static Mutex<Vec<BemOperatorChoice>> {
    BEM_OPERATOR_LOG.get_or_init(|| Mutex::new(Vec::new()))
}

/// Record one solve's operator choice. The log is process-wide, capped at
/// [`BEM_OPERATOR_LOG_CAP`] entries, and never affects the solve.
fn record_operator_choice(choice: &BemOperatorChoice) {
    let mut log = operator_log()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if log.len() < BEM_OPERATOR_LOG_CAP {
        log.push(choice.clone());
    }
}

/// Snapshot of every operator choice recorded by BEM solves in this process.
pub fn operator_choice_log() -> Vec<BemOperatorChoice> {
    operator_log()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
}

/// Clear the process-wide operator-choice log (tests and CLI report resets).
pub fn clear_operator_choice_log() {
    operator_log()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clear();
}

impl FmmBemSolver {
    /// Build the ACA H-matrix operator for wavenumber `k`.
    pub fn build_aca_operator(&self, k: f64, params: &AcaParams) -> AcaHMatrix {
        AcaHMatrix::build(&self.elements, &self.solid_angle_diag, k, params)
    }

    fn fmm_predicted_error_db(ka_leaf: f64) -> f64 {
        if ka_leaf <= FMM_SAFE_KA_LEAF {
            FMM_SAFE_HRTF_ERROR_DB
        } else {
            FMM_MEASURED_HRTF_ERROR_DB
        }
    }

    /// Predicted sphere HRTF-shape error of the degree-3 multipole operator.
    ///
    /// Inside [`FMM_MULTIPOLE_MAX_KA_LEAF`] the bound is the measured maximum
    /// over the sphere sweep documented on that constant. Outside it the
    /// operator has no measurement, so the choice is explicitly uncertified
    /// (`+inf` dB) instead of extrapolating a series whose truncation error
    /// grows with `k * a_leaf`.
    fn fmm_multipole_predicted_error_db(ka_leaf: f64) -> f64 {
        // Sabotage (`ABRAS_SABOTAGE_FMM_CERT_EXTRAPOLATE=1`): extrapolate the in-band
        // measurement beyond its k*a_leaf band, so the multipole is silently
        // certified at 16 kHz and the out-of-band refusal test turns red.
        #[cfg(test)]
        if fmm_cert_extrapolate_sabotage() {
            return FMM_MULTIPOLE_MEASURED_HRTF_ERROR_DB;
        }
        if ka_leaf <= FMM_MULTIPOLE_MAX_KA_LEAF {
            FMM_MULTIPOLE_MEASURED_HRTF_ERROR_DB
        } else {
            f64::INFINITY
        }
    }

    /// Render a predicted FMM error for the operator-choice justifications.
    /// An infinite bound means "no measurement in this `k * a_leaf` regime",
    /// which is stated explicitly rather than printed as `inf dB`.
    fn fmm_error_bound_text(bound: f64) -> String {
        if bound.is_finite() {
            format!("{bound:.2} dB")
        } else {
            "uncertified outside the measured k*a_leaf band".to_string()
        }
    }

    /// The policy's configured FMM operator and its predicted error at
    /// `ka_leaf`. Selection branches use this so the recorded choice and the
    /// solve dispatch can never disagree with [`BemOperatorPolicy::fmm_operator`].
    fn fmm_choice(&self, policy: &BemOperatorPolicy, ka_leaf: f64) -> (BemOperator, f64) {
        match policy.fmm_operator {
            BemFmmOperator::DipoleP1 => (
                BemOperator::FmmDipoleP1,
                Self::fmm_predicted_error_db(ka_leaf),
            ),
            BemFmmOperator::Multipole => (
                BemOperator::FmmMultipole,
                Self::fmm_multipole_predicted_error_db(ka_leaf),
            ),
        }
    }

    /// Choose the production operator for wavenumber `k` under `policy`.
    ///
    /// The decision is recorded in the process-wide operator log by the solve
    /// entry points; this function itself is side-effect free.
    pub fn select_operator(&self, k: f64, policy: &BemOperatorPolicy) -> BemOperatorChoice {
        self.select_operator_with_estimate(k, policy).0
    }

    /// [`Self::select_operator`], also returning the sampled-rank storage
    /// projection it consulted (when an ACA estimate was needed). The plan
    /// reuses this projection so a plan and the selection it reports cannot
    /// disagree, and the sampler runs once per plan instead of twice.
    fn select_operator_with_estimate(
        &self,
        k: f64,
        policy: &BemOperatorPolicy,
    ) -> (BemOperatorChoice, Option<AcaStorageEstimate>) {
        let n = self.elements.len();
        let ka = k * self.eff_radius_m;
        let ka_leaf = k * self.octree.max_leaf_radius();
        let target = policy.target_hrtf_error_db;
        let aca_bound = ACA_MEASURED_HRTF_ERROR_DB;
        let (fmm_operator, fmm_bound) = self.fmm_choice(policy, ka_leaf);
        let dense_ok = n <= policy.max_dense_elements;

        let dense_low_freq = dense_ok && ka <= policy.dense_max_ka;
        let dense_no_certified_accelerator = dense_ok && aca_bound > target;
        // Project the ACA build before committing to it. The block structure
        // is exact arithmetic over the tree `build` walks; the rank is sampled
        // from a deterministic spread of blocks per source-size class
        // (`estimate_storage_sampled`) instead of charging the hard cap.
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        let aca_estimate = if dense_low_freq || dense_no_certified_accelerator {
            None
        } else {
            Some(AcaHMatrix::estimate_storage_sampled(
                &self.elements,
                k,
                &policy.aca,
                &AcaSampleParams::default(),
            ))
        };
        #[cfg(test)]
        let skip_budget = aca_skip_budget_sabotage();
        #[cfg(not(test))]
        let skip_budget = false;
        // The rank-cap walk is a conservative envelope and is checked as-is;
        // the sampled projection must leave the measured-envelope headroom.
        let headroom = |e: &AcaStorageEstimate| {
            if e.worst_case_ranks {
                1.0
            } else {
                ACA_SAMPLED_BUDGET_HEADROOM
            }
        };
        let aca_fits = skip_budget
            || aca_estimate
                .as_ref()
                .is_none_or(|e| e.bytes as f64 * headroom(e) <= policy.max_aca_bytes as f64);
        let aca_refusal = aca_estimate.as_ref().and_then(|e| {
            (!skip_budget && e.bytes as f64 * headroom(e) > policy.max_aca_bytes as f64).then(
                || {
                    let kind = if e.worst_case_ranks {
                        "rank-cap"
                    } else {
                        "sampled-rank"
                    };
                    let margin = headroom(e);
                    format!(
                        "ACA refused before allocation: {kind} projected {:.2} GiB ({} bytes; {} \
                         blocks, {} rank-sampled, {} block visits charged at rank<={} plus {} exact \
                         near entries, 16 B/complex) x {margin:.2} headroom exceeds the {:.2} GiB \
                         budget",
                        e.bytes as f64 / GIB,
                        e.bytes,
                        e.blocks,
                        e.sampled_blocks,
                        e.blocks_at_rank_cap,
                        policy.aca.max_rank,
                        e.near_entries,
                        policy.max_aca_bytes as f64 / GIB
                    )
                },
            )
        });
        let aca_note = aca_refusal
            .as_ref()
            .map(|why| format!("; {why}"))
            .unwrap_or_default();
        let aca_storage_note = aca_estimate
            .as_ref()
            .filter(|e| e.bytes as f64 * headroom(e) <= policy.max_aca_bytes as f64)
            .map(|e| {
                let kind = if e.worst_case_ranks {
                    "rank-cap"
                } else {
                    "sampled-rank"
                };
                let margin = headroom(e);
                format!(
                    "; {kind} projected storage {:.2} GiB x {margin:.2} headroom <= {:.2} GiB \
                     budget ({} of {} blocks rank-sampled, max sampled rank {})",
                    e.bytes as f64 / GIB,
                    policy.max_aca_bytes as f64 / GIB,
                    e.sampled_blocks,
                    e.blocks,
                    e.max_sampled_rank
                )
            })
            .unwrap_or_default();

        let (operator, predicted, justification) = if dense_low_freq
            || dense_no_certified_accelerator
        {
            let why = if dense_low_freq {
                format!(
                    "ka={ka:.3} <= {:.2} (low-frequency regime)",
                    policy.dense_max_ka
                )
            } else {
                format!(
                    "no accelerated operator is certifiable at this target (ACA measured \
                     bound {aca_bound:.3} dB > target {target:.2} dB)"
                )
            };
            (
                BemOperator::DenseExact,
                0.0,
                format!(
                    "exact dense reference: n={n} <= {} and {why}; \
                     operator error 0 dB by definition",
                    policy.max_dense_elements
                ),
            )
        } else if aca_bound <= target && aca_fits {
            (
                BemOperator::AcaHMatrix,
                aca_bound,
                format!(
                    "ACA H-matrix (tol={:.1e}, max_rank={}, leaf_cap={}, eta={:.1}): \
                     measured sphere HRTF error {aca_bound:.2} dB <= target {target:.2} dB; \
                     k*a_leaf={ka_leaf:.2}{aca_storage_note}",
                    policy.aca.tolerance, policy.aca.max_rank, policy.aca.leaf_cap, policy.aca.eta
                ),
            )
        } else if ka_leaf <= policy.fmm_max_ka_leaf && fmm_bound <= target {
            (
                fmm_operator,
                fmm_bound,
                format!(
                    "{} FMM: k*a_leaf={ka_leaf:.3} <= {:.2}; measured sphere \
                     HRTF error {fmm_bound:.2} dB (theta 0.35, leaf 16) <= target {target:.2} dB\
                     {aca_note}",
                    fmm_operator.label(),
                    policy.fmm_max_ka_leaf
                ),
            )
        } else if policy.fmm_operator == BemFmmOperator::Multipole && fmm_bound <= target {
            // The multipole is certified beyond the p=1 `k*a_leaf` band by its
            // own measured sweep; select it as a certified operator rather than
            // labelling it a best-effort fallback.
            (
                BemOperator::FmmMultipole,
                fmm_bound,
                format!(
                    "degree-{} multipole FMM: k*a_leaf={ka_leaf:.3} <= {:.2}; measured sphere \
                     HRTF error {fmm_bound:.2} dB <= target {target:.2} dB{aca_note}",
                    self.fmm_degree, FMM_MULTIPOLE_MAX_KA_LEAF
                ),
            )
        } else if dense_ok {
            (
                BemOperator::DenseExact,
                0.0,
                format!(
                    "exact dense fallback: no accelerated operator is certified at \
                     k*a_leaf={ka_leaf:.3}; n={n} <= {}{aca_note}",
                    policy.max_dense_elements
                ),
            )
        } else if aca_bound <= target {
            // ACA is certified by its measured error but projected over budget,
            // and neither dense nor the measured-safe FMM is available here.
            let why = aca_refusal.clone().unwrap_or_default();
            (
                fmm_operator,
                fmm_bound,
                format!(
                    "no certified operator for n={n}, k*a_leaf={ka_leaf:.3}: {why}; dense cap \
                     {} and the measured-safe FMM regime ({:.2}) excluded; {} FMM selected as \
                     the only affordable best-effort operator ({})",
                    policy.max_dense_elements,
                    policy.fmm_max_ka_leaf,
                    fmm_operator.label(),
                    Self::fmm_error_bound_text(fmm_bound)
                ),
            )
        } else if aca_fits {
            (
                BemOperator::AcaHMatrix,
                aca_bound,
                format!(
                    "target {target:.2} dB not certifiable: n={n} exceeds dense cap {} and \
                     k*a_leaf={ka_leaf:.3} exceeds the measured FMM bound; ACA \
                     (tol={:.1e}) selected as the best available operator{aca_storage_note}",
                    policy.max_dense_elements, policy.aca.tolerance
                ),
            )
        } else {
            let why = aca_refusal.clone().unwrap_or_default();
            (
                fmm_operator,
                fmm_bound,
                format!(
                    "no certified operator for n={n}, k*a_leaf={ka_leaf:.3}: {why}; dense cap \
                     {} and the measured-safe FMM regime ({:.2}) excluded; {} FMM selected as \
                     the only affordable best-effort operator ({})",
                    policy.max_dense_elements,
                    policy.fmm_max_ka_leaf,
                    fmm_operator.label(),
                    Self::fmm_error_bound_text(fmm_bound)
                ),
            )
        };
        let meets_target = predicted <= target;
        let choice = BemOperatorChoice {
            operator,
            wavenumber: k,
            ka_leaf,
            predicted_operator_error_db: predicted,
            target_operator_error_db: target,
            meets_target,
            justification,
        };
        (choice, aca_estimate)
    }

    fn dense_operator_choice(&self, k: f64, policy: &BemOperatorPolicy) -> BemOperatorChoice {
        BemOperatorChoice {
            operator: BemOperator::DenseExact,
            wavenumber: k,
            ka_leaf: k * self.octree.max_leaf_radius(),
            predicted_operator_error_db: 0.0,
            target_operator_error_db: policy.target_hrtf_error_db,
            meets_target: true,
            justification: "caller requested the exact dense reference (use_fmm=false); \
                            operator error 0 dB by definition"
                .to_string(),
        }
    }

    fn operator_choice_for(
        &self,
        k: f64,
        operator: BemOperator,
        policy: &BemOperatorPolicy,
    ) -> BemOperatorChoice {
        let ka_leaf = k * self.octree.max_leaf_radius();
        let predicted = match operator {
            BemOperator::DenseExact => 0.0,
            BemOperator::AcaHMatrix => ACA_MEASURED_HRTF_ERROR_DB,
            BemOperator::FmmDipoleP1 => Self::fmm_predicted_error_db(ka_leaf),
            BemOperator::FmmMultipole => Self::fmm_multipole_predicted_error_db(ka_leaf),
        };
        let target = policy.target_hrtf_error_db;
        BemOperatorChoice {
            operator,
            wavenumber: k,
            ka_leaf,
            predicted_operator_error_db: predicted,
            target_operator_error_db: target,
            meets_target: predicted <= target,
            justification: format!(
                "operator forced by caller for diagnostics: {} (measured/estimated \
                 error {}; target {target:.2} dB)",
                operator.label(),
                Self::fmm_error_bound_text(predicted)
            ),
        }
    }

    /// Plan one policy-driven reciprocal HRTF solve and refuse it before any
    /// operator is built when it would run an uncertified operator or exceed the
    /// caller's work budget.
    ///
    /// The production entry points
    /// ([`Self::solve_reciprocal_hrtfs_with_cuda`] and the policy variants) use
    /// `tol = 1e-12` and `max_iters = policy.max_gmres_iters` per ear and are
    /// infallible: at capture scale they can spend hours in GMRES on an operator
    /// that does not meet the HRTF target. This plan makes that cost explicit
    /// first. It allocates no operator: the only kernel entries it evaluates
    /// are the sampled ACA blocks the selection projection factorises
    /// ([`AcaHMatrix::estimate_storage_sampled`], bounded by
    /// [`AcaSampleParams::max_sample_entries`]), and the rest of the work is
    /// the octree walk shared with [`AcaHMatrix::estimate_storage`].
    ///
    /// Refusal order: [`BemPlanRefusal::UncertifiedOperator`] first (the
    /// operator cannot meet the policy's HRTF target), then
    /// [`BemPlanRefusal::BudgetExceeded`].
    ///
    /// Sabotage (tests only): `ABRAS_SABOTAGE_BEM_PLAN_SKIP_CERT=1` and
    /// `ABRAS_SABOTAGE_BEM_PLAN_SKIP_BUDGET=1` disable the respective refusal so
    /// the guard tests turn red; only an explicit `1`/`true` arms a leg.
    pub fn plan_reciprocal_hrtfs(
        &self,
        f_hz: f64,
        c_m_s: f64,
        ears: usize,
        policy: &BemOperatorPolicy,
        budget: &BemSolveBudget,
    ) -> std::result::Result<BemSolvePlan, BemPlanRefusal> {
        let k = 2.0 * PI * f_hz / c_m_s.max(1e-9);
        // Reuse the selection's sampled projection: the plan must charge the
        // same block structure the operator choice was admitted against, and
        // sampling twice would both cost time and risk a different estimate.
        let (choice, aca_estimate) = self.select_operator_with_estimate(k, policy);
        let n = self.elements.len();
        let matvec_macs = match choice.operator {
            BemOperator::DenseExact => (n as u128) * (n as u128),
            BemOperator::AcaHMatrix => aca_estimate
                .map(|e| (e.compressed_entries + e.near_entries) as u128)
                .unwrap_or_else(|| {
                    let est = AcaHMatrix::estimate_storage(&self.elements, &policy.aca);
                    (est.compressed_entries + est.near_entries) as u128
                }),
            BemOperator::FmmDipoleP1 => self.fmm_matvec_work_estimate(),
            BemOperator::FmmMultipole => self.fmm_multipole_matvec_work_estimate(),
        };
        let ears = ears.max(1);
        // Each GMRES restart pays one residual application of its own, besides
        // the inner iterations and the two final true-residual measurements.
        // Clamp the restart exactly as the solver clamps it, so the estimate is
        // an upper bound when a policy sets `gmres_restart < max_gmres_iters`;
        // `max_gmres_iters + 3` is exact only for a single restart.
        #[cfg(test)]
        let one_restart = bem_plan_one_restart_sabotage();
        #[cfg(not(test))]
        let one_restart = false;
        let restart = policy
            .max_gmres_iters
            .clamp(8, policy.gmres_restart.max(8))
            .max(1);
        let restarts = if policy.max_gmres_iters == 0 {
            0
        } else if one_restart {
            1
        } else {
            policy.max_gmres_iters.div_ceil(restart)
        };
        let applications = ears as u128 * (policy.max_gmres_iters as u128 + restarts as u128 + 2);
        let plan = BemSolvePlan {
            choice: choice.clone(),
            unknowns: n,
            ears,
            max_gmres_iters: policy.max_gmres_iters,
            matvec_macs,
            total_macs: applications * matvec_macs,
        };
        #[cfg(test)]
        let skip_cert = bem_plan_skip_cert_sabotage();
        #[cfg(not(test))]
        let skip_cert = false;
        if budget.require_certified_operator && !choice.meets_target && !skip_cert {
            return Err(BemPlanRefusal::UncertifiedOperator { choice });
        }
        #[cfg(test)]
        let skip_budget = bem_plan_skip_budget_sabotage();
        #[cfg(not(test))]
        let skip_budget = false;
        if plan.total_macs > budget.max_total_macs && !skip_budget {
            return Err(BemPlanRefusal::BudgetExceeded {
                plan: Box::new(plan),
                max_total_macs: budget.max_total_macs,
            });
        }
        Ok(plan)
    }

    /// Estimated complex multiply-adds of one `matvec_fmm_dipole_p1` pass.
    ///
    /// The p=1 traversal charges each target element one three-component dipole
    /// evaluation per admissible cluster visit and one exact
    /// `helmholtz_dgreen_dny` evaluation per near-field leaf-pair entry. This
    /// walk runs once per target *leaf* using the leaf's bounding sphere:
    /// requiring `(r_node + r_leaf) / (dist - r_leaf) < theta` is stricter than
    /// the per-element `r_node / dist < theta`, so the direct work is
    /// over-estimated and no kernel entry is evaluated. Below 193 elements the
    /// matvec falls back to the exact dense operator and is charged `n^2`.
    fn fmm_matvec_work_estimate(&self) -> u128 {
        let n = self.elements.len();
        if n <= 192 {
            return (n as u128) * (n as u128);
        }
        let nodes = &self.octree.nodes;
        let theta = self.octree.theta;
        let mut work = 0u128;
        let mut stack: Vec<usize> = Vec::with_capacity(64);
        for t in (0..nodes.len()).filter(|&id| nodes[id].children.is_empty()) {
            let rows = nodes[t].indices.len() as u128;
            let tc = nodes[t].center;
            let tr = nodes[t].radius;
            stack.clear();
            stack.push(0usize);
            while let Some(s) = stack.pop() {
                let node = &nodes[s];
                let dist = v3_norm(v3_sub(node.center, tc));
                let far = dist > tr + 1e-12
                    && (node.radius + tr) / (dist - tr) < theta
                    && node.children.len() > 1;
                if far {
                    work += rows;
                } else if node.children.is_empty() {
                    work += rows * (node.indices.len() as u128);
                } else {
                    for &ch in &node.children {
                        stack.push(ch);
                    }
                }
            }
        }
        work
    }

    /// Estimated complex multiply-adds of one multipole [`Self::matvec_fmm`]
    /// pass at [`Self::fmm_degree`].
    ///
    /// Mirrors [`fmm_collect_pairs`]'s dual-tree recursion without evaluating a
    /// kernel, so the plan charges the operator it will actually build. Per
    /// admissible node pair the M2L tensor contraction is charged `4 * kl^2`
    /// (a three-component dot per target monomial plus the accumulation), each
    /// near leaf pair `|t| * |s|` exact kernel entries, P2M + L2P `4 * n * kl`,
    /// and every child's M2M + L2L list the exact number of coefficient terms
    /// `((p+1)(p+2)/2)^3` at three complex MACs each. The estimate never
    /// evaluates a kernel and allocates only the traversal stack.
    fn fmm_multipole_matvec_work_estimate(&self) -> u128 {
        let nodes = &self.octree.nodes;
        if nodes.is_empty() {
            return 0;
        }
        let p = self.fmm_degree.max(1) as u128;
        let kl = (p + 1) * (p + 2) * (p + 3) / 6;
        // Per child: product over the three axes of the (a_i >= b_i) pair count.
        let per_axis = (p + 1) * (p + 2) / 2;
        let translation_terms = per_axis * per_axis * per_axis;
        let mut work = 4 * self.elements.len() as u128 * kl;
        work += 3 * translation_terms * (nodes.len().saturating_sub(1) as u128);
        let theta = self.octree.theta;
        let mut stack: Vec<(usize, usize)> = Vec::with_capacity(64);
        stack.push((0, 0));
        while let Some((t, s)) = stack.pop() {
            let nt = &nodes[t];
            let ns = &nodes[s];
            let dist = v3_norm(v3_sub(nt.center, ns.center));
            if dist > 1e-9 && (ns.radius + nt.radius) / dist < theta {
                work += 4 * kl * kl;
                continue;
            }
            let t_leaf = nt.children.is_empty();
            let s_leaf = ns.children.is_empty();
            if t_leaf && s_leaf {
                work += (nt.indices.len() * ns.indices.len()) as u128;
            } else if s_leaf || (!t_leaf && nt.radius >= ns.radius) {
                for &c in &nt.children {
                    stack.push((c, s));
                }
            } else {
                for &c in &ns.children {
                    stack.push((t, c));
                }
            }
        }
        work
    }
}

/// Repo sabotage policy (`crates/abras-verify/src/checks.rs`): a leg is armed
/// only by an explicit affirmative. `0`, `false`, empty, or an unset variable
/// leave the guard active.
#[cfg(test)]
fn sabotage_flag_value(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Cached test-only switch for the measured-head `k*h` gate in
/// [`check_measured_head_edge`]: when armed, an under-resolved measured-head
/// mesh is admitted, so the coarse-mesh gate test turns red.
#[cfg(test)]
fn bem_mesh_kh_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_SKIP_MESH_KH")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the certification refusal in
/// [`FmmBemSolver::plan_reciprocal_hrtfs`].
#[cfg(test)]
fn bem_plan_skip_cert_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_PLAN_SKIP_CERT")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the MAC-budget refusal in
/// [`FmmBemSolver::plan_reciprocal_hrtfs`].
#[cfg(test)]
fn bem_plan_skip_budget_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_PLAN_SKIP_BUDGET")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for [`AcaHMatrix::estimate_storage_sampled`]: when
/// armed, the sampled-rank projection collapses to the worst-case rank-cap
/// walk, so the tests that show the sampled projection is tighter (and that it
/// admits the capture-scale mesh the rank-cap bound refused) turn red.
#[cfg(test)]
fn aca_sample_worst_case_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_ACA_SAMPLE_WORST_CASE")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for [`AcaHMatrix::estimate_storage_sampled`]: when
/// armed, every admissible block is charged rank 1 regardless of the measured
/// sample, so the test that requires the projection to cover the built
/// operator turns red.
#[cfg(test)]
fn aca_sample_underreport_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_ACA_SAMPLE_UNDERREPORT")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the `max_aca_bytes` check in
/// [`FmmBemSolver::select_operator_with_estimate`]: when armed, the sampled
/// projection is never compared with the budget, so the budget-guard test
/// turns red.
#[cfg(test)]
fn aca_skip_budget_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_ACA_SKIP_BUDGET")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the per-restart residual charge in
/// [`FmmBemSolver::plan_reciprocal_hrtfs`]: when armed, the plan charges a single
/// restart per ear (the historical `max_gmres_iters + 3` formula) even when the
/// policy restarts more often.
#[cfg(test)]
fn bem_plan_one_restart_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_PLAN_ONE_RESTART")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the small-mesh dense fallback at the CUDA FMM
/// seam in [`FmmBemSolver::solve_gmres_with_chief_cuda_impl`]: when armed, a
/// forced `FmmDipoleP1` solve below 193 elements builds the octree device plan
/// instead of the exact dense operator, so it no longer mirrors the CPU
/// `matvec_fmm_dipole_p1` fallback.
#[cfg(all(test, feature = "cuda"))]
fn bem_fmm_small_mesh_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_FMM_SMALL_MESH")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the non-finite-residual loud gate in
/// [`FmmBemSolver::solve_gmres_with_chief_cuda_impl`]: when armed, the gate
/// ignores non-finiteness (the historical `residual > threshold` behavior) and a
/// NaN residual is silent again.
#[cfg(test)]
fn bem_gmres_loud_gate_nan_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_GMRES_LOUD_NAN")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the device-resident GMRES recurrence
/// (`CUDA_PERF_PLAN` §3 Part A): `ABRAS_SABOTAGE_BEM_DEVICE_GMRES=1` asks the
/// device solver to drop Arnoldi basis vector 0 from its solution update
/// (`GpuGmresSabotage::DropFirstUpdateTerm`), so the CPU/GPU reciprocal-solve
/// parity test must go red. The switch is read in `abras-core` (the CUDA crate is
/// compiled without `cfg(test)` when this crate's tests link it) and passed
/// across the API boundary.
#[cfg(all(test, feature = "cuda"))]
fn bem_device_gmres_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_DEVICE_GMRES")
                .ok()
                .as_deref(),
        )
    })
}

/// Production twin: the diagnostic switch is compiled out of shipped builds.
#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn bem_device_gmres_sabotage() -> bool {
    false
}

// Test-only thread-local switch that pins the older host-GMRES loop for the
// measured benchmark comparing the two engines in one process. Production
// selection is governed by `bem_device_gmres_enabled`.
#[cfg(all(test, feature = "cuda"))]
thread_local! {
    static BEM_FORCE_HOST_GMRES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(all(test, feature = "cuda"))]
fn bem_force_host_gmres() -> bool {
    BEM_FORCE_HOST_GMRES.with(|c| c.get())
}

#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn bem_force_host_gmres() -> bool {
    false
}

/// Set the benchmark-only host-GMRES pin on the calling thread.
#[cfg(all(test, feature = "cuda"))]
fn set_bem_force_host_gmres(force: bool) {
    BEM_FORCE_HOST_GMRES.with(|c| c.set(force));
}

/// `ABRAS_BEM_DEVICE_GMRES=1` opts into the device-resident GMRES. The host loop
/// is the default: measured on the RTX 5070 (consumer Blackwell), the
/// device engine does not beat the host loop — the single-CTA modified
/// Gram-Schmidt is FP64-bound on one SM, while the host loop spends the same
/// applies and does MGS on every CPU core. See
/// `cuda_bem_parity_tests::cuda_device_gmres_benchmark` for the table. The
/// environment switch is read per eligible solve; test builds can pin the
/// choice on the calling thread so the parity test exercises the device path
/// without a process-wide variable.
#[cfg(feature = "cuda")]
fn bem_device_gmres_enabled() -> bool {
    #[cfg(test)]
    if let Some(pinned) = BEM_DEVICE_GMRES_OVERRIDE.with(|c| c.get()) {
        return pinned;
    }
    std::env::var("ABRAS_BEM_DEVICE_GMRES")
        .map(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("true")
        })
        .unwrap_or(false)
}

/// `ABRAS_BEM_DEVICE_ASSEMBLY=1` opts into the W2-E device assembly of the dense
/// double-layer matrix (`abras_cuda::bem_assemble`). Off by default: the host
/// assembly through [`AbrasCudaRuntime::bem_dense_operator`] remains the
/// `matvec_exact` contract path, and the device path is selected per solve so a
/// host without the kernel falls back cleanly.
#[cfg(feature = "cuda")]
fn bem_device_assembly_enabled() -> bool {
    std::env::var("ABRAS_BEM_DEVICE_ASSEMBLY")
        .map(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("true")
        })
        .unwrap_or(false)
}

#[cfg(all(test, feature = "cuda"))]
thread_local! {
    static BEM_DEVICE_GMRES_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static BEM_DEVICE_GMRES_SOLVES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static BEM_DEVICE_GMRES_ATTEMPTS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

// Test-only forced device failures, so the two fallback-recording paths can be
// exercised on a healthy GPU. Thread-local: the GMRES/matvec code runs on the
// calling thread, so one test cannot perturb another.
#[cfg(all(test, feature = "cuda"))]
thread_local! {
    static BEM_ACA_APPLY_FORCE_ERROR: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    static BEM_MATVEC_FORCE_CUDA_ERROR: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    static BEM_DEVICE_GMRES_FORCE_ERROR: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Pin the device-GMRES choice on the calling thread (test builds only).
#[cfg(all(test, feature = "cuda"))]
fn set_bem_device_gmres_enabled(enabled: bool) {
    BEM_DEVICE_GMRES_OVERRIDE.with(|c| c.set(Some(enabled)));
}

/// Number of device-resident GMRES solves entered on this thread (test builds
/// only); the parity test uses it to prove the device path was not skipped by a
/// silent CPU fallback.
#[cfg(all(test, feature = "cuda"))]
fn bem_device_gmres_solves() -> u64 {
    BEM_DEVICE_GMRES_SOLVES.with(|c| c.get())
}

#[cfg(all(test, feature = "cuda"))]
fn note_bem_device_gmres_solve() {
    BEM_DEVICE_GMRES_SOLVES.with(|c| c.set(c.get() + 1));
}

/// Number of device-GMRES entry attempts on this thread (test builds only).
/// Counted at the call site before the device solver runs, so an excluded solve
/// that wrongly reaches the entry point is visible even when the call itself
/// fails (a zero iteration cap rejects before solving).
#[cfg(all(test, feature = "cuda"))]
fn bem_device_gmres_attempts() -> u64 {
    BEM_DEVICE_GMRES_ATTEMPTS.with(|c| c.get())
}

#[cfg(all(test, feature = "cuda"))]
fn note_bem_device_gmres_attempt() {
    BEM_DEVICE_GMRES_ATTEMPTS.with(|c| c.set(c.get() + 1));
}

#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn note_bem_device_gmres_solve() {}

/// `ABRAS_BEM_DEVICE_RHS=1` opts into the W2-E-2 device reciprocal projection
/// (`kernels/bem_rhs.cu`): the per-frequency `sum_j q_j G(y_j, r_src)` sweep and
/// the CHIEF weights run on the GPU, the host loop stays the reference and the
/// fallback. Off by default: it changes the summation association (tree vs the
/// CPU's ascending j), so its parity gate is relative with an absolute floor
/// (`cuda_bem_rhs_projection_matches_cpu`), never `to_bits`. Test builds can pin
/// the choice on the calling thread so the parity test exercises the device path
/// without a process-wide variable.
#[cfg(feature = "cuda")]
fn bem_device_rhs_enabled() -> bool {
    #[cfg(test)]
    if let Some(pinned) = BEM_DEVICE_RHS_OVERRIDE.with(|c| c.get()) {
        return pinned;
    }
    std::env::var("ABRAS_BEM_DEVICE_RHS")
        .map(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("true")
        })
        .unwrap_or(false)
}

#[cfg(all(test, feature = "cuda"))]
thread_local! {
    static BEM_DEVICE_RHS_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static BEM_DEVICE_RHS_PROJECTIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Pin the device-RHS choice on the calling thread (test builds only).
#[cfg(all(test, feature = "cuda"))]
fn set_bem_device_rhs_enabled(enabled: bool) {
    BEM_DEVICE_RHS_OVERRIDE.with(|c| c.set(Some(enabled)));
}

/// Number of device reciprocal projections entered on this thread (test builds
/// only); the parity test uses it to prove the device path was not skipped by a
/// silent CPU fallback.
#[cfg(all(test, feature = "cuda"))]
fn bem_device_rhs_projections() -> u64 {
    BEM_DEVICE_RHS_PROJECTIONS.with(|c| c.get())
}

#[cfg(all(test, feature = "cuda"))]
fn note_bem_device_rhs_projection() {
    BEM_DEVICE_RHS_PROJECTIONS.with(|c| c.set(c.get() + 1));
}

#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn note_bem_device_rhs_projection() {}

/// Cached test-only switch: drop the CHIEF terms from the device projection while
/// the host reference keeps them, so the tolerance gate must turn red.
#[cfg(all(feature = "cuda", test))]
fn bem_device_rhs_drop_chief_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_PROJ_DROP_CHIEF")
                .ok()
                .as_deref(),
        )
    })
}

#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn bem_device_rhs_drop_chief_sabotage() -> bool {
    false
}

/// Cached test-only switch for the non-finite-vertex refusal in
/// [`FmmBemSolver::new_with_cuda`]: when armed, a mesh with a NaN/infinite
/// coordinate is accepted and poisons the assembly (the pre-fix behavior).
#[cfg(test)]
fn bem_allow_nonfinite_vertex_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_ALLOW_NONFINITE_VERTEX")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the inward-orientation gate in
/// [`watertight_winding_repair`] and [`FmmBemSolver::new_with_cuda`]: when armed, a
/// globally inward-wound input keeps its supplied winding (the pre-fix behavior)
/// instead of being re-oriented outward.
#[cfg(test)]
fn bem_inward_mesh_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_INWARD_MESH")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the sign of the winding field in
/// [`generalized_winding_number`]: when armed, the accumulated solid-angle sum is
/// negated (the pre-fix sign convention), so the inside/outside conformance test
/// and the open-hole repair gate turn red.
#[cfg(test)]
fn winding_sign_flip_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_WINDING_SIGN_FLIP")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the extent-derived repair resolution in
/// [`watertight_winding_repair_for_voxel`]: when armed, the historical fixed
/// `16^3` grid is used instead of the voxel-size derivation, so the ear-canal
/// preservation gate turns red.
#[cfg(test)]
fn repair_fixed_grid_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_REPAIR_FIXED_16")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the isotropic remesh subdivision drive: when
/// armed, [`isotropic_acoustic_remesh_with_budget`] returns the input without
/// splitting, so the `h <= lambda/6` bound gate turns red.
#[cfg(test)]
fn remesh_skip_subdivision_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_REMESH_SKIP_SUBDIVISION")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the isotropic remesh face budget: when armed, a
/// round that would exceed `max_faces` runs anyway, so the hard-ceiling gate
/// turns red.
#[cfg(test)]
fn remesh_ignore_budget_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_REMESH_IGNORE_BUDGET")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the isotropic remesh target judgement: when
/// armed, `target_met` is judged by the loop's exit path (the pre-fix behavior)
/// instead of the final geometry, so the exact-round-limit gate turns red.
#[cfg(test)]
fn remesh_exit_path_judgement_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_REMESH_EXIT_PATH")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the adaptive remesh hard face budget: when armed,
/// the split pass ignores `max_faces`, so the budget-miss gate turns red.
#[cfg(test)]
fn adaptive_ignore_budget_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_ADAPTIVE_IGNORE_BUDGET")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the closed-2-manifold gate in
/// [`FmmBemSolver::new_with_cuda`]: when armed, an open mesh is assembled into
/// the invalid operator, so the open-mesh refusal gate turns red.
#[cfg(test)]
fn bem_allow_open_mesh_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_ALLOW_OPEN_MESH")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the relative-index mapping in
/// [`TriangleMesh::from_obj_str`]: when armed, a negative OBJ index is resolved
/// off by one, so the `v/vt/vn` + relative-index conformance test turns red.
#[cfg(test)]
fn obj_relative_index_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_OBJ_RELATIVE_INDEX")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the voxel-grid rounding in
/// [`watertight_winding_repair_for_voxel`]: when armed, the derived grid uses
/// floor instead of ceil, so a padded extent that is not an integer number of
/// target voxels puts the voxel above the target and
/// `repair_grid_resolution_is_extent_derived_and_capped` turns red.
#[cfg(test)]
fn repair_floor_grid_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_REPAIR_FLOOR_GRID")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the orientation criterion in
/// [`watertight_winding_repair`]: when armed, the pre-fix signed-volume
/// heuristic is used, which inverts a correctly wound open patch offset from
/// the origin, so `winding_repair_keeps_a_correctly_wound_offset_patch` turns
/// red.
#[cfg(test)]
fn repair_signed_volume_orient_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_REPAIR_SIGNED_VOLUME_ORIENT")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the empty-input guard in
/// [`watertight_winding_repair_for_voxel`]: when armed, the guard is removed, so
/// a triangle-less cloud derives a full `REPAIR_MAX_GRID^3` grid from its
/// bounds and `repair_of_an_empty_input_returns_an_empty_mesh_at_the_floor_grid`
/// turns red.
#[cfg(test)]
fn repair_empty_no_guard_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_REPAIR_EMPTY_NO_GUARD")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for [`AcaParams::tolerance`]: when armed, every block
/// factorisation uses the historical fixed `1e-4` instead of the caller's value,
/// so `aca_tolerance_orders_rank_and_error` turns red.
#[cfg(test)]
fn aca_ignore_tolerance_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_ACA_IGNORE_TOLERANCE")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for [`AcaParams::eta`]: when armed, admissibility uses
/// eta = 1.0 regardless of the requested value, so the eta sweep test turns red.
#[cfg(test)]
fn aca_ignore_eta_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_ACA_IGNORE_ETA")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the failed-apply stage in the GMRES matvec
/// closure: when armed, a failed ACA apply is recorded under `"bem-matvec"` (the
/// pre-fix behavior), so `failed_aca_apply_is_recorded_under_the_aca_stage`
/// turns red.
#[cfg(test)]
fn bem_aca_failure_misstage_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_ACA_FAILURE_MISSTAGE")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the fallback record in
/// [`FmmBemSolver::matvec_exact_with_cuda`]: when armed, a requested CUDA
/// matvec that fell back is not recorded (the pre-fix silent fallback), so
/// `matvec_exact_with_cuda_records_its_fallback` turns red.
#[cfg(test)]
fn bem_matvec_silent_fallback_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_MATVEC_SILENT_FALLBACK")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the preconditioner clause of the device-GMRES
/// eligibility check: when armed, a block-Jacobi policy is treated as eligible,
/// so `block_jacobi_preconditioner_keeps_the_host_gmres_loop` turns red.
#[cfg(all(test, feature = "cuda"))]
fn bem_gmres_eligible_any_precond_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_GMRES_ELIGIBLE_ANY_PRECOND")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the entire device-GMRES eligibility gate
/// (`CUDA_PERF_PLAN` §3 Part A): when armed, any operator already resident on the
/// device enters the device engine regardless of the documented exclusions, so
/// `cuda_device_gmres_eligibility_exclusions_keep_the_host_loop` turns red.
#[cfg(all(test, feature = "cuda"))]
fn bem_gmres_eligibility_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_GMRES_ELIGIBILITY")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the iteration-cap clause of the device-GMRES
/// eligibility check: when armed, a zero-cap solve (`max_iters = 0`) is treated
/// as eligible and reaches the device entry point (the device solver then rejects
/// it), so the zero-cap leg of
/// `cuda_device_gmres_eligibility_exclusions_keep_the_host_loop` turns red on the
/// thread-local attempt counter.
#[cfg(all(test, feature = "cuda"))]
fn bem_gmres_eligible_zero_cap_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_GMRES_ELIGIBLE_ZERO_CAP")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the host-assembly stage record in
/// [`FmmBemSolver::dense_operator_on_cuda`]: when armed, a host-assembled dense
/// operator uploaded to the device is not recorded (the pre-fix behavior), so
/// `cuda_dense_bem_operator_matches_cpu_forward_and_adjoint` turns red.
#[cfg(all(test, feature = "cuda"))]
fn bem_dense_stage_silent_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_DENSE_STAGE_SILENT")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the ACA truncation guard in [`aca_factor_block`]:
/// when armed, a block that hit the rank cap without meeting the tolerance is
/// stored truncated instead of being split, so
/// `aca_max_rank_cap_splits_instead_of_truncating` turns red.
#[cfg(test)]
fn aca_truncate_at_cap_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_ACA_TRUNCATE_AT_CAP")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the multipole certification bound in
/// [`FmmBemSolver::fmm_multipole_predicted_error_db`]: when armed, the measured
/// in-band error is extrapolated beyond `FMM_MULTIPOLE_MAX_KA_LEAF` instead of
/// reporting the operator as uncertified, so
/// `fmm_multipole_refuses_out_of_band_before_the_solve` turns red.
#[cfg(test)]
fn fmm_cert_extrapolate_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_FMM_CERT_EXTRAPOLATE")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the sample-grid / extraction-grid consistency in
/// [`watertight_winding_repair`]: when armed, the iso-surface is extracted from the
/// unpadded origin while the samples use the padded origin, shifting the solid by
/// the 22% pad, so `repair_output_tracks_the_input_surface_within_a_voxel`
/// turns red.
#[cfg(test)]
fn repair_pad_origin_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_REPAIR_PAD_ORIGIN")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the signed-volume fallback in
/// [`watertight_winding_repair`]: when armed, a numerically zero bbox-centre
/// winding never falls back to the closed-surface signed volume, so an inward
/// multi-shell stays inward and `repair_reorients_an_inward_multi_shell`
/// turns red.
#[cfg(test)]
fn repair_no_signed_volume_fallback_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_REPAIR_NO_SIGNED_VOLUME_FALLBACK")
                .ok()
                .as_deref(),
        )
    })
}

/// Cached test-only switch for the Van Oosterom–Strackee denominator in
/// [`triangle_solid_angle_winding`]: when armed, a 1e-9 relative epsilon is
/// subtracted from `den`, the classic near-coplanar branch flip. An on-surface
/// face point then reports 1.5 instead of the 1/2 sphere fraction, so
/// `winding_is_exact_on_the_surface` turns red.
#[cfg(test)]
fn winding_on_surface_eps_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_WINDING_ON_SURFACE_EPS")
                .ok()
                .as_deref(),
        )
    })
}

/// Log-spaced acoustic BEM anchor frequencies: DC (`0 Hz`) plus 28 anchors from
/// 80 Hz up to `min(16 kHz, nyquist)`. Shared by the IR synthesizer and its tests.
fn bem_anchor_frequencies(fs: f64) -> Vec<f64> {
    let f_top = (fs * 0.5).min(16_000.0);
    let n_anchors = 28usize;
    let mut anchor_f = Vec::with_capacity(n_anchors + 1);
    anchor_f.push(0.0_f64);
    for a in 0..n_anchors {
        let t = (a as f64) / ((n_anchors - 1) as f64);
        anchor_f.push(80.0 * (f_top / 80.0).powf(t));
    }
    anchor_f
}

/// Split a sampled complex response into anchor log-magnitudes and a phase that
/// is unwrapped across anchors (each step adds the principal value of the phase
/// increment). Magnitudes are floored at `-240 dB` so a true null stays finite.
fn log_magnitude_unwrapped_phase(vals: &[Complex]) -> (Vec<f64>, Vec<f64>) {
    let mut log_mag = Vec::with_capacity(vals.len());
    let mut phase = Vec::with_capacity(vals.len());
    for (i, v) in vals.iter().enumerate() {
        log_mag.push(v.norm().max(1e-12).ln());
        let raw = v.arg();
        if i == 0 {
            phase.push(raw);
        } else {
            let prev = phase[i - 1];
            let mut delta = raw - prev;
            delta -= 2.0 * PI * (delta / (2.0 * PI)).round();
            phase.push(prev + delta);
        }
    }
    (log_mag, phase)
}

/// Interpolate a sampled complex response in log-magnitude (linear in frequency)
/// and unwrapped phase. Unlike a Cartesian Re/Im chord, this cannot cut a phantom
/// magnitude notch between anchors when the phase turns quickly.
fn interp_log_mag_unwrapped_phase(
    freqs: &[f64],
    log_mag: &[f64],
    phase: &[f64],
    f: f64,
) -> Complex {
    if f <= freqs[0] {
        return Complex::from_polar(log_mag[0].exp(), phase[0]);
    }
    let last = freqs.len() - 1;
    if f >= freqs[last] {
        return Complex::from_polar(log_mag[last].exp(), phase[last]);
    }
    let mut lo = 0usize;
    let mut hi = last;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if freqs[mid] <= f {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t = ((f - freqs[lo]) / (freqs[hi] - freqs[lo]).max(1e-12)).clamp(0.0, 1.0);
    let logm = log_mag[lo] + t * (log_mag[hi] - log_mag[lo]);
    let ph = phase[lo] + t * (phase[hi] - phase[lo]);
    Complex::from_polar(logm.exp(), ph)
}

/// Locate the ear-canal-entrance element for one ear (`ear_sign = +1` left, `-1` right).
///
/// Mesh2HRTF practice treats the blocked-ear-canal microphone as a single mesh
/// triangle that "best represents the blocked ear canal microphone position"
/// (Mesh2HRTF-tools `Basic_Project_export`), with the canal opening "smoothly
/// plugged-shut at the entrance" (Mesh2HRTF `Express_Basic_HRTF_tutorial`); the
/// virtual microphone is an element of the closed mesh at the canal entrance
/// (Any2HRTF/Mesh2HRTF issue #102). Anatomically that element is the floor of the
/// concha bowl: it is **recessed medially relative to its one-ring neighbours**
/// (the helix rim is the lateral extremum) and its outward normal points laterally
/// out of the ear. The previous criterion maximized `y * ear_sign` and therefore
/// selected the helix rim, up to ~2 cm lateral of the canal entrance.
fn find_ear_element(mesh: &TriangleMesh, elems: &[BemElement], ear_sign: f64) -> usize {
    let (mn, mx) = mesh.bounds();
    let scale = ((mx[1] - mn[1]) * 0.5).max(1e-9);

    // Face -> element map with the same degenerate-triangle filter as
    // `TriangleMesh::elements()`, plus vertex incidence for one-ring averages.
    let mut vert_elems: Vec<Vec<usize>> = vec![Vec::new(); mesh.vertices.len()];
    let mut elem_verts: Vec<[usize; 3]> = Vec::with_capacity(elems.len());
    for &[i, j, k] in &mesh.faces {
        let p0 = mesh.vertices[i];
        let p1 = mesh.vertices[j];
        let p2 = mesh.vertices[k];
        if v3_norm(v3_cross(v3_sub(p1, p0), v3_sub(p2, p0))) < 1e-18 {
            continue;
        }
        for v in [i, j, k] {
            vert_elems[v].push(elem_verts.len());
        }
        elem_verts.push([i, j, k]);
    }

    if elem_verts.len() != elems.len() {
        // Defensive fallback: keep the old lateral-extremum choice rather than
        // indexing a mismatched adjacency table.
        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (i, e) in elems.iter().enumerate() {
            let score =
                e.centroid[1] * ear_sign - 0.5 * e.centroid[0].abs() - 0.5 * e.centroid[2].abs();
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        return best_idx;
    }

    let lat: Vec<f64> = elems.iter().map(|e| e.centroid[1] * ear_sign).collect();
    let lat_max = lat.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut scored = false;
    for (i, e) in elems.iter().enumerate() {
        let n_lat = e.normal[1] * ear_sign;
        // Ear region only: the lateral half of the head with a laterally
        // outward-facing surface (excludes the medial wall and the far ear).
        if lat[i] < 0.5 * lat_max || n_lat < 0.2 {
            continue;
        }
        // Area-weighted lateral coordinate of the one-ring: a concha-floor element
        // sits medial of its ring (concavity < 0), a helix-rim element lateral (> 0).
        let mut acc = 0.0_f64;
        let mut weight_sum = 0.0_f64;
        for &v in &elem_verts[i] {
            for &j in &vert_elems[v] {
                if j != i {
                    acc += elems[j].area * lat[j];
                    weight_sum += elems[j].area;
                }
            }
        }
        let neighbor_lat = if weight_sum > 0.0 {
            acc / weight_sum
        } else {
            lat[i]
        };
        let concavity = (lat[i] - neighbor_lat) / scale;
        let axial = (e.centroid[0].abs() + e.centroid[2].abs()) / scale;
        let score = -3.0 * concavity + n_lat - axial + 0.25 * (lat[i] / scale);
        if score > best_score {
            best_score = score;
            best_idx = i;
            scored = true;
        }
    }

    if !scored {
        // No laterally-facing element (e.g. an open or inside-out mesh): fall back
        // to the lateral extremum so the caller still has a usable index.
        for (i, &l) in lat.iter().enumerate() {
            if l > best_score {
                best_score = l;
                best_idx = i;
            }
        }
    }
    best_idx
}

#[inline]
fn c_div(a: Complex, b: Complex) -> Complex {
    let d = b.norm_sq().max(1e-30);
    Complex::new(
        (a.re * b.re + a.im * b.im) / d,
        (a.im * b.re - a.re * b.im) / d,
    )
}

fn cvec_norm(v: &[Complex]) -> f64 {
    v.iter().map(|c| c.norm_sq()).sum::<f64>().sqrt()
}

fn cvec_dot_conj(a: &[Complex], b: &[Complex]) -> Complex {
    let mut acc = Complex::ZERO;
    for (&ai, &bi) in a.iter().zip(b) {
        acc = acc.add(ai.conj().mul(bi));
    }
    acc
}

/// Zero-FMA Blackwell (`sm_120`) CUDA kernel source for 3D FMM-BEM Helmholtz near-field
/// & far-field double-layer matvec (compiled with `--fmad=false`).
pub const BLACKWELL_FMM_BEM_CUDA: &str = r#"
// abras Exact 3D Helmholtz FMM-BEM Kernel for Blackwell (sm_120)
// Compiled with: nvcc -arch=sm_120 --fmad=false
extern "C" __global__ void abras_bem_nearfield_matvec(
    const double* __restrict__ cx,
    const double* __restrict__ cy,
    const double* __restrict__ cz,
    const double* __restrict__ nx,
    const double* __restrict__ ny,
    const double* __restrict__ nz,
    const double* __restrict__ area,
    const double* __restrict__ diag,
    const double* __restrict__ xr,
    const double* __restrict__ xi,
    double* __restrict__ yr,
    double* __restrict__ yi,
    double k_wave,
    int n_elem
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elem) return;
    double px = cx[i], py = cy[i], pz = cz[i];
    double acc_r = __dmul_rn(diag[i], xr[i]);
    double acc_i = __dmul_rn(diag[i], xi[i]);
    const double inv_4pi = 0.07957747154594767;
    for (int j = 0; j < n_elem; ++j) {
        if (i == j) continue;
        double dx = __dsub_rn(cx[j], px);
        double dy = __dsub_rn(cy[j], py);
        double dz = __dsub_rn(cz[j], pz);
        double r2 = __dadd_rn(__dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy)), __dmul_rn(dz, dz));
        double r = sqrt(r2);
        double dn = __ddiv_rn(__dadd_rn(__dadd_rn(__dmul_rn(dx, nx[j]), __dmul_rn(dy, ny[j])), __dmul_rn(dz, nz[j])), r);
        double kr = __dmul_rn(k_wave, r);
        double ckr = cos(kr);
        double skr = sin(kr);
        double scale = __dmul_rn(__dmul_rn(-area[j], dn), __ddiv_rn(inv_4pi, r2));
        // (-1 - i kr) * (ckr - i skr) = (-ckr - kr*skr) + i (skr - kr*ckr)
        double gr = __dmul_rn(scale, __dsub_rn(-ckr, __dmul_rn(kr, skr)));
        double gi = __dmul_rn(scale, __dsub_rn(skr, __dmul_rn(kr, ckr)));
        acc_r = __dadd_rn(acc_r, __dsub_rn(__dmul_rn(gr, xr[j]), __dmul_rn(gi, xi[j])));
        acc_i = __dadd_rn(acc_i, __dadd_rn(__dmul_rn(gr, xi[j]), __dmul_rn(gi, xr[j])));
    }
    yr[i] = acc_r;
    yi[i] = acc_i;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scattering::{rigid_sphere_green, sph_to_cart};

    #[test]
    fn obj_roundtrip_and_auto_mm_scaling() {
        let orig = TriangleMesh::sphere(0.0875, 1);
        let obj = orig.to_obj_string();
        let parsed = TriangleMesh::from_obj_str(&obj).expect("parse OBJ");
        assert_eq!(parsed.vertices.len(), orig.vertices.len());
        assert_eq!(parsed.faces.len(), orig.faces.len());

        // Test mm-authored OBJ (diameter 175 mm -> auto-scaled to 0.175 m)
        let mm_mesh = TriangleMesh::sphere(87.5, 1);
        let parsed_mm = TriangleMesh::from_obj_str(&mm_mesh.to_obj_string()).expect("parse mm OBJ");
        let (mn, mx) = parsed_mm.bounds();
        let diam = mx[0] - mn[0];
        assert!(
            (diam - 0.175).abs() < 1e-4,
            "expected 0.175 m diameter, got {diam}"
        );
    }

    /// OBJ face syntax: `v/vt/vn` and `v//vn` tokens resolve to their vertex index, a
    /// negative index is relative to the vertices defined so far (`-1` is the last one),
    /// an n-gon fans from its first vertex, and a degenerate fan triangle is dropped. The
    /// exact index tuples are pinned so an off-by-one in the relative mapping cannot pass.
    /// Sabotage leg: `ABRAS_SABOTAGE_OBJ_RELATIVE_INDEX=1` shifts every relative reference
    /// by one vertex and turns the two negative-index faces red.
    #[test]
    fn obj_parses_vt_vn_tokens_relative_indices_and_ngon_fans() {
        let src = "\
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 1.0 1.0 0.0
v 0.0 1.0 0.0
v 0.0 0.0 1.0
v 1.0 0.0 1.0
v 1.0 1.0 1.0
v 0.0 1.0 1.0
vt 0.0 0.0
vn 0.0 0.0 1.0
f 1/1/1 2/1/1 3/1/1
f 4//1 5//1 6//1
f 1 2 3 4 5
f -8 -6 -4
f -3//1 -2//1 -1//1
f 1 1 2
";
        let mesh = TriangleMesh::from_obj_str(src).expect("parse OBJ face syntax");
        assert_eq!(mesh.vertices.len(), 8, "all eight `v` records must be read");
        assert_eq!(
            mesh.faces,
            vec![
                [0, 1, 2], // v/vt/vn tokens, triangle
                [3, 4, 5], // v//vn tokens, triangle
                [0, 1, 2], // 5-gon fan, first wedge
                [0, 2, 3], // 5-gon fan, second wedge
                [0, 3, 4], // 5-gon fan, third wedge
                [0, 2, 4], // relative indices -8 -6 -4
                [5, 6, 7], // relative indices -3 -2 -1
                           // `f 1 1 2` is degenerate and contributes nothing
            ],
            "OBJ face indices changed; the relative-index mapping is off \
             (ABRAS_SABOTAGE_OBJ_RELATIVE_INDEX must be unset)"
        );
    }

    #[test]
    fn generalized_winding_number_repairs_open_hole_into_watertight_solid() {
        // Start with a closed sphere and punch a gaping hole by deleting 15% of its triangles!
        let mut broken = TriangleMesh::sphere(0.0875, 2);
        let orig_faces = broken.faces.len();
        broken.faces.retain(|&[a, b, c]| {
            let cz = (broken.vertices[a][2] + broken.vertices[b][2] + broken.vertices[c][2]) / 3.0;
            cz < 0.06
        });
        assert!(broken.faces.len() < orig_faces);
        assert!(
            !broken.stats(344.8).is_watertight,
            "broken mesh with open top hole must not be watertight"
        );

        // Generalized Winding Number + Marching Tetrahedra closes the hole cleanly!
        let repaired = watertight_winding_repair(&broken, 18);
        let st = repaired.stats(344.8);
        assert!(
            st.is_watertight,
            "repaired mesh must have 0 boundary edges and winding ~ 1.0 (got boundary={}, w={:.4})",
            st.boundary_edges, st.center_winding
        );
        assert!(
            (st.center_winding - 1.0).abs() < 1e-6,
            "closed watertight solid must have exact winding 1.0 at center, got {}",
            st.center_winding
        );
    }

    /// Outward-wound cube of half-extent `half` (12 triangles, closed 2-manifold).
    fn cube_mesh(half: f64) -> TriangleMesh {
        let h = half;
        let vertices = vec![
            [-h, -h, -h],
            [h, -h, -h],
            [h, h, -h],
            [-h, h, -h],
            [-h, -h, h],
            [h, -h, h],
            [h, h, h],
            [-h, h, h],
        ];
        let faces = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        TriangleMesh { vertices, faces }
    }

    /// The winding-field convention. One octant triangle subtends exactly `1/8` of the
    /// sphere (Van Oosterom–Strackee), and a closed outward-wound cube gives `w = 1`
    /// strictly inside and `w = 0` strictly outside. Sabotage leg:
    /// `ABRAS_SABOTAGE_WINDING_SIGN_FLIP=1` negates the field and turns every assertion
    /// here red.
    #[test]
    fn winding_field_is_positive_inside_and_zero_outside() {
        let octant = triangle_solid_angle_winding(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        );
        assert!(
            (octant - 0.125).abs() < 1e-15,
            "one octant triangle must contribute exactly +1/8 of the sphere, got {octant}"
        );
        let reversed = triangle_solid_angle_winding(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        );
        assert!(
            (reversed + 0.125).abs() < 1e-15,
            "reversing the triangle orientation must negate the contribution, got {reversed}"
        );

        let cube = cube_mesh(0.1);
        assert_eq!(cube.faces.len(), 12, "cube fixture must have 12 triangles");
        assert!(
            cube.stats(343.0).is_watertight,
            "cube fixture must be a closed 2-manifold"
        );
        let inside = generalized_winding_number(&cube, [0.0, 0.0, 0.0]);
        assert!(
            (inside - 1.0).abs() < 1e-12,
            "w must be exactly 1 strictly inside a closed outward mesh, got {inside} \
             (ABRAS_SABOTAGE_WINDING_SIGN_FLIP must be unset)"
        );
        let outside = generalized_winding_number(&cube, [0.5, 0.0, 0.0]);
        assert!(
            outside.abs() < 1e-12,
            "w must be 0 strictly outside a closed mesh, got {outside}"
        );
    }

    /// A globally inward-wound mesh is the same closed surface with every normal flipped:
    /// the signed winding field is `-1` inside, so the `w = 0.5` iso-surface is empty.
    /// Repair must re-orient the input before sampling instead of returning no solid.
    #[test]
    fn winding_repair_reorients_an_inward_wound_closed_mesh() {
        let sphere = TriangleMesh::sphere(0.0875, 2);
        let mut inward = sphere.clone();
        for f in &mut inward.faces {
            f.swap(1, 2);
        }
        let raw = inward.stats(343.0);
        assert!(
            raw.is_watertight,
            "flipped fixture must stay a closed surface"
        );
        assert!(
            (raw.center_winding + 1.0).abs() < 1e-6,
            "fixture must wind inward (centre winding -1), got {}",
            raw.center_winding
        );

        let outward = watertight_winding_repair(&sphere, 16);
        let repaired = watertight_winding_repair(&inward, 16);
        assert!(
            !repaired.faces.is_empty(),
            "repair of an inward-wound closed mesh produced an empty solid"
        );
        assert_eq!(repaired.faces.len(), outward.faces.len());
        let st = repaired.stats(343.0);
        assert!(st.is_watertight, "repaired mesh must be watertight");
        assert!(
            st.center_winding > 0.5,
            "repaired solid must wind outward, got w = {}",
            st.center_winding
        );
    }

    /// The BEM jump relation `(0.5 I - K)` requires normals pointing out of the
    /// scatterer. A watertight but globally inward-wound mesh must be re-oriented
    /// before the solid-angle diagonal and the ear/CHIEF selection are assembled,
    /// otherwise the solver silently solves the interior problem instead.
    #[test]
    fn solver_reorients_an_inward_wound_watertight_mesh() {
        let sphere = TriangleMesh::sphere(0.0875, 2);
        let mut inward = sphere.clone();
        for f in &mut inward.faces {
            f.swap(1, 2);
        }

        let reference = FmmBemSolver::new(&sphere).expect("outward sphere");
        let flipped = FmmBemSolver::new(&inward).expect("inward sphere");

        let max_diag = flipped
            .solid_angle_diag
            .iter()
            .zip(&reference.solid_angle_diag)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let f_hz = 1200.0;
        let c = 344.0;
        let r_src = sph_to_cart(45.0, 10.0, 2.0);
        let h_ref =
            reference.solve_reciprocal_hrtfs(f_hz, c, &[r_src], reference.left_ear_elem, false)[0];
        let h_flipped =
            flipped.solve_reciprocal_hrtfs(f_hz, c, &[r_src], flipped.left_ear_elem, false)[0];
        let rel = h_flipped.sub(h_ref).norm() / h_ref.norm().max(1e-30);
        println!(
            "inward mesh: max_diag={max_diag:e} solve_rel={rel:e} chief={} vs {} ear={} vs {}",
            flipped.chief_points.len(),
            reference.chief_points.len(),
            flipped.left_ear_elem,
            reference.left_ear_elem
        );

        assert_eq!(
            flipped.left_ear_elem, reference.left_ear_elem,
            "ear selection depends on the normal orientation"
        );
        assert_eq!(
            flipped.chief_points.len(),
            reference.chief_points.len(),
            "interior CHIEF points require outward winding"
        );
        assert!(
            max_diag < 1e-12,
            "solid-angle diagonal differs by {max_diag:e} for the same closed surface"
        );
        assert!(
            rel < 1e-10,
            "inward-wound mesh solve differs from the outward one by rel = {rel:e}"
        );
    }

    /// The ear-canal entrance must be the recessed concha floor used by Mesh2HRTF as
    /// the blocked-ear-canal microphone triangle, not the lateral helix rim that the
    /// old `y * ear_sign` extremum selected.
    #[test]
    fn ear_canal_element_is_concha_floor_not_helix_rim() {
        let mesh = TriangleMesh::procedural_head_with_pinnae(0.0875, 5);
        let elems = mesh.elements();
        for sign in [1.0_f64, -1.0] {
            let lat_max = elems
                .iter()
                .map(|e| e.centroid[1] * sign)
                .fold(f64::NEG_INFINITY, f64::max);
            // Old criterion: maximal lateral extremity -> the helix rim.
            let old_idx = elems
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    let sa = a.centroid[1] * sign
                        - 0.5 * a.centroid[0].abs()
                        - 0.5 * a.centroid[2].abs();
                    let sb = b.centroid[1] * sign
                        - 0.5 * b.centroid[0].abs()
                        - 0.5 * b.centroid[2].abs();
                    sa.partial_cmp(&sb).unwrap()
                })
                .map(|(i, _)| i)
                .unwrap();
            let old_lat = elems[old_idx].centroid[1] * sign;
            assert!(
                old_lat > lat_max - 0.01,
                "old helix criterion must pick a near-rim element"
            );

            let idx = find_ear_element(&mesh, &elems, sign);
            let e = &elems[idx];
            let lat = e.centroid[1] * sign;
            assert!(
                old_lat - lat > 0.010,
                "sabotage witness: the old helix criterion sits >= 10 mm lateral of the \
                 concha floor (old={old_lat:.4}, concha={lat:.4})"
            );
            assert!(
                lat_max - lat > 0.010,
                "selected element must be recessed >= 10 mm medial of the helix rim \
                 (lat={lat:.4}, rim={lat_max:.4})"
            );
            assert!(
                e.centroid[0] > -0.030 && e.centroid[0] < 0.010,
                "ear-canal element must sit near the canal position (x={:.4})",
                e.centroid[0]
            );
            assert!(
                e.centroid[2].abs() < 0.015,
                "ear-canal element must sit near the horizontal ear plane (z={:.4})",
                e.centroid[2]
            );
            assert!(
                e.normal[1] * sign > 0.9,
                "ear-canal element must face laterally out of the ear (n_y={:.3})",
                e.normal[1] * sign
            );
        }
    }

    #[test]
    fn log_mag_unwrapped_phase_interpolation_has_no_phantom_notch() {
        let anchor_f = bem_anchor_frequencies(48_000.0);
        // Contralateral ITD (0.65 ms) rotates the phase by ~pi between adjacent
        // log anchors near 4 kHz. A Cartesian Re/Im chord collapses towards zero
        // there; log-magnitude + unwrapped phase must keep |H| == 1.
        let itd_s = 0.000_65;
        let vals: Vec<Complex> = anchor_f
            .iter()
            .map(|&f| Complex::from_polar(1.0, 2.0 * PI * f * itd_s))
            .collect();
        let (log_mag, phase) = log_magnitude_unwrapped_phase(&vals);

        let mut min_mag_new = f64::INFINITY;
        let mut min_mag_chord = f64::INFINITY;
        for w in 1..anchor_f.len() {
            for j in 1..32 {
                let t = (j as f64) / 32.0;
                let f = anchor_f[w - 1] + t * (anchor_f[w] - anchor_f[w - 1]);
                let h = interp_log_mag_unwrapped_phase(&anchor_f, &log_mag, &phase, f);
                min_mag_new = min_mag_new.min(h.norm());
                // Reference: the old Cartesian chord between the same anchors.
                let a = vals[w - 1];
                let b = vals[w];
                let chord = Complex::new(a.re + t * (b.re - a.re), a.im + t * (b.im - a.im));
                min_mag_chord = min_mag_chord.min(chord.norm());
            }
        }
        assert!(
            min_mag_new > 0.999,
            "log-mag/unwrapped-phase interpolation cut a phantom notch: min |H|={min_mag_new:.4}"
        );
        assert!(
            min_mag_chord < 0.5,
            "test fixture must expose the old Cartesian chord notch: min |H|={min_mag_chord:.4}"
        );
    }

    #[test]
    fn log_mag_unwrapped_phase_reconstructs_smooth_response_to_1_percent() {
        let anchor_f = bem_anchor_frequencies(48_000.0);
        // Smooth HRTF-like response: power-law magnitude with a broad HF shelf and a
        // linear propagation phase, sampled at exactly the 28 production anchors.
        // 0.15 ms ITD keeps every per-anchor phase step below pi, so the response is
        // representable by the 28-anchor grid (the property under test is the
        // log-magnitude/unwrapped-phase interpolation itself).
        let truth = |f: f64| {
            let mag = (1.0 + 0.15 * (1.0 + f / 500.0).ln())
                * (1.0 + 0.35 / (1.0 + (f / 6_000.0).powi(2))).sqrt();
            Complex::from_polar(mag, -2.0 * PI * f * 0.000_15)
        };
        let vals: Vec<Complex> = anchor_f.iter().map(|&f| truth(f)).collect();
        let (log_mag, phase) = log_magnitude_unwrapped_phase(&vals);
        let mut max_rel = 0.0_f64;
        for w in 1..anchor_f.len() {
            for j in 1..32 {
                let t = (j as f64) / 32.0;
                let f = anchor_f[w - 1] + t * (anchor_f[w] - anchor_f[w - 1]);
                let got = interp_log_mag_unwrapped_phase(&anchor_f, &log_mag, &phase, f);
                let want = truth(f);
                max_rel = max_rel.max(got.sub(want).norm() / want.norm());
            }
        }
        assert!(
            max_rel < 0.01,
            "log-mag/unwrapped-phase reconstruction error {max_rel:.4} exceeds 1%"
        );
    }

    /// Build a head-scale watertight sphere with a blind, ear-canal-scale cylindrical
    /// cavity (radius 2.5 mm, depth 5 mm) by iso-surfacing an analytic solid.
    fn sphere_with_canal_mesh(grid: usize) -> TriangleMesh {
        const R: f64 = 0.035;
        const HOLE_R: f64 = 0.0025;
        const HOLE_DEPTH: f64 = 0.005;
        let half = R * 1.44;
        let step = 2.0 * half / ((grid - 1) as f64);
        let mut field = vec![0.0_f64; grid * grid * grid];
        for ix in 0..grid {
            for iy in 0..grid {
                for iz in 0..grid {
                    let p = [
                        -half + (ix as f64) * step,
                        -half + (iy as f64) * step,
                        -half + (iz as f64) * step,
                    ];
                    let in_hole =
                        p[1] > R - HOLE_DEPTH && (p[0] * p[0] + p[2] * p[2]) < HOLE_R * HOLE_R;
                    let inside = v3_norm(p) < R && !in_hole;
                    field[(ix * grid + iy) * grid + iz] = if inside { 1.0 } else { 0.0 };
                }
            }
        }
        extract_isosurface_marching_tetrahedra(&field, grid, [-half; 3], [step; 3], 0.5)
    }

    /// True when the surface reaches at least ~2.8 mm below the cavity mouth
    /// (`y = 0.0343`) inside the 2.5 mm canal radius. The analytic floor is at
    /// `y = 0.030`; a coarse repair that only interpolates across the mouth stays
    /// near `y = 0.033` and must not count as preserved.
    fn has_canal_cavity(mesh: &TriangleMesh) -> bool {
        mesh.vertices.iter().any(|v| {
            let r_axis = (v[0] * v[0] + v[2] * v[2]).sqrt();
            v[1] > 0.026 && v[1] < 0.0315 && r_axis < 0.0025
        })
    }

    /// Extent-derived repair resolution (~2 mm voxel) must keep the ear-canal-scale
    /// cavity that the old fixed 16^3 grid erased.
    #[test]
    fn watertight_winding_repair_for_voxel_preserves_ear_canal_cavity() {
        let raw = sphere_with_canal_mesh(48);
        assert!(
            has_canal_cavity(&raw),
            "analytic fixture must contain the 5 mm deep, 5 mm wide canal cavity"
        );

        let (repaired, grid) = watertight_winding_repair_for_voxel(&raw);
        assert!(
            grid > 16,
            "repair resolution must be derived from the mesh extent, got {grid}"
        );
        let stats = repaired.stats(343.0);
        assert!(stats.is_watertight, "repaired mesh must be watertight");
        assert!(
            has_canal_cavity(&repaired),
            "repair at the derived {grid}^3 grid (~2 mm voxel) must preserve the canal cavity"
        );

        // Sabotage witness: the old fixed 16^3 grid (~6.6 mm voxels here, ~21 mm on a
        // 22 cm head) cannot resolve a 5 mm-wide, 5 mm-deep cavity and fills it in: its
        // iso-surface only reaches ~1.4 mm into the mouth instead of the 5 mm floor.
        let old = watertight_winding_repair(&raw, 16);
        assert!(old.stats(343.0).is_watertight);
        assert!(
            !has_canal_cavity(&old),
            "16^3 repair was expected to erase the ear-canal cavity (sabotage witness)"
        );
    }

    /// The voxel repair grid is derived from the padded mesh extent at the 2 mm target,
    /// never a fixed resolution and never floor-rounded: a 60 mm body lands on a 45^3
    /// grid whose voxel is 1.9636 mm (at or below the target), floor rounding would
    /// land on 44^3 / 2.0093 mm (above the target), and a head-scale 22 cm body is
    /// capped at `REPAIR_MAX_GRID`.
    /// Sabotage legs: `ABRAS_SABOTAGE_REPAIR_FLOOR_GRID=1` restores the floor rounding
    /// (44^3, voxel above target) and `ABRAS_SABOTAGE_REPAIR_FIXED_16=1` forces 16^3;
    /// both turn the assertions red.
    #[test]
    fn repair_grid_resolution_is_extent_derived_and_capped() {
        let (_, body_grid) = watertight_winding_repair_for_voxel(&cube_mesh(0.03));
        assert_eq!(
            body_grid, 45,
            "a 0.06 m body must get ceil(0.06*1.44/0.002)+1 = 45 grid samples \
             (ABRAS_SABOTAGE_REPAIR_FIXED_16 and ABRAS_SABOTAGE_REPAIR_FLOOR_GRID \
             must be unset)"
        );
        // The repair pads every axis by 22% on both sides: 1.44x the raw span.
        let voxel_m = (0.06 * 1.44) / ((body_grid - 1) as f64);
        assert!(
            voxel_m <= REPAIR_TARGET_VOXEL_M && voxel_m > 0.9 * REPAIR_TARGET_VOXEL_M,
            "the derived grid must land the longest axis at or below the {} mm target, \
             got {:.4} mm (floor rounding would give 2.0093 mm)",
            REPAIR_TARGET_VOXEL_M * 1e3,
            voxel_m * 1e3
        );

        let (_, head_grid) = watertight_winding_repair_for_voxel(&cube_mesh(0.11));
        assert_eq!(
            head_grid, REPAIR_MAX_GRID,
            "a 0.22 m body must hit the {REPAIR_MAX_GRID}^3 cap instead of growing unbounded"
        );
    }

    /// A correctly wound (outward) open half-sphere cap whose centre sits at `x = -2 m`
    /// has a negative signed volume relative to the origin — the origin lies on the
    /// cap's inner side — so the old signed-volume orientation gate inverts it even
    /// though its winding is right. The repair must decide orientation from the sign of
    /// the winding number at the bounding-box centre and leave the cap as it is.
    /// Sabotage leg: `ABRAS_SABOTAGE_REPAIR_SIGNED_VOLUME_ORIENT=1` reinstates the
    /// signed-volume criterion, inverts the cap, and the non-empty assertion turns red.
    #[test]
    fn winding_repair_keeps_a_correctly_wound_offset_patch() {
        let mut patch = TriangleMesh::sphere(0.5, 2);
        patch.faces.retain(|&[a, b, c]| {
            patch.vertices[a][0] + patch.vertices[b][0] + patch.vertices[c][0] > 0.0
        });
        for v in &mut patch.vertices {
            v[0] -= 2.0;
        }
        assert_eq!(patch.faces.len(), 64, "fixture must be a half-sphere cap");
        assert!(
            !patch.stats(343.0).is_watertight,
            "the cap must be an open surface"
        );

        // Witness that the red leg exists: the signed-volume heuristic DOES flip this
        // correctly wound patch.
        let mut volume_probe = patch.clone();
        volume_probe.orient_outward();
        assert_ne!(
            volume_probe.faces, patch.faces,
            "fixture must have a negative signed volume for the red leg to discriminate"
        );
        let (mn, mx) = patch.bounds();
        let center = v3_scale(v3_add(mn, mx), 0.5);
        let w_center = generalized_winding_number(&patch, center);
        assert!(
            w_center > 0.49,
            "a correctly wound cap must have w ~ 0.5 at its bbox centre, got {w_center}"
        );

        let (repaired, grid) = watertight_winding_repair_for_voxel(&patch);
        assert!(
            !repaired.faces.is_empty(),
            "a correctly wound open cap must repair to a non-empty solid \
             (ABRAS_SABOTAGE_REPAIR_SIGNED_VOLUME_ORIENT must be unset)"
        );
        let st = repaired.stats(343.0);
        assert!(
            st.is_watertight,
            "repaired cap must be watertight (grid {grid}^3)"
        );
        assert!(
            st.center_winding > 0.25,
            "repaired solid must wind outward, got w = {}",
            st.center_winding
        );
    }

    /// An input with nothing to repair must not derive a grid from degenerate bounds:
    /// `bounds()` is ±inf for no vertices, a vertex cloud with no triangles would
    /// derive (and allocate) a full `REPAIR_MAX_GRID^3` grid, and a faces-only mesh
    /// would index an empty vertex list while sampling. The guard returns an empty mesh
    /// at the floor resolution for all three shapes, with no NaN.
    /// Sabotage leg: `ABRAS_SABOTAGE_REPAIR_EMPTY_NO_GUARD=1` removes the guard, so the
    /// triangle-less cloud derives a 96^3 grid and the test turns red.
    #[test]
    fn repair_of_an_empty_input_returns_an_empty_mesh_at_the_floor_grid() {
        let empty = TriangleMesh {
            vertices: Vec::new(),
            faces: Vec::new(),
        };
        let (out, grid) = watertight_winding_repair_for_voxel(&empty);
        assert!(out.vertices.is_empty() && out.faces.is_empty());
        assert_eq!(
            grid, 8,
            "an empty input has no extent: floor grid 8, not a NaN-derived size"
        );

        // A vertex cloud with no triangles has no surface to sample, yet its finite
        // span would derive a full 96^3 grid without the guard.
        let cloud = TriangleMesh {
            vertices: cube_mesh(0.11).vertices,
            faces: Vec::new(),
        };
        let (out, grid) = watertight_winding_repair_for_voxel(&cloud);
        assert!(out.vertices.is_empty() && out.faces.is_empty());
        assert_eq!(
            grid, 8,
            "no triangles must not derive a {REPAIR_MAX_GRID}^3 grid \
             (ABRAS_SABOTAGE_REPAIR_EMPTY_NO_GUARD must be unset)"
        );

        // Faces without vertices is a malformed mesh; sampling the winding field would
        // index the empty vertex list and panic.
        let orphan = TriangleMesh {
            vertices: Vec::new(),
            faces: vec![[0, 1, 2], [0, 2, 1]],
        };
        let (out, grid) = watertight_winding_repair_for_voxel(&orphan);
        assert!(out.vertices.is_empty() && out.faces.is_empty());
        assert_eq!(grid, 8);
    }

    #[test]
    fn watertight_means_closed_even_when_the_bbox_centre_is_outside() {
        // Two disjoint closed spheres: every edge is shared by exactly two faces, but the
        // bounding-box centre lies in the gap between them, so its winding number is 0.
        let mut mesh = TriangleMesh::sphere(0.05, 1);
        let mut second = TriangleMesh::sphere(0.05, 1);
        for v in &mut second.vertices {
            v[0] += 0.30;
        }
        let offset = mesh.vertices.len();
        mesh.vertices.extend_from_slice(&second.vertices);
        mesh.faces.extend(
            second
                .faces
                .iter()
                .map(|&[a, b, c]| [a + offset, b + offset, c + offset]),
        );

        let st = mesh.stats(344.8);
        assert_eq!(st.boundary_edges, 0);
        assert!(
            st.center_winding.abs() < 1e-6,
            "bbox centre must be outside both spheres, got winding {}",
            st.center_winding
        );
        assert!(
            st.is_watertight,
            "a closed multi-shell mesh is watertight even when its bbox centre is outside"
        );
    }

    /// A watertight mesh with a non-finite coordinate passes the edge-count
    /// predicate (NaN edge lengths still have two incident faces, and `f64::max`
    /// ignores NaN), so the constructor — not `stats` — must refuse it before it
    /// poisons every element normal and area.
    /// Sabotage leg: `ABRAS_SABOTAGE_BEM_ALLOW_NONFINITE_VERTEX=1` restores the
    /// acceptance and turns this test red.
    #[test]
    fn non_finite_mesh_vertices_are_refused_before_assembly() {
        let mut mesh = TriangleMesh::sphere(0.0875, 1);
        assert!(
            mesh.stats(343.0).is_watertight,
            "the fixture must be watertight so only the coordinate check can reject it"
        );
        mesh.vertices[3][1] = f64::NAN;
        let err = FmmBemSolver::new(&mesh).expect_err(
            "a NaN vertex must be refused \
             (ABRAS_SABOTAGE_BEM_ALLOW_NONFINITE_VERTEX must be unset)",
        );
        let text = err.to_string();
        assert!(
            text.contains("vertex 3") && text.contains("not finite"),
            "unexpected error: {text}"
        );
        mesh.vertices[3][1] = f64::INFINITY;
        assert!(
            FmmBemSolver::new(&mesh).is_err(),
            "an infinite vertex must be refused too"
        );
    }

    /// The core `h <= lambda_min / 6` invariant on the isotropic path. Sabotage leg:
    /// `ABRAS_SABOTAGE_REMESH_SKIP_SUBDIVISION=1` returns the input unsplit and turns the
    /// edge-bound assertion red.
    #[test]
    fn isotropic_acoustic_remesh_enforces_lambda_over_6_bound() {
        let coarse = TriangleMesh::sphere(0.0875, 1);
        let h_target = 0.025; // 25 mm test target (fast in unit test)
        let remeshed = isotropic_acoustic_remesh(&coarse, h_target, 4);
        let st = remeshed.stats(344.8);
        assert!(
            st.is_watertight,
            "remeshed surface must stay 100% watertight"
        );
        assert!(
            st.max_edge_m <= h_target,
            "remeshed max edge {:.4} m exceeds h_target {:.4} m",
            st.max_edge_m,
            h_target
        );
    }

    /// A round that would exceed the hard face budget is not attempted, and the miss is
    /// reported with exact counts rather than hidden. Sabotage leg:
    /// `ABRAS_SABOTAGE_REMESH_IGNORE_BUDGET=1` runs the over-budget round and turns the
    /// exact-count assertion red.
    #[test]
    fn isotropic_acoustic_remesh_budget_below_target_reports_miss_with_exact_counts() {
        let coarse = TriangleMesh::sphere(0.0875, 1);
        assert_eq!(coarse.faces.len(), 32, "sphere(_, 1) fixture has 32 faces");
        let h_target = 0.025;
        // Exactly one conforming round fits: 32 -> 128 faces. The fixture needs more rounds.
        let budget = coarse.faces.len() * 4;
        let (remeshed, report) =
            isotropic_acoustic_remesh_with_budget(&coarse, h_target, 4, budget);
        assert_eq!(report.requested_max_faces, budget);
        assert_eq!(report.achieved_faces, remeshed.faces.len());
        assert_eq!(
            report.achieved_faces, 128,
            "one permitted round must have run"
        );
        assert!(
            !report.target_met,
            "h target {h_target} m cannot be reached under a {budget}-face budget"
        );
        let st = remeshed.stats(344.8);
        assert!(
            st.max_edge_m > h_target,
            "fixture must actually miss the target; max edge {:.4} m",
            st.max_edge_m
        );
        assert!(st.is_watertight);
    }

    #[test]
    fn isotropic_acoustic_remesh_sufficient_budget_reports_target_met() {
        let coarse = TriangleMesh::sphere(0.0875, 1);
        let h_target = 0.025;
        let budget = DEFAULT_MAX_REMESH_FACES;
        let (remeshed, report) =
            isotropic_acoustic_remesh_with_budget(&coarse, h_target, 4, budget);
        assert!(
            report.target_met,
            "default {budget}-face budget must reach h <= {h_target} m"
        );
        assert_eq!(report.requested_max_faces, budget);
        assert_eq!(report.achieved_faces, remeshed.faces.len());
        assert!(report.achieved_faces <= budget);
        let st = remeshed.stats(344.8);
        assert!(st.max_edge_m <= h_target);
        assert!(st.is_watertight);
        // The legacy entry point keeps the default budget and produces the same faces.
        let legacy = isotropic_acoustic_remesh(&coarse, h_target, 4);
        assert_eq!(legacy.faces, remeshed.faces);
    }

    /// A mesh that lands exactly on `max_rounds` is judged by its final geometry, not by
    /// which branch exited the loop. Sabotage leg: `ABRAS_SABOTAGE_REMESH_EXIT_PATH=1`
    /// restores the exit-path judgement and turns the `target_met` assertion red.
    #[test]
    fn isotropic_acoustic_remesh_exact_round_limit_reports_target_met() {
        let coarse = TriangleMesh::sphere(0.0875, 1);
        let h_target = 0.025;
        let budget = DEFAULT_MAX_REMESH_FACES;
        // Stats-based discovery, independent of the report: the minimum permitted rounds
        // after which this fixture's geometry satisfies the edge bound.
        let rounds_needed = (1..=4)
            .find(|&rounds| {
                let (candidate, _) =
                    isotropic_acoustic_remesh_with_budget(&coarse, h_target, rounds, budget);
                candidate.stats(344.8).max_edge_m <= h_target
            })
            .expect("fixture must converge within 4 rounds");
        // The final subdivision lands exactly on max_rounds and the mesh conforms, so the
        // report must judge the final geometry rather than the loop's exit path.
        let (remeshed, report) =
            isotropic_acoustic_remesh_with_budget(&coarse, h_target, rounds_needed, budget);
        assert!(
            report.target_met,
            "{rounds_needed} rounds suffice for h <= {h_target} m, but the report says miss"
        );
        assert_eq!(report.achieved_faces, remeshed.faces.len());
        assert_eq!(report.requested_max_faces, budget);
        assert!(remeshed.stats(344.8).max_edge_m <= h_target);
    }

    #[test]
    fn isotropic_acoustic_remesh_one_round_short_reports_target_miss() {
        let coarse = TriangleMesh::sphere(0.0875, 1);
        let h_target = 0.025;
        let budget = DEFAULT_MAX_REMESH_FACES;
        let rounds_needed = (1..=4)
            .find(|&rounds| {
                let (candidate, _) =
                    isotropic_acoustic_remesh_with_budget(&coarse, h_target, rounds, budget);
                candidate.stats(344.8).max_edge_m <= h_target
            })
            .expect("fixture must converge within 4 rounds");
        assert!(rounds_needed > 1, "fixture must need more than one round");
        let (short, report) =
            isotropic_acoustic_remesh_with_budget(&coarse, h_target, rounds_needed - 1, budget);
        assert!(
            !report.target_met,
            "{} rounds are short of h <= {h_target} m, but the report says met",
            rounds_needed - 1
        );
        assert_eq!(report.achieved_faces, short.faces.len());
        assert!(short.stats(344.8).max_edge_m > h_target);
    }

    /// One equilateral triangle with the given side length, in metres.
    fn single_triangle(side: f64) -> TriangleMesh {
        let height = side * 3.0_f64.sqrt() / 2.0;
        TriangleMesh {
            vertices: vec![[0.0, 0.0, 0.0], [side, 0.0, 0.0], [side / 2.0, height, 0.0]],
            faces: vec![[0, 1, 2]],
        }
    }

    #[test]
    fn isotropic_sub_floor_request_never_reports_target_met() {
        // 9e-5 m edges: longer than the 1e-5 m request, shorter than the 1e-4 m floor. The old
        // code floored the bound to 1e-4 and reported this mesh as met.
        let mesh = single_triangle(9.0e-5);
        let (out, report) = isotropic_acoustic_remesh_with_budget(&mesh, 1.0e-5, 0, 64);
        assert_eq!(report.requested_max_edge_m, 1.0e-5);
        assert_eq!(report.applied_max_edge_m, ISOTROPIC_MIN_EDGE_M);
        assert!(
            !report.target_met,
            "SILENT FLOOR: a 9e-5 m edge must not report target_met against a 1e-5 m request \
             (ABRAS_SABOTAGE_REMESH_SILENT_FLOOR must be unset)"
        );
        assert!(max_edge_length(&out) > report.requested_max_edge_m);
        let message = report
            .miss_diagnostic(max_edge_length(&out))
            .expect("a sub-floor request must produce a visible miss");
        assert!(message.contains("requested h_max 1.000000e-5"));
        assert!(message.contains("applied bound 1.000000e-4"));
    }

    /// Workspace for the edge-flip criterion. The four-vertex core is u=0, v=1,
    /// w=2, x=3 sharing edge (u,v) (faces [u,v,w] and [v,u,x]); each extra fan
    /// triangle touches only its own core vertex, so it raises that vertex's
    /// valence without touching the other three.
    fn flip_test_workspace(
        u_extra: usize,
        v_extra: usize,
        w_extra: usize,
        x_extra: usize,
        w_z: f64,
        x_z: f64,
    ) -> AdaptiveRemeshWorkspace {
        let mut verts = vec![
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.5, w_z],
            [0.0, -1.5, x_z],
        ];
        let mut faces = vec![[0usize, 1, 2], [1, 0, 3]];
        let add_fan = |center: usize,
                       count: usize,
                       verts: &mut Vec<[f64; 3]>,
                       faces: &mut Vec<[usize; 3]>| {
            for k in 0..count {
                let a = verts.len();
                verts.push([20.0 + k as f64, 20.0, 0.0]);
                let b = verts.len();
                verts.push([20.0 + k as f64, 21.0, 0.0]);
                faces.push([center, a, b]);
            }
        };
        add_fan(0, u_extra, &mut verts, &mut faces);
        add_fan(1, v_extra, &mut verts, &mut faces);
        add_fan(2, w_extra, &mut verts, &mut faces);
        add_fan(3, x_extra, &mut verts, &mut faces);
        let nf = faces.len();
        let nv = verts.len();
        AdaptiveRemeshWorkspace {
            verts,
            faces,
            alive_face: vec![true; nf],
            vsize: vec![0.01; nv],
            feature_vert: vec![false; nv],
            alive_vert: vec![true; nv],
        }
    }

    /// Useful flip: u,v valence 8 (val +2), w,x valence 6 (val 0). Before 8,
    /// corrected after 4 -> accepted; the pre-fix criterion computed 10 -> rejected.
    #[test]
    fn edge_flip_reducing_valence_deviation_is_accepted() {
        let mut ws = flip_test_workspace(6, 6, 5, 5, 0.0, 0.0);
        let faces_before = ws.faces.len();
        ws.flip_edges(180.0);
        assert_eq!(ws.faces.len(), faces_before + 2, "useful flip was rejected");
        assert!(!ws.alive_face[0] && !ws.alive_face[1]);
        let (_, edges) = build_adjacency(&ws.faces, &ws.alive_face, ws.verts.len());
        assert_eq!(edges.get(&edge_key(2, 3)).map(Vec::len), Some(2));
    }

    /// Harmful flip: all four vertices at valence 4 (val -2). Before 16,
    /// corrected after 20 -> rejected; the pre-fix criterion computed 10 -> accepted.
    #[test]
    fn edge_flip_increasing_valence_deviation_is_rejected() {
        let mut ws = flip_test_workspace(2, 2, 3, 3, 0.0, 0.0);
        let faces_before = ws.faces.len();
        ws.flip_edges(180.0);
        assert_eq!(ws.faces.len(), faces_before, "harmful flip was applied");
        assert!(ws.alive_face.iter().all(|&a| a));
        let (_, edges) = build_adjacency(&ws.faces, &ws.alive_face, ws.verts.len());
        assert!(!edges.contains_key(&edge_key(2, 3)));
    }

    /// Feature guard: valences 6/6/4/4 pass the corrected criterion (8 -> 4),
    /// but edge (u,v) is a 28.07-degree crease, so the flip must be refused.
    #[test]
    fn edge_flip_across_sharp_feature_is_refused() {
        let mut ws = flip_test_workspace(4, 4, 3, 3, 0.8, 0.0);
        let faces_before = ws.faces.len();
        ws.flip_edges(10.0);
        assert_eq!(
            ws.faces.len(),
            faces_before,
            "flip crossed a sharp feature edge"
        );
        assert!(ws.alive_face.iter().all(|&a| a));
    }

    /// Trusted-audit F2 cases in raw valence terms. (7,7,5,5) -> (6,6,6,6):
    /// deviations 1,1,-1,-1 give before 4, corrected after 0 -> accepted.
    /// (6,6,5,5) -> (5,5,6,6): before 2, corrected after 2 -> a tie never
    /// improves, so it must be rejected; the pre-fix formula scores 2 -> 0 and
    /// wrongly flips it.
    #[test]
    fn edge_flip_valence_cases_match_the_audit() {
        let mut useful = flip_test_workspace(5, 5, 4, 4, 0.0, 0.0);
        let faces_before = useful.faces.len();
        useful.flip_edges(180.0);
        assert_eq!(
            useful.faces.len(),
            faces_before + 2,
            "(7,7,5,5) flip was rejected"
        );
        let (vfaces, _) = build_adjacency(&useful.faces, &useful.alive_face, useful.verts.len());
        let valence = |vi: usize| vfaces[vi].iter().filter(|&&f| useful.alive_face[f]).count();
        assert_eq!(
            [valence(0), valence(1), valence(2), valence(3)],
            [6, 6, 6, 6],
            "(7,7,5,5) flip must land all four vertices on regular valence 6"
        );

        let mut tie = flip_test_workspace(4, 4, 4, 4, 0.0, 0.0);
        let faces_before = tie.faces.len();
        tie.flip_edges(180.0);
        assert_eq!(
            tie.faces.len(),
            faces_before,
            "(6,6,5,5) flip is a valence tie (2 -> 2) and must be rejected"
        );
        assert!(tie.alive_face.iter().all(|&a| a));
    }

    /// Two flips in one pass that share vertex 0. The first flip (0,1) is the
    /// usual (8,8,6,6) acceptance. The second flip (0,4) has a fresh delta of
    /// -2 and must be accepted; if the first flip does not record its
    /// replacement faces in `vfaces[0]` and `vfaces[4]`, the stale valences
    /// make the delta non-negative and the flip is wrongly rejected. The fan
    /// counts put every core vertex on the valence the arithmetic below needs.
    /// Sabotage leg: `ABRAS_SABOTAGE_FLIP_WX_ONLY_REFRESH=1` restores the
    /// pre-fix w/x-only refresh and turns this test red (42 faces, not 44).
    #[test]
    fn edge_flip_refreshes_shared_vertex_adjacency() {
        let mut verts = vec![
            [-1.0, 0.0, 0.0], // 0: u, shared by both quads
            [1.0, 0.0, 0.0],  // 1: v of the first quad
            [0.0, 1.5, 0.0],  // 2: w
            [0.0, -1.5, 0.0], // 3: x
            [1.0, 10.0, 0.0], // 4: v of the second quad
            [0.0, 6.0, 0.0],  // 5: w
            [0.0, 4.0, 0.0],  // 6: x
        ];
        let mut faces = vec![[0usize, 1, 2], [1, 0, 3], [0, 4, 5], [4, 0, 6]];
        let fan_counts = [4usize, 6, 5, 5, 6, 5, 5];
        for (center, &count) in fan_counts.iter().enumerate() {
            for k in 0..count {
                let a = verts.len();
                verts.push([30.0 + k as f64, 30.0, 0.0]);
                let b = verts.len();
                verts.push([30.0 + k as f64, 31.0, 0.0]);
                faces.push([center, a, b]);
            }
        }
        let nf = faces.len();
        let nv = verts.len();
        let mut ws = AdaptiveRemeshWorkspace {
            verts,
            faces,
            alive_face: vec![true; nf],
            vsize: vec![0.01; nv],
            feature_vert: vec![false; nv],
            alive_vert: vec![true; nv],
        };
        let faces_before = ws.faces.len();
        ws.flip_edges(180.0);
        assert_eq!(
            ws.faces.len(),
            faces_before + 4,
            "both the (0,1) and the shared-vertex (0,4) flips must be applied \
             (ABRAS_SABOTAGE_FLIP_WX_ONLY_REFRESH must be unset)"
        );
    }

    /// An infinite `h_max` is vacuously satisfied: every finite edge is shorter than `+inf`.
    /// The pre-fix code floored it to `1e-4`, quadrupled the face count every round until
    /// the budget stopped it, and then reported the request as not met. Sabotage leg:
    /// restore the non-finite -> floor mapping and this test goes red on the face count.
    #[test]
    fn infinite_request_is_vacuously_met_and_never_subdivides() {
        let mesh = single_triangle(1.0e-2);
        let (out, report) =
            isotropic_acoustic_remesh_with_budget(&mesh, f64::INFINITY, 8, 1_000_000);
        assert_eq!(
            out.faces.len(),
            mesh.faces.len(),
            "an infinite bound must not subdivide a single face"
        );
        assert_eq!(out.vertices.len(), mesh.vertices.len());
        assert!(
            report.applied_max_edge_m.is_infinite(),
            "no finite bound was applied, got {}",
            report.applied_max_edge_m
        );
        assert!(
            report.target_met,
            "an infinite request is vacuously satisfied"
        );
        assert!(
            report.miss_diagnostic(max_edge_length(&out)).is_none(),
            "a vacuously met request must not produce a miss diagnostic"
        );
    }

    /// An empty mesh has no edges to drive or violate. The pre-fix code indexed the median
    /// of an empty curvature vector and panicked (`kappa_sorted[len/2]`); the contract is a
    /// documented no-op with a vacuously met report. Sabotage leg: delete the empty-mesh
    /// guard and this test goes red on the panic.
    #[test]
    fn empty_mesh_is_a_documented_no_op_not_a_panic() {
        let mesh = TriangleMesh {
            vertices: Vec::new(),
            faces: Vec::new(),
        };
        let (out, report) =
            adaptive_acoustic_remesh_with_budget(&mesh, 1.0e-2, AdaptiveRemeshParams::default());
        assert!(out.vertices.is_empty(), "an empty mesh stays empty");
        assert!(out.faces.is_empty(), "an empty mesh stays empty");
        assert_eq!(report.achieved_faces, 0);
        assert_eq!(report.requested_max_faces, DEFAULT_MAX_REMESH_FACES);
        assert_eq!(report.applied_max_edge_m, 1.0e-2);
        assert!(
            report.target_met,
            "an empty mesh vacuously satisfies any element bound"
        );
        assert!(
            report.miss_diagnostic(0.0).is_none(),
            "a vacuously met request must not produce a miss diagnostic"
        );

        // Vertices without faces are equally a no-op: there is nothing to remesh.
        let loose = TriangleMesh {
            vertices: vec![[0.0; 3], [1.0; 3]],
            faces: Vec::new(),
        };
        let (out, report) =
            adaptive_acoustic_remesh_with_budget(&loose, 1.0e-2, AdaptiveRemeshParams::default());
        assert!(out.faces.is_empty());
        assert!(report.target_met);
    }

    /// The `try_` entry point has an error channel, so an empty mesh is a clear `Err`
    /// rather than the panicking entry point's no-op. Pre-fix it panicked inside the
    /// shared implementation.
    #[test]
    fn try_remesh_rejects_empty_mesh_with_a_clear_error() {
        let mesh = TriangleMesh {
            vertices: Vec::new(),
            faces: Vec::new(),
        };
        let err = try_adaptive_acoustic_remesh_with_budget(
            &mesh,
            1.0e-2,
            AdaptiveRemeshParams::default(),
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("no triangles"),
            "the error must name the empty input, got: {msg}"
        );
    }

    #[test]
    fn isotropic_at_floor_request_is_honored() {
        let mesh = single_triangle(9.0e-5);
        let (_, report) = isotropic_acoustic_remesh_with_budget(&mesh, 1.0e-4, 0, 64);
        assert_eq!(report.requested_max_edge_m, 1.0e-4);
        assert_eq!(report.applied_max_edge_m, 1.0e-4);
        assert!(report.target_met, "a 9e-5 m edge meets the 1e-4 m request");
    }

    #[test]
    fn miss_diagnostic_is_none_when_the_target_is_met() {
        let mesh = single_triangle(9.0e-5);
        let (_, report) = isotropic_acoustic_remesh_with_budget(&mesh, 1.0e-4, 0, 64);
        assert!(report.miss_diagnostic(max_edge_length(&mesh)).is_none());
        let miss = RemeshBudgetReport {
            requested_max_faces: 64,
            achieved_faces: 1,
            requested_max_edge_m: 1.0e-5,
            applied_max_edge_m: 1.0e-4,
            target_met: false,
        };
        let message = miss.miss_diagnostic(9.0e-5).expect("miss must be visible");
        assert!(message.contains("requested h_max 1.000000e-5"));
        assert!(message.contains("applied bound 1.000000e-4"));
    }

    #[test]
    fn adaptive_params_out_of_band_are_explicit_errors() {
        let mesh = single_triangle(9.0e-5);
        let out_of_range = AdaptiveRemeshParams {
            min_edge_m: 1.0e-7,
            ..AdaptiveRemeshParams::default()
        };
        let message = format!(
            "{}",
            try_adaptive_acoustic_remesh_with_budget(&mesh, 8.0e-3, out_of_range).unwrap_err()
        );
        assert!(message.contains("min_edge_m"), "{message}");

        let inverted = AdaptiveRemeshParams {
            min_edge_m: 9.0e-3,
            max_edge_m: 8.0e-3,
            ..AdaptiveRemeshParams::default()
        };
        assert!(try_adaptive_acoustic_remesh_with_budget(&mesh, 8.0e-3, inverted).is_err());

        // Default floor (0.8 mm) under a 0.5 mm acoustic ceiling: previously lowered silently.
        let floor_above_ceiling = AdaptiveRemeshParams {
            min_edge_m: 0.8e-3,
            ..AdaptiveRemeshParams::default()
        };
        let message = format!(
            "{}",
            try_adaptive_acoustic_remesh_with_budget(&mesh, 5.0e-4, floor_above_ceiling)
                .unwrap_err()
        );
        assert!(message.contains("effective acoustic ceiling"), "{message}");

        // Green control: the default band under a valid bound still succeeds.
        let sphere = TriangleMesh::sphere(0.0875, 1);
        let (_, report) = try_adaptive_acoustic_remesh_with_budget(
            &sphere,
            6.0e-2,
            AdaptiveRemeshParams {
                rounds: 0,
                ..AdaptiveRemeshParams::default()
            },
        )
        .expect("default params must stay valid");
        assert!(report.target_met);
        assert_eq!(report.requested_max_edge_m, 6.0e-2);
        assert_eq!(report.applied_max_edge_m, 6.0e-2);
    }

    #[test]
    #[should_panic(expected = "min_edge_m")]
    fn adaptive_invalid_params_panic_in_non_try_entry() {
        let mesh = single_triangle(9.0e-5);
        let _ = adaptive_acoustic_remesh(
            &mesh,
            8.0e-3,
            AdaptiveRemeshParams {
                min_edge_m: 1.0e-7,
                ..AdaptiveRemeshParams::default()
            },
        );
    }

    // ------------------------------------------------------------------
    // Curvature-adaptive (Dunyach/Botsch-Kobbelt) remeshing
    // ------------------------------------------------------------------

    fn mesh_area(m: &TriangleMesh) -> f64 {
        m.faces
            .iter()
            .map(|&[a, b, c]| {
                0.5 * v3_norm(v3_cross(
                    v3_sub(m.vertices[b], m.vertices[a]),
                    v3_sub(m.vertices[c], m.vertices[a]),
                ))
            })
            .sum()
    }

    fn unique_edge_lengths_where(
        m: &TriangleMesh,
        pred: impl Fn([f64; 3], [f64; 3]) -> bool,
    ) -> Vec<f64> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for &[a, b, c] in &m.faces {
            for &(i, j) in &[(a, b), (b, c), (c, a)] {
                let key = (i.min(j), i.max(j));
                if seen.insert(key) && pred(m.vertices[i], m.vertices[j]) {
                    out.push(v3_norm(v3_sub(m.vertices[i], m.vertices[j])));
                }
            }
        }
        out
    }

    fn median_of(v: &mut [f64]) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    fn euler_characteristic(m: &TriangleMesh) -> i64 {
        let mut edges = HashSet::new();
        for &[a, b, c] in &m.faces {
            for &(i, j) in &[(a, b), (b, c), (c, a)] {
                edges.insert((i.min(j), i.max(j)));
            }
        }
        m.vertices.len() as i64 - edges.len() as i64 + m.faces.len() as i64
    }

    /// 35 mm sphere with a blind 2.5 mm-radius, 5 mm-deep ear-canal-scale cavity,
    /// iso-surfaced from a *continuous* signed distance field. The binary field used by
    /// `sphere_with_canal_mesh` places vertices with ~0.5 mm radial jitter, which swamps the
    /// discrete curvature (median ~500 1/m instead of 1/R = 28.6 1/m) and is therefore not a
    /// valid curvature-remeshing fixture; the scan pipeline's TSDF is continuous like this.
    fn canal_sdf_mesh(grid: usize) -> TriangleMesh {
        const R: f64 = 0.035;
        const HOLE_R: f64 = 0.0025;
        const HOLE_DEPTH: f64 = 0.005;
        let half = R * 1.44;
        let step = 2.0 * half / ((grid - 1) as f64);
        let mut field = vec![0.0_f64; grid * grid * grid];
        for ix in 0..grid {
            for iy in 0..grid {
                for iz in 0..grid {
                    let p = [
                        -half + (ix as f64) * step,
                        -half + (iy as f64) * step,
                        -half + (iz as f64) * step,
                    ];
                    let d_sphere = v3_norm(p) - R;
                    let r_cyl = (p[0] * p[0] + p[2] * p[2]).sqrt();
                    let d_cyl = (r_cyl - HOLE_R).max((R - HOLE_DEPTH) - p[1]);
                    // Solid = sphere minus the open cylinder above the cavity floor.
                    field[(ix * grid + iy) * grid + iz] = d_sphere.max(-d_cyl);
                }
            }
        }
        extract_isosurface_marching_tetrahedra(&field, grid, [-half; 3], [step; 3], 0.0)
    }

    /// Worst chordal cutting of the analytic 2.5 mm cavity wall: for every edge whose two
    /// endpoints lie on the barrel (r within 30 um of 2.5 mm, y in the cavity depth range),
    /// the radial deficit of the edge midpoint from the cylinder, `2.5 mm - r(midpoint)`.
    /// For a chord of length `c` this is the sagitta `c^2 / (8 R)`. Measuring against the
    /// analytic cylinder rather than the input surface keeps the input's own faceting out
    /// of the number; the tight radial window keeps mouth/floor transition edges out.
    ///
    /// Returns `(worst, samples)`. `worst` alone is ambiguous: 0.0 means either a perfect
    /// wall or a mesh with no qualifying wall edge at all, so callers that must tell
    /// "resolved" from "absent" have to look at `samples`.
    fn cavity_wall_sagitta(m: &TriangleMesh) -> (f64, usize) {
        let mut seen = HashSet::new();
        let mut samples = 0usize;
        let mut worst = 0.0_f64;
        for &[a, b, c] in &m.faces {
            for &(i, j) in &[(a, b), (b, c), (c, a)] {
                if !seen.insert((i.min(j), i.max(j))) {
                    continue;
                }
                let (p, q) = (m.vertices[i], m.vertices[j]);
                let rp = (p[0] * p[0] + p[2] * p[2]).sqrt();
                let rq = (q[0] * q[0] + q[2] * q[2]).sqrt();
                if !(0.00247..=0.00253).contains(&rp)
                    || !(0.00247..=0.00253).contains(&rq)
                    || !(0.0305..=0.0335).contains(&p[1])
                    || !(0.0305..=0.0335).contains(&q[1])
                {
                    continue;
                }
                let rm = (((p[0] + q[0]) * 0.5).powi(2) + ((p[2] + q[2]) * 0.5).powi(2)).sqrt();
                samples += 1;
                worst = worst.max(0.0025 - rm);
            }
        }
        (worst, samples)
    }

    /// Cavity interior: within 3.5 mm of the +y axis and above the floor plane.
    fn in_canal_cavity(p: [f64; 3]) -> bool {
        (p[0] * p[0] + p[2] * p[2]).sqrt() < 0.0035 && p[1] > 0.028
    }

    fn far_hemisphere(p: [f64; 3]) -> bool {
        p[1] < -0.02
    }

    /// Lowest surface point within the 2 mm core of the canal (the cavity floor).
    fn canal_floor_y(m: &TriangleMesh) -> f64 {
        m.vertices
            .iter()
            .filter(|v| (v[0] * v[0] + v[2] * v[2]).sqrt() < 0.002 && v[1] > 0.02)
            .map(|v| v[1])
            .fold(f64::INFINITY, f64::min)
    }

    /// Median radius of the cylindrical wall just above the cavity floor (away from the
    /// rounded mouth lip, which legitimately reaches ~3.3 mm on the input itself).
    fn canal_wall_radius(m: &TriangleMesh) -> f64 {
        let mut r: Vec<f64> = m
            .vertices
            .iter()
            .filter(|v| v[1] > 0.0305 && v[1] < 0.0325)
            .map(|v| (v[0] * v[0] + v[2] * v[2]).sqrt())
            .filter(|&r| r > 0.0015 && r < 0.0030)
            .collect();
        if r.is_empty() {
            return 0.0;
        }
        median_of(&mut r)
    }

    #[test]
    fn discrete_curvature_matches_a_sphere_and_gauss_bonnet() {
        let r = 0.0875;
        let mesh = TriangleMesh::sphere(r, 4);
        let kappa = discrete_max_curvature(&mesh);
        let mut sorted = kappa.clone();
        let med = median_of(&mut sorted);
        let expected = 1.0 / r;
        assert!(
            (med - expected).abs() / expected < 0.02,
            "median discrete curvature {med:.4} 1/m vs analytic {expected:.4} 1/m"
        );

        // Gauss-Bonnet: for a closed genus-0 surface the angle deficits sum to exactly 4 pi,
        // independent of the triangulation.
        let mut angle_sum = vec![0.0_f64; mesh.vertices.len()];
        for &[i, j, k] in &mesh.faces {
            let p0 = mesh.vertices[i];
            let p1 = mesh.vertices[j];
            let p2 = mesh.vertices[k];
            let e01 = v3_sub(p1, p0);
            let e02 = v3_sub(p2, p0);
            let e12 = v3_sub(p2, p1);
            let twice = v3_norm(v3_cross(e01, e02));
            let a0 = twice.atan2(v3_dot(e01, e02));
            let a1 = twice.atan2(v3_dot(v3_scale(e01, -1.0), e12));
            angle_sum[i] += a0;
            angle_sum[j] += a1;
            angle_sum[k] += PI - a0 - a1;
        }
        let deficit: f64 = angle_sum.iter().map(|&a| 2.0 * PI - a).sum();
        assert!(
            (deficit - 4.0 * PI).abs() < 1e-9,
            "Gauss-Bonnet angle deficit {deficit:.12} != 4 pi {:.12}",
            4.0 * PI
        );
    }

    #[test]
    fn adaptive_remesh_preserves_a_pinna_cavity_and_the_edge_distribution() {
        let input = canal_sdf_mesh(96);
        let in_stats = input.stats(344.8);
        let in_floor = canal_floor_y(&input);
        let in_radius = canal_wall_radius(&input);
        let in_cavity_edges =
            unique_edge_lengths_where(&input, |a, b| in_canal_cavity(a) && in_canal_cavity(b));
        let in_cavity_med = median_of(&mut in_cavity_edges.clone());
        println!(
            "input: {} faces, mean edge {:.3} mm, cavity floor y {:.4} mm, wall r {:.4} mm, cavity edges n={} median {:.3} mm",
            in_stats.faces,
            in_stats.mean_edge_m * 1e3,
            in_floor * 1e3,
            in_radius * 1e3,
            in_cavity_edges.len(),
            in_cavity_med * 1e3,
        );

        let params = AdaptiveRemeshParams {
            tolerance_m: 7.3e-5,
            max_faces: 30_000,
            ..AdaptiveRemeshParams::default()
        };
        let out = adaptive_acoustic_remesh(&input, 8.0e-3, params);
        let stats = out.stats(344.8);
        assert!(stats.is_watertight, "adaptive remesh broke watertightness");
        assert_eq!(
            euler_characteristic(&out),
            2,
            "adaptive remesh changed the genus (Euler characteristic)"
        );

        let floor = canal_floor_y(&out);
        let radius = canal_wall_radius(&out);
        let (dev, dev_n) = cavity_wall_sagitta(&out);
        let mut cav =
            unique_edge_lengths_where(&out, |a, b| in_canal_cavity(a) && in_canal_cavity(b));
        let mut far =
            unique_edge_lengths_where(&out, |a, b| far_hemisphere(a) && far_hemisphere(b));
        let cav_med = median_of(&mut cav);
        let far_med = median_of(&mut far);
        println!(
            "adaptive: {} faces, floor y {:.4} mm (input {:.4}), wall r {:.4} mm (input {:.4}), wall sagitta {:.4} mm over n={}, cavity edges n={} median {:.3} mm max {:.3}, far median {:.3} mm",
            stats.faces,
            floor * 1e3,
            in_floor * 1e3,
            radius * 1e3,
            in_radius * 1e3,
            dev * 1e3,
            dev_n,
            cav.len(),
            cav_med * 1e3,
            cav.iter().cloned().fold(0.0_f64, f64::max) * 1e3,
            far_med * 1e3,
        );

        // Cavity preservation: the floor depth is unchanged and the worst wall chord cuts
        // no more than 0.1 mm inside the analytic 2.5 mm cylinder (the stated tolerance).
        assert!(
            (floor - in_floor).abs() < 5.0e-5,
            "cavity floor moved by {:.4} mm",
            (floor - in_floor).abs() * 1e3
        );
        assert!(
            dev_n > 0,
            "adaptive remesh left no cavity wall edge in the measured window, so the \
             0.1 mm chord tolerance was not actually exercised"
        );
        assert!(
            dev <= 1.0e-4,
            "cavity wall sagitta {:.4} mm exceeds the stated 0.1 mm tolerance",
            dev * 1e3
        );
        // Distribution: the cavity sits between the input's own 0.62 mm sampling and the
        // ~0.93 mm the field prescribes there; the far field is coarsened to the clamp.
        assert!(
            (0.55e-3..=1.1e-3).contains(&cav_med),
            "cavity median edge {:.3} mm is outside the 0.55-1.1 mm band (input {:.3} mm)",
            cav_med * 1e3,
            in_cavity_med * 1e3
        );
        assert!(
            far_med >= 2.2e-3,
            "far-field median edge {:.3} mm is not coarsened",
            far_med * 1e3
        );
        assert!(
            far_med > 3.0 * cav_med,
            "gradient target failed: far median {:.3} mm vs cavity {:.3} mm",
            far_med * 1e3,
            cav_med * 1e3
        );

        // Control 1: sizing field pinned to a uniform coarse 8 mm (curvature weight zeroed).
        // The feature lock keeps the rim, but the cavity wall is resolved only at 8 mm.
        let uniform = AdaptiveRemeshParams {
            min_edge_m: 8.0e-3,
            max_edge_m: 8.0e-3,
            ..params
        };
        let flat = adaptive_acoustic_remesh(&input, 8.0e-3, uniform);
        let (flat_dev, flat_n) = cavity_wall_sagitta(&flat);
        let mut flat_cav =
            unique_edge_lengths_where(&flat, |a, b| in_canal_cavity(a) && in_canal_cavity(b));
        let flat_cav_med = median_of(&mut flat_cav);
        println!(
            "uniform control: {} faces, floor y {:.4} mm, wall chord error {:.3} mm over n={}, cavity median {:.3} mm",
            flat.faces.len(),
            canal_floor_y(&flat) * 1e3,
            flat_dev * 1e3,
            flat_n,
            flat_cav_med * 1e3
        );
        assert!(
            flat_cav_med > 1.1e-3,
            "uniform control unexpectedly refined the cavity to {:.3} mm",
            flat_cav_med * 1e3
        );
        // The sagitta margin is modest (even a coarse mesh represents a 2.5 mm cylinder
        // within ~0.12 mm); the decisive discriminator is the cavity edge distribution.
        // A control mesh with no qualifying wall edge at all is *less* resolved than any
        // finite sagitta, so absence also satisfies this check; the printout records n.
        assert!(
            flat_n == 0 || flat_dev > 1.5 * dev,
            "uniform control's cavity sagitta {:.4} mm over n={} is not worse than the \
             adaptive {:.4} mm",
            flat_dev * 1e3,
            flat_n,
            dev * 1e3
        );

        // Control 2: curvature *and* feature weight both disabled (feature angle 180 deg).
        // Only this fully uniform variant lets the collapse pass flatten the cavity.
        let flat_no_feature = adaptive_acoustic_remesh(
            &input,
            8.0e-3,
            AdaptiveRemeshParams {
                feature_angle_deg: 180.0,
                ..uniform
            },
        );
        let lost_floor = canal_floor_y(&flat_no_feature);
        let (lost_dev, lost_n) = cavity_wall_sagitta(&flat_no_feature);
        println!(
            "uniform + no-feature control: {} faces, floor y {:.4} mm, wall chord error {:.3} mm over n={}",
            flat_no_feature.faces.len(),
            lost_floor * 1e3,
            lost_dev * 1e3,
            lost_n
        );
        // Destruction is proven by any of: no wall edge left in the measured window (the
        // cavity is gone), the wall chord cutting deeper than 0.1 mm, or the floor moving.
        assert!(
            lost_n == 0 || lost_dev > 1.0e-4 || (lost_floor - in_floor).abs() > 5.0e-5,
            "with curvature and feature weights both disabled the cavity still survived \
             intact (floor {:.4} mm, dev {:.4} mm over n={})",
            lost_floor * 1e3,
            lost_dev * 1e3,
            lost_n
        );
    }

    /// A caller region sizing field must override the curvature field where it returns
    /// `Some` and defer to it where it returns `None`, without breaking watertightness or
    /// the face budget.
    ///
    /// The smooth sphere is the discriminator: its curvature field is uniform (~8.5 mm
    /// with the default tolerance), so any 2.5 mm edge inside the region can only come from
    /// the region field. The no-region control is run in the same test so the assertion is
    /// known to fail when the override is removed.
    #[test]
    fn region_sizing_field_overrides_the_curvature_field_on_a_sphere() {
        const R: f64 = 0.0875;
        // 2048-face input: one edge is ~10 mm, so the region boundary transition stays
        // inside a narrow band and the +0.75R measure region is fully interior to it.
        let input = TriangleMesh::sphere(R, 4);
        let in_stats = input.stats(344.8);
        println!(
            "region input: {} faces, {} vertices, mean edge {:.3} mm",
            in_stats.faces,
            in_stats.vertices,
            in_stats.mean_edge_m * 1e3
        );
        let params = AdaptiveRemeshParams {
            min_edge_m: 0.8e-3,
            max_edge_m: 10.0e-3,
            max_faces: 25_000,
            ..AdaptiveRemeshParams::default()
        };
        // +x cap refined to 2.5 mm, the -x cap coarsened to 6 mm, the band between left to
        // the curvature field.
        let region = |p: [f64; 3]| -> Option<f64> {
            if p[0] > 0.60 * R {
                Some(2.5e-3)
            } else if p[0] < -0.60 * R {
                Some(6.0e-3)
            } else {
                None
            }
        };
        let (out, report) =
            adaptive_acoustic_remesh_with_sizing_and_budget(&input, 10.0e-3, params, &region);
        let stats = out.stats(344.8);
        let near = unique_edge_lengths_where(&out, |a, b| a[0] > 0.75 * R && b[0] > 0.75 * R);
        let far = unique_edge_lengths_where(&out, |a, b| a[0] < -0.75 * R && b[0] < -0.75 * R);
        let body =
            unique_edge_lengths_where(&out, |a, b| a[0].abs() < 0.40 * R && b[0].abs() < 0.40 * R);
        let near_med = median_of(&mut near.clone());
        let near_max = near.iter().cloned().fold(0.0_f64, f64::max);
        let far_med = median_of(&mut far.clone());
        let body_med = median_of(&mut body.clone());
        println!(
            "region out: {} faces (budget {}), watertight {}, near n={} median {:.3} max {:.3} mm, \
             far n={} median {:.3} mm, body n={} median {:.3} mm, target_met {}",
            stats.faces,
            params.max_faces,
            stats.is_watertight,
            near.len(),
            near_med * 1e3,
            near_max * 1e3,
            far.len(),
            far_med * 1e3,
            body.len(),
            body_med * 1e3,
            report.target_met,
        );
        assert!(stats.is_watertight, "region remesh broke watertightness");
        assert_eq!(
            euler_characteristic(&out),
            2,
            "region remesh changed the genus (Euler characteristic)"
        );
        assert!(
            stats.faces <= params.max_faces,
            "region remesh exceeded the face budget: {} > {}",
            stats.faces,
            params.max_faces
        );
        assert!(
            near.len() >= 30,
            "only {} near-region edges found; the region was not actually sampled",
            near.len()
        );
        // Split threshold is 4/3 L = 3.33 mm and the closing cleanup enforces it; the
        // collapse threshold is 4/5 L = 2.0 mm, so the band is [2.0, 3.33] mm.
        assert!(
            (1.9e-3..=3.4e-3).contains(&near_med),
            "near-region median edge {:.3} mm is outside the 2.5 mm target band [1.9, 3.4]",
            near_med * 1e3
        );
        assert!(
            near_max <= 3.6e-3,
            "near-region max edge {:.3} mm exceeds the 4/3 x 2.5 mm split threshold",
            near_max * 1e3
        );
        assert!(
            (4.5e-3..=7.5e-3).contains(&far_med),
            "far-region median edge {:.3} mm is outside the 6 mm target band [4.5, 7.5]",
            far_med * 1e3
        );
        // The unmodified curvature field lands around 6-8.5 mm on this sphere; the exact
        // value moves with the discrete curvature estimate, so the assertion only has to
        // separate it from the refined region.
        assert!(
            body_med > 5.0e-3,
            "body median edge {:.3} mm is finer than the curvature field should allow",
            body_med * 1e3
        );

        // Control: the same mesh without the region field. The near region must fall back
        // to the uniform curvature field; if this control also refines, the region assertion
        // above is not discriminating.
        let flat = adaptive_acoustic_remesh(&input, 10.0e-3, params);
        let flat_near = unique_edge_lengths_where(&flat, |a, b| a[0] > 0.75 * R && b[0] > 0.75 * R);
        let flat_near_med = median_of(&mut flat_near.clone());
        println!(
            "no-region control: {} faces, near n={} median {:.3} mm",
            flat.faces.len(),
            flat_near.len(),
            flat_near_med * 1e3
        );
        assert!(
            flat_near_med > 5.0e-3,
            "control without a region field refined the near region to {:.3} mm, so the \
             region test does not discriminate",
            flat_near_med * 1e3
        );

        // Determinism: an identical call must produce an identical mesh.
        let again = adaptive_acoustic_remesh_with_sizing(&input, 10.0e-3, params, &region);
        assert_eq!(
            again.vertices, out.vertices,
            "region remesh is not deterministic"
        );
        assert_eq!(again.faces, out.faces, "region remesh is not deterministic");
    }

    /// The anatomical region recipe the grading track exists for: ~1 mm pinna, ~4 mm
    /// contralateral, 10 mm skull/torso. On the head+shoulders fixture it must land in the
    /// mandated 15-25k face band without breaking watertightness.
    #[test]
    fn region_sizing_lands_a_graded_head_in_the_15_25k_band() {
        let input = bust_mesh();
        let in_stats = input.stats(344.8);
        // Analytic pinna centres of `procedural_head_with_pinnae`: the concha sculpt is
        // centred on the unit direction (-0.06, +-1, -0.03) scaled by the ellipsoid.
        let ear_l = [-0.0059, 0.0821, -0.0031];
        let ear_r = [0.0059, -0.0821, -0.0031];
        let dist = |p: [f64; 3], q: [f64; 3]| v3_norm(v3_sub(p, q));
        let region = |p: [f64; 3]| -> Option<f64> {
            let d = dist(p, ear_l).min(dist(p, ear_r));
            if d < 0.015 {
                Some(1.0e-3)
            } else if d < 0.045 {
                Some(4.0e-3)
            } else {
                Some(10.0e-3)
            }
        };
        // 14 mm acoustic cap: a 10 mm field target must not be split by the closing
        // acoustic cleanup (which splits any edge above the cap, turning a 10 mm target
        // into ~7 mm edges). The 8-12 mm skull band corresponds to lambda/6 at ~4-5 kHz;
        // the high-frequency work is carried by the 1 mm pinna and 4 mm contralateral bands.
        let params = AdaptiveRemeshParams {
            min_edge_m: 0.8e-3,
            max_edge_m: 14.0e-3,
            max_faces: 25_000,
            ..AdaptiveRemeshParams::default()
        };
        let (out, report) =
            adaptive_acoustic_remesh_with_sizing_and_budget(&input, 14.0e-3, params, &region);
        let stats = out.stats(344.8);
        let pinna = unique_edge_lengths_where(&out, |a, b| {
            dist(a, ear_l).min(dist(a, ear_r)) < 0.012 && dist(b, ear_l).min(dist(b, ear_r)) < 0.012
        });
        let skull = unique_edge_lengths_where(&out, |a, b| {
            dist(a, ear_l).min(dist(a, ear_r)) > 0.08 && dist(b, ear_l).min(dist(b, ear_r)) > 0.08
        });
        let pinna_med = median_of(&mut pinna.clone());
        let skull_med = median_of(&mut skull.clone());
        println!(
            "graded head input: {} faces, area {:.3} m2; out: {} faces (budget {}), watertight {}, \
             pinna n={} median {:.3} mm, skull n={} median {:.3} mm, target_met {}",
            in_stats.faces,
            mesh_area(&input),
            stats.faces,
            params.max_faces,
            stats.is_watertight,
            pinna.len(),
            pinna_med * 1e3,
            skull.len(),
            skull_med * 1e3,
            report.target_met,
        );
        assert!(
            stats.is_watertight,
            "graded head remesh broke watertightness"
        );
        assert!(
            report.target_met,
            "graded head remesh exhausted the budget before meeting the region targets \
             ({} faces, max {})",
            stats.faces, params.max_faces
        );
        assert!(
            (15_000..=25_000).contains(&stats.faces),
            "graded head landed at {} faces, outside the mandated 15-25k band",
            stats.faces
        );
        assert!(
            pinna.len() >= 30,
            "only {} pinna edges found; the ear region was not sampled",
            pinna.len()
        );
        // 1 mm target: split at 4/3 mm, collapse below 4/5 mm, so the equilibrium lands
        // just under 1 mm.
        assert!(
            (0.8e-3..=1.35e-3).contains(&pinna_med),
            "pinna median edge {:.3} mm missed the ~1 mm band",
            pinna_med * 1e3
        );
        assert!(
            (6.5e-3..=12.5e-3).contains(&skull_med),
            "skull median edge {:.3} mm missed the 8-12 mm band",
            skull_med * 1e3
        );
    }

    /// Graded-mesh accuracy control: apply the ear-relative region recipe to the analytic
    /// sphere and compare the dense-operator HRTF against the Mie series with the uniform
    /// 2048-element sphere at the same frequencies. The graded mesh must land between the
    /// uniform meshes it sits between in face count, not degrade the analytic match.
    ///
    /// The dense exact operator runs on the GPU (`cuda` feature) because the uniform
    /// 2048-element CPU matvec alone is ~0.28 s per iteration.
    #[test]
    #[ignore = "measurement; graded sphere vs Mie, GPU dense; run in release with --ignored --nocapture"]
    #[cfg(feature = "cuda")]
    fn graded_sphere_region_mie_control() {
        let c = 343.0;
        let dirs: Vec<[f64; 3]> = (0..8)
            .map(|i| sph_to_cart(i as f64 * 45.0, 0.0, 1.47))
            .collect();
        let uniform = TriangleMesh::sphere(0.0875, 4);
        let uniform_solver = FmmBemSolver::new(&uniform).expect("uniform sphere solver");
        let ear_l = uniform_solver.elements[uniform_solver.left_ear_elem].centroid;
        let ear_r = uniform_solver.elements[uniform_solver.right_ear_elem].centroid;
        let dist = |p: [f64; 3], q: [f64; 3]| v3_norm(v3_sub(p, q));
        let region = |p: [f64; 3]| -> Option<f64> {
            let d = dist(p, ear_l).min(dist(p, ear_r));
            if d < 0.020 {
                Some(1.0e-3)
            } else if d < 0.050 {
                Some(4.0e-3)
            } else {
                Some(10.0e-3)
            }
        };
        let graded = adaptive_acoustic_remesh_with_sizing(
            &uniform,
            12.0e-3,
            AdaptiveRemeshParams {
                min_edge_m: 0.8e-3,
                max_edge_m: 12.0e-3,
                max_faces: 30_000,
                ..AdaptiveRemeshParams::default()
            },
            &region,
        );
        let graded_solver = FmmBemSolver::new(&graded).expect("graded sphere solver");
        println!(
            "# graded sphere: uniform {} faces -> graded {} faces, mean edge {:.3} mm",
            uniform_solver.elements.len(),
            graded_solver.elements.len(),
            graded.stats(c).mean_edge_m * 1e3
        );
        println!("mesh,f_hz,ka,n,ear,iters,res,level_db,rms_db,max_db");
        for (label, solver) in [("uniform2048", &uniform_solver), ("graded", &graded_solver)] {
            for &f in &[8_000.0_f64, 16_000.0] {
                let k = 2.0 * PI * f / c;
                for &ear in &[solver.left_ear_elem, solver.right_ear_elem] {
                    let mut report = GmresReport::default();
                    let (h, choice) = solver.solve_reciprocal_hrtfs_with_limits(
                        f,
                        c,
                        &dirs,
                        ear,
                        false,
                        1e-10,
                        2048,
                        None,
                        true,
                        Some(&mut report),
                    );
                    assert_eq!(choice.operator, BemOperator::DenseExact);
                    let p = solver.elements[ear].centroid;
                    let r_ear = v3_norm(p);
                    let mut deltas = Vec::with_capacity(dirs.len());
                    for (di, &src) in dirs.iter().enumerate() {
                        let r_src = v3_norm(src);
                        let cos = v3_dot(src, p) / (r_src * r_ear);
                        let g_ref = helmholtz_green(k, [0.0, 0.0, 0.0], src);
                        let mie = rigid_sphere_green(k, 0.0875, r_src, r_ear, cos).div(g_ref);
                        let mie_db = 20.0 * mie.norm().max(1e-300).log10();
                        let h_db = 20.0 * h[di].norm().max(1e-300).log10();
                        deltas.push(h_db - mie_db);
                    }
                    let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
                    let rms = (deltas.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>()
                        / deltas.len() as f64)
                        .sqrt();
                    let max = deltas
                        .iter()
                        .map(|d| (d - mean).abs())
                        .fold(0.0_f64, f64::max);
                    println!(
                        "{label},{f:.0},{ka:.3},{n},{ear},{iters},{res:.2e},{mean:.3},{rms:.4},{max:.4}",
                        ka = k * 0.0875,
                        n = solver.elements.len(),
                        iters = report.iterations,
                        res = report.restart_residuals.last().copied().unwrap_or(f64::NAN),
                    );
                }
            }
        }
    }

    /// A region target outside the admissible band is clamped, never applied verbatim: the
    /// acoustic bound still caps every edge.
    #[test]
    fn region_sizing_is_clamped_to_the_acoustic_band() {
        let input = TriangleMesh::sphere(0.0875, 2);
        let params = AdaptiveRemeshParams {
            min_edge_m: 0.8e-3,
            max_edge_m: 20.0e-3,
            max_faces: 20_000,
            ..AdaptiveRemeshParams::default()
        };
        let h_acoustic = 6.0e-3;
        // Absurd targets: 0.1 um (below min_edge) on one half, 1 m (above max) on the other.
        let region =
            |p: [f64; 3]| -> Option<f64> { if p[0] > 0.0 { Some(1.0e-7) } else { Some(1.0) } };
        let out = adaptive_acoustic_remesh_with_sizing(&input, h_acoustic, params, &region);
        let stats = out.stats(344.8);
        assert!(
            stats.is_watertight,
            "clamped region remesh broke watertightness"
        );
        // 4/3 L with L <= h_acoustic: no edge may exceed 1.05 x 4/3 x 6 mm.
        let worst = out
            .faces
            .iter()
            .flat_map(|f| [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])])
            .map(|(a, b)| v3_norm(v3_sub(out.vertices[a], out.vertices[b])))
            .fold(0.0_f64, f64::max);
        assert!(
            worst <= 1.05 * (4.0 / 3.0) * h_acoustic,
            "region target bypassed the acoustic bound: worst edge {:.3} mm > {:.3} mm",
            worst * 1e3,
            1.05 * (4.0 / 3.0) * h_acoustic * 1e3
        );
    }

    /// Head + shoulders fixture: the two closed shells are disjoint (a multi-shell watertight
    /// surface), total area ~0.4 m^2, so the region-adaptive 25-35k head-mesh target applies.
    fn bust_mesh() -> TriangleMesh {
        let mut head = TriangleMesh::procedural_head_with_pinnae(0.0875, 5);
        let mut torso = TriangleMesh::sphere(1.0, 5);
        for v in &mut torso.vertices {
            v[0] *= 0.20;
            v[1] *= 0.11;
            v[2] = v[2] * 0.16 - 0.26;
        }
        torso.orient_outward();
        let off = head.vertices.len();
        head.vertices.extend_from_slice(&torso.vertices);
        head.faces.extend(
            torso
                .faces
                .iter()
                .map(|&[a, b, c]| [a + off, b + off, c + off]),
        );
        head
    }

    #[test]
    fn adaptive_remesh_lands_a_head_mesh_in_the_25_35k_band() {
        let input = bust_mesh();
        let in_stats = input.stats(344.8);
        println!(
            "bust input: {} faces, {} vertices, area {:.4} m2, mean edge {:.3} mm",
            in_stats.faces,
            in_stats.vertices,
            mesh_area(&input),
            in_stats.mean_edge_m * 1e3
        );
        // Head-band parameters: 0.9 mm feature floor in the pinna/concha (the middle of the
        // mandated 0.8-1.0 mm band), 10 mm clamp on the cranium and torso (the 4/5 collapse
        // threshold realises a ~7-8 mm median there).
        let out = adaptive_acoustic_remesh(
            &input,
            0.02,
            AdaptiveRemeshParams {
                // 0.19 mm tolerance puts the cranium (kappa ~ 11 1/m) at the 10 mm clamp,
                // so the coarse regions realise a ~8 mm median instead of 6.2 mm and the
                // 35k budget goes to the pinna instead of the skull.
                tolerance_m: 1.9e-4,
                min_edge_m: 0.9e-3,
                max_edge_m: 10.0e-3,
                feature_scale_m: 18.0e-3,
                ..AdaptiveRemeshParams::default()
            },
        );
        let stats = out.stats(344.8);
        assert!(stats.is_watertight, "adaptive remesh broke watertightness");
        assert_eq!(
            euler_characteristic(&out),
            4,
            "two-shell genus must be preserved"
        );

        // The sculpted ear is centred on unit direction (ux, uz) = (-0.06, -0.03), i.e.
        // world (-5.9 mm, -3.1 mm) in (x, z). The helix rim sits at unit radius 0.21, about
        // 21 mm in world (x, z), so a 21 mm disc covers the concha plus helix without the
        // gentle blend into the skull. The skull is the cranium away from the ears; the
        // torso is the second shell at z < -0.15.
        let pinna = |p: [f64; 3]| {
            let dx = p[0] + 0.0059;
            let dz = p[2] + 0.0031;
            p[1].abs() > 0.06 && (dx * dx + dz * dz).sqrt() < 0.021
        };
        let concha = |p: [f64; 3]| {
            let dx = p[0] + 0.0059;
            let dz = p[2] + 0.0031;
            p[1].abs() > 0.06 && (dx * dx + dz * dz).sqrt() < 0.012
        };
        let skull = |p: [f64; 3]| p[1].abs() < 0.05 && p[2] > -0.09;
        let torso = |p: [f64; 3]| p[2] < -0.15;
        let kappa = discrete_max_curvature(&input);
        let mut kp: Vec<f64> = (0..input.vertices.len())
            .filter(|&i| pinna(input.vertices[i]))
            .map(|i| kappa[i])
            .collect();
        kp.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "input kappa: pinna n={} p10 {:.1} p50 {:.1} (R {:.2} mm) p90 {:.1}",
            kp.len(),
            kp[kp.len() / 10],
            kp[kp.len() / 2],
            1e3 / kp[kp.len() / 2],
            kp[kp.len() * 9 / 10]
        );
        let mut pin = unique_edge_lengths_where(&out, |a, b| pinna(a) && pinna(b));
        let mut sk = unique_edge_lengths_where(&out, |a, b| skull(a) && skull(b));
        let mut to = unique_edge_lengths_where(&out, |a, b| torso(a) && torso(b));
        let pin_min = pin.iter().cloned().fold(f64::INFINITY, f64::min);
        let pin_med = median_of(&mut pin);
        println!(
            "adaptive bust: {} faces, area {:.4} m2, pinna n={} median {:.3} mm min {:.3}, skull n={} median {:.3} mm, torso n={} median {:.3} mm",
            stats.faces,
            mesh_area(&out),
            pin.len(),
            pin_med * 1e3,
            pin_min * 1e3,
            sk.len(),
            median_of(&mut sk.clone()) * 1e3,
            to.len(),
            median_of(&mut to.clone()) * 1e3,
        );
        assert!(
            (25_000..=35_000).contains(&stats.faces),
            "adaptive head mesh has {} faces, outside the 25-35k target",
            stats.faces
        );
        let mut con = unique_edge_lengths_where(&out, |a, b| concha(a) && concha(b));
        let con_med = median_of(&mut con);
        println!("concha: n={} median {:.3} mm", con.len(), con_med * 1e3);
        for (name, med) in [("pinna", pin_med), ("concha", con_med)] {
            assert!(
                (0.8e-3..=1.0e-3).contains(&med),
                "{name} median edge {:.3} mm is outside the mandated 0.8-1.0 mm band",
                med * 1e3
            );
        }
        assert!(
            (6.0e-3..=10.0e-3).contains(&median_of(&mut sk)),
            "skull median edge is not in the 6-10 mm band"
        );
        assert!(
            (6.0e-3..=10.0e-3).contains(&median_of(&mut to)),
            "torso median edge is not in the 6-10 mm band"
        );
    }

    /// The adaptive split pass honours the hard face ceiling and reports the miss as a
    /// typed error instead of clamping. Sabotage leg:
    /// `ABRAS_SABOTAGE_ADAPTIVE_IGNORE_BUDGET=1` lifts the cap and turns the
    /// `achieved <= budget` assertion red.
    #[test]
    fn adaptive_remesh_budget_miss_is_an_explicit_error_never_a_clamp() {
        let input = canal_sdf_mesh(16);
        // Leave the input itself below the cap, so the split pass has to honour it rather
        // than starting over budget (an input already above the cap is reported as a miss
        // by `target_met = achieved <= budget`, not fixed by destroying the surface).
        let budget = input.faces.len() + 400;
        let params = AdaptiveRemeshParams {
            tolerance_m: 5.5e-5,
            max_faces: budget,
            ..AdaptiveRemeshParams::default()
        };
        // h = 0.9 mm cannot be reached from a ~3.6 mm input within 400 extra faces.
        let (out, report) = adaptive_acoustic_remesh_with_budget(&input, 0.9e-3, params);
        assert!(
            !report.target_met,
            "an unreachable 0.9 mm bound within {budget} faces must report a miss"
        );
        assert_eq!(report.requested_max_faces, budget);
        assert_eq!(report.achieved_faces, out.faces.len());
        println!(
            "budget miss: input {} faces, achieved {} / {budget}",
            input.faces.len(),
            out.faces.len()
        );
        assert!(
            out.faces.len() <= budget,
            "the split pass exceeded the hard face budget: {} > {budget}",
            out.faces.len()
        );
        assert!(
            out.faces.len() > input.faces.len(),
            "the face cap was hit before the split pass refined anything"
        );
        let err = try_adaptive_acoustic_remesh_with_budget(&input, 0.9e-3, params)
            .expect_err("try_ must return an explicit error on a budget miss");
        let msg = err.to_string();
        assert!(
            msg.contains("did not meet the element bound") && msg.contains("faces achieved"),
            "unexpected budget-miss error: {msg}"
        );
        println!("budget miss error: {msg}");

        // A bound the budget can actually hold reports target_met honestly, with the
        // closing split guard enforcing the exact acoustic limit (not 4/3 of it).
        let ok = AdaptiveRemeshParams {
            max_faces: 40_000,
            ..params
        };
        let (ok_mesh, ok_report) = try_adaptive_acoustic_remesh_with_budget(&input, 2.0e-3, ok)
            .expect("a 40k budget must meet h <= 2 mm on the canal fixture");
        println!(
            "budget ok: {} faces, max edge {:.4} mm",
            ok_report.achieved_faces,
            ok_mesh.stats(344.8).max_edge_m * 1e3
        );
        assert!(ok_report.target_met);
        assert!(
            ok_mesh.stats(344.8).max_edge_m <= 2.0e-3,
            "max edge {:.4} mm exceeds the 2 mm acoustic bound",
            ok_mesh.stats(344.8).max_edge_m * 1e3
        );
    }

    #[test]
    fn acoustic_bound_is_used_exactly_and_sub_floor_values_are_explicit_errors() {
        let input = canal_sdf_mesh(16);
        // A bound below the numerical floor must be refused, not silently raised.
        let err = try_adaptive_acoustic_remesh_with_budget(
            &input,
            5.0e-7,
            AdaptiveRemeshParams {
                max_faces: input.faces.len() + 50,
                ..AdaptiveRemeshParams::default()
            },
        )
        .expect_err("a sub-micrometre acoustic bound must be an explicit error");
        let msg = err.to_string();
        println!("sub-floor acoustic bound error: {msg}");
        assert!(msg.contains("outside the supported range"), "{msg}");
        assert!(msg.contains("0.000000500"), "{msg}");

        // The default 0.8 mm sizing floor is above a 0.05 mm acoustic ceiling. That
        // contradiction is an explicit band error (the old code silently lowered the
        // floor to the ceiling); the requested bound must still be named.
        let err = try_adaptive_acoustic_remesh_with_budget(
            &input,
            5.0e-5,
            AdaptiveRemeshParams {
                max_faces: input.faces.len() + 40,
                ..AdaptiveRemeshParams::default()
            },
        )
        .expect_err("the default 0.8 mm floor cannot be honored at a 0.05 mm bound");
        let msg = err.to_string();
        println!("band above 0.05 mm ceiling error: {msg}");
        assert!(
            msg.contains("min_edge_m"),
            "band error must name the band: {msg}"
        );
        assert!(
            msg.contains("5.000000e-5"),
            "requested bound was not reported: {msg}"
        );
        assert!(
            !msg.contains("0.000100"),
            "the old 0.1 mm floor is still being applied: {msg}"
        );

        // A supported bound with a band that fits it, unreachable within the face
        // budget, must report the requested value in the budget miss.
        let err = try_adaptive_acoustic_remesh_with_budget(
            &input,
            5.0e-5,
            AdaptiveRemeshParams {
                min_edge_m: 2.0e-5,
                max_faces: input.faces.len() + 40,
                ..AdaptiveRemeshParams::default()
            },
        )
        .expect_err("0.05 mm is unreachable within 40 extra faces");
        let msg = err.to_string();
        println!("unreachable 0.05 mm bound error: {msg}");
        assert!(
            msg.contains("0.000050"),
            "requested bound was not reported: {msg}"
        );
        assert!(
            !msg.contains("0.000100"),
            "the old 0.1 mm floor is still being applied: {msg}"
        );
    }

    #[test]
    fn fmm_bem_reciprocity_holds_to_1e_11_and_matches_analytical_sphere() {
        let sphere = TriangleMesh::sphere(0.0875, 2); // 128 elements
        let solver = FmmBemSolver::new(&sphere).expect("build BEM solver");

        let f_hz = 1200.0;
        let c = 344.0;
        let r_src = sph_to_cart(45.0, 10.0, 2.0);

        let h_direct = solver.solve_direct_hrtf(f_hz, c, r_src, solver.left_ear_elem, false);
        let h_recip =
            solver.solve_reciprocal_hrtfs(f_hz, c, &[r_src], solver.left_ear_elem, false)[0];
        let rel_diff = h_direct.sub(h_recip).norm() / h_direct.norm().max(1e-12);
        assert!(
            rel_diff < 1e-11,
            "Gumerov BEM reciprocity failed: direct={h_direct:?}, recip={h_recip:?}, rel={rel_diff:e}"
        );

        // Compare ipsilateral vs contralateral ILD against exact analytical Duda-Martens Mie series!
        let k = 2.0 * PI * f_hz / c;
        let ear_l = solver.elements[solver.left_ear_elem].centroid;
        let ear_r = solver.elements[solver.right_ear_elem].centroid;
        let h_bem_l =
            solver.solve_reciprocal_hrtfs(f_hz, c, &[r_src], solver.left_ear_elem, false)[0];
        let h_bem_r =
            solver.solve_reciprocal_hrtfs(f_hz, c, &[r_src], solver.right_ear_elem, false)[0];
        let g_ref = helmholtz_green(k, [0.0, 0.0, 0.0], r_src);
        let r_s = v3_norm(r_src);
        let r_el = v3_norm(ear_l);
        let r_er = v3_norm(ear_r);
        let cos_l = v3_dot(r_src, ear_l) / (r_s * r_el);
        let cos_r = v3_dot(r_src, ear_r) / (r_s * r_er);
        let h_mie_l = c_div(rigid_sphere_green(k, 0.0875, r_s, r_el, cos_l), g_ref);
        let h_mie_r = c_div(rigid_sphere_green(k, 0.0875, r_s, r_er, cos_r), g_ref);

        let ild_bem_db = 20.0 * (h_bem_l.norm() / h_bem_r.norm()).log10();
        let ild_mie_db = 20.0 * (h_mie_l.norm() / h_mie_r.norm()).log10();
        assert!(
            (ild_bem_db - ild_mie_db).abs() < 0.75,
            "BEM ILD ({ild_bem_db:.2} dB) drifted too far from exact Mie sphere ({ild_mie_db:.2} dB)"
        );
    }

    /// The solid-angle diagonal uses the closed-surface identity, so an open mesh
    /// must be rejected at construction — never silently assembled into an invalid
    /// operator. The fan below has 5 valid triangles (passing the old `len >= 4`
    /// gate) but 5 rim boundary edges.
    /// Watertightness is a hard precondition of the closed-surface solid-angle identity:
    /// an open fan must be refused before assembly. Sabotage leg:
    /// `ABRAS_SABOTAGE_BEM_ALLOW_OPEN_MESH=1` accepts the open mesh and turns the
    /// rejection red.
    #[test]
    fn fmm_bem_solver_rejects_an_open_mesh() {
        let mut vertices = vec![[0.0, 0.0, 0.0]];
        for k in 0..5 {
            let a = 2.0 * PI * (k as f64) / 5.0;
            vertices.push([0.1 * a.cos(), 0.1 * a.sin(), 0.0]);
        }
        let faces: Vec<[usize; 3]> = (0..5).map(|k| [0, 1 + k, 1 + (k + 1) % 5]).collect();
        let open = TriangleMesh { vertices, faces };
        let st = open.stats(343.0);
        assert_eq!(st.faces, 5, "fan must have 5 valid triangles");
        assert_eq!(st.boundary_edges, 5, "fan rim must be 5 open edges");
        assert!(
            !st.is_watertight,
            "open fan must not pass the watertight gate"
        );

        match FmmBemSolver::new(&open) {
            Err(err) => {
                let msg = err.to_string();
                assert!(
                    msg.contains("not watertight") && msg.contains('5'),
                    "expected a watertightness error naming 5 boundary edges, got `{msg}`"
                );
            }
            Ok(_) => panic!("open mesh must be rejected, not silently assembled"),
        }
    }

    /// `ir_len < 8` used to underflow `ir_len - fade` in the closing taper (debug
    /// panic, release OOB). Short requests are clamped up to the documented
    /// minimum and must return exactly that many finite samples.
    #[test]
    fn binaural_synthesis_clamps_short_ir_len_to_the_documented_minimum() {
        // 32 elements: the clamp is length arithmetic, not an accuracy check, so
        // the coarsest sphere keeps the 7-length sweep fast.
        let sphere = TriangleMesh::sphere(0.0875, 1);
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let atm = AtmosphereCfg::default();
        let sources = [[1.0, 0.0, 0.0]];
        for ir_len in 1..FmmBemSolver::MIN_BINAURAL_IR_LEN {
            let irs = solver.synthesize_binaural_irs(&sources, 48_000, ir_len, &atm);
            assert_eq!(
                irs.len(),
                sources.len(),
                "ir_len {ir_len}: source count changed"
            );
            let (l, r) = &irs[0];
            assert_eq!(
                l.len(),
                FmmBemSolver::MIN_BINAURAL_IR_LEN,
                "ir_len {ir_len}: left IR must be clamped to the documented minimum"
            );
            assert_eq!(
                r.len(),
                FmmBemSolver::MIN_BINAURAL_IR_LEN,
                "ir_len {ir_len}: right IR must be clamped to the documented minimum"
            );
            assert!(
                l.iter().chain(r.iter()).all(|s| s.is_finite()),
                "ir_len {ir_len}: clamped IR must be finite"
            );
        }
    }

    /// Measured error of the degree-`p` multipole operator against the dense
    /// reference on a 128-element sphere. The degree-6 column must beat degree 3,
    /// and degree 3 must stay inside the documented budget; `ABRAS_SABOTAGE_FMM_P1_ONLY=1`
    /// forces both calls back to the old p=1 dipole model to prove the test discriminates.
    #[test]
    fn fmm_multipole_matches_dense_and_converges_with_degree() {
        let sphere = TriangleMesh::sphere(0.0875, 2); // 128 elements
        let mut solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        // Leaf cap 8 gives this small sphere enough clusters for a non-empty far
        // field at the production theta 0.35; the production cap of 16 leaves every
        // pair near. The theta sweep below rebuilds the tree for each value.
        let tree = |theta: f64| FmmOctree::build(&solver.elements, 8, theta);
        solver.octree = tree(0.35);
        solver.clear_fmm_plan_cache();
        assert_eq!(solver.fmm_degree, 3, "default multipole degree must be 3");
        let n = solver.elements.len();
        let x = probe_vector(n);
        let a = 0.0875;
        for &ka in &[0.5_f64, 1.5, 3.0] {
            let k = ka / a;
            let (pairs, near, nodes) = solver.fmm_plan_stats(k, 3);
            assert!(
                pairs > 0,
                "accuracy fixture has an empty far field at ka={ka}: {nodes} nodes, {near} near pairs"
            );
            let dense = solver.matvec_exact(k, &x, false);
            let e3 = rel_l2(&solver.matvec_fmm_with_degree(k, &x, false, 3), &dense);
            let e6 = rel_l2(&solver.matvec_fmm_with_degree(k, &x, false, 6), &dense);
            println!(
                "FMM multipole sphere a={a} n={n} ka={ka:.2}: pairs={pairs} near={near} \
                 nodes={nodes} degree3 rel_l2={e3:.3e} degree6 rel_l2={e6:.3e}"
            );
            assert!(
                e6 < e3,
                "degree 6 ({e6:e}) must beat degree 3 ({e3:e}) at ka={ka}"
            );
            assert!(
                e3 < 2e-3,
                "degree-3 multipole rel_l2 {e3:e} exceeds the documented 2e-3 budget at ka={ka}"
            );
            // Two-radius MAC sweep, run at one wavenumber only: each theta rebuilds
            // the tree and every degree-3 kernel, so sweeping all three ka values
            // triples the plan cost without adding evidence. A tighter theta admits
            // fewer, farther clusters; a looser theta admits closer ones. Degree-3
            // error must be monotone in theta.
            if (ka - 1.5).abs() < 1e-12 {
                let mut theta_err = [0.0_f64; 2];
                for (slot, &theta) in [0.2_f64, 0.5].iter().enumerate() {
                    solver.octree = tree(theta);
                    solver.clear_fmm_plan_cache();
                    let (tp, tn, _) = solver.fmm_plan_stats(k, 3);
                    assert!(
                        tp > 0,
                        "empty far field at theta={theta}, ka={ka}: {tn} near pairs"
                    );
                    let e = rel_l2(&solver.matvec_fmm_with_degree(k, &x, false, 3), &dense);
                    println!(
                        "FMM multipole theta sweep ka={ka:.2}: theta={theta:.2} pairs={tp} \
                         near={tn} degree3 rel_l2={e:.3e}"
                    );
                    theta_err[slot] = e;
                    solver.octree = tree(0.35);
                    solver.clear_fmm_plan_cache();
                }
                assert!(
                    theta_err[0] <= e3 && e3 <= theta_err[1],
                    "degree-3 error must grow with theta at ka={ka}: theta0.2={:.3e} \
                     theta0.35={e3:.3e} theta0.5={:.3e}",
                    theta_err[0],
                    theta_err[1]
                );
            }
        }
    }

    /// Exact bilinear (non-conjugated) transpose identity for the multipole
    /// operator: `<x, A y> == <A^T x, y>` for degrees 3 and 6.
    #[test]
    fn fmm_multipole_adjoint_is_the_exact_algebraic_transpose() {
        let sphere = TriangleMesh::sphere(0.0875, 2); // 128 elements
        let mut solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        solver.octree = FmmOctree::build(&solver.elements, 8, 0.35);
        solver.clear_fmm_plan_cache();
        let n = solver.elements.len();
        let x = probe_vector(n);
        let y: Vec<Complex> = (0..n)
            .map(|i| {
                let t = i as f64 + 1.0;
                Complex::new((0.71 * t).sin(), (1.13 * t).cos())
            })
            .collect();
        let k = 1.5 / 0.0875;
        let (pairs, near, nodes) = solver.fmm_plan_stats(k, 3);
        assert!(
            pairs > 0,
            "transpose fixture has an empty far field: {nodes} nodes, {near} near pairs"
        );
        let bilinear = |a: &[Complex], b: &[Complex]| {
            a.iter()
                .zip(b)
                .fold(Complex::ZERO, |acc, (&u, &v)| acc.add(u.mul(v)))
        };
        for degree in [3_usize, 6] {
            let ax = solver.matvec_fmm_with_degree(k, &x, false, degree);
            let aty = solver.matvec_fmm_with_degree(k, &y, true, degree);
            let lhs = bilinear(&ax, &y);
            let rhs = bilinear(&x, &aty);
            let rel = lhs.sub(rhs).norm() / lhs.norm().max(1e-30);
            println!(
                "FMM multipole transpose degree={degree}: pairs={pairs} near={near} nodes={nodes} \
                 |<Ax,y> - <x,A^T y>| / |<Ax,y>| = {rel:.3e}"
            );
            assert!(
                rel < 1e-12,
                "degree {degree} multipole forward/adjoint are not algebraic transposes: rel={rel:e}"
            );
        }
    }

    #[test]
    fn policy_selected_operator_preserves_direct_reciprocal_equality() {
        let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let solver = FmmBemSolver::new(&head).expect("build FMM-BEM solver");
        let f_hz = 2500.0;
        let c = 344.85;
        let r_src = sph_to_cart(30.0, 0.0, 2.0);
        let policy = BemOperatorPolicy::default();
        let choice = solver.select_operator(2.0 * PI * f_hz / c, &policy);
        assert_eq!(choice.operator, BemOperator::AcaHMatrix);
        assert!(choice.meets_target);

        let h_direct = solver.solve_direct_hrtf(f_hz, c, r_src, solver.left_ear_elem, true);
        let h_recip =
            solver.solve_reciprocal_hrtfs(f_hz, c, &[r_src], solver.left_ear_elem, true)[0];
        let rel = h_direct.sub(h_recip).norm() / h_direct.norm().max(1e-12);
        assert!(
            rel < 1e-10,
            "policy-selected ({}) direct/adjoint reciprocity error too large: {rel:e}",
            choice.operator.label()
        );
    }

    #[test]
    fn chief_regularization_suppresses_ka_pi_irregular_frequency_and_preserves_reciprocity() {
        let sphere = TriangleMesh::sphere(0.0875, 2); // 128 elements
        let solver = FmmBemSolver::new(&sphere).expect("build BEM solver");
        assert!(
            solver.chief_points.len() >= 4,
            "expected >= 4 strictly interior CHIEF points, got {}",
            solver.chief_points.len()
        );

        let c = 344.0;
        // First interior Dirichlet eigenfrequency: k * a_eff = pi
        let f_eig = c / (2.0 * solver.eff_radius_m);
        let k = 2.0 * PI * f_eig / c;
        let r_src = sph_to_cart(40.0, 15.0, 2.0);
        assert!(solver.chief_alpha(k) > 0.0, "CHIEF must engage at ka = pi");

        // Compare interior residual WITH CHIEF vs WITHOUT CHIEF (sabotage baseline).
        let rhs_raw: Vec<Complex> = solver
            .elements
            .iter()
            .map(|e| helmholtz_green(k, e.centroid, r_src))
            .collect();
        let p_no_chief = solver.solve_gmres(k, &rhs_raw, false, false, 1e-12, 120);
        let res_no_chief = solver.chief_interior_residual(k, &p_no_chief, r_src);

        let alpha = solver.chief_alpha(k);
        let c_mat = solver.chief_matrix(k);
        let mut rhs_chief = rhs_raw;
        for (m, &xm) in solver.chief_points.iter().enumerate() {
            let g_int = helmholtz_green(k, xm, r_src).scale(alpha);
            for (j, &cmj) in c_mat[m].iter().enumerate() {
                rhs_chief[j] = rhs_chief[j].add(cmj.conj().mul(g_int));
            }
        }
        let p_chief =
            solver.solve_gmres_with_chief(k, &rhs_chief, false, false, 1e-12, 120, alpha, &c_mat);
        let res_chief = solver.chief_interior_residual(k, &p_chief, r_src);

        assert!(
            res_chief < res_no_chief * 0.35 && res_chief < 0.08,
            "CHIEF failed to suppress ka=pi resonance: with_chief={res_chief:.4}, without_chief={res_no_chief:.4}"
        );

        // Verify exact algebraic reciprocity holds right at ka = pi with CHIEF active!
        let h_dir = solver.solve_direct_hrtf(f_eig, c, r_src, solver.left_ear_elem, false);
        let h_rec =
            solver.solve_reciprocal_hrtfs(f_eig, c, &[r_src], solver.left_ear_elem, false)[0];
        let rel = h_dir.sub(h_rec).norm() / h_dir.norm().max(1e-12);
        assert!(
            rel < 1e-11,
            "CHIEF-regularized reciprocity failed at ka=pi: rel={rel:e}"
        );
    }

    /// Deterministic pseudo-random complex vector (same generator as the probe).
    fn probe_vector(n: usize) -> Vec<Complex> {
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

    fn rel_l2(a: &[Complex], b: &[Complex]) -> f64 {
        let mut num = 0.0;
        let mut den = 0.0;
        for (x, y) in a.iter().zip(b.iter()) {
            num += x.sub(*y).norm_sq();
            den += y.norm_sq();
        }
        (num.max(1e-300) / den.max(1e-300)).sqrt()
    }

    /// HRTF-shape error of one operator against the analytic Mie series:
    /// mean level offset removed, then RMS/max over all ear-direction pairs.
    fn sphere_hrtf_shape_error(
        solver: &FmmBemSolver,
        f_hz: f64,
        c_m_s: f64,
        dirs: &[[f64; 3]],
        forced: Option<BemOperator>,
    ) -> (f64, f64, f64, BemOperatorChoice) {
        let k = 2.0 * PI * f_hz / c_m_s;
        let policy = BemOperatorPolicy::default();
        let ears = [solver.left_ear_elem, solver.right_ear_elem];
        let ear_pos = [
            solver.elements[ears[0]].centroid,
            solver.elements[ears[1]].centroid,
        ];
        let mut deltas = Vec::with_capacity(2 * dirs.len());
        let mut choice = solver.dense_operator_choice(k, &policy);
        for (ei, &ear) in ears.iter().enumerate() {
            let h = match forced {
                Some(operator) => {
                    choice = solver.operator_choice_for(k, operator, &policy);
                    solver.solve_reciprocal_hrtfs_with_operator(
                        f_hz, c_m_s, dirs, ear, operator, false,
                    )
                }
                None => {
                    let (h, ch) = solver.solve_reciprocal_hrtfs_with_policy(
                        f_hz, c_m_s, dirs, ear, &policy, true, false,
                    );
                    choice = ch;
                    h
                }
            };
            let p = ear_pos[ei];
            let r_ear = v3_norm(p);
            for (di, &src) in dirs.iter().enumerate() {
                let r_src = v3_norm(src);
                let cos = v3_dot(src, p) / (r_src * r_ear);
                let g_ref = helmholtz_green(k, [0.0, 0.0, 0.0], src);
                let mie = rigid_sphere_green(k, 0.0875, r_src, r_ear, cos).div(g_ref);
                let mie_db = 20.0 * mie.norm().max(1e-300).log10();
                deltas.push(20.0 * h[di].norm().max(1e-300).log10() - mie_db);
            }
        }
        let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
        let rms = (deltas.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>()
            / deltas.len() as f64)
            .sqrt();
        let max = deltas
            .iter()
            .map(|d| (d - mean).abs())
            .fold(0.0_f64, f64::max);
        (mean, rms, max, choice)
    }

    #[test]
    fn aca_hmatrix_matvec_matches_dense_on_sphere_and_head() {
        let sphere = TriangleMesh::sphere(0.0875, 4); // 2048 elements
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let n = solver.elements.len();
        let k = 2.0 * PI * 16000.0 / 343.0;
        let x = probe_vector(n);
        let dense = solver.matvec_exact(k, &x, false);
        let dense_adj = solver.matvec_exact(k, &x, true);
        let t_build = std::time::Instant::now();
        let aca = solver.build_aca_operator(k, &AcaParams::default());
        let build_ms = t_build.elapsed().as_secs_f64() * 1e3;
        let t_apply = std::time::Instant::now();
        let y = aca.apply(&x, false);
        let apply_ms = t_apply.elapsed().as_secs_f64() * 1e3;
        let y_adj = aca.apply(&x, true);
        let err = rel_l2(&y, &dense);
        let err_adj = rel_l2(&y_adj, &dense_adj);
        let st = aca.stats();
        let near_entries: usize = aca
            .near
            .iter()
            .map(|&(t, s)| aca.nodes[t].indices.len() * aca.nodes[s].indices.len())
            .sum();
        let total_entries = st.compressed_entries + near_entries;
        println!(
            "ACA sphere n={n} f=16000: blocks={} near={} leaves={} max_rank={} mean_rank={:.2} \
             U/V={} near={} total={} / dense {} ({:.4}x) build={build_ms:.1} ms \
             apply={apply_ms:.1} ms rel_fwd={err:.3e} ({:.1} dB) \
             rel_adj={err_adj:.3e} ({:.1} dB)",
            st.blocks,
            st.near_leaf_pairs,
            st.leaves,
            st.max_rank,
            st.mean_rank,
            st.compressed_entries,
            near_entries,
            total_entries,
            st.dense_entries,
            total_entries as f64 / st.dense_entries.max(1) as f64,
            20.0 * err.max(1e-300).log10(),
            20.0 * err_adj.max(1e-300).log10(),
        );
        assert!(
            err < 1.0e-3,
            "ACA forward matvec relative error {err:.3e} exceeds 1e-3"
        );
        assert!(
            err_adj < 1.0e-3,
            "ACA adjoint matvec relative error {err_adj:.3e} exceeds 1e-3"
        );

        let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 3); // 512 elements
        let head_solver = FmmBemSolver::new(&head).expect("build head BEM solver");
        let nh = head_solver.elements.len();
        let kh = 2.0 * PI * 8000.0 / 343.0;
        let xh = probe_vector(nh);
        let dense_h = head_solver.matvec_exact(kh, &xh, false);
        let aca_h = head_solver.build_aca_operator(kh, &AcaParams::default());
        let err_h = rel_l2(&aca_h.apply(&xh, false), &dense_h);
        let sth = aca_h.stats();
        println!(
            "ACA head n={nh} f=8000: blocks={} near={} max_rank={} mean_rank={:.2} \
             rel_fwd={err_h:.3e} ({:.1} dB)",
            sth.blocks,
            sth.near_leaf_pairs,
            sth.max_rank,
            sth.mean_rank,
            20.0 * err_h.max(1e-300).log10(),
        );
        assert!(
            err_h < 1.0e-3,
            "ACA head matvec relative error {err_h:.3e} exceeds 1e-3"
        );
    }

    #[test]
    fn aca_approximation_rank_grows_with_ka() {
        let sphere = TriangleMesh::sphere(0.0875, 4);
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let mut means = Vec::new();
        for f_hz in [1000.0, 4000.0, 16000.0] {
            let k = 2.0 * PI * f_hz / 343.0;
            let aca = solver.build_aca_operator(k, &AcaParams::default());
            let st = aca.stats();
            println!(
                "ACA rank growth: f={f_hz:.0} Hz ka={:.2} blocks={} near={} leaves={} \
                 max_rank={} mean_rank={:.2}",
                k * 0.0875,
                st.blocks,
                st.near_leaf_pairs,
                st.leaves,
                st.max_rank,
                st.mean_rank
            );
            means.push(st.mean_rank);
        }
        assert!(
            means[2] > means[0] + 1.0,
            "ACA mean rank did not grow from ka={:.2} to ka={:.2}: {means:?}",
            2.0 * PI * 1000.0 / 343.0 * 0.0875,
            2.0 * PI * 16000.0 / 343.0 * 0.0875
        );
    }

    #[test]
    fn operator_policy_switches_dense_to_aca_and_rejects_fmm_at_16k() {
        let sphere = TriangleMesh::sphere(0.0875, 4);
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let policy = BemOperatorPolicy::default();
        let k_of = |f: f64| 2.0 * PI * f / 343.0;
        let low = solver.select_operator(k_of(1000.0), &policy);
        let mid = solver.select_operator(k_of(4000.0), &policy);
        let high = solver.select_operator(k_of(16000.0), &policy);
        let fmm16 = solver.operator_choice_for(k_of(16000.0), BemOperator::FmmDipoleP1, &policy);
        println!(
            "operator policy: 1 kHz -> {} ({:.3} dB); 4 kHz -> {} ({:.3} dB); \
             16 kHz -> {} ({:.3} dB); forced FMM 16 kHz meets_target={} ({:.2} dB)",
            low.operator.label(),
            low.predicted_operator_error_db,
            mid.operator.label(),
            mid.predicted_operator_error_db,
            high.operator.label(),
            high.predicted_operator_error_db,
            fmm16.meets_target,
            fmm16.predicted_operator_error_db
        );
        assert_eq!(low.operator, BemOperator::DenseExact);
        assert!(low.meets_target);
        assert_eq!(mid.operator, BemOperator::AcaHMatrix);
        assert!(mid.meets_target);
        assert_eq!(high.operator, BemOperator::AcaHMatrix);
        assert!(high.meets_target);
        assert!(!fmm16.meets_target, "p=1 FMM must be rejected at 16 kHz");
        assert!(fmm16.predicted_operator_error_db >= FMM_MEASURED_HRTF_ERROR_DB);
    }

    #[test]
    fn aca_storage_estimate_is_conservative_against_the_built_operator() {
        let sphere = TriangleMesh::sphere(0.0875, 4);
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let k = 2.0 * PI * 16000.0 / 343.0;
        let params = AcaParams::default();
        let est = AcaHMatrix::estimate_storage(&solver.elements, &params);
        let aca = solver.build_aca_operator(k, &params);
        let st = aca.stats();
        let near_entries: usize = aca
            .near
            .iter()
            .map(|&(t, s)| aca.nodes[t].indices.len() * aca.nodes[s].indices.len())
            .sum();
        let actual_bytes = 16 * (st.compressed_entries + near_entries);
        println!(
            "ACA storage estimate: leaves={} blocks={} near_pairs={} compressed<={} near={} \
             bytes={} ({:.3} GiB); built: blocks={} near_pairs={} compressed={} near={} \
             bytes={} ({:.3} GiB); projection={:.2}x max_rank={}",
            est.leaves,
            est.blocks,
            est.near_leaf_pairs,
            est.compressed_entries,
            est.near_entries,
            est.bytes,
            est.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            st.blocks,
            st.near_leaf_pairs,
            st.compressed_entries,
            near_entries,
            actual_bytes,
            actual_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            est.bytes as f64 / actual_bytes.max(1) as f64,
            st.max_rank
        );
        assert!(
            est.blocks >= st.blocks,
            "the projection saw {} blocks, fewer than the {} built",
            est.blocks,
            st.blocks
        );
        assert!(
            est.compressed_entries >= st.compressed_entries,
            "rank-cap estimate {} is below the built {}",
            est.compressed_entries,
            st.compressed_entries
        );
        assert_eq!(est.bytes, 16 * (est.compressed_entries + est.near_entries));
        assert!(
            est.bytes >= actual_bytes,
            "projection {} B is below the built {} B",
            est.bytes,
            actual_bytes
        );
        assert!(
            est.bytes <= 3 * actual_bytes,
            "projection {} B is more than 3x the built {} B, so the budget check would \
             refuse meshes it can hold",
            est.bytes,
            actual_bytes
        );
        assert!(
            est.bytes <= BemOperatorPolicy::default().max_aca_bytes,
            "the measured 2048-element sphere must fit the default ACA budget"
        );
        assert_eq!(est.sampled_blocks, 0);
        assert_eq!(est.blocks_at_rank_cap, est.blocks);
        assert_eq!(est.max_sampled_rank, 0);
        assert!(est.worst_case_ranks);
    }

    /// The sampled-rank projection must be measurably tighter than the rank
    /// cap and still cover the operator the build actually allocates on the
    /// tracked 2048-element sphere. This is the row-3 acceptance premise:
    /// selection now budgets against measured ranks, not the cap.
    ///
    /// Sabotage legs: `ABRAS_SABOTAGE_BEM_ACA_SAMPLE_WORST_CASE=1` makes the
    /// sampled walk collapse to the rank cap (no longer tighter), and
    /// `ABRAS_SABOTAGE_BEM_ACA_SAMPLE_UNDERREPORT=1` charges rank 1 (below the
    /// built operator); both turn this test red.
    #[test]
    fn sampled_estimate_is_tighter_than_the_rank_cap_and_covers_the_build() {
        let sphere = TriangleMesh::sphere(0.0875, 4);
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let k = 2.0 * PI * 16000.0 / 343.0;
        let params = AcaParams::default();
        let worst = AcaHMatrix::estimate_storage(&solver.elements, &params);
        let sampled = AcaHMatrix::estimate_storage_sampled(
            &solver.elements,
            k,
            &params,
            &AcaSampleParams::default(),
        );
        // The block structure is shared, so only the rank charge may differ.
        // The sampled charge walk additionally descends the families `build`
        // splits; that turns some descriptor blocks into exact near pairs, so
        // it can only see more near-field pairs than the descriptor walk.
        assert_eq!(sampled.leaves, worst.leaves);
        assert_eq!(sampled.blocks, worst.blocks);
        assert!(sampled.near_leaf_pairs >= worst.near_leaf_pairs);
        assert!(sampled.near_entries >= worst.near_entries);
        assert!(
            !sampled.worst_case_ranks,
            "the sampled walk must measure ranks (ABRAS_SABOTAGE_BEM_ACA_SAMPLE_WORST_CASE \
             must be unset)"
        );
        assert!(sampled.sampled_blocks > 0, "no block was factorised");
        assert!(sampled.sampled_blocks <= sampled.blocks);
        assert!(sampled.blocks_at_rank_cap <= sampled.blocks);
        assert!(sampled.max_sampled_rank > 0);

        let aca = solver.build_aca_operator(k, &params);
        let st = aca.stats();
        let near_entries: usize = aca
            .near
            .iter()
            .map(|&(t, s)| aca.nodes[t].indices.len() * aca.nodes[s].indices.len())
            .sum();
        let actual_bytes = 16 * (st.compressed_entries + near_entries);
        println!(
            "sampled projection: worst={} B ({:.2}x built) sampled={} B ({:.2}x built) \
             built={} B; {} of {} blocks sampled, {} at cap, max sampled rank {} (built max {})",
            worst.bytes,
            worst.bytes as f64 / actual_bytes.max(1) as f64,
            sampled.bytes,
            sampled.bytes as f64 / actual_bytes.max(1) as f64,
            actual_bytes,
            sampled.sampled_blocks,
            sampled.blocks,
            sampled.blocks_at_rank_cap,
            sampled.max_sampled_rank,
            st.max_rank
        );
        assert!(
            sampled.compressed_entries < worst.compressed_entries,
            "the sampled rank charge ({}) must beat the rank cap ({})",
            sampled.compressed_entries,
            worst.compressed_entries
        );
        assert!(
            sampled.bytes < worst.bytes,
            "sampled projection {} B must be below the rank-cap projection {} B",
            sampled.bytes,
            worst.bytes
        );
        assert!(
            sampled.bytes >= actual_bytes,
            "sampled projection {} B is below the built {} B",
            sampled.bytes,
            actual_bytes
        );
        assert_eq!(
            sampled.bytes,
            16 * (sampled.compressed_entries + sampled.near_entries)
        );
    }

    /// Read one `kB` field (`VmRSS:` or `VmHWM:`) from `/proc/self/status`.
    #[cfg(target_os = "linux")]
    fn proc_status_kib(field: &str) -> Option<u64> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        status.lines().find_map(|line| {
            let rest = line.strip_prefix(field)?;
            rest.split_whitespace().next()?.parse().ok()
        })
    }

    /// Per-mesh ACA build wall time and process RSS, recorded for roadmap row 3
    /// ("measured wall/RSS per mesh"). Not a gate invariant, so it is
    /// `#[ignore]`d and must be run explicitly:
    ///
    /// ```text
    /// cargo test --release -p abras-core --lib aca_build_wall_and_rss_per_mesh \
    ///     -- --ignored --nocapture --test-threads=1
    /// ```
    ///
    /// The 32,768-element capture-scale build additionally requires
    /// `ABRAS_BEM_ACA_SCALE_MEASURE=1`; it is the mesh whose archived probe
    /// measured 70.02 s and 5.30 GiB built (scan-realdata lane, 2026-12-02).
    ///
    /// Measured 2026-12-05 (`--release`, `AcaParams::default`, scale row
    /// enabled; VmRSS/VmHWM are the deltas across the build, values in the
    /// printed CSV are KiB):
    ///
    /// | mesh | n | f (Hz) | wall (s) | VmRSS Δ | VmHWM Δ | built | sampled proj. | rank-cap proj. | dense 16n² |
    /// |---|---|---|---|---|---|---|---|---|---|
    /// | sphere2048 | 2048 | 16000 | 0.182 | 48.6 MiB | 48.5 MiB | 55.8 MiB | 63.9 MiB (1.15x) | 85.7 MiB (1.54x) | 64.0 MiB |
    /// | sphere8192 | 8192 | 16000 | 2.013 | 569.5 MiB | 534.8 MiB | 618.3 MiB | 709.8 MiB (1.15x) | 1138.5 MiB (1.84x) | 1024.0 MiB |
    /// | head32768 | 32768 | 2000 | 12.347 | 4527.0 MiB | 4519.7 MiB | 5434.7 MiB | 6923.8 MiB (1.27x) | 16955.4 MiB (3.12x) | 16384.0 MiB |
    ///
    /// The rank-cap projection is what the old 16 GiB budget refused on the
    /// capture-scale head; the sampled projection is 0.41x of it and the build
    /// lands at 1.27x the sampled charge, inside [`ACA_SAMPLED_BUDGET_HEADROOM`].
    /// A second run the same day reproduced the shape (0.168 / 1.906 / 12.300 s;
    /// VmRSS Δ 49,744 / 583,124 / 4,638,328 KiB), so the table is representative,
    /// not a single lucky sample.
    #[test]
    #[ignore = "measurement: run with --ignored --nocapture --test-threads=1"]
    fn aca_build_wall_and_rss_per_mesh() {
        let c = 343.0;
        let mut cases: Vec<(&str, TriangleMesh, f64)> = vec![
            ("sphere2048", TriangleMesh::sphere(0.0875, 4), 16_000.0),
            ("sphere8192", TriangleMesh::sphere(0.0875, 5), 16_000.0),
        ];
        if std::env::var("ABRAS_BEM_ACA_SCALE_MEASURE").as_deref() == Ok("1") {
            cases.push((
                "head32768",
                TriangleMesh::procedural_head_with_pinnae(0.0875, 6),
                2_000.0,
            ));
        } else {
            println!(
                "# head32768 skipped: set ABRAS_BEM_ACA_SCALE_MEASURE=1 for the capture-scale row"
            );
        }
        let params = AcaParams::default();
        println!(
            "mesh,n,f_hz,wall_s,rss_delta_kib,hwm_delta_kib,built_bytes,sampled_bytes,\
             worst_bytes,blocks,max_rank,mean_rank"
        );
        for (name, mesh, f_hz) in cases {
            let solver = FmmBemSolver::new(&mesh).expect("build BEM solver");
            let n = solver.elements.len();
            let k = 2.0 * PI * f_hz / c;
            let sampled = AcaHMatrix::estimate_storage_sampled(
                &solver.elements,
                k,
                &params,
                &AcaSampleParams::default(),
            );
            let worst = AcaHMatrix::estimate_storage(&solver.elements, &params);
            #[cfg(target_os = "linux")]
            let (rss0, hwm0) = (proc_status_kib("VmRSS:"), proc_status_kib("VmHWM:"));
            let t0 = std::time::Instant::now();
            let aca = solver.build_aca_operator(k, &params);
            let wall_s = t0.elapsed().as_secs_f64();
            #[cfg(target_os = "linux")]
            let (rss_delta, hwm_delta) = {
                let rss1 = proc_status_kib("VmRSS:").unwrap_or(0) as i64;
                let hwm1 = proc_status_kib("VmHWM:").unwrap_or(0) as i64;
                (
                    rss1 - rss0.unwrap_or(0) as i64,
                    hwm1 - hwm0.unwrap_or(0) as i64,
                )
            };
            #[cfg(not(target_os = "linux"))]
            let (rss_delta, hwm_delta) = (0i64, 0i64);
            let st = aca.stats();
            let near_entries: usize = aca
                .near
                .iter()
                .map(|&(t, s)| aca.nodes[t].indices.len() * aca.nodes[s].indices.len())
                .sum();
            let built_bytes = 16 * (st.compressed_entries + near_entries);
            println!(
                "{name},{n},{f_hz},{wall_s:.3},{rss_delta},{hwm_delta},{built_bytes},{},{},\
                 {},{},{}",
                sampled.bytes, worst.bytes, st.blocks, st.max_rank, st.mean_rank
            );
            assert!(
                sampled.bytes >= built_bytes,
                "{name}: sampled projection {} B below the built {} B",
                sampled.bytes,
                built_bytes
            );
        }
    }

    /// The BEM plan sabotage switches follow the repo's explicit-affirmative
    /// policy (`crates/abras-verify/src/checks.rs`): `0`, `false`, empty, or an
    /// unset variable must not disarm either refusal. This is the negative leg
    /// of `ABRAS_SABOTAGE_BEM_PLAN_SKIP_CERT` / `..._BUDGET`.
    #[test]
    fn bem_plan_sabotage_switch_requires_explicit_affirmative() {
        assert!(!sabotage_flag_value(None));
        for off in ["", "0", "false", "yes", "no", "TRUE"] {
            assert!(
                !sabotage_flag_value(Some(off)),
                "{off:?} must not arm a sabotage leg"
            );
        }
        for on in ["1", "true"] {
            assert!(
                sabotage_flag_value(Some(on)),
                "{on:?} must arm a sabotage leg"
            );
        }
    }

    /// A plan that requires a certified operator must refuse the policy's
    /// best-effort p=1 FMM fallback (8.34 dB) before any operator is built.
    /// Sabotage leg: `ABRAS_SABOTAGE_BEM_PLAN_SKIP_CERT=1` turns this red.
    #[test]
    fn plan_refuses_an_uncertified_operator_before_the_solve() {
        // 8192 elements at 16 kHz with a one-byte ACA budget: ACA is certified but
        // unaffordable, the dense cap excludes n, and k*a_leaf exceeds the
        // measured-safe FMM bound, so the policy selects an uncertified FMM.
        let sphere = TriangleMesh::sphere(0.0875, 5);
        let solver = FmmBemSolver::new(&sphere).expect("build 8192-element sphere solver");
        let policy = BemOperatorPolicy {
            max_aca_bytes: 1,
            // This guard is about the uncertified p=1 fallback: the multipole
            // is certified at this k*a_leaf by its own measured sweep.
            fmm_operator: BemFmmOperator::DipoleP1,
            ..BemOperatorPolicy::default()
        };
        let budget = BemSolveBudget {
            require_certified_operator: true,
            ..BemSolveBudget::default()
        };
        let refused = solver
            .plan_reciprocal_hrtfs(16_000.0, 343.0, 2, &policy, &budget)
            .expect_err(
                "an uncertified operator must be refused before the solve \
                 (ABRAS_SABOTAGE_BEM_PLAN_SKIP_CERT must be unset)",
            );
        println!("refused plan: {refused}");
        assert!(refused.to_string().contains("not certified"));
        match refused {
            BemPlanRefusal::UncertifiedOperator { choice } => {
                assert_eq!(choice.operator, BemOperator::FmmDipoleP1);
                assert!(!choice.meets_target);
                assert!(choice.justification.contains("no certified operator"));
                println!(
                    "refused uncertified plan: operator={} error={:.2} dB > target {:.2} dB",
                    choice.operator.label(),
                    choice.predicted_operator_error_db,
                    choice.target_operator_error_db
                );
            }
            other => panic!("expected UncertifiedOperator, got {other:?}"),
        }
        // Control: without the certification requirement the same solve plans,
        // with the uncertified choice recorded, so the refusal is the guard.
        let allowed = solver
            .plan_reciprocal_hrtfs(16_000.0, 343.0, 2, &policy, &BemSolveBudget::default())
            .expect("best-effort planning is allowed without the certification requirement");
        assert_eq!(allowed.choice.operator, BemOperator::FmmDipoleP1);
        assert!(!allowed.choice.meets_target);
        assert!(allowed.total_macs > 0);
    }

    /// A plan over the caller's work budget must be refused with the estimate
    /// attached, and the ACA model must bound the operator that is built.
    /// Sabotage leg: `ABRAS_SABOTAGE_BEM_PLAN_SKIP_BUDGET=1` turns this red.
    #[test]
    fn plan_refuses_a_solve_over_the_work_budget_before_the_solve() {
        let sphere = TriangleMesh::sphere(0.0875, 4); // 2048 elements
        let solver = FmmBemSolver::new(&sphere).expect("build 2048-element sphere solver");
        let policy = BemOperatorPolicy::default();
        let k = 2.0 * PI * 16_000.0 / 343.0;
        let plan = solver
            .plan_reciprocal_hrtfs(16_000.0, 343.0, 2, &policy, &BemSolveBudget::default())
            .expect("the default budget plans the certified ACA solve");
        assert_eq!(plan.choice.operator, BemOperator::AcaHMatrix);
        assert!(plan.choice.meets_target);
        assert!(plan.matvec_macs > 0);
        assert_eq!(
            plan.total_macs,
            2 * (policy.max_gmres_iters as u128 + 3) * plan.matvec_macs,
            "every application the GMRES loop performs per ear must be charged"
        );
        // The ACA term is the same sampled-rank projection selection used, and
        // on this tracked fixture the built operator must not exceed it.
        let est = AcaHMatrix::estimate_storage_sampled(
            &solver.elements,
            k,
            &policy.aca,
            &AcaSampleParams::default(),
        );
        assert!(!est.worst_case_ranks, "selection must use the sampled walk");
        assert!(est.sampled_blocks > 0, "the projection must measure ranks");
        assert_eq!(
            plan.matvec_macs,
            (est.compressed_entries + est.near_entries) as u128
        );
        let built = solver.build_aca_operator(k, &policy.aca);
        let near_entries: usize = built
            .near
            .iter()
            .map(|&(t, s)| built.nodes[t].indices.len() * built.nodes[s].indices.len())
            .sum();
        let actual_entries = built.stats().compressed_entries + near_entries;
        assert!(
            actual_entries as u128 <= plan.matvec_macs,
            "the sampled-rank projection must bound the built operator: {actual_entries} > {}",
            plan.matvec_macs
        );
        println!(
            "plan: n={} operator={} matvec_macs={} (built entries {actual_entries}) total_macs={} \
             for {} ears x {} iters",
            plan.unknowns,
            plan.choice.operator.label(),
            plan.matvec_macs,
            plan.total_macs,
            plan.ears,
            plan.max_gmres_iters
        );
        // One complex MAC below the plan: the same solve is refused with the
        // identical estimate attached.
        let tight = BemSolveBudget {
            max_total_macs: plan.total_macs - 1,
            ..BemSolveBudget::default()
        };
        let refused = solver
            .plan_reciprocal_hrtfs(16_000.0, 343.0, 2, &policy, &tight)
            .expect_err(
                "an over-budget plan must be refused before the solve \
                 (ABRAS_SABOTAGE_BEM_PLAN_SKIP_BUDGET must be unset)",
            );
        println!("refused plan: {refused}");
        assert!(refused.to_string().contains("MAC budget"));
        match refused {
            BemPlanRefusal::BudgetExceeded {
                plan: refused_plan,
                max_total_macs,
            } => {
                assert_eq!(refused_plan.total_macs, plan.total_macs);
                assert_eq!(max_total_macs, plan.total_macs - 1);
            }
            other => panic!("expected BudgetExceeded, got {other:?}"),
        }
    }

    /// The MAC budget must charge one residual application per GMRES restart,
    /// not one per ear. With `gmres_restart = 8` and 64 iterations the solver
    /// performs `64 + 8 + 2` applications per ear; the historical `64 + 3`
    /// admitted a solve doing more work than the budget approved.
    /// Sabotage leg: `ABRAS_SABOTAGE_BEM_PLAN_ONE_RESTART=1` restores the
    /// one-restart charge and turns this test red.
    #[test]
    fn plan_charges_one_residual_application_per_gmres_restart() {
        let sphere = TriangleMesh::sphere(0.0875, 2);
        let solver = FmmBemSolver::new(&sphere).expect("build solver");
        let iters = 64usize;
        let restart = 8usize;
        let policy = BemOperatorPolicy {
            max_gmres_iters: iters,
            gmres_restart: restart,
            ..BemOperatorPolicy::default()
        };
        let plan = solver
            .plan_reciprocal_hrtfs(2_500.0, 343.0, 2, &policy, &BemSolveBudget::default())
            .expect("the default budget plans the solve");
        let restarts = iters.div_ceil(restart) as u128;
        assert_eq!(
            plan.total_macs,
            2 * (iters as u128 + restarts + 2) * plan.matvec_macs,
            "GMRES performs one residual application per restart; the budget must charge it"
        );
        assert!(
            plan.total_macs > 2 * (iters as u128 + 3) * plan.matvec_macs,
            "the one-restart charge would under-count this policy"
        );
        // End-to-end premise: with `tol = 0` the solve cannot stop early, so 64
        // iterations under an 8-vector restart perform exactly 8 residual
        // applications — one per recorded restart.
        let mut report = GmresReport::default();
        let _ = solver.solve_reciprocal_hrtfs_impl(
            2_500.0,
            343.0,
            &[[0.0, 0.0, 2.0]],
            solver.left_ear_elem,
            true,
            &policy,
            None,
            false,
            0.0,
            iters,
            None,
            Some(&mut report),
        );
        assert_eq!(report.iterations, iters, "the solve must run to the cap");
        assert_eq!(
            report.restart_residuals.len(),
            restarts as usize,
            "one residual application per outer GMRES restart"
        );
        println!(
            "per-restart budget: n={} iters={iters} restart={restart} restarts={restarts} \
             total_macs={} measured_restart_residuals={}",
            plan.unknowns,
            plan.total_macs,
            report.restart_residuals.len()
        );
    }

    /// A coarse measured-head mesh must be refused before any solve, with the
    /// measured `k*h`, the mesh edge and the edge the band requires in the
    /// message. The same mesh assembled into a solver reports the identical
    /// refusal, so a head path cannot bypass the free-function check.
    /// Sabotage leg: `ABRAS_SABOTAGE_BEM_SKIP_MESH_KH=1` admits the mesh and
    /// turns the `expect_err` red.
    #[test]
    fn measured_head_gate_refuses_a_coarse_mesh_with_kh_and_the_required_edge() {
        // 512-face procedural head: 32.6 mm maximum edge, k*h 9.6 at 16 kHz.
        let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let refused = check_measured_head_mesh(&head, 16_000.0, 343.0, MEASURED_HEAD_MAX_KH)
            .expect_err(
                "a 32.6 mm measured head at 16 kHz is k*h ~9.6 and must be refused \
                 (ABRAS_SABOTAGE_BEM_SKIP_MESH_KH must be unset)",
            );
        match &refused {
            BemMeshRefusal::MeasuredHeadUnderResolved {
                f_hz,
                max_edge_m,
                k_h,
                max_k_h,
                required_max_edge_m,
            } => {
                assert_eq!(*f_hz, 16_000.0);
                assert_eq!(*max_k_h, MEASURED_HEAD_MAX_KH);
                assert!(
                    (*max_edge_m - 0.0326494).abs() < 2e-4,
                    "coarse mesh edge {max_edge_m}"
                );
                assert!(*k_h > 9.0 && *k_h < 10.0, "k*h = {k_h}");
                assert!(
                    (*required_max_edge_m * 1e3 - 10.2359).abs() < 1e-3,
                    "required edge {} mm",
                    required_max_edge_m * 1e3
                );
            }
        }
        let text = refused.to_string();
        println!("refused measured head: {text}");
        for needle in ["k*h = 9.", "max edge 32.6", "k*h 3.3-3.9", "+4.5 to +11 dB"] {
            assert!(
                text.contains(needle),
                "refusal must carry {needle:?}, got {text:?}"
            );
        }

        let solver = FmmBemSolver::new(&head).expect("512-element head solver");
        assert!(
            (solver.max_edge_m() - 0.0326494).abs() < 2e-4,
            "solver max edge {}",
            solver.max_edge_m()
        );
        assert_eq!(
            solver
                .check_measured_head_resolution(16_000.0, 343.0, MEASURED_HEAD_MAX_KH)
                .expect_err("the assembled solver must refuse the same mesh"),
            refused,
            "free-function and solver refusals must agree"
        );
    }

    /// The refined 6.6 mm procedural head (k*h 1.93 at 16 kHz) passes the same
    /// gate: a compliant measured mesh is admitted, not refused.
    #[test]
    fn measured_head_gate_admits_a_compliant_mesh() {
        let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 6); // 32,768 faces
        let edge = max_edge_length(&head);
        let k_h = 2.0 * PI * 16_000.0 / 343.0 * edge;
        println!(
            "compliant head: max edge {:.3} mm, k*h {k_h:.2} at 16 kHz",
            edge * 1e3
        );
        assert!(k_h < MEASURED_HEAD_MAX_KH, "fixture must be compliant");
        check_measured_head_mesh(&head, 16_000.0, 343.0, MEASURED_HEAD_MAX_KH)
            .expect("a k*h 1.93 measured head must be admitted");
    }

    /// The gate is inclusive at `k*h == 3` and uses the band's own required
    /// edge; this pins the arithmetic `h = 3 c / (2 pi f)` (10.236 mm at
    /// 16 kHz) that the refusal message presents to the caller.
    #[test]
    fn measured_head_gate_boundary_is_kh_three() {
        let c = 343.0;
        let f = 16_000.0;
        let h_lim = max_edge_for_kh(f, c, MEASURED_HEAD_MAX_KH);
        assert!(
            (h_lim * 1e3 - 10.2359).abs() < 1e-3,
            "required edge {} mm",
            h_lim * 1e3
        );
        check_measured_head_edge(h_lim, f, c, MEASURED_HEAD_MAX_KH)
            .expect("k*h == 3 is the inclusive bound");
        let refused = check_measured_head_edge(h_lim * 1.001, f, c, MEASURED_HEAD_MAX_KH)
            .expect_err("one part in a thousand over the bound must be refused");
        match refused {
            BemMeshRefusal::MeasuredHeadUnderResolved { k_h, .. } => {
                assert!(k_h > 3.0 && k_h < 3.01, "k*h = {k_h}");
            }
        }
    }

    /// Invalid gate inputs (NaN/infinite/zero/negative frequency, sound speed, band or
    /// edge) are unsatisfiable and must be refused, never admitted through a NaN
    /// comparison; `max_edge_for_kh` reports 0.0 for each so the refusal names an
    /// unsatisfiable required edge. Sabotage leg: `ABRAS_SABOTAGE_BEM_SKIP_MESH_KH=1`
    /// admits every input and turns every `expect_err` below red.
    #[test]
    fn measured_head_gate_refuses_invalid_inputs_instead_of_admitting_them() {
        let bad = [
            (f64::NAN, 16_000.0, 343.0, MEASURED_HEAD_MAX_KH),
            (f64::INFINITY, 16_000.0, 343.0, MEASURED_HEAD_MAX_KH),
            (0.005, f64::NAN, 343.0, MEASURED_HEAD_MAX_KH),
            (0.005, 0.0, 343.0, MEASURED_HEAD_MAX_KH),
            (0.005, 16_000.0, f64::INFINITY, MEASURED_HEAD_MAX_KH),
            (0.005, 16_000.0, -343.0, MEASURED_HEAD_MAX_KH),
            (0.005, 16_000.0, 343.0, f64::NAN),
            (0.005, 16_000.0, 343.0, 0.0),
        ];
        for (edge, f, c, max_k_h) in bad {
            check_measured_head_edge(edge, f, c, max_k_h).expect_err(&format!(
                "invalid gate input (edge {edge} m, {f} Hz, {c} m/s, max k*h {max_k_h}) \
                 must be refused, not admitted"
            ));
        }

        for (f, c, max_k_h) in [
            (f64::NAN, 343.0, MEASURED_HEAD_MAX_KH),
            (0.0, 343.0, MEASURED_HEAD_MAX_KH),
            (16_000.0, f64::NAN, MEASURED_HEAD_MAX_KH),
            (16_000.0, 0.0, MEASURED_HEAD_MAX_KH),
            (16_000.0, 343.0, f64::INFINITY),
            (16_000.0, 343.0, -1.0),
        ] {
            assert_eq!(
                max_edge_for_kh(f, c, max_k_h),
                0.0,
                "max_edge_for_kh({f}, {c}, {max_k_h}) must be 0.0 (unsatisfiable)"
            );
        }
    }

    /// Row-3 pin for the scan lane's 2 kHz probe on the capture-scale mesh
    /// (32,768 elements): the rank-cap projection refuses this mesh at
    /// 16.56 GiB against the 16 GiB budget, so the old policy fell back to the
    /// uncertified 8.34 dB p=1 FMM. The sampled-rank projection is 6.77 GiB
    /// (5.31 GiB built), which with the measured-envelope headroom still fits
    /// the budget: the certified ACA operator is admitted, and the plan that
    /// requires certification now succeeds instead of refusing.
    ///
    /// Sabotage leg: `ABRAS_SABOTAGE_BEM_ACA_SAMPLE_WORST_CASE=1` collapses the
    /// sampled walk to the rank cap and turns the admission assertions red.
    ///
    /// If a policy or estimator change refuses this case again, this test fails
    /// on purpose: re-measure and update the scan probe expectation.
    #[test]
    fn capture_scale_plan_certifies_aca_under_the_sampled_projection() {
        let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 6); // 32,768 faces
        let solver = FmmBemSolver::new(&head).expect("capture-scale head solver");
        let policy = BemOperatorPolicy::default();
        let k = 2.0 * PI * 2000.0 / 344.85;
        let t0 = std::time::Instant::now();
        let sampled = AcaHMatrix::estimate_storage_sampled(
            &solver.elements,
            k,
            &policy.aca,
            &AcaSampleParams::default(),
        );
        let sampled_s = t0.elapsed().as_secs_f64();
        let worst = AcaHMatrix::estimate_storage(&solver.elements, &policy.aca);
        println!(
            "capture-scale projection: n={} blocks={} worst={:.2} GiB sampled={:.2} GiB \
             ({:.3}x worst, {sampled_s:.2} s, {} of {} descriptor blocks rank-sampled, \
             {} block visits at rank cap, max sampled rank {})",
            solver.elements.len(),
            sampled.blocks,
            worst.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            sampled.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            sampled.bytes as f64 / worst.bytes.max(1) as f64,
            sampled.sampled_blocks,
            sampled.blocks,
            sampled.blocks_at_rank_cap,
            sampled.max_sampled_rank
        );
        assert!(
            worst.bytes > policy.max_aca_bytes,
            "the rank-cap projection must be the one the old bound refused: {} <= {}",
            worst.bytes,
            policy.max_aca_bytes
        );
        assert!(
            !sampled.worst_case_ranks && sampled.sampled_blocks > 0,
            "selection must use the sampled walk (ABRAS_SABOTAGE_BEM_ACA_SAMPLE_WORST_CASE \
             must be unset)"
        );
        assert!(
            sampled.bytes as f64 * ACA_SAMPLED_BUDGET_HEADROOM <= policy.max_aca_bytes as f64,
            "the sampled projection x {ACA_SAMPLED_BUDGET_HEADROOM} headroom must admit the \
             capture-scale mesh: {} B x {} > {}",
            sampled.bytes,
            ACA_SAMPLED_BUDGET_HEADROOM,
            policy.max_aca_bytes
        );
        let plan = solver
            .plan_reciprocal_hrtfs(2000.0, 344.85, 2, &policy, &BemSolveBudget::default())
            .expect("the permissive budget returns the plan");
        assert_eq!(plan.choice.operator, BemOperator::AcaHMatrix);
        assert!(plan.choice.meets_target);
        assert!(plan.unknowns > 32_000, "capture-scale mesh: {plan:?}");
        assert_eq!(
            plan.matvec_macs,
            (sampled.compressed_entries + sampled.near_entries) as u128,
            "the plan must charge the projection selection admitted"
        );
        println!(
            "capture-scale plan: n={} operator={} meets_target={} ({:.2} dB) matvec_macs={} \
             total_macs={}",
            plan.unknowns,
            plan.choice.operator.label(),
            plan.choice.meets_target,
            plan.choice.predicted_operator_error_db,
            plan.matvec_macs,
            plan.total_macs
        );
        let certified = solver
            .plan_reciprocal_hrtfs(
                2000.0,
                344.85,
                2,
                &policy,
                &BemSolveBudget {
                    require_certified_operator: true,
                    ..BemSolveBudget::default()
                },
            )
            .expect("the sampled projection certifies this operator; a refusal is a regression");
        assert_eq!(certified.choice.operator, BemOperator::AcaHMatrix);
    }

    #[test]
    fn aca_budget_guard_refuses_before_allocation_and_records_the_projection() {
        let k = 2.0 * PI * 16000.0 / 343.0;
        let params = AcaParams::default();

        // Control: the default budget selects ACA on the 2048-element sphere.
        let sphere = TriangleMesh::sphere(0.0875, 4);
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let est = AcaHMatrix::estimate_storage_sampled(
            &solver.elements,
            k,
            &params,
            &AcaSampleParams::default(),
        );
        let worst = AcaHMatrix::estimate_storage(&solver.elements, &params);
        assert!(est.bytes < worst.bytes, "the sampled walk must be tighter");
        let ok = solver.select_operator(k, &BemOperatorPolicy::default());
        println!(
            "ACA within budget: {} ({})",
            ok.operator.label(),
            ok.justification
        );
        assert_eq!(ok.operator, BemOperator::AcaHMatrix);
        assert!(ok.meets_target);
        assert!(ok.justification.contains("projected storage"));

        // Sabotage the budget just below the projection: the same mesh must be
        // refused before allocation and fall back to a certified operator.
        let policy = BemOperatorPolicy {
            max_aca_bytes: est.bytes - 1,
            ..BemOperatorPolicy::default()
        };
        let refused = solver.select_operator(k, &policy);
        println!(
            "ACA over budget: operator={} meets_target={} ({})",
            refused.operator.label(),
            refused.meets_target,
            refused.justification
        );
        assert_ne!(refused.operator, BemOperator::AcaHMatrix);
        assert_eq!(refused.operator, BemOperator::DenseExact);
        assert!(refused.meets_target, "the dense fallback is certified here");
        assert!(
            refused
                .justification
                .contains("ACA refused before allocation")
        );
        assert!(
            refused
                .justification
                .contains(&format!("{} bytes", est.bytes))
        );
        assert!(refused.justification.contains("budget"));

        // On a mesh above the dense cap with no measured-safe FMM, the refusal is
        // recorded as meets_target=false and no ACA allocation is attempted.
        let big = TriangleMesh::sphere(0.0875, 5);
        let big_solver = FmmBemSolver::new(&big).expect("build 8192-element sphere solver");
        let big_est = AcaHMatrix::estimate_storage_sampled(
            &big_solver.elements,
            k,
            &params,
            &AcaSampleParams::default(),
        );
        let tight = BemOperatorPolicy {
            max_aca_bytes: 1,
            // Keep this leg on the uncertified p=1 fallback: the multipole is
            // certified at this k*a_leaf by its own measured sweep.
            fmm_operator: BemFmmOperator::DipoleP1,
            ..BemOperatorPolicy::default()
        };
        assert!(big_est.bytes > tight.max_aca_bytes);
        let no_cert = big_solver.select_operator(k, &tight);
        println!(
            "8192 over budget: estimate={} bytes ({:.3} GiB) blocks={} -> operator={} \
             meets_target={} ({})",
            big_est.bytes,
            big_est.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            big_est.blocks,
            no_cert.operator.label(),
            no_cert.meets_target,
            no_cert.justification
        );
        assert_eq!(no_cert.operator, BemOperator::FmmDipoleP1);
        assert!(!no_cert.meets_target);
        assert!(
            no_cert
                .justification
                .contains("ACA refused before allocation")
        );
        assert!(no_cert.justification.contains("no certified operator"));

        // Positive control: the same 8192 mesh with the default budget selects ACA,
        // so the refusal above is the budget and nothing else.
        let ok_big = big_solver.select_operator(k, &BemOperatorPolicy::default());
        assert_eq!(ok_big.operator, BemOperator::AcaHMatrix);
        assert!(ok_big.meets_target);
    }

    #[test]
    fn sphere_16k_hrtf_meets_target_under_policy_and_forced_fmm_fails_it() {
        let sphere = TriangleMesh::sphere(0.0875, 4);
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let c = 343.0;
        let f = 16000.0;
        let dirs: Vec<[f64; 3]> = (0..8)
            .map(|i| sph_to_cart(i as f64 * 45.0, 0.0, 1.47))
            .collect();
        // No `clear_operator_choice_log()` here: this test reads the choice returned by
        // the solve, not the process-wide log, and clearing it races the tests that do.
        let (_, rms_policy, max_policy, policy_choice) =
            sphere_hrtf_shape_error(&solver, f, c, &dirs, None);
        let (_, rms_fmm, max_fmm, fmm_choice) =
            sphere_hrtf_shape_error(&solver, f, c, &dirs, Some(BemOperator::FmmDipoleP1));
        println!(
            "16 kHz sphere HRTF shape vs Mie: policy {} rms={rms_policy:.2} dB max={max_policy:.2} dB \
             (meets_target={}); forced p=1 FMM rms={rms_fmm:.2} dB max={max_fmm:.2} dB \
             (meets_target={})",
            policy_choice.operator.label(),
            policy_choice.meets_target,
            fmm_choice.meets_target
        );
        assert_eq!(policy_choice.operator, BemOperator::AcaHMatrix);
        assert!(policy_choice.meets_target);
        assert!(
            rms_policy <= 1.5,
            "policy-selected {} HRTF RMS {rms_policy:.2} dB exceeds the 1.5 dB target \
             (max {max_policy:.2} dB)",
            policy_choice.operator.label()
        );
        assert!(!fmm_choice.meets_target);
        assert!(
            rms_fmm > 1.5,
            "forced p=1 FMM at 16 kHz unexpectedly met the target: rms={rms_fmm:.2} dB"
        );
    }

    /// Tracked-fixture gate for the multipole policy wiring. The fixture is the
    /// sha256-pinned `tests/fixtures/bem/icosphere_r0875_s4.ply`, the exact
    /// `TriangleMesh::sphere(0.0875, 4)` geometry (2048 faces); a missing or
    /// modified fixture is a hard failure, never a skip. The 2048-element size
    /// is deliberate: a 512-element sphere's octree chains single children, so
    /// the p=1 MAC finds no far clusters and the parity operator degenerates to
    /// the exact dense sum, which cannot discriminate a dispatch sabotage.
    ///
    /// Discriminators: at `ka = 3.0` the policy (dense cap 64, one-byte ACA
    /// budget, `fmm_operator = Multipole`) must record `fmm-multipole`; the
    /// shared dispatch must match the
    /// exact dense operator within the documented degree-3 bound while the p=1
    /// parity operator is measurably worse; the plan must charge the multipole
    /// dual-tree walk.
    ///
    /// Sabotage leg: `ABRAS_SABOTAGE_BEM_FMM_MULTIPOLE_AS_P1=1` routes the
    /// multipole dispatch to p=1 and turns the accuracy gate red.
    #[test]
    fn fmm_multipole_operator_is_wired_and_fixture_gated() {
        use sha2::{Digest, Sha256};

        const FIXTURE_SHA256: &str =
            "b14b2394f65205f1d10f8a92bdd25456c0768dc31d0b8218a7fff3432be4a1d4";
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/bem/icosphere_r0875_s4.ply");
        let bytes = std::fs::read(&path).unwrap_or_else(|e| {
            panic!(
                "missing tracked BEM operator fixture {}: {e}; this test never skips its fixture",
                path.display()
            )
        });
        let digest = Sha256::digest(&bytes);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            FIXTURE_SHA256,
            "fixture {} does not match its pinned sha256",
            path.display()
        );
        let ply = crate::mesh_io::read_ply_file(&path).expect("parse the tracked PLY fixture");
        let mesh = ply
            .to_triangle_mesh()
            .expect("the tracked fixture is a closed triangle mesh");
        assert_eq!(
            (mesh.vertices.len(), mesh.faces.len()),
            (1026, 2048),
            "fixture geometry changed"
        );
        let solver = FmmBemSolver::new(&mesh).expect("build the BEM solver on the fixture");
        assert_eq!(solver.fmm_degree, 3, "default multipole degree");

        // ka = 3.0, the top of the measured degree-3 operator band.
        let k = 3.0 / solver.eff_radius_m;
        let policy = BemOperatorPolicy {
            max_dense_elements: 64,
            max_aca_bytes: 1,
            fmm_operator: BemFmmOperator::Multipole,
            ..BemOperatorPolicy::default()
        };
        let choice = solver.select_operator(k, &policy);
        println!(
            "fixture multipole selection: operator={} ka_leaf={:.3} predicted={:.2} dB \
             meets_target={} ({})",
            choice.operator.label(),
            choice.ka_leaf,
            choice.predicted_operator_error_db,
            choice.meets_target,
            choice.justification
        );
        assert_eq!(
            choice.operator,
            BemOperator::FmmMultipole,
            "the default policy must select the multipole when ACA is unaffordable: {}",
            choice.justification
        );
        assert!(
            choice.meets_target,
            "the measured multipole bound must meet the 1.5 dB target"
        );
        assert!(choice.justification.contains("multipole"));

        let f = k * 343.0 / (2.0 * PI);
        let plan = solver
            .plan_reciprocal_hrtfs(f, 343.0, 2, &policy, &BemSolveBudget::default())
            .expect("the certified multipole plan must be admitted");
        println!(
            "fixture multipole plan: matvec_macs={} total_macs={} operator={}",
            plan.matvec_macs,
            plan.total_macs,
            plan.choice.operator.label()
        );
        assert_eq!(plan.choice.operator, BemOperator::FmmMultipole);
        assert!(plan.matvec_macs > 0, "the multipole walk must be charged");
        assert!(plan.total_macs >= plan.matvec_macs);
        println!(
            "fixture FMM matvec estimate: multipole={} p1={}",
            solver.fmm_multipole_matvec_work_estimate(),
            solver.fmm_matvec_work_estimate()
        );

        // Dispatch accuracy against the exact dense operator. The multipole is
        // the only path here: below 193 elements p=1 falls back to dense, so the
        // fixture must stay above that floor for the comparison to discriminate.
        let x = probe_vector(solver.elements.len());
        let dense = solver.matvec_exact(k, &x, false);
        let dense_adj = solver.matvec_exact(k, &x, true);
        let multipole = solver.matvec_selected(BemOperator::FmmMultipole, k, &x, false);
        let multipole_adj = solver.matvec_selected(BemOperator::FmmMultipole, k, &x, true);
        let p1 = solver.matvec_fmm_dipole_p1(k, &x, false);
        let err_mp = rel_l2(&multipole, &dense);
        let err_mp_adj = rel_l2(&multipole_adj, &dense_adj);
        let err_p1 = rel_l2(&p1, &dense);
        println!(
            "fixture multipole matvec: multipole rel_l2={err_mp:.3e} (adjoint {err_mp_adj:.3e}); \
             p=1 rel_l2={err_p1:.3e}"
        );
        assert!(
            err_mp < 2.0e-3,
            "multipole forward rel_l2={err_mp:.3e} exceeds the documented degree-3 bound 2e-3 \
             (ABRAS_SABOTAGE_BEM_FMM_MULTIPOLE_AS_P1 must be unset)"
        );
        assert!(
            err_mp_adj < 2.0e-3,
            "multipole adjoint rel_l2={err_mp_adj:.3e} exceeds the documented degree-3 bound 2e-3"
        );
        assert!(
            err_p1 > 5.0 * err_mp,
            "the p=1 parity operator must be measurably worse than the multipole \
             (p=1 {err_p1:.3e} vs multipole {err_mp:.3e})"
        );
    }

    /// Measurement: HRTF-shape RMS error of the degree-3 multipole operator
    /// against the exact dense operator on the exact 2048-element sphere
    /// (radius 0.0875 m), over the 500 Hz-16 kHz sweep. The HRTF statistic is
    /// the mean-removed RMS over 8 source directions x 2 ears; because both
    /// solves share the mesh and RHS, the dense discretisation floor cancels
    /// and what remains is the operator's own error. Each row also prints the
    /// raw matvec relative L2 (independent of GMRES) and both solves' final
    /// unpreconditioned residuals, so a non-converged row can never be mistaken
    /// for measured operator error.
    ///
    /// Rows through 4 kHz converge and pin [`FMM_MULTIPOLE_MAX_KA_LEAF`] and
    /// [`FMM_MULTIPOLE_MEASURED_HRTF_ERROR_DB`]; the 8 kHz row converges but
    /// is out of band (4.14 dB), and the 16 kHz row is out of band with its
    /// multipole GMRES leg hitting the iteration cap (the residual print says
    /// so). Both are reported for the record and excluded from the constant.
    ///
    /// Ignored: a measurement, not a gate. Run with
    /// `cargo test --release -p abras-core --lib fmm_multipole_hrtf_shape_measurement -- --ignored --nocapture`.
    #[test]
    #[ignore = "measurement; 2048-element sphere multipole-vs-dense HRTF sweep"]
    fn fmm_multipole_hrtf_shape_measurement() {
        let sphere = TriangleMesh::sphere(0.0875, 4);
        let solver = FmmBemSolver::new(&sphere).expect("2048-element sphere solver");
        let dirs: Vec<[f64; 3]> = (0..8)
            .map(|i| sph_to_cart(i as f64 * 45.0, 0.0, 1.47))
            .collect();
        let policy = BemOperatorPolicy::default();
        let ears = [solver.left_ear_elem, solver.right_ear_elem];
        let n = solver.elements.len();
        let x = probe_vector(n);
        for f in [500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0] {
            let k = 2.0 * PI * f / 343.0;
            let ka_leaf = k * solver.octree.max_leaf_radius();
            let mv_err = rel_l2(
                &solver.matvec_selected(BemOperator::FmmMultipole, k, &x, false),
                &solver.matvec_exact(k, &x, false),
            );
            let mut deltas = Vec::with_capacity(2 * dirs.len());
            let mut d_res = f64::NAN;
            let mut m_res = f64::NAN;
            for &ear in &ears {
                let mut d_rep = GmresReport::default();
                let dense = solver
                    .solve_reciprocal_hrtfs_with_operator_limits(
                        f,
                        343.0,
                        &dirs,
                        ear,
                        BemOperator::DenseExact,
                        true,
                        &policy,
                        1e-8,
                        300,
                        None,
                        false,
                        Some(&mut d_rep),
                    )
                    .0;
                let mut m_rep = GmresReport::default();
                let multipole = solver
                    .solve_reciprocal_hrtfs_with_operator_limits(
                        f,
                        343.0,
                        &dirs,
                        ear,
                        BemOperator::FmmMultipole,
                        true,
                        &policy,
                        1e-8,
                        300,
                        None,
                        false,
                        Some(&mut m_rep),
                    )
                    .0;
                d_res = d_rep
                    .final_unpreconditioned_residual
                    .unwrap_or(f64::NAN)
                    .max(d_res);
                m_res = m_rep
                    .final_unpreconditioned_residual
                    .unwrap_or(f64::NAN)
                    .max(m_res);
                for (d, m) in dense.iter().zip(&multipole) {
                    deltas.push(
                        20.0 * d.norm().max(1e-300).log10() - 20.0 * m.norm().max(1e-300).log10(),
                    );
                }
            }
            let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
            let rms = (deltas.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>()
                / deltas.len() as f64)
                .sqrt();
            let max = deltas
                .iter()
                .map(|d| (d - mean).abs())
                .fold(0.0_f64, f64::max);
            let certified = rms <= DEFAULT_BEM_HRTF_TARGET_DB
                && d_res <= BEM_GMRES_LOUD_RESIDUAL
                && m_res <= BEM_GMRES_LOUD_RESIDUAL;
            println!(
                "multipole HRTF vs dense f={f:.0} Hz: ka_leaf={ka_leaf:.4} n={n} \
                 matvec_rel_l2={mv_err:.3e} rms={rms:.4} dB max={max:.4} dB \
                 dense_res={d_res:.3e} multipole_res={m_res:.3e} certified={certified}"
            );
        }
    }

    #[test]
    fn aca_pivot_sabotage_fails_the_matvec_accuracy_test() {
        let sphere = TriangleMesh::sphere(0.0875, 4);
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let n = solver.elements.len();
        let k = 2.0 * PI * 16000.0 / 343.0;
        let x = probe_vector(n);
        let dense = solver.matvec_exact(k, &x, false);
        let params = AcaParams::default();
        let good = AcaHMatrix::build(&solver.elements, &solver.solid_angle_diag, k, &params);
        let bad = AcaHMatrix::build_with_sabotage(
            &solver.elements,
            &solver.solid_angle_diag,
            k,
            &params,
            true,
        );
        let err_good = rel_l2(&good.apply(&x, false), &dense);
        let err_bad = rel_l2(&bad.apply(&x, false), &dense);
        println!(
            "ACA pivot sabotage: partial-pivot rel={err_good:.3e} ({:.1} dB); \
             first-row/column rel={err_bad:.3e} ({:.1} dB); \
             good blocks={} bad blocks={}",
            20.0 * err_good.max(1e-300).log10(),
            20.0 * err_bad.max(1e-300).log10(),
            good.stats().blocks,
            bad.stats().blocks
        );
        assert!(
            err_good < 1.0e-3,
            "unsabotaged ACA matvec rel={err_good:.3e} exceeds 1e-3"
        );
        assert!(
            err_bad > 1.0e-3 && err_bad > 10.0 * err_good,
            "ACA pivot sabotage did not degrade accuracy: good={err_good:.3e}, bad={err_bad:.3e}"
        );
    }

    #[test]
    fn operator_choice_is_recorded_with_measured_justification() {
        clear_operator_choice_log();
        let sphere = TriangleMesh::sphere(0.0875, 2); // 128 elements -> dense policy
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let f = 1234.5;
        let c = 343.0;
        let k = 2.0 * PI * f / c;
        let _ = solver.solve_reciprocal_hrtfs(
            f,
            c,
            &[sph_to_cart(0.0, 0.0, 1.47)],
            solver.left_ear_elem,
            true,
        );
        let log = operator_choice_log();
        let hit = log
            .iter()
            .find(|choice| (choice.wavenumber - k).abs() < 1e-12)
            .expect("solve did not record an operator choice");
        println!(
            "recorded operator choice: {:?} meets_target={} justification={}",
            hit.operator, hit.meets_target, hit.justification
        );
        assert_eq!(hit.operator, BemOperator::DenseExact);
        assert!(hit.meets_target);
        assert!(hit.justification.contains("exact dense"));
    }

    /// Direct operator-attributable HRTF error: the same reciprocal solve with
    /// the exact dense operator and with the ACA operator, differenced in dB.
    /// `cargo test --release -p abras-core --lib bem::tests::aca_hrtf_delta -- --ignored --nocapture`
    #[test]
    #[ignore = "measurement; run in release with --ignored --nocapture"]
    fn aca_hrtf_delta_vs_dense_16k() {
        let sphere = TriangleMesh::sphere(0.0875, 4);
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let c = 343.0;
        let f = 16000.0;
        clear_operator_choice_log();
        let dirs: Vec<[f64; 3]> = (0..8)
            .map(|i| sph_to_cart(i as f64 * 45.0, 0.0, 1.47))
            .collect();
        let mut deltas = Vec::new();
        for &ear in &[solver.left_ear_elem, solver.right_ear_elem] {
            let dense = solver.solve_reciprocal_hrtfs_with_operator(
                f,
                c,
                &dirs,
                ear,
                BemOperator::DenseExact,
                false,
            );
            let aca = solver.solve_reciprocal_hrtfs_with_operator(
                f,
                c,
                &dirs,
                ear,
                BemOperator::AcaHMatrix,
                false,
            );
            for (a, d) in aca.iter().zip(&dense) {
                deltas.push(20.0 * (a.norm().max(1e-300) / d.norm().max(1e-300)).log10());
            }
        }
        let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
        let rms = (deltas.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>()
            / deltas.len() as f64)
            .sqrt();
        let max = deltas
            .iter()
            .map(|d| (d - mean).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "ACA vs dense HRTF at 16 kHz ({} ear-direction pairs): mean={mean:.5} dB \
             rms={rms:.5} dB max={max:.5} dB",
            deltas.len()
        );
        for choice in operator_choice_log() {
            println!(
                "choice: operator={} ka_leaf={:.3} predicted_error={:.4} dB meets_target={}",
                choice.operator.label(),
                choice.ka_leaf,
                choice.predicted_operator_error_db,
                choice.meets_target
            );
        }
    }

    /// Per-solve wall clock for one reciprocal 16 kHz solve (one ear, 8 source
    /// directions) with each operator, including the one-time operator build.
    /// `cargo test --release -p abras-core --lib bem::tests::operator_solve_cost -- --ignored --nocapture`
    #[test]
    #[ignore = "measurement; per-solve cost; run in release with --ignored --nocapture"]
    fn operator_solve_cost_16k() {
        let sphere = TriangleMesh::sphere(0.0875, 4);
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let dirs: Vec<[f64; 3]> = (0..8)
            .map(|i| sph_to_cart(i as f64 * 45.0, 0.0, 1.47))
            .collect();
        for (name, operator) in [
            ("dense", BemOperator::DenseExact),
            ("aca", BemOperator::AcaHMatrix),
            ("fmm", BemOperator::FmmDipoleP1),
        ] {
            let t = std::time::Instant::now();
            let h = solver.solve_reciprocal_hrtfs_with_operator(
                16000.0,
                343.0,
                &dirs,
                solver.left_ear_elem,
                operator,
                false,
            );
            let ms = t.elapsed().as_secs_f64() * 1e3;
            println!(
                "16 kHz reciprocal solve n={} ({name}, 8 directions): {ms:.1} ms, |H[0]|={:.6}",
                solver.elements.len(),
                h[0].norm()
            );
        }
    }

    /// End-to-end dense-vs-ACA comparison on the same mesh and RHS (one ear, one
    /// source direction at 16 kHz) for n=2048 and n=8192, recorded for the
    /// operator-selection rationale: wall time, process peak RSS, GMRES
    /// residual, and the HRTF error of ACA against the dense reference.
    ///
    /// `cargo test --release -p abras-core --lib bem::tests::dense_vs_aca_end_to_end -- --ignored --nocapture --test-threads=1`
    ///
    /// The dense CPU path recomputes each coefficient per matvec and stores no
    /// matrix; the documented `16 n^2` footprint is the explicit operator the
    /// CUDA path materialises, measured here as the host allocation of
    /// [`FmmBemSolver::dense_matrix`] and reported separately.
    #[test]
    #[ignore = "measurement; run in release with --ignored --nocapture --test-threads=1"]
    fn dense_vs_aca_end_to_end() {
        #[cfg(target_os = "linux")]
        fn rss_pair() -> (i64, i64) {
            (
                proc_status_kib("VmRSS:").unwrap_or(0) as i64,
                proc_status_kib("VmHWM:").unwrap_or(0) as i64,
            )
        }
        #[cfg(not(target_os = "linux"))]
        fn rss_pair() -> (i64, i64) {
            (0, 0)
        }
        let c = 343.0;
        let f_hz = 16_000.0;
        let tol = 1e-12;
        let max_iters = 500;
        for (name, mesh) in [
            ("sphere2048", TriangleMesh::sphere(0.0875, 4)),
            ("sphere8192", TriangleMesh::sphere(0.0875, 5)),
        ] {
            let solver = FmmBemSolver::new(&mesh).expect("BEM solver");
            let n = solver.elements.len();
            let k = 2.0 * PI * f_hz / c;
            let sources = [sph_to_cart(30.0, 0.0, 2.0)];
            let policy = BemOperatorPolicy::default();

            // Explicit dense operator footprint: the CUDA path builds both n x n
            // matrices on the host (16 n^2 B) before upload. The CPU GMRES path
            // recomputes coefficients instead, so this is a separate probe.
            #[cfg(feature = "cuda")]
            {
                let (rss0, hwm0) = rss_pair();
                let t = std::time::Instant::now();
                let (mr, mi) = solver.dense_matrix(k, false);
                let build_s = t.elapsed().as_secs_f64();
                let (rss1, hwm1) = rss_pair();
                println!(
                    "dense-matrix name={name} n={n} bytes={} (16n^2={}) build_s={build_s:.3} \
                     rss_delta_kib={} hwm_delta_kib={}",
                    8 * (mr.len() + mi.len()),
                    16 * n * n,
                    rss1 - rss0,
                    hwm1 - hwm0
                );
                drop(mr);
                drop(mi);
            }

            let mut hrtfs: Vec<Vec<Complex>> = Vec::new();
            for (mode, operator) in [
                ("dense", BemOperator::DenseExact),
                ("aca", BemOperator::AcaHMatrix),
            ] {
                let (rss0, hwm0) = rss_pair();
                let t = std::time::Instant::now();
                let mut rep = GmresReport::default();
                let (h, choice) = solver.solve_reciprocal_hrtfs_with_operator_limits(
                    f_hz,
                    c,
                    &sources,
                    solver.left_ear_elem,
                    operator,
                    true,
                    &policy,
                    tol,
                    max_iters,
                    None,
                    false,
                    Some(&mut rep),
                );
                let wall_s = t.elapsed().as_secs_f64();
                let (rss1, hwm1) = rss_pair();
                assert_eq!(choice.operator, operator, "forced operator was substituted");
                println!(
                    "solve name={name} n={n} operator={mode} f_hz={f_hz} wall_s={wall_s:.3} \
                     rss_delta_kib={} hwm_delta_kib={} iters={} final_resid={:.3e} h0={:.9}",
                    rss1 - rss0,
                    hwm1 - hwm0,
                    rep.iterations,
                    rep.final_unpreconditioned_residual.unwrap_or(f64::NAN),
                    h[0].norm()
                );
                hrtfs.push(h);
            }
            let rel = hrtfs[1][0].sub(hrtfs[0][0]).norm() / hrtfs[0][0].norm().max(1e-300);
            println!(
                "accuracy name={name} n={n} rel_aca_vs_dense={rel:.3e} db={:.3}",
                20.0 * rel.log10()
            );
        }
    }

    /// Scaling measurement for the directive's 15k-25k element regime, on the
    /// largest exactly-generated sphere used here (8192 elements). Compares leaf
    /// capacities and rank caps against one dense matvec.
    /// `cargo test --release -p abras-core --lib bem::tests::aca_scaling -- --ignored --nocapture`
    #[test]
    #[ignore = "measurement; 8192-element scaling; run in release with --ignored --nocapture"]
    fn aca_scaling_8192() {
        let sphere = TriangleMesh::sphere(0.0875, 5); // 8192 elements
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let n = solver.elements.len();
        let k = 2.0 * PI * 16000.0 / 343.0;
        let x = probe_vector(n);
        let td = std::time::Instant::now();
        let dense = solver.matvec_exact(k, &x, false);
        let dense_ms = td.elapsed().as_secs_f64() * 1e3;
        println!("scaling n={n} f=16000: dense matvec {dense_ms:.1} ms");
        for (leaf_cap, max_rank) in [(64, 64), (128, 64), (128, 128), (256, 128)] {
            let params = AcaParams {
                tolerance: 1e-4,
                max_rank,
                leaf_cap,
                eta: 1.0,
            };
            let tb = std::time::Instant::now();
            let aca = solver.build_aca_operator(k, &params);
            let build_ms = tb.elapsed().as_secs_f64() * 1e3;
            let y = aca.apply(&x, false);
            let err = rel_l2(&y, &dense);
            let ta = std::time::Instant::now();
            std::hint::black_box(aca.apply(&x, false));
            let apply_ms = ta.elapsed().as_secs_f64() * 1e3;
            let st = aca.stats();
            let near_entries: usize = aca
                .near
                .iter()
                .map(|&(t, s)| aca.nodes[t].indices.len() * aca.nodes[s].indices.len())
                .sum();
            let total_entries = st.compressed_entries + near_entries;
            println!(
                "scaling leaf={leaf_cap} max_rank={max_rank}: rel={err:.3e} blocks={} near={} \
                 leaves={} max_rank={} mean_rank={:.2} U/V={} near={} total={} ({:.3}x) \
                 build={build_ms:.0} ms apply={apply_ms:.1} ms",
                st.blocks,
                st.near_leaf_pairs,
                st.leaves,
                st.max_rank,
                st.mean_rank,
                st.compressed_entries,
                near_entries,
                total_entries,
                total_entries as f64 / st.dense_entries.max(1) as f64,
            );
        }
    }

    /// Measured band/cost report. Not part of the default suite (it runs dense
    /// reference solves at six bands and takes minutes in release):
    /// `cargo test --release -p abras-core --lib bem::tests::aca_operator_band_report -- --ignored --nocapture`
    #[test]
    #[ignore = "measured band/cost report; run in release with --ignored --nocapture"]
    fn aca_operator_band_report() {
        let sphere = TriangleMesh::sphere(0.0875, 4);
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let n = solver.elements.len();
        let c = 343.0;
        let dirs: Vec<[f64; 3]> = (0..8)
            .map(|i| sph_to_cart(i as f64 * 45.0, 0.0, 1.47))
            .collect();
        let x = probe_vector(n);
        println!(
            "f_hz,ka,operator,blocks,max_rank,mean_rank,build_ms,matvec_ms,\
             matvec_rel_db,rms_vs_mie_db,max_vs_mie_db,dense_matvec_ms,fmm_matvec_ms"
        );
        for f in [500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0] {
            let k = 2.0 * PI * f / c;
            let dense = solver.matvec_exact(k, &x, false);
            let mut td = Vec::new();
            for _ in 0..3 {
                let t = std::time::Instant::now();
                std::hint::black_box(solver.matvec_exact(k, &x, false));
                td.push(t.elapsed().as_secs_f64() * 1e3);
            }
            td.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let dense_ms = td[1];

            let tb = std::time::Instant::now();
            let aca = solver.build_aca_operator(k, &AcaParams::default());
            let build_ms = tb.elapsed().as_secs_f64() * 1e3;
            let st = aca.stats();
            let ya = aca.apply(&x, false);
            let err = rel_l2(&ya, &dense);
            let mut ta = Vec::new();
            for _ in 0..3 {
                let t = std::time::Instant::now();
                std::hint::black_box(aca.apply(&x, false));
                ta.push(t.elapsed().as_secs_f64() * 1e3);
            }
            ta.sort_by(|a, b| a.partial_cmp(b).unwrap());

            let fmm = solver.matvec_fmm_dipole_p1(k, &x, false);
            let err_fmm = rel_l2(&fmm, &dense);
            let mut tf = Vec::new();
            for _ in 0..3 {
                let t = std::time::Instant::now();
                std::hint::black_box(solver.matvec_fmm_dipole_p1(k, &x, false));
                tf.push(t.elapsed().as_secs_f64() * 1e3);
            }
            tf.sort_by(|a, b| a.partial_cmp(b).unwrap());

            let (_, rms_policy, max_policy, choice) =
                sphere_hrtf_shape_error(&solver, f, c, &dirs, None);
            println!(
                "{f:.0},{ka:.3},{op},{blocks},{max_rank},{mean_rank:.2},{build_ms:.1},\
                 {apply_ms:.1},{rel_db:.1},{rms:.2},{max_db:.2},{dense_ms:.1},{fmm_ms:.1}",
                ka = k * 0.0875,
                op = choice.operator.label(),
                blocks = st.blocks,
                max_rank = st.max_rank,
                mean_rank = st.mean_rank,
                build_ms = build_ms,
                apply_ms = ta[1],
                rel_db = 20.0 * err.max(1e-300).log10(),
                rms = rms_policy,
                max_db = max_policy,
                dense_ms = dense_ms,
                fmm_ms = tf[1]
            );
            println!(
                "#   f={f:.0}: old p=1 FMM matvec rel error {:.2} dB",
                20.0 * err_fmm.max(1e-300).log10()
            );
        }
    }

    /// A GMRES solve cut off by the iteration cap must still report the true
    /// residual of the vector it returns; the loud gate and the report are what
    /// stand between a capped solve and a silently wrong HRTF.
    ///
    /// Sabotage: removing the post-loop residual block leaves
    /// `final_true_residual` as `None` and reddens the first assertion.
    #[test]
    fn gmres_records_final_true_residual_when_the_cap_is_hit() {
        let solver = FmmBemSolver::new(&TriangleMesh::sphere(0.0875, 4)).expect("sphere solver");
        let dir = [sph_to_cart(0.0, 0.0, 1.47)];
        assert_eq!(
            BemOperatorPolicy::default().max_gmres_iters,
            DEFAULT_BEM_MAX_GMRES_ITERS,
            "policy default must carry the named GMRES cap, not a literal"
        );
        // Restart 32 is measured to stagnate on the 19,798-element graded mesh at
        // 8 kHz (||r||/||b|| = 0.173 after 500 iterations); the default must carry
        // the measured-convergent restart, not the stale inline value.
        assert_eq!(
            BemOperatorPolicy::default().gmres_restart,
            DEFAULT_BEM_GMRES_RESTART,
            "policy default must carry the named GMRES restart, not a literal"
        );
        assert_eq!(
            DEFAULT_BEM_GMRES_RESTART, 500,
            "the default restart is the measured-convergent value for the graded mesh; \
             reverting it to 32 reintroduces the 0.173 residual stall"
        );

        // Cap hit after one iteration: the returned vector cannot satisfy tol, so
        // the measured final residual must exceed the loud threshold.
        let mut capped = GmresReport::default();
        let _ = solver.solve_reciprocal_hrtfs_with_limits(
            8_000.0,
            343.0,
            &dir,
            solver.left_ear_elem,
            true,
            1e-12,
            1,
            None,
            false,
            Some(&mut capped),
        );
        assert_eq!(
            capped.iterations, 1,
            "the one-iteration cap was not honoured"
        );
        let capped_res = capped
            .final_true_residual
            .expect("a capped solve must record its final true residual");
        assert!(
            capped_res > BEM_GMRES_LOUD_RESIDUAL,
            "one-iteration solve reported final ||r||/||b||={capped_res:.3e}; expected above the \
             loud threshold {BEM_GMRES_LOUD_RESIDUAL:.1e}"
        );

        // Converged control at the policy cap: the recorded value tracks the
        // requested tolerance, so the measurement is not a constant.
        let mut converged = GmresReport::default();
        let _ = solver.solve_reciprocal_hrtfs_with_limits(
            1_000.0,
            343.0,
            &dir,
            solver.left_ear_elem,
            true,
            1e-10,
            BemOperatorPolicy::default().max_gmres_iters,
            None,
            false,
            Some(&mut converged),
        );
        let converged_res = converged
            .final_true_residual
            .expect("a converged solve must record its final true residual");
        assert!(
            converged_res <= 1e-10,
            "converged control reported final ||r||/||b||={converged_res:.3e} > 1e-10"
        );
        assert!(
            converged.iterations < BemOperatorPolicy::default().max_gmres_iters,
            "converged control consumed the whole cap ({} iterations)",
            converged.iterations
        );
    }

    /// The loud gate is the only signal that GMRES did not converge, so a
    /// non-finite residual must trip it: `NaN > threshold` is false, and a
    /// poisoned operator would otherwise return NaN HRTFs silently.
    /// Sabotage leg: `ABRAS_SABOTAGE_BEM_GMRES_LOUD_NAN=1` restores the bare
    /// `residual > threshold` comparison and turns this test red.
    #[test]
    fn gmres_loud_gate_reports_non_finite_residuals() {
        assert!(!bem_gmres_loud_gate(0.0));
        assert!(!bem_gmres_loud_gate(BEM_GMRES_LOUD_RESIDUAL));
        assert!(bem_gmres_loud_gate(BEM_GMRES_LOUD_RESIDUAL * 2.0));
        assert!(
            bem_gmres_loud_gate(f64::NAN),
            "a NaN residual must be loud (ABRAS_SABOTAGE_BEM_GMRES_LOUD_NAN must be unset)"
        );
        assert!(bem_gmres_loud_gate(f64::INFINITY));
        assert!(bem_gmres_loud_gate(f64::NEG_INFINITY));
    }

    /// Regression for the LU pivot recording: `lu_factor` must return the swap
    /// target `piv[k] = p`, so `lu_solve`'s replay of the elimination swaps
    /// reproduces the row permutation exactly. With the old running-permutation
    /// recording a single swap cancels itself and a 3-cycle scrambles the
    /// right-hand side. Sabotage leg: `ABRAS_SABOTAGE_LU_FINAL_PIVOT=1`
    /// restores the old recording and turns this test red.
    #[test]
    fn lu_partial_pivoting_replays_the_elimination_swaps() {
        // Case (a): only elimination step 0 pivots (rows 0 <-> 2).
        let one_swap = [
            [
                Complex::new(1.0, 0.0),
                Complex::new(5.0, 0.0),
                Complex::new(2.0, 0.0),
            ],
            [
                Complex::new(2.0, 0.0),
                Complex::new(9.0, 0.0),
                Complex::new(1.0, 0.0),
            ],
            [
                Complex::new(4.0, 0.0),
                Complex::new(3.0, 0.0),
                Complex::new(8.0, 0.0),
            ],
        ];
        // Case (b): steps 0 and 1 pivot (0 <-> 1, then 1 <-> 2): a 3-cycle.
        let three_cycle = [
            [
                Complex::new(1.0, 0.0),
                Complex::new(2.0, 0.0),
                Complex::new(3.0, 0.0),
            ],
            [
                Complex::new(4.0, 0.0),
                Complex::new(5.0, 0.0),
                Complex::new(6.0, 0.0),
            ],
            [
                Complex::new(0.0, 0.0),
                Complex::new(7.0, 0.0),
                Complex::new(2.0, 0.0),
            ],
        ];
        let x_true = [
            Complex::new(1.0, 0.5),
            Complex::new(-2.0, 1.0),
            Complex::new(0.5, -0.25),
        ];
        for (a, expect_perm) in [(one_swap, [2usize, 1, 0]), (three_cycle, [1, 2, 0])] {
            // Build b = A x_true: the exact solution is known without a second
            // elimination implementation, so the comparison cannot share the
            // factorisation's permutation machinery.
            let b: Vec<Complex> = (0..3)
                .map(|r| (0..3).fold(Complex::ZERO, |s, c| s.add(a[r][c].mul(x_true[c]))))
                .collect();
            let mut lu: Vec<Complex> = a.iter().flatten().copied().collect();
            let piv = lu_factor(&mut lu, 3);
            let mut perm: Vec<usize> = (0..3).collect();
            for (k, &p) in piv.iter().enumerate() {
                if p != k {
                    perm.swap(k, p);
                }
            }
            assert_eq!(
                perm, expect_perm,
                "the fixture must force the intended pivot pattern: piv={piv:?}"
            );
            let mut x = b;
            lu_solve(&lu, &piv, 3, &mut x);
            let err = x
                .iter()
                .zip(x_true.iter())
                .map(|(l, r)| l.sub(*r).norm_sq().sqrt())
                .fold(0.0_f64, f64::max);
            assert!(
                err < 1e-12,
                "PA=LU solve with piv={piv:?} returned {x:?}, expected {x_true:?} \
                 (max err {err:.3e})"
            );
        }
    }

    /// Block Jacobi must cut GMRES iterations relative to the scalar diagonal on
    /// the same ACA operator and reach the same converged residual. The
    /// identity-block run is the sabotage control: a no-op preconditioner
    /// cannot beat the diagonal baseline, so the reduction assertion is red
    /// when the blocks are identity.
    #[test]
    fn block_jacobi_reduces_iterations_and_identity_blocks_do_not() {
        use std::sync::atomic::Ordering;
        // A sphere is useless here: its solid angle is nearly constant, so the
        // scalar diagonal is already a near-scalar scaling and the identity
        // control ties it exactly. The procedural head has the pinna/neck
        // solid-angle variation the block solve is meant to capture.
        let mesh = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let solver = FmmBemSolver::new(&mesh).expect("head solver");
        let dir = [sph_to_cart(0.0, 0.0, 1.47)];
        let f = 8_000.0;
        let run = |precond: BemPreconditioner, identity: bool| -> (usize, f64) {
            BLOCK_JACOBI_IDENTITY_SABOTAGE.store(identity, Ordering::Relaxed);
            let policy = BemOperatorPolicy {
                preconditioner: precond,
                ..BemOperatorPolicy::default()
            };
            let mut rep = GmresReport::default();
            let (_h, choice) = solver.solve_reciprocal_hrtfs_with_policy_limits(
                f,
                343.0,
                &dir,
                solver.left_ear_elem,
                true,
                &policy,
                1e-10,
                policy.max_gmres_iters,
                None,
                false,
                Some(&mut rep),
            );
            BLOCK_JACOBI_IDENTITY_SABOTAGE.store(false, Ordering::Relaxed);
            assert_eq!(
                choice.operator,
                BemOperator::AcaHMatrix,
                "the block preconditioner test needs the ACA operator"
            );
            (
                rep.iterations,
                rep.final_unpreconditioned_residual.unwrap_or(f64::NAN),
            )
        };
        let (diag_iters, diag_res) = run(BemPreconditioner::Diagonal, false);
        let (block_iters, block_res) = run(BemPreconditioner::BlockJacobi, false);
        let (identity_iters, _) = run(BemPreconditioner::BlockJacobi, true);
        println!(
            "8 kHz procedural head: diagonal={diag_iters} iters ({diag_res:.2e}), \
             block={block_iters} iters ({block_res:.2e}), identity-block={identity_iters} iters"
        );
        assert!(
            diag_res <= 1e-9 && block_res <= 1e-9,
            "both preconditioned solves must converge: diagonal={diag_res:.2e} block={block_res:.2e}"
        );
        assert!(
            block_iters < diag_iters,
            "block Jacobi must reduce iterations vs the scalar diagonal: \
             block={block_iters} diagonal={diag_iters}"
        );
        // The no-op control: with identity blocks the block run IS the
        // unpreconditioned run, so this comparison is what turns red when the
        // block solve is sabotaged to identity.
        assert!(
            block_iters < identity_iters,
            "the iteration reduction must come from the blocks, not from running \
             unpreconditioned: block={block_iters} identity-block={identity_iters}"
        );
    }

    /// The reciprocal HRTF solve applies the **adjoint** ACA operator, so its
    /// block-Jacobi diagonal blocks must be transposed too. Graded two-scale
    /// fixture: a coarse skull-scale sphere (32 elements, largest area 3.3e-3 m^2)
    /// in contact with a 75.7x finer pinna-scale sphere (128 elements, smallest
    /// area 4.4e-5 m^2).
    /// With a 256-element ACA leaf cap the whole fixture is one near block, so the
    /// corrected adjoint preconditioner is the exact transpose and the adjoint
    /// solve converges in one iteration; the pre-fix forward blocks leave a
    /// residual coupling and take more. `ABRAS_SABOTAGE_BLOCK_JACOBI_WRONG_ADJOINT=1`
    /// forces forward blocks for both runs and turns the strict inequality red.
    #[test]
    fn block_jacobi_adjoint_blocks_reduce_adjoint_gmres_iterations() {
        use std::sync::atomic::Ordering;
        let mut mesh = TriangleMesh::sphere(0.0875, 1);
        let pinna = TriangleMesh::sphere(0.024, 2);
        let shift = [0.0875 + 0.024, 0.0, 0.0];
        let base = mesh.vertices.len();
        mesh.vertices
            .extend(pinna.vertices.iter().map(|&v| v3_add(v, shift)));
        mesh.faces.extend(
            pinna
                .faces
                .iter()
                .map(|f| [f[0] + base, f[1] + base, f[2] + base]),
        );
        let solver = FmmBemSolver::new(&mesh).expect("graded fixture solver");
        let mut areas: Vec<f64> = solver.elements.iter().map(|e| e.area).collect();
        areas.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let ratio = areas.last().unwrap() / areas.first().unwrap();
        assert!(
            (50.0..=100.0).contains(&ratio),
            "graded fixture area ratio {ratio:.1} outside the 50-100x skull/pinna band \
             (areas {:.3e}..{:.3e} m^2, n={})",
            areas.first().unwrap(),
            areas.last().unwrap(),
            areas.len()
        );
        let dir = [sph_to_cart(0.0, 0.0, 1.47)];
        let f = 8_000.0;
        let policy = BemOperatorPolicy {
            preconditioner: BemPreconditioner::BlockJacobi,
            aca: AcaParams {
                leaf_cap: 256,
                ..AcaParams::default()
            },
            ..BemOperatorPolicy::default()
        };
        let run = |wrong_adjoint_blocks: bool| -> (usize, f64, BemOperator) {
            BLOCK_JACOBI_WRONG_ADJOINT_SABOTAGE.store(wrong_adjoint_blocks, Ordering::Relaxed);
            let mut rep = GmresReport::default();
            let (_h, choice) = solver.solve_reciprocal_hrtfs_with_policy_limits(
                f,
                343.0,
                &dir,
                solver.left_ear_elem,
                true,
                &policy,
                1e-10,
                policy.max_gmres_iters,
                Some(0.0), // no CHIEF: isolate the near-field block transpose
                false,
                Some(&mut rep),
            );
            BLOCK_JACOBI_WRONG_ADJOINT_SABOTAGE.store(false, Ordering::Relaxed);
            (
                rep.iterations,
                rep.final_unpreconditioned_residual.unwrap_or(f64::NAN),
                choice.operator,
            )
        };
        let (adj_iters, adj_res, adj_op) = run(false);
        let (fwd_iters, fwd_res, fwd_op) = run(true);
        println!(
            "graded two-scale fixture n={} area ratio {ratio:.1}: adjoint blocks={adj_iters} \
             iters ({adj_res:.2e}), forward blocks={fwd_iters} iters ({fwd_res:.2e})",
            areas.len()
        );
        assert_eq!(adj_op, BemOperator::AcaHMatrix);
        assert_eq!(fwd_op, BemOperator::AcaHMatrix);
        assert!(
            adj_res <= 1e-9 && fwd_res <= 1e-9,
            "both solves must converge: adjoint={adj_res:.2e} forward={fwd_res:.2e}"
        );
        assert!(
            adj_iters < fwd_iters,
            "adjoint block Jacobi must reduce adjoint GMRES iterations: \
             adjoint-blocks={adj_iters} forward-blocks={fwd_iters}"
        );
    }

    /// [`AcaParams::tolerance`] is a real per-block Frobenius knob: a loose
    /// tolerance must store a lower-rank, less accurate operator than a tight
    /// one. Sabotage (`ABRAS_SABOTAGE_ACA_IGNORE_TOLERANCE=1`) pins every block
    /// to the historical 1e-4, so both sweeps build the identical operator and
    /// every ordering assertion here turns red.
    #[test]
    fn aca_tolerance_orders_rank_and_error() {
        let sphere = TriangleMesh::sphere(0.0875, 4); // 2048 elements
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let n = solver.elements.len();
        let k = 2.0 * PI * 16000.0 / 343.0;
        let x = probe_vector(n);
        let dense = solver.matvec_exact(k, &x, false);
        let loose = AcaParams {
            tolerance: 1.0e-2,
            ..AcaParams::default()
        };
        let tight = AcaParams {
            tolerance: 1.0e-6,
            ..AcaParams::default()
        };
        let op_loose = solver.build_aca_operator(k, &loose);
        let op_tight = solver.build_aca_operator(k, &tight);
        let err_loose = rel_l2(&op_loose.apply(&x, false), &dense);
        let err_tight = rel_l2(&op_tight.apply(&x, false), &dense);
        let st_loose = op_loose.stats();
        let st_tight = op_tight.stats();
        println!(
            "ACA tolerance sweep n={n} f=16000: tol=1e-2 blocks={} near={} max_rank={} \
             mean_rank={:.2} entries={} err={err_loose:.3e}; tol=1e-6 blocks={} near={} \
             max_rank={} mean_rank={:.2} entries={} err={err_tight:.3e}",
            st_loose.blocks,
            st_loose.near_leaf_pairs,
            st_loose.max_rank,
            st_loose.mean_rank,
            st_loose.compressed_entries,
            st_tight.blocks,
            st_tight.near_leaf_pairs,
            st_tight.max_rank,
            st_tight.mean_rank,
            st_tight.compressed_entries,
        );
        assert!(
            err_tight < err_loose,
            "the tight tolerance must build the more accurate operator: \
             err(1e-2)={err_loose:.3e}, err(1e-6)={err_tight:.3e} \
             (ABRAS_SABOTAGE_ACA_IGNORE_TOLERANCE must be unset)"
        );
        assert!(
            st_tight.compressed_entries > st_loose.compressed_entries,
            "the tight tolerance must store more U/V entries than the loose one: \
             1e-2={}, 1e-6={} (ABRAS_SABOTAGE_ACA_IGNORE_TOLERANCE must be unset)",
            st_loose.compressed_entries,
            st_tight.compressed_entries,
        );
    }

    /// [`AcaParams::eta`] is a real admissibility knob. A small eta admits whole
    /// coarse blocks (fewer, larger compressed blocks and a smaller exact near
    /// field); a large eta refuses them and descends further, storing more but
    /// smaller blocks and a larger exact near field. Sabotage
    /// (`ABRAS_SABOTAGE_ACA_IGNORE_ETA=1`) pins every walk to eta=1.0, so both
    /// sweeps build the same tree and the block / near-pair ordering
    /// assertions turn red.
    #[test]
    fn aca_eta_changes_the_block_structure() {
        let sphere = TriangleMesh::sphere(0.0875, 4); // 2048 elements
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let k = 2.0 * PI * 16000.0 / 343.0;
        let loose = AcaParams {
            eta: 0.5,
            ..AcaParams::default()
        };
        let strict = AcaParams {
            eta: 2.0,
            ..AcaParams::default()
        };
        let st_loose = solver.build_aca_operator(k, &loose).stats();
        let st_strict = solver.build_aca_operator(k, &strict).stats();
        println!(
            "ACA eta sweep f=16000: eta=0.5 blocks={} near={} leaves={} mean_rank={:.2}; \
             eta=2.0 blocks={} near={} leaves={} mean_rank={:.2}",
            st_loose.blocks,
            st_loose.near_leaf_pairs,
            st_loose.leaves,
            st_loose.mean_rank,
            st_strict.blocks,
            st_strict.near_leaf_pairs,
            st_strict.leaves,
            st_strict.mean_rank,
        );
        assert!(
            st_strict.blocks > st_loose.blocks,
            "eta=2.0 must descend further and store more (smaller) compressed blocks \
             than eta=0.5: {} vs {} (ABRAS_SABOTAGE_ACA_IGNORE_ETA must be unset)",
            st_strict.blocks,
            st_loose.blocks,
        );
        assert!(
            st_strict.near_leaf_pairs > st_loose.near_leaf_pairs,
            "eta=2.0 must push more pairs into the exact near field: {} vs {}",
            st_strict.near_leaf_pairs,
            st_loose.near_leaf_pairs,
        );
    }

    /// [`AcaParams::max_rank`] is a hard split cap, never a truncation: at
    /// 1e-12 a rank-8 cap cannot meet the tolerance, so every admissible block
    /// is split down to exact leaf pairs and the operator stays accurate.
    /// Sabotage (`ABRAS_SABOTAGE_ACA_TRUNCATE_AT_CAP=1`) stores the rank-8
    /// factor anyway, so the matvec error and split counts here turn red.
    #[test]
    fn aca_max_rank_cap_splits_instead_of_truncating() {
        let sphere = TriangleMesh::sphere(0.0875, 4); // 2048 elements
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let n = solver.elements.len();
        let k = 2.0 * PI * 16000.0 / 343.0;
        let x = probe_vector(n);
        let dense = solver.matvec_exact(k, &x, false);
        let params = AcaParams {
            tolerance: 1.0e-12,
            max_rank: 8,
            ..AcaParams::default()
        };
        let aca = solver.build_aca_operator(k, &params);
        let st = aca.stats();
        let err = rel_l2(&aca.apply(&x, false), &dense);
        println!(
            "ACA max_rank=8 tol=1e-12 n={n}: blocks={} near={} leaves={} max_rank={} \
             entries={} err={err:.3e}",
            st.blocks, st.near_leaf_pairs, st.leaves, st.max_rank, st.compressed_entries,
        );
        assert!(
            st.max_rank <= 8,
            "no stored block may exceed the rank cap: {} > 8",
            st.max_rank,
        );
        assert!(
            err < 1.0e-3,
            "a rank-8 cap at 1e-12 must split to exact pairs, not truncate: \
             matvec error {err:.3e} (ABRAS_SABOTAGE_ACA_TRUNCATE_AT_CAP must be unset)"
        );
        assert!(
            st.near_leaf_pairs > 500,
            "the rank-8 cap must split into the exact near field: only {} near pairs \
             (ABRAS_SABOTAGE_ACA_TRUNCATE_AT_CAP must be unset)",
            st.near_leaf_pairs,
        );
    }

    /// The degree-3 multipole is certified only inside
    /// [`FMM_MULTIPOLE_MAX_KA_LEAF`]. Above the band its predicted error is
    /// `+inf` (no measurement), the choice does not meet the target, and a plan
    /// that requires a certified operator must refuse it before any solve.
    /// Sabotage (`ABRAS_SABOTAGE_FMM_CERT_EXTRAPOLATE=1`) extrapolates the in-band
    /// 0.12 dB measurement, silently certifying it and turning this red.
    #[test]
    fn fmm_multipole_refuses_out_of_band_before_the_solve() {
        let sphere = TriangleMesh::sphere(0.0875, 4); // 2048 elements
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let policy = BemOperatorPolicy {
            // Exclude dense and ACA so the multipole is the only candidate.
            max_dense_elements: 64,
            max_aca_bytes: 1,
            fmm_operator: BemFmmOperator::Multipole,
            ..BemOperatorPolicy::default()
        };
        let f_hz = 16_000.0;
        let k = 2.0 * PI * f_hz / 343.0;
        let choice = solver.select_operator(k, &policy);
        println!(
            "out-of-band multipole: n={} operator={} ka_leaf={:.3} (band {:.3}) \
             predicted={:?} meets_target={} ({})",
            solver.elements.len(),
            choice.operator.label(),
            choice.ka_leaf,
            FMM_MULTIPOLE_MAX_KA_LEAF,
            choice.predicted_operator_error_db,
            choice.meets_target,
            choice.justification,
        );
        assert_eq!(choice.operator, BemOperator::FmmMultipole);
        assert!(
            choice.ka_leaf > FMM_MULTIPOLE_MAX_KA_LEAF,
            "the fixture must sit above the measured band: ka_leaf={:.3} <= {:.3}",
            choice.ka_leaf,
            FMM_MULTIPOLE_MAX_KA_LEAF,
        );
        assert!(
            choice.predicted_operator_error_db.is_infinite(),
            "out of band the multipole has no measurement and must be uncertified, got {:.3} dB \
             (ABRAS_SABOTAGE_FMM_CERT_EXTRAPOLATE must be unset)",
            choice.predicted_operator_error_db,
        );
        assert!(!choice.meets_target);

        let budget = BemSolveBudget {
            require_certified_operator: true,
            ..BemSolveBudget::default()
        };
        let refused = solver
            .plan_reciprocal_hrtfs(f_hz, 343.0, 2, &policy, &budget)
            .expect_err(
                "an out-of-band multipole must be refused before the solve \
                 (ABRAS_SABOTAGE_FMM_CERT_EXTRAPOLATE must be unset)",
            );
        println!("refused out-of-band plan: {refused}");
        match refused {
            BemPlanRefusal::UncertifiedOperator { choice } => {
                assert_eq!(choice.operator, BemOperator::FmmMultipole);
                assert!(choice.predicted_operator_error_db.is_infinite());
            }
            other => panic!("expected UncertifiedOperator, got {other:?}"),
        }
    }

    /// The repair grid pads every axis by 22% of the span, and the extracted
    /// solid must still track the input surface within a voxel: the extraction
    /// origin is the padded lower corner, not the raw mesh bound. Sabotage
    /// (`ABRAS_SABOTAGE_REPAIR_PAD_ORIGIN=1`) extracts from the unpadded origin,
    /// shifting the whole solid by the 13.2 mm pad and turning this red.
    #[test]
    fn repair_output_tracks_the_input_surface_within_a_voxel() {
        let cube = cube_mesh(0.03);
        let (repaired, grid) = watertight_winding_repair_for_voxel(&cube);
        assert_eq!(grid, 45, "the extent-derived grid for a 60 mm cube is 45");
        let step = (0.06 * 1.44) / 44.0;
        assert!(
            !repaired.faces.is_empty(),
            "repair of the closed cube produced no solid"
        );
        let (mn, mx) = repaired.bounds();
        let (cmn, cmx) = cube.bounds();
        println!(
            "repair bbox: grid={grid} voxel={step:.6} m raw=[{cmn:?}..{cmx:?}] \
             repaired=[{mn:?}..{mx:?}]"
        );
        for a in 0..3 {
            assert!(
                (mn[a] - cmn[a]).abs() <= 1.5 * step,
                "repaired min axis {a} = {} is {} m from the input {} (> 1.5 voxels = {}); \
                 the extraction origin must be the padded corner \
                 (ABRAS_SABOTAGE_REPAIR_PAD_ORIGIN must be unset)",
                mn[a],
                (mn[a] - cmn[a]).abs(),
                cmn[a],
                1.5 * step,
            );
            assert!(
                (mx[a] - cmx[a]).abs() <= 1.5 * step,
                "repaired max axis {a} = {} is {} m from the input {} (> 1.5 voxels = {})",
                mx[a],
                (mx[a] - cmx[a]).abs(),
                cmx[a],
                1.5 * step,
            );
        }
    }

    /// Two disjoint inward-wound shells: the bbox centre lies in the gap, where
    /// the winding is numerically zero, so the orientation must fall back to the
    /// closed-surface signed volume and flip both shells outward before sampling.
    /// Sabotage (`ABRAS_SABOTAGE_REPAIR_NO_SIGNED_VOLUME_FALLBACK=1`) skips that
    /// fallback, leaving both shells inward, and the repair returns no solid.
    #[test]
    fn repair_reorients_an_inward_multi_shell() {
        let mut shell_a = TriangleMesh::sphere(0.05, 2);
        let mut shell_b = TriangleMesh::sphere(0.05, 2);
        for v in &mut shell_b.vertices {
            v[0] += 0.30;
        }
        // Both shells inward: every face flipped.
        for f in shell_a.faces.iter_mut().chain(shell_b.faces.iter_mut()) {
            f.swap(1, 2);
        }
        let offset = shell_a.vertices.len();
        let mut multi = shell_a.clone();
        multi.vertices.extend_from_slice(&shell_b.vertices);
        multi.faces.extend(
            shell_b
                .faces
                .iter()
                .map(|f| [f[0] + offset, f[1] + offset, f[2] + offset]),
        );
        let w_a = generalized_winding_number(&multi, [0.0, 0.0, 0.0]);
        let w_b = generalized_winding_number(&multi, [0.30, 0.0, 0.0]);
        let (bmn, bmx) = multi.bounds();
        let centre = [
            0.5 * (bmn[0] + bmx[0]),
            0.5 * (bmn[1] + bmx[1]),
            0.5 * (bmn[2] + bmx[2]),
        ];
        let w_centre = generalized_winding_number(&multi, centre);
        println!(
            "inward multi-shell: n={} w(shell A)={w_a:.3} w(shell B)={w_b:.3} \
             w(bbox centre {centre:?})={w_centre:.3e}",
            multi.vertices.len(),
        );
        assert!(
            w_a < -0.5 && w_b < -0.5,
            "fixture must wind inward: wA={w_a}, wB={w_b}"
        );
        assert!(
            w_centre.abs() < REPAIR_ORIENT_WINDING_EPS,
            "the bbox centre must fall in the gap for the signed-volume fallback to decide: \
             w={w_centre:e}"
        );

        let repaired = watertight_winding_repair(&multi, 40);
        let st = repaired.stats(343.0);
        println!(
            "inward multi-shell repair: faces={} watertight={} boundary={}",
            repaired.faces.len(),
            st.is_watertight,
            st.boundary_edges,
        );
        assert!(
            !repaired.faces.is_empty(),
            "repair of an inward multi-shell produced an empty solid \
             (ABRAS_SABOTAGE_REPAIR_NO_SIGNED_VOLUME_FALLBACK must be unset)"
        );
        assert!(st.is_watertight, "repaired multi-shell must be watertight");
        let ra = generalized_winding_number(&repaired, [0.0, 0.0, 0.0]);
        let rb = generalized_winding_number(&repaired, [0.30, 0.0, 0.0]);
        assert!(
            ra > 0.5 && rb > 0.5,
            "both repaired shells must wind outward: wA={ra:.3}, wB={rb:.3}"
        );
    }

    /// The Generalized Winding Number is well defined on the surface itself
    /// (Van Oosterom–Strackee half-space convention): exactly 1/2 on a face,
    /// 1/4 on an edge, 1/8 on a vertex of a closed cube, and the strict
    /// inside/outside values are exact. Sabotage
    /// (`ABRAS_SABOTAGE_WINDING_ON_SURFACE_EPS=1`) perturbs the solid-angle
    /// denominator, moving the on-surface values and turning this red.
    #[test]
    fn winding_is_exact_on_the_surface() {
        let cube = cube_mesh(0.1);
        let face = generalized_winding_number(&cube, [0.1, 0.0, 0.0]);
        let edge = generalized_winding_number(&cube, [0.1, 0.1, 0.0]);
        let vertex = generalized_winding_number(&cube, [0.1, 0.1, 0.1]);
        let inside = generalized_winding_number(&cube, [0.09, 0.0, 0.0]);
        let outside = generalized_winding_number(&cube, [0.11, 0.0, 0.0]);
        println!(
            "winding on a unit cube: face={face:.17} edge={edge:.17} vertex={vertex:.17} \
             inside={inside:.17} outside={outside:.17}"
        );
        assert!(
            (face - 0.5).abs() < 1e-12,
            "a point on a face must see exactly 1/2, got {face:.17} \
             (ABRAS_SABOTAGE_WINDING_ON_SURFACE_EPS must be unset)"
        );
        assert!(
            (edge - 0.25).abs() < 1e-12,
            "a point on an edge must see exactly 1/4, got {edge:.17}"
        );
        assert!(
            (vertex - 0.125).abs() < 1e-12,
            "a point on a vertex must see exactly 1/8, got {vertex:.17}"
        );
        assert!(
            (inside - 1.0).abs() < 1e-12,
            "a strictly interior point must see exactly 1, got {inside:.17}"
        );
        assert!(
            outside.abs() < 1e-12,
            "a strictly exterior point must see exactly 0, got {outside:.17}"
        );
    }

    /// A failed GPU apply of an ACA operator must be recorded under the ACA
    /// stage, not the generic dense matvec stage: the GMRES matvec closure uses
    /// one stage selector for its success and failure paths. Sabotage (test
    /// only) `ABRAS_SABOTAGE_BEM_ACA_FAILURE_MISSTAGE=1` restores the pre-fix
    /// misfiling and turns this red.
    #[test]
    fn failed_aca_apply_is_recorded_under_the_aca_stage() {
        assert_eq!(
            gpu_matvec_stage(BemOperator::AcaHMatrix, true),
            "bem-aca",
            "a failed ACA apply must be reported under the ACA stage \
             (ABRAS_SABOTAGE_BEM_ACA_FAILURE_MISSTAGE must be unset)"
        );
        assert_eq!(
            gpu_matvec_stage(BemOperator::AcaHMatrix, false),
            "bem-aca",
            "a successful ACA apply stays under the ACA stage"
        );
        for operator in [
            BemOperator::DenseExact,
            BemOperator::FmmDipoleP1,
            BemOperator::FmmMultipole,
        ] {
            assert_eq!(gpu_matvec_stage(operator, false), "bem-matvec");
            assert_eq!(gpu_matvec_stage(operator, true), "bem-matvec");
        }
    }

    /// [`FmmBemSolver::matvec_exact_with_cuda`] must never fall back silently: a
    /// requested offload records the GPU dispatch or the CPU-fallback reason,
    /// while `use_cuda = false` records nothing. Sabotage (test only)
    /// `ABRAS_SABOTAGE_BEM_MATVEC_SILENT_FALLBACK=1` restores the silent fallback
    /// and turns this red; the forced-error thread-local makes the fallback
    /// deterministic on GPU and CPU-only hosts alike.
    #[test]
    fn matvec_exact_with_cuda_records_its_fallback() {
        let sphere = TriangleMesh::sphere(0.0875, 1); // 80 elements
        let solver = FmmBemSolver::new(&sphere).expect("build sphere BEM solver");
        let k = 2.0 * PI * 1000.0 / 343.0;
        let x = probe_vector(solver.elements.len());
        let reference = solver.matvec_exact(k, &x, false);

        let before_off = crate::cuda_report::stage_counts("bem-matvec");
        let cpu_only = solver.matvec_exact_with_cuda(k, &x, false, false);
        let after_off = crate::cuda_report::stage_counts("bem-matvec");
        assert_eq!(
            before_off, after_off,
            "use_cuda=false must record no bem-matvec stage outcome"
        );
        assert_eq!(
            cpu_only, reference,
            "the CPU path must stay the exact matvec_exact reference"
        );

        #[cfg(feature = "cuda")]
        BEM_MATVEC_FORCE_CUDA_ERROR.with(|c| c.set(true));
        let before = crate::cuda_report::stage_counts("bem-matvec");
        let fallback = solver.matvec_exact_with_cuda(k, &x, false, true);
        #[cfg(feature = "cuda")]
        BEM_MATVEC_FORCE_CUDA_ERROR.with(|c| c.set(false));
        let after = crate::cuda_report::stage_counts("bem-matvec");
        assert_eq!(
            fallback, reference,
            "the fallback must be the exact CPU matvec_exact result"
        );
        assert!(
            after != before,
            "a requested CUDA matvec that fell back recorded nothing \
             (bem-matvec gpu/cpu {before:?} -> {after:?}); \
             ABRAS_SABOTAGE_BEM_MATVEC_SILENT_FALLBACK must be unset"
        );
    }
}

/// Live CPU/GPU parity for the cached zero-FMA BEM operators. Every runtime lookup goes
/// through [`crate::cuda_test_policy::shared_cuda_runtime_or_skip`], so an unavailable
/// GPU skips with a printed reason unless `ABRAS_REQUIRE_CUDA_TESTS` turns it into a
/// hard failure.
#[cfg(all(test, feature = "cuda"))]
mod cuda_bem_parity_tests {
    use super::*;
    use crate::cuda_test_policy::shared_cuda_runtime_or_skip;
    use crate::scattering::sph_to_cart;

    fn max_complex_diff(a: &[Complex], b: &[Complex]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| x.sub(*y).norm())
            .fold(0.0_f64, f64::max)
    }

    fn probe_vector(n: usize, seed: f64) -> Vec<Complex> {
        (0..n)
            .map(|i| {
                let t = i as f64;
                Complex::new((t * 0.37 + seed).sin() + 0.1, (t * 0.59 - seed).cos() - 0.2)
            })
            .collect()
    }

    /// `bem-matvec` GPU dispatch count from the process-wide CUDA report, parsed
    /// from its rendered line. A parity test that silently fell back to the CPU
    /// would leave this unchanged, so the test can refuse a vacuous comparison.
    fn bem_matvec_gpu_calls() -> usize {
        crate::cuda_report::summary()
            .lines
            .iter()
            .find_map(|line| line.strip_prefix("stage bem-matvec: GPU ("))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|count| count.parse().ok())
            .unwrap_or(0)
    }

    #[test]
    fn cuda_dense_bem_operator_matches_cpu_forward_and_adjoint() {
        let Some(rt) =
            shared_cuda_runtime_or_skip("cuda_dense_bem_operator_matches_cpu_forward_and_adjoint")
        else {
            return;
        };
        let solver = FmmBemSolver::new(&TriangleMesh::sphere(0.0875, 2)).expect("BEM solver");
        let n = solver.elements.len();
        let k = 2.0 * PI * 1400.0 / 344.0;
        let x = probe_vector(n, 0.0);
        for adjoint in [false, true] {
            let (dense_gpu_before, _) = crate::cuda_report::stage_counts("bem-dense");
            let cpu = solver.matvec_exact(k, &x, adjoint);
            let gpu = solver
                .matvec_exact_on_cuda(&rt, k, &x, adjoint)
                .expect("dense CUDA matvec");
            let (dense_gpu_after, _) = crate::cuda_report::stage_counts("bem-dense");
            assert!(
                dense_gpu_after > dense_gpu_before,
                "dense adjoint={adjoint} n={n}: the function returned a device result but \
                 the bem-dense stage recorded no GPU entry ({dense_gpu_before} -> \
                 {dense_gpu_after}); a device matvec must never be invisible in the report"
            );
            let err = max_complex_diff(&gpu, &cpu);
            assert!(
                err < 1e-13,
                "dense BEM adjoint={adjoint} n={n}: max |gpu - cpu| = {err:e} >= 1e-13"
            );
            eprintln!("dense BEM adjoint={adjoint} n={n}: max |gpu - cpu| = {err:.3e}");
        }
    }

    #[test]
    fn cuda_fmm_bem_operator_matches_cpu_forward_and_adjoint() {
        let Some(rt) =
            shared_cuda_runtime_or_skip("cuda_fmm_bem_operator_matches_cpu_forward_and_adjoint")
        else {
            return;
        };
        let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let solver = FmmBemSolver::new(&head).expect("FMM-BEM solver");
        let n = solver.elements.len();
        assert!(n > 192, "FMM parity test needs FMM-sized mesh, got n={n}");
        let k = 2.0 * PI * 2500.0 / 344.85;
        let x1 = probe_vector(n, 0.0);
        let x2 = probe_vector(n, 1.7);
        for adjoint in [false, true] {
            let plan = solver.build_cuda_fmm_plan(k, adjoint);
            let mut op = rt
                .bem_fmm_operator(&plan, adjoint)
                .expect("cached FMM CUDA operator");
            // Same cached operator applied twice: proves coefficients stay on device.
            for (round, x) in [x1.clone(), x2.clone()].iter().enumerate() {
                let cpu = solver.matvec_fmm_dipole_p1(k, x, adjoint);
                let x_re: Vec<f64> = x.iter().map(|c| c.re).collect();
                let x_im: Vec<f64> = x.iter().map(|c| c.im).collect();
                let (yr, yi) = op.apply(&x_re, &x_im).expect("FMM CUDA apply");
                let gpu: Vec<Complex> = yr
                    .into_iter()
                    .zip(yi)
                    .map(|(r, im)| Complex::new(r, im))
                    .collect();
                let err = max_complex_diff(&gpu, &cpu);
                assert!(
                    err < 1e-12,
                    "FMM BEM adjoint={adjoint} n={n} round={round}: \
                     max |gpu - cpu| = {err:e} >= 1e-12"
                );
                eprintln!(
                    "FMM BEM adjoint={adjoint} n={n} round={round} \
                     ({} nodes, {} levels): max |gpu - cpu| = {err:.3e}",
                    plan.node_count,
                    plan.max_level + 1
                );
            }
        }
    }

    #[test]
    fn cuda_gmres_reciprocal_solve_matches_cpu_fmm() {
        let Some(_rt) = shared_cuda_runtime_or_skip("cuda_gmres_reciprocal_solve_matches_cpu_fmm")
        else {
            return;
        };
        // The device-resident engine is opt-in (`ABRAS_BEM_DEVICE_GMRES=1`); pin it
        // on for this thread so the parity check runs against it and not the host
        // loop. `bem_device_gmres_solves` below proves the device path really ran.
        set_bem_device_gmres_enabled(true);
        let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let solver = FmmBemSolver::new(&head).expect("FMM-BEM solver");
        assert!(solver.elements.len() > 192);
        let c = 344.85;
        let f_hz = 2500.0;
        let r_src = sph_to_cart(30.0, 0.0, 2.0);
        // Both sides must use the same operator for a parity test. This case targets
        // the p=1 FMM kernels specifically, so force that operator on both sides
        // instead of letting the policy choose the ACA H-matrix.
        let cpu = solver.solve_reciprocal_hrtfs_with_operator(
            f_hz,
            c,
            &[r_src],
            solver.left_ear_elem,
            BemOperator::FmmDipoleP1,
            false,
        )[0];
        let (gpu_hrtfs, gpu_choice) = solver.solve_reciprocal_hrtfs_impl(
            f_hz,
            c,
            &[r_src],
            solver.left_ear_elem,
            true,
            &BemOperatorPolicy::default(),
            Some(BemOperator::FmmDipoleP1),
            true,
            1e-12,
            120,
            None,
            None,
        );
        // Restore the default (host-loop) selection for any later test sharing
        // this worker thread; the solve counter below already recorded the run.
        set_bem_device_gmres_enabled(false);
        assert_eq!(gpu_choice.operator, BemOperator::FmmDipoleP1);
        assert!(
            bem_device_gmres_solves() > 0,
            "the device-resident GMRES did not run (silent CPU fallback): the parity \
             check would only compare the CPU against the host GPU loop"
        );
        let gpu = gpu_hrtfs[0];
        let rel = gpu.sub(cpu).norm() / cpu.norm().max(1e-30);
        assert!(
            rel < 1e-10,
            "GMRES reciprocal solve CPU-FMM vs GPU-FMM rel = {rel:e} >= 1e-10 \
             (cpu={cpu:?}, gpu={gpu:?})"
        );
        eprintln!(
            "GMRES reciprocal solve n={}: rel |gpu - cpu| = {rel:.3e}",
            solver.elements.len()
        );
    }

    #[test]
    fn block_jacobi_preconditioner_keeps_the_host_gmres_loop() {
        let Some(_rt) =
            shared_cuda_runtime_or_skip("block_jacobi_preconditioner_keeps_the_host_gmres_loop")
        else {
            return;
        };
        set_bem_device_gmres_enabled(true);
        let solver = FmmBemSolver::new(&TriangleMesh::sphere(0.0875, 2)).expect("BEM solver");
        let policy = BemOperatorPolicy {
            preconditioner: BemPreconditioner::BlockJacobi,
            ..BemOperatorPolicy::default()
        };
        let dirs = [sph_to_cart(30.0, 0.0, 1.47)];
        let solves_before = bem_device_gmres_solves();
        let mut rep = GmresReport::default();
        let (_h, choice) = solver.solve_reciprocal_hrtfs_impl(
            2_500.0,
            344.85,
            &dirs,
            solver.left_ear_elem,
            true,
            &policy,
            Some(BemOperator::DenseExact),
            true,
            1e-12,
            120,
            None,
            Some(&mut rep),
        );
        set_bem_device_gmres_enabled(false);
        assert_eq!(choice.operator, BemOperator::DenseExact);
        assert_eq!(
            bem_device_gmres_solves(),
            solves_before,
            "a block-Jacobi policy entered the device GMRES; its host-side block \
             factors cannot be applied there"
        );
        assert!(
            rep.iterations > 0,
            "the host loop must have solved the system"
        );
    }

    #[test]
    fn forced_device_gmres_error_records_the_bem_matvec_fallback() {
        let Some(_rt) = shared_cuda_runtime_or_skip(
            "forced_device_gmres_error_records_the_bem_matvec_fallback",
        ) else {
            return;
        };
        set_bem_device_gmres_enabled(true);
        BEM_DEVICE_GMRES_FORCE_ERROR.with(|c| c.set(true));
        let solver = FmmBemSolver::new(&TriangleMesh::procedural_head_with_pinnae(0.0875, 3))
            .expect("FMM-BEM solver");
        let dirs = [sph_to_cart(30.0, 0.0, 2.0)];
        let solves_before = bem_device_gmres_solves();
        let (_, cpu_before) = crate::cuda_report::stage_counts("bem-matvec");
        let mut rep = GmresReport::default();
        let (_h, choice) = solver.solve_reciprocal_hrtfs_impl(
            2_500.0,
            344.85,
            &dirs,
            solver.left_ear_elem,
            true,
            &BemOperatorPolicy::default(),
            Some(BemOperator::FmmDipoleP1),
            true,
            1e-12,
            120,
            None,
            Some(&mut rep),
        );
        BEM_DEVICE_GMRES_FORCE_ERROR.with(|c| c.set(false));
        set_bem_device_gmres_enabled(false);
        let (_, cpu_after) = crate::cuda_report::stage_counts("bem-matvec");
        assert_eq!(choice.operator, BemOperator::FmmDipoleP1);
        assert_eq!(
            bem_device_gmres_solves(),
            solves_before,
            "the forced error must abort before the device solve is entered"
        );
        assert!(
            cpu_after > cpu_before,
            "the failing device GMRES recorded no bem-matvec CPU fallback \
             ({cpu_before} -> {cpu_after}); the host loop would run silently"
        );
        assert!(
            rep.iterations > 0,
            "the host loop must have solved the system"
        );
    }

    /// Forced p=1 FMM below 193 elements must match the CPU, which returns the
    /// exact dense operator (`matvec_fmm_dipole_p1`'s small-mesh fallback). The
    /// CUDA seam must mirror that fallback instead of running an octree
    /// approximation the CPU never applies.
    /// Sabotage leg: `ABRAS_SABOTAGE_BEM_FMM_SMALL_MESH=1` restores the octree
    /// device plan below 193 elements and turns this test red.
    #[test]
    fn cuda_forced_fmm_mirrors_the_small_mesh_dense_fallback() {
        let Some(_rt) =
            shared_cuda_runtime_or_skip("cuda_forced_fmm_mirrors_the_small_mesh_dense_fallback")
        else {
            return;
        };
        // A plain 128-element sphere splits into exactly eight 16-element
        // octants, so every pair is near-field and the octree plan would equal
        // the dense operator. Add a small disjoint closed body (an 8-face
        // octahedron, 0.3 m away) to force an internal node and far-field
        // interactions, so the sabotage twin can actually differ.
        let mut mesh = TriangleMesh::sphere(0.0875, 2);
        let bump = TriangleMesh::sphere(0.02, 0);
        let offset = mesh.vertices.len();
        mesh.vertices
            .extend(bump.vertices.iter().map(|v| [v[0] + 0.30, v[1], v[2]]));
        mesh.faces.extend(
            bump.faces
                .iter()
                .map(|&[a, b, c]| [a + offset, b + offset, c + offset]),
        );
        assert!(
            mesh.stats(343.0).is_watertight,
            "the two-shell fixture must be watertight"
        );
        let solver = FmmBemSolver::new(&mesh).expect("FMM-BEM solver");
        let n = solver.elements.len();
        assert!(
            n <= 192,
            "small-mesh fallback test needs n <= 192, got n={n}"
        );
        let c = 344.85;
        let f_hz = 500.0;
        let k = 2.0 * PI * f_hz / c;
        let plan = solver.build_cuda_fmm_plan(k, true);
        assert!(
            !plan.adj_node_i.is_empty(),
            "the fixture must exercise at least one far-field interaction; otherwise the \
             octree twin is numerically identical to the dense fallback"
        );
        let r_src = sph_to_cart(30.0, 0.0, 2.0);
        let cpu = solver.solve_reciprocal_hrtfs_with_operator(
            f_hz,
            c,
            &[r_src],
            solver.left_ear_elem,
            BemOperator::FmmDipoleP1,
            false,
        )[0];
        let gpu_calls_before = bem_matvec_gpu_calls();
        let mut report = GmresReport::default();
        let (gpu_hrtfs, gpu_choice) = solver.solve_reciprocal_hrtfs_impl(
            f_hz,
            c,
            &[r_src],
            solver.left_ear_elem,
            true,
            &BemOperatorPolicy::default(),
            Some(BemOperator::FmmDipoleP1),
            true,
            1e-12,
            120,
            None,
            Some(&mut report),
        );
        assert_eq!(gpu_choice.operator, BemOperator::FmmDipoleP1);
        assert!(
            report.iterations > 0,
            "the solve converged without applying the operator; the parity check would be vacuous"
        );
        assert!(
            bem_matvec_gpu_calls() > gpu_calls_before,
            "the solve fell back to the CPU instead of dispatching the device operator: {:?}",
            crate::cuda_report::summary().lines
        );
        let gpu = gpu_hrtfs[0];
        let rel = gpu.sub(cpu).norm() / cpu.norm().max(1e-30);
        assert!(
            rel < 1e-10,
            "forced FMM at n={n}: GPU vs CPU dense fallback rel = {rel:e} >= 1e-10 \
             (cpu={cpu:?}, gpu={gpu:?})"
        );
        eprintln!("forced FMM small-mesh fallback n={n}: rel |gpu - cpu| = {rel:.3e}");
    }

    #[test]
    fn cuda_solid_angle_diag_matches_cpu_assembly() {
        let Some(rt) = shared_cuda_runtime_or_skip("cuda_solid_angle_diag_matches_cpu_assembly")
        else {
            return;
        };
        let mesh = TriangleMesh::sphere(0.0875, 5); // 8192 elements: O(n^2) assembly path
        let elements = mesh.elements();
        assert!(elements.len() >= 8192);
        let cpu = solid_angle_diag_cpu(&elements);
        let mut cen = Vec::with_capacity(3 * elements.len());
        let mut nrm = Vec::with_capacity(3 * elements.len());
        let mut area = Vec::with_capacity(elements.len());
        for e in &elements {
            cen.extend_from_slice(&e.centroid);
            nrm.extend_from_slice(&e.normal);
            area.push(e.area);
        }
        let gpu = rt
            .bem_solid_angle_diag(&cen, &nrm, &area)
            .expect("GPU solid-angle diagonal");
        assert_eq!(gpu.len(), cpu.len());
        let err = gpu
            .iter()
            .zip(&cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            err <= 1e-13,
            "solid-angle diagonal n={}: max |gpu - cpu| = {err:e} > 1e-13",
            elements.len()
        );
        eprintln!(
            "solid-angle diagonal n={}: max |gpu - cpu| = {err:.3e}",
            elements.len()
        );
    }

    /// Compare a device result against the CPU reference bit for bit.
    /// Returns `(re_mismatches, im_mismatches, max_abs_diff)`.
    fn bitexact_report(gpu: &(Vec<f64>, Vec<f64>), cpu: &[Complex]) -> (usize, usize, f64) {
        let (gr, gi) = gpu;
        assert_eq!(gr.len(), cpu.len());
        assert_eq!(gi.len(), cpu.len());
        let mut re_bad = 0usize;
        let mut im_bad = 0usize;
        let mut max_diff = 0.0_f64;
        for ((&r, &i), c) in gr.iter().zip(gi).zip(cpu) {
            if r.to_bits() != c.re.to_bits() {
                re_bad += 1;
            }
            if i.to_bits() != c.im.to_bits() {
                im_bad += 1;
            }
            max_diff = max_diff.max((r - c.re).abs()).max((i - c.im).abs());
        }
        (re_bad, im_bad, max_diff)
    }

    fn aca_bitexact_case(mesh: &TriangleMesh, f_hz: f64, label: &str) {
        let Some(_rt) = shared_cuda_runtime_or_skip(
            "cuda_aca_hmatrix_matches_cpu_bit_exactly_on_sphere_and_head",
        ) else {
            return;
        };
        let solver = FmmBemSolver::new(mesh).expect("FMM-BEM solver");
        let k = 2.0 * PI * f_hz / 344.85;
        let aca = solver.build_aca_operator(k, &AcaParams::default());
        let n = aca.len();
        assert!(
            aca.stats().blocks > 0,
            "{label}: no ACA blocks at {f_hz} Hz"
        );
        for adjoint in [false, true] {
            let x = probe_vector(n, if adjoint { 2.3 } else { 0.7 });
            let cpu = aca.apply(&x, adjoint);
            let plan = aca.build_cuda_plan(adjoint);
            let x_re: Vec<f64> = x.iter().map(|c| c.re).collect();
            let x_im: Vec<f64> = x.iter().map(|c| c.im).collect();
            let gpu = crate::try_run_aca_matvec_gpu(&plan, &x_re, &x_im)
                .expect("GPU ACA H-matrix matvec");
            let (re_bad, im_bad, max_diff) = bitexact_report(&gpu, &cpu);
            assert_eq!(
                (re_bad, im_bad),
                (0, 0),
                "{label} adjoint={adjoint} n={n}: {re_bad} re / {im_bad} im components differ from \
                 the CPU reference (max |diff| = {max_diff:e})"
            );
            eprintln!(
                "ACA bit-exact {label} adjoint={adjoint} n={n}: {} blocks, {} block entries, \
                 {} near entries, max |diff| = {max_diff:.3e}",
                plan.block_count,
                plan.entry_start.last().copied().unwrap_or(0),
                plan.near_start.last().copied().unwrap_or(0),
            );
        }
    }

    #[test]
    fn cuda_aca_hmatrix_matches_cpu_bit_exactly_on_sphere_and_head() {
        // 2048 elements / 16 kHz is the measured ACA operator (`AcaHMatrix` docs):
        // 840 blocks, ranks up to 32, so this exercises multi-level block ordering.
        aca_bitexact_case(&TriangleMesh::sphere(0.0875, 4), 16_000.0, "sphere");
        aca_bitexact_case(
            &TriangleMesh::procedural_head_with_pinnae(0.0875, 3),
            8_000.0,
            "head",
        );
    }

    #[test]
    fn cuda_aca_dropped_block_sabotage_fails_bitexact_parity_then_reverts() {
        let Some(rt) = shared_cuda_runtime_or_skip(
            "cuda_aca_dropped_block_sabotage_fails_bitexact_parity_then_reverts",
        ) else {
            return;
        };
        let solver = FmmBemSolver::new(&TriangleMesh::sphere(0.0875, 3)).expect("FMM-BEM solver");
        let k = 2.0 * PI * 16_000.0 / 344.85;
        let aca = solver.build_aca_operator(k, &AcaParams::default());
        let n = aca.len();
        let x = probe_vector(n, 1.1);
        let x_re: Vec<f64> = x.iter().map(|c| c.re).collect();
        let x_im: Vec<f64> = x.iter().map(|c| c.im).collect();
        let cpu = aca.apply(&x, false);

        // Applied sabotage: drop block 0 from the device plan; parity must fail.
        let sabotaged = aca.build_cuda_plan_with_sabotage(false, Some(0));
        let gpu_bad = rt
            .run_aca_matvec(&sabotaged, &x_re, &x_im)
            .expect("sabotaged GPU ACA matvec");
        let (re_bad, im_bad, max_diff) = bitexact_report(&gpu_bad, &cpu);
        assert!(
            re_bad + im_bad > 0 && max_diff > 0.0,
            "SABOTAGE FAILED: block 0 was dropped from the device plan but the GPU result \
             still matched the CPU bit for bit"
        );
        eprintln!(
            "ACA sabotage (block 0 dropped): {re_bad} re / {im_bad} im mismatches, \
             max |diff| = {max_diff:.3e}"
        );

        // Reverted: the clean plan must reproduce the CPU result exactly again.
        let clean = aca.build_cuda_plan(false);
        let gpu_ok = rt
            .run_aca_matvec(&clean, &x_re, &x_im)
            .expect("clean GPU ACA matvec");
        let (re_bad, im_bad, max_diff) = bitexact_report(&gpu_ok, &cpu);
        assert_eq!(
            (re_bad, im_bad),
            (0, 0),
            "after reverting the sabotage: {re_bad} re / {im_bad} im components differ from CPU \
             (max |diff| = {max_diff:e})"
        );

        // Positive control: a single perturbed factor (one mantissa bit) must also be
        // detected, so the bit-exact equality above is not vacuous.
        let mut perturbed = aca.build_cuda_plan(false);
        let factor = perturbed
            .apply_factor_re
            .first_mut()
            .expect("ACA plan has at least one apply factor");
        *factor = f64::from_bits(factor.to_bits() ^ (1u64 << 40));
        let gpu_pert = rt
            .run_aca_matvec(&perturbed, &x_re, &x_im)
            .expect("perturbed GPU ACA matvec");
        let (re_bad, im_bad, max_diff) = bitexact_report(&gpu_pert, &cpu);
        assert!(
            re_bad + im_bad > 0 && max_diff > 0.0,
            "POSITIVE CONTROL FAILED: one perturbed ACA factor still matched the CPU bit for bit"
        );
        eprintln!(
            "ACA positive control (one factor bit flipped): {re_bad} re / {im_bad} im \
             mismatches, max |diff| = {max_diff:.3e}"
        );
    }

    #[test]
    fn cuda_aca_solve_records_the_gpu_kernel_and_no_cpu_fallback() {
        let Some(_rt) = shared_cuda_runtime_or_skip(
            "cuda_aca_solve_records_the_gpu_kernel_and_no_cpu_fallback",
        ) else {
            return;
        };
        let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let solver = FmmBemSolver::new(&head).expect("FMM-BEM solver");
        let c = 344.85;
        let r_src = sph_to_cart(30.0, 0.0, 2.0);
        let (hrtfs, choice) = solver.solve_reciprocal_hrtfs_impl(
            8_000.0,
            c,
            &[r_src],
            solver.left_ear_elem,
            true,
            &BemOperatorPolicy::default(),
            None,
            true,
            1e-12,
            120,
            None,
            None,
        );
        assert_eq!(choice.operator, BemOperator::AcaHMatrix);
        assert!(!hrtfs.is_empty());

        // End-to-end: the policy-selected ACA solve must be bit-identical on CPU and GPU,
        // not just the individual matvec.
        let (cpu_hrtfs, cpu_choice) = solver.solve_reciprocal_hrtfs_impl(
            8_000.0,
            c,
            &[r_src],
            solver.left_ear_elem,
            true,
            &BemOperatorPolicy::default(),
            None,
            false,
            1e-12,
            120,
            None,
            None,
        );
        assert_eq!(cpu_choice.operator, BemOperator::AcaHMatrix);
        let (cpu, gpu) = (cpu_hrtfs[0], hrtfs[0]);
        assert_eq!(
            (gpu.re.to_bits(), gpu.im.to_bits()),
            (cpu.re.to_bits(), cpu.im.to_bits()),
            "policy-selected ACA reciprocal solve CPU vs GPU differs: cpu={cpu:?} gpu={gpu:?}"
        );

        let report = crate::cuda_report::summary();
        let aca_lines: Vec<&String> = report
            .lines
            .iter()
            .filter(|l| l.contains("stage bem-aca:"))
            .collect();
        assert!(
            !aca_lines.is_empty(),
            "no bem-aca stage line was recorded: {:?}",
            report.lines
        );
        let gpu_line = aca_lines
            .iter()
            .find(|l| l.contains(": GPU "))
            .unwrap_or_else(|| panic!("no GPU bem-aca stage line: {aca_lines:?}"));
        assert!(
            gpu_line.contains("abras_bem_aca_apply"),
            "GPU stage line does not name the ACA kernel: {gpu_line}"
        );
        assert!(
            !aca_lines.iter().any(|l| l.contains("CPU fallback")),
            "ACA solve reported a CPU fallback: {aca_lines:?}"
        );
        eprintln!("ACA stage: {gpu_line}");

        // Strengthened failure-stage leg: force the ACA device apply to fail and
        // require the fallback to be recorded under "bem-aca", never the generic
        // dense matvec stage. Sabotage (`ABRAS_SABOTAGE_BEM_ACA_FAILURE_MISSTAGE=1`)
        // records it under "bem-matvec" and turns this red.
        let (_, aca_cpu_before) = crate::cuda_report::stage_counts("bem-aca");
        let (_, mv_cpu_before) = crate::cuda_report::stage_counts("bem-matvec");
        BEM_ACA_APPLY_FORCE_ERROR.with(|c| c.set(true));
        let (_forced, forced_choice) = solver.solve_reciprocal_hrtfs_impl(
            8_000.0,
            c,
            &[r_src],
            solver.left_ear_elem,
            true,
            &BemOperatorPolicy::default(),
            None,
            true,
            1e-6,
            40,
            None,
            None,
        );
        BEM_ACA_APPLY_FORCE_ERROR.with(|c| c.set(false));
        assert_eq!(forced_choice.operator, BemOperator::AcaHMatrix);
        let (_, aca_cpu_after) = crate::cuda_report::stage_counts("bem-aca");
        let (_, mv_cpu_after) = crate::cuda_report::stage_counts("bem-matvec");
        assert!(
            aca_cpu_after > aca_cpu_before,
            "a failed ACA apply was not recorded under the ACA stage \
             (bem-aca CPU fallbacks {aca_cpu_before} -> {aca_cpu_after}); \
             ABRAS_SABOTAGE_BEM_ACA_FAILURE_MISSTAGE must be unset"
        );
        assert_eq!(
            mv_cpu_after, mv_cpu_before,
            "a failed ACA apply was misfiled under the generic matvec stage \
             (bem-matvec CPU fallbacks {mv_cpu_before} -> {mv_cpu_after})"
        );
    }

    /// One measured row of the device-GMRES table: CPU solve, the old host-GMRES GPU
    /// solve (pinned on this thread), and the device-resident solve, followed by the
    /// HRTF difference of each GPU engine against the CPU reference.
    fn device_gmres_bench_row(
        solver: &FmmBemSolver,
        name: &str,
        f_hz: f64,
        c: f64,
        dirs: &[[f64; 3]],
        operator: BemOperator,
    ) {
        let n = solver.elements.len();
        let policy = BemOperatorPolicy::default();
        // The device engine is opt-in; enable it for both GPU legs (the host leg is
        // pinned by `set_bem_force_host_gmres`).
        set_bem_device_gmres_enabled(true);
        let run = |use_cuda: bool, force_host: bool| -> (Vec<Complex>, GmresReport, f64) {
            set_bem_force_host_gmres(force_host);
            let mut rep = GmresReport::default();
            let t = std::time::Instant::now();
            let (h, _choice) = solver.solve_reciprocal_hrtfs_impl(
                f_hz,
                c,
                dirs,
                solver.left_ear_elem,
                true,
                &policy,
                Some(operator),
                use_cuda,
                1e-12,
                120,
                None,
                Some(&mut rep),
            );
            let ms = t.elapsed().as_secs_f64() * 1e3;
            set_bem_force_host_gmres(false);
            (h, rep, ms)
        };
        // Warm each engine once so the timed calls exclude runtime/operator-built
        // first-touch costs (the shared runtime itself is already initialized).
        let _ = run(false, false);
        let _ = run(true, true);
        let _ = run(true, false);

        let solves_before = bem_device_gmres_solves();
        let (h_cpu, rep_cpu, cpu_ms) = run(false, false);
        let (h_host, rep_host, host_ms) = run(true, true);
        let (h_dev, rep_dev, dev_ms) = run(true, false);
        // Restore the default (host-loop) selection for any later test sharing
        // this worker thread; the counter assertion below still sees the run.
        set_bem_device_gmres_enabled(false);
        assert!(
            bem_device_gmres_solves() > solves_before,
            "case={name}: the device-resident GMRES did not run, so the device column \
             would silently measure the host loop"
        );
        let max_dh = |a: &[Complex], b: &[Complex]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| x.sub(*y).norm())
                .fold(0.0_f64, f64::max)
        };
        let rel = h_dev
            .iter()
            .zip(&h_cpu)
            .map(|(a, b)| a.sub(*b).norm_sq())
            .sum::<f64>()
            .sqrt()
            / h_cpu
                .iter()
                .map(|c| c.norm_sq())
                .sum::<f64>()
                .sqrt()
                .max(1e-30);
        let dh_host = max_dh(&h_host, &h_cpu);
        let dh_dev = max_dh(&h_dev, &h_cpu);
        // The benchmark is also the only check that drives the fused MGS at
        // n > 512 (the 8192-element sphere selects the 16-slot instantiation),
        // so the measured row must be numerically sound, not just printed.
        assert!(
            rel < 1e-10,
            "case={name},n={n}: device-resident GMRES vs CPU rel = {rel:e} >= 1e-10 \
             (max |dh| = {dh_dev:e}); the fused multi-slot MGS path diverged"
        );
        println!(
            "case={name},n={n},f_hz={f_hz:.0},operator={},cpu_ms={cpu_ms:.1},\
             gpu_host_ms={host_ms:.1},gpu_device_ms={dev_ms:.1},\
             iters_cpu={},iters_host={},iters_device={},\
             max_abs_dh_host={dh_host:.3e},max_abs_dh_device={dh_dev:.3e},rel_device={rel:.3e}",
            operator.label(),
            rep_cpu.iterations,
            rep_host.iterations,
            rep_dev.iterations,
        );
    }

    /// Measured CPU vs old host-GMRES GPU vs device-GMRES table for
    /// `CUDA_PERF_PLAN` §3 Part A. Not part of the default suite (it runs full CPU
    /// BEM solves):
    /// `ABRAS_REQUIRE_CUDA_TESTS=1 cargo test --release -p abras-core --features cuda \
    ///  --lib bem::cuda_bem_parity_tests::cuda_device_gmres_benchmark \
    ///  -- --ignored --nocapture` (under the CUDA GPU lock).
    #[test]
    #[ignore = "measurement; release + GPU lock + --ignored --nocapture"]
    fn cuda_device_gmres_benchmark() {
        let Some(_rt) = shared_cuda_runtime_or_skip("cuda_device_gmres_benchmark") else {
            return;
        };
        let c = 344.85;
        let dirs: Vec<[f64; 3]> = (0..4)
            .map(|i| sph_to_cart(30.0, i as f64 * 90.0, 1.5))
            .collect();
        println!("DEVICE-GMRES TABLE (cpu=host loop, host=old GPU-loop, device=new GPU-resident)");
        let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let head_solver = FmmBemSolver::new(&head).expect("head solver");
        for f in [2_500.0_f64, 16_000.0] {
            device_gmres_bench_row(&head_solver, "head", f, c, &dirs, BemOperator::FmmDipoleP1);
        }
        // The 8192-element sphere is the large-n regime the plan calls out (B3).
        let sphere = TriangleMesh::sphere(0.0875, 5);
        let sphere_solver = FmmBemSolver::new(&sphere).expect("8192-element sphere solver");
        device_gmres_bench_row(
            &sphere_solver,
            "sphere8192",
            2_500.0,
            c,
            &dirs,
            BemOperator::FmmDipoleP1,
        );
    }

    /// W2-E end-to-end dense solve: one `DenseExact` reciprocal solve per row,
    /// best-of-5, with the dense matrix filled on the host (env unset) or assembled
    /// on the device (`ABRAS_BEM_DEVICE_ASSEMBLY=1`). Run once per env state:
    /// `ABRAS_REQUIRE_CUDA_TESTS=1 cargo test --release -p abras-core --features cuda
    ///  --lib bem::cuda_bem_parity_tests::cuda_dense_assembly_solve_bench --
    ///  --ignored --nocapture` under the CUDA GPU lock.
    #[test]
    #[ignore = "measurement; release + GPU lock + --ignored --nocapture; run with ABRAS_BEM_DEVICE_ASSEMBLY unset and =1"]
    fn cuda_dense_assembly_solve_bench() {
        let Some(_rt) = shared_cuda_runtime_or_skip("cuda_dense_assembly_solve_bench") else {
            return;
        };
        let c = 344.85;
        let dirs: Vec<[f64; 3]> = (0..4)
            .map(|i| sph_to_cart(30.0, i as f64 * 90.0, 1.5))
            .collect();
        let policy = BemOperatorPolicy::default();
        for (name, mesh) in [
            ("sphere128", TriangleMesh::sphere(0.0875, 2)),
            (
                "head512",
                TriangleMesh::procedural_head_with_pinnae(0.0875, 3),
            ),
        ] {
            let solver = FmmBemSolver::new(&mesh).expect("BEM solver");
            let n = solver.elements.len();
            let run = || {
                let mut rep = GmresReport::default();
                let t = std::time::Instant::now();
                let (h, choice) = solver.solve_reciprocal_hrtfs_impl(
                    2_500.0,
                    c,
                    &dirs,
                    solver.left_ear_elem,
                    true,
                    &policy,
                    Some(BemOperator::DenseExact),
                    true,
                    1e-12,
                    120,
                    None,
                    Some(&mut rep),
                );
                let ms = t.elapsed().as_secs_f64() * 1e3;
                assert_eq!(choice.operator, BemOperator::DenseExact);
                (h, rep, ms)
            };
            // Warm-up: runtime, module load, allocator first touch; not timed.
            let _ = run();
            let mut samples = Vec::with_capacity(5);
            let mut iters = 0;
            for _ in 0..5 {
                let (_h, rep, ms) = run();
                samples.push(ms);
                iters = rep.iterations;
            }
            samples.sort_by(|a, b| a.partial_cmp(b).expect("finite timings"));
            println!(
                "dense-solve name={name} n={n} device_assembly={} cpu_best_ms={:.1} \
                 cpu_median_ms={:.1} iters={iters}",
                bem_device_assembly_enabled(),
                samples[0],
                samples[2]
            );
        }
    }

    /// Distance in ULPs between two finite `f64` values (monotonic bit key, so
    /// `+0.0`/`-0.0` compare equal and the sign boundary is handled).
    fn ulp_diff(a: f64, b: f64) -> u64 {
        fn key(x: f64) -> i64 {
            let bits = x.to_bits() as i64;
            if bits < 0 { i64::MIN - bits } else { bits }
        }
        if a == b {
            return 0;
        }
        if !a.is_finite() || !b.is_finite() {
            return u64::MAX;
        }
        (key(a) - key(b)).unsigned_abs()
    }

    /// W2-E-2 RHS kernels: the device green fill + CHIEF accumulation must match
    /// `solve_direct_hrtf`'s host RHS within 4 ULP. The device trig is the
    /// Cody-Waite + fdlibm path (<= 1 ULP vs glibc on the BEM envelope); every
    /// other operation is the CPU's ordered intrinsic.
    ///
    /// These kernels are deliberately not wired into `solve_direct_hrtf` (its only
    /// callers are `abras-verify`); this test drives them through `BemRhsGpu`.
    ///
    /// Sabotage legs (each must turn the ULP gate red):
    /// `ABRAS_SABOTAGE_BEM_RHS_DROP_CHIEF=1` (skip the CHIEF accumulation) and
    /// `ABRAS_SABOTAGE_BEM_RHS_OFFSET=1` (perturb `k` by 1e-12).
    #[test]
    fn cuda_bem_rhs_green_max_ulp() {
        let Some(_rt) = shared_cuda_runtime_or_skip("cuda_bem_rhs_green_max_ulp") else {
            return;
        };
        let gpu = abras_cuda::bem_rhs::BemRhsGpu::shared().expect("bem_rhs module");
        let drop_chief = sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_RHS_DROP_CHIEF")
                .ok()
                .as_deref(),
        );
        let offset = sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_RHS_OFFSET")
                .ok()
                .as_deref(),
        );
        let c = 344.85;
        for (label, mesh) in [
            ("sphere128", TriangleMesh::sphere(0.0875, 2)),
            (
                "head512",
                TriangleMesh::procedural_head_with_pinnae(0.0875, 3),
            ),
        ] {
            let solver = FmmBemSolver::new(&mesh).expect("FMM-BEM solver");
            let n = solver.elements.len();
            let mut centroids = Vec::with_capacity(3 * n);
            for e in &solver.elements {
                centroids.extend_from_slice(&e.centroid);
            }
            for f_hz in [2_500.0_f64, 8_000.0] {
                let k = 2.0 * PI * f_hz / c;
                let r_src = sph_to_cart(35.0, 20.0, 1.4);
                let alpha = solver.chief_alpha(k);
                let chief_mat = if alpha > 0.0 {
                    solver.chief_matrix(k)
                } else {
                    Vec::new()
                };
                // Host reference: exactly `solve_direct_hrtf`'s construction.
                let mut rhs_cpu: Vec<Complex> = solver
                    .elements
                    .iter()
                    .map(|e| helmholtz_green(k, e.centroid, r_src))
                    .collect();
                let mut g_re = Vec::new();
                let mut g_im = Vec::new();
                let mut mat_re = Vec::new();
                let mut mat_im = Vec::new();
                if alpha > 0.0 {
                    for (m, &xm) in solver.chief_points.iter().enumerate() {
                        let g_int = helmholtz_green(k, xm, r_src).scale(alpha);
                        g_re.push(g_int.re);
                        g_im.push(g_int.im);
                        for (j, &cmj) in chief_mat[m].iter().enumerate() {
                            rhs_cpu[j] = rhs_cpu[j].add(cmj.conj().mul(g_int));
                        }
                        for cmj in &chief_mat[m] {
                            mat_re.push(cmj.re);
                            mat_im.push(cmj.im);
                        }
                    }
                }
                let chief = if alpha > 0.0 && !drop_chief {
                    Some(abras_cuda::bem_rhs::BemChiefRhs {
                        mat_re: &mat_re,
                        mat_im: &mat_im,
                        g_re: &g_re,
                        g_im: &g_im,
                    })
                } else {
                    None
                };
                let k_dev = if offset { k + 1e-12 } else { k };
                let (dev_re, dev_im) = gpu
                    .green_rhs_with_chief(&centroids, k_dev, r_src, chief)
                    .expect("device RHS");
                // The entry ULP count is not a valid gate here: green =
                // trig(kr) * inv has an *absolute* trig error bound (~2 ULP of a
                // value in [-1, 1], i.e. <= 2.3e-16) and entries pass through zero
                // (sin near a multiple of pi), where the same absolute delta is
                // arbitrarily many ULPs of a tiny entry (measured: 64 ULP on a
                // 1.4e-17 absolute delta). The equivalent, well-posed gate is the
                // absolute bound scaled by that entry's inv = 1/(4*pi*r), with a
                // 2x margin over the theoretical 2-ULP trig difference.
                assert_eq!(dev_re.len(), n);
                let mut worst_ratio = 0.0_f64;
                let mut max_abs = 0.0_f64;
                let mut max_ulp = 0u64;
                for (j, ((&r, &i), cpu)) in dev_re.iter().zip(&dev_im).zip(&rhs_cpu).enumerate() {
                    let d = (r - cpu.re).abs().max((i - cpu.im).abs());
                    let inv = 1.0
                        / (4.0
                            * PI
                            * v3_norm(v3_sub(solver.elements[j].centroid, r_src)).max(1e-12));
                    worst_ratio = worst_ratio.max(d / (4.5e-16 * inv));
                    max_abs = max_abs.max(d);
                    max_ulp = max_ulp.max(ulp_diff(r, cpu.re)).max(ulp_diff(i, cpu.im));
                }
                assert!(
                    worst_ratio <= 1.0,
                    "{label} f={f_hz:.0} Hz: device RHS |Δ| = {max_abs:e} exceeds the \
                     2-ULP trig bound x2 margin (worst ratio {worst_ratio:.3e} > 1, \
                     diagnostic max_ulp={max_ulp}), alpha={alpha}, n_chief={}",
                    g_re.len()
                );
                eprintln!(
                    "bem_rhs fill: {label} n={n} f={f_hz:.0} Hz alpha={alpha} \
                     n_chief={} max_abs={max_abs:.3e} bound_ratio={worst_ratio:.3e} \
                     max_ulp(diagnostic)={max_ulp}",
                    g_re.len()
                );
            }
        }
    }

    /// W2-E-2 projection: the device `sum_j q_j G(y_j, r_src) + sum_m w_m G(x_m, r_src)`
    /// tree reduction must match the host ascending loop within a relative 1e-12
    /// (absolute floor 1e-6, because `acc` passes through HRTF notches where the
    /// relative error is unbounded). The CPU order is the reference; the device
    /// association is the documented tolerance.
    ///
    /// Sabotage legs (each must turn the gate red):
    /// `ABRAS_SABOTAGE_BEM_PROJ_DROP_CHIEF=1` (drop the CHIEF terms) and
    /// `ABRAS_SABOTAGE_BEM_PROJ_SCALE=1` (scale `q[0]` by 1 + 1e-9).
    #[test]
    fn cuda_bem_rhs_projection_matches_cpu() {
        let Some(_rt) = shared_cuda_runtime_or_skip("cuda_bem_rhs_projection_matches_cpu") else {
            return;
        };
        let gpu = abras_cuda::bem_rhs::BemRhsGpu::shared().expect("bem_rhs module");
        let drop_chief = sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_PROJ_DROP_CHIEF")
                .ok()
                .as_deref(),
        );
        let scale = sabotage_flag_value(
            std::env::var("ABRAS_SABOTAGE_BEM_PROJ_SCALE")
                .ok()
                .as_deref(),
        );
        let c = 344.85;
        let sources: Vec<[f64; 3]> = (0..16)
            .map(|i| sph_to_cart(30.0, i as f64 * 22.5, 1.4))
            .collect();
        for (label, mesh) in [
            ("sphere128", TriangleMesh::sphere(0.0875, 2)),
            (
                "head512",
                TriangleMesh::procedural_head_with_pinnae(0.0875, 3),
            ),
        ] {
            let solver = FmmBemSolver::new(&mesh).expect("FMM-BEM solver");
            let n = solver.elements.len();
            let mut centroids = Vec::with_capacity(3 * n);
            for e in &solver.elements {
                centroids.extend_from_slice(&e.centroid);
            }
            let mut src = Vec::with_capacity(3 * sources.len());
            for s in &sources {
                src.extend_from_slice(s);
            }
            for f_hz in [2_500.0_f64, 8_000.0] {
                let k = 2.0 * PI * f_hz / c;
                let alpha = solver.chief_alpha(k);
                let chief_mat = if alpha > 0.0 {
                    solver.chief_matrix(k)
                } else {
                    Vec::new()
                };
                let mut q = probe_vector(n, 0.31);
                // Host reference: the exact `solve_reciprocal_hrtfs_impl` loop.
                let chief_weights: Vec<Complex> = if alpha > 0.0 {
                    chief_mat
                        .iter()
                        .map(|row| {
                            let mut acc = Complex::ZERO;
                            for (j, &cmj) in row.iter().enumerate() {
                                acc = acc.add(cmj.conj().mul(q[j]));
                            }
                            acc.scale(alpha)
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let hrtfs_cpu: Vec<Complex> = sources
                    .iter()
                    .map(|&r_src| {
                        let mut acc = Complex::ZERO;
                        for (j, ej) in solver.elements.iter().enumerate() {
                            acc = acc.add(q[j].mul(helmholtz_green(k, ej.centroid, r_src)));
                        }
                        for (m, &xm) in solver.chief_points.iter().enumerate() {
                            if let Some(&wm) = chief_weights.get(m) {
                                acc = acc.add(wm.mul(helmholtz_green(k, xm, r_src)));
                            }
                        }
                        let g_ref = helmholtz_green(k, [0.0, 0.0, 0.0], r_src);
                        c_div(acc, g_ref)
                    })
                    .collect();

                let mut mat_re = Vec::new();
                let mut mat_im = Vec::new();
                let mut points = Vec::new();
                if alpha > 0.0 {
                    for (m, &xm) in solver.chief_points.iter().enumerate() {
                        points.extend_from_slice(&xm);
                        for cmj in &chief_mat[m] {
                            mat_re.push(cmj.re);
                            mat_im.push(cmj.im);
                        }
                    }
                }
                let use_chief = alpha > 0.0 && !drop_chief;
                if scale {
                    q[0] = q[0].scale(1.0 + 1e-9);
                }
                let q_re: Vec<f64> = q.iter().map(|x| x.re).collect();
                let q_im: Vec<f64> = q.iter().map(|x| x.im).collect();
                let chief = if use_chief {
                    Some(abras_cuda::bem_rhs::BemChiefArgs {
                        points: &points,
                        mat_re: &mat_re,
                        mat_im: &mat_im,
                        alpha,
                    })
                } else {
                    None
                };
                let args = abras_cuda::bem_rhs::BemRhsArgs {
                    n,
                    centroids: &centroids,
                    k,
                    q_re: &q_re,
                    q_im: &q_im,
                    chief,
                    sources: &src,
                };
                let (dev_re, dev_im) = gpu.project(&args).expect("device projection");
                let mut max_rel = 0.0_f64;
                for (i, cpu) in hrtfs_cpu.iter().enumerate() {
                    let dev = Complex::new(dev_re[i], dev_im[i]);
                    let rel = dev.sub(*cpu).norm() / cpu.norm().max(1e-6);
                    max_rel = max_rel.max(rel);
                }
                assert!(
                    max_rel < 1e-12,
                    "{label} f={f_hz:.0} Hz: device projection max relative |Δ| = \
                     {max_rel:e} >= 1e-12 (sources={}, alpha={alpha}, n_chief={})",
                    sources.len(),
                    if use_chief { points.len() / 3 } else { 0 }
                );
                eprintln!(
                    "bem_rhs project: {label} n={n} f={f_hz:.0} Hz sources={} \
                     alpha={alpha} max_rel={max_rel:.3e}",
                    sources.len()
                );
            }
        }
    }

    /// W2-E-2 end-to-end: `ABRAS_BEM_DEVICE_RHS=1` must change only where the
    /// reciprocal projection runs, not the solve it feeds. Both legs pin the dense
    /// exact operator so the comparison isolates the projection; the thread-local
    /// counter proves the device path was entered instead of falling back.
    #[test]
    fn cuda_bem_device_rhs_end_to_end_matches_host() {
        let Some(_rt) = shared_cuda_runtime_or_skip("cuda_bem_device_rhs_end_to_end_matches_host")
        else {
            return;
        };
        set_bem_device_rhs_enabled(true);
        let mesh = TriangleMesh::procedural_head_with_pinnae(0.0875, 2);
        let solver = FmmBemSolver::new_with_cuda(&mesh, true).expect("cuda solver");
        let c = 344.85;
        let f_hz = 8_000.0;
        let sources: Vec<[f64; 3]> = (0..16)
            .map(|i| sph_to_cart(30.0, i as f64 * 22.5, 1.4))
            .collect();
        let cpu = solver.solve_reciprocal_hrtfs_with_operator(
            f_hz,
            c,
            &sources,
            solver.left_ear_elem,
            BemOperator::DenseExact,
            false,
        );
        let before = bem_device_rhs_projections();
        let gpu = solver.solve_reciprocal_hrtfs_with_operator(
            f_hz,
            c,
            &sources,
            solver.left_ear_elem,
            BemOperator::DenseExact,
            true,
        );
        set_bem_device_rhs_enabled(false);
        assert!(
            bem_device_rhs_projections() > before,
            "the device reciprocal projection did not run (silent CPU fallback): the \
             parity check would only compare the CPU against itself"
        );
        let mut max_rel = 0.0_f64;
        for (i, cpu_h) in cpu.iter().enumerate() {
            max_rel = max_rel.max(gpu[i].sub(*cpu_h).norm() / cpu_h.norm().max(1e-6));
        }
        assert!(
            max_rel < 1e-10,
            "reciprocal HRTFs diverge with the device projection on: max relative \
             |Δ| = {max_rel:e} >= 1e-10 (n={}, sources={})",
            solver.elements.len(),
            sources.len()
        );
        eprintln!(
            "bem_rhs end-to-end: n={} f={f_hz:.0} Hz sources={} max_rel={max_rel:.3e}",
            solver.elements.len(),
            sources.len()
        );
    }

    /// Relative L2 difference `||a - b|| / ||b||` of two complex vectors.
    fn rel_l2(a: &[Complex], b: &[Complex]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| x.sub(*y).norm_sq())
            .sum::<f64>()
            .sqrt()
            / b.iter().map(|c| c.norm_sq()).sum::<f64>().sqrt().max(1e-30)
    }

    /// Forward-mode device GMRES: the reciprocal HRTF path always solves the
    /// adjoint system ([`FmmBemSolver::solve_reciprocal_hrtfs_impl`] passes
    /// `adjoint = true`), so the forward operator orientation would otherwise
    /// reach only the host loop. Solve the forward system `(0.5 I - K) q = e_ear`
    /// on the same p=1 FMM operator with CUDA off and with the device engine
    /// pinned on; the device solve must match the CPU reference.
    ///
    /// Sabotage leg: `ABRAS_SABOTAGE_BEM_DEVICE_GMRES=1` drops the first update
    /// term (`GpuGmresSabotage::DropFirstUpdateTerm`) and turns this test red.
    #[test]
    fn cuda_device_gmres_forward_solve_matches_the_cpu_reference() {
        let Some(_rt) = shared_cuda_runtime_or_skip(
            "cuda_device_gmres_forward_solve_matches_the_cpu_reference",
        ) else {
            return;
        };
        set_bem_device_gmres_enabled(true);
        let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let solver = FmmBemSolver::new(&head).expect("FMM-BEM solver");
        let n = solver.elements.len();
        assert!(n > 192, "the FMM path needs an FMM-sized mesh, got n={n}");
        let k = 2.0 * PI * 2_500.0 / 344.85;
        let mut rhs = vec![Complex::ZERO; n];
        rhs[solver.left_ear_elem] = Complex::ONE;
        let policy = BemOperatorPolicy::default();
        let solves_before = bem_device_gmres_solves();
        let (cpu, cpu_choice) = solver.solve_gmres_with_chief_cuda_impl(
            k,
            &rhs,
            false,
            true,
            1e-12,
            120,
            0.0,
            &[],
            false,
            &policy,
            Some(BemOperator::FmmDipoleP1),
            None,
        );
        let (dev, dev_choice) = solver.solve_gmres_with_chief_cuda_impl(
            k,
            &rhs,
            false,
            true,
            1e-12,
            120,
            0.0,
            &[],
            true,
            &policy,
            Some(BemOperator::FmmDipoleP1),
            None,
        );
        set_bem_device_gmres_enabled(false);
        assert_eq!(cpu_choice.operator, BemOperator::FmmDipoleP1);
        assert_eq!(dev_choice.operator, BemOperator::FmmDipoleP1);
        assert!(
            bem_device_gmres_solves() > solves_before,
            "the device-resident GMRES did not run for the forward solve (silent CPU \
             fallback): the parity check would compare the CPU against itself"
        );
        let rel = rel_l2(&dev, &cpu);
        assert!(
            rel < 1e-10,
            "forward device GMRES n={n}: rel |device - cpu| = {rel:e} >= 1e-10 \
             (forward orientation diverged from the host loop)"
        );
        eprintln!("device GMRES forward solve n={n}: rel |device - cpu| = {rel:.3e}");
    }

    /// Every device-GMRES eligibility exclusion, pinned one leg at a time: the
    /// device engine must stay out of the solve and the host loop must carry it.
    /// Two thread-local counters are the observables, so a concurrently running
    /// test cannot perturb them: the device-attempt counter moves when an excluded
    /// call wrongly reaches the entry point (the zero-cap leg is caught here —
    /// the device solver rejects it before solving), and the device-solve counter
    /// moves when one wrongly completes.
    ///
    /// Sabotage legs: `ABRAS_SABOTAGE_BEM_GMRES_ELIGIBILITY=1` forces the whole
    /// gate open (the not-opted-in, ACA and host-pin legs then reach the device
    /// entry point); `ABRAS_SABOTAGE_BEM_GMRES_ELIGIBLE_ZERO_CAP=1` drops only
    /// the iteration-cap clause (the zero-cap leg then reaches it). Each turns
    /// this test red.
    #[test]
    fn cuda_device_gmres_eligibility_exclusions_keep_the_host_loop() {
        let Some(_rt) = shared_cuda_runtime_or_skip(
            "cuda_device_gmres_eligibility_exclusions_keep_the_host_loop",
        ) else {
            return;
        };
        let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let solver = FmmBemSolver::new(&head).expect("FMM-BEM solver");
        let n = solver.elements.len();
        assert!(n > 192);
        let mut rhs = vec![Complex::ZERO; n];
        rhs[solver.left_ear_elem] = Complex::ONE;
        let policy = BemOperatorPolicy::default();
        let low_k = 2.0 * PI * 2_500.0 / 344.85;
        let high_k = 2.0 * PI * 8_000.0 / 344.85;

        // One solve: `(choice, report, device solves entered, device entry attempts)`.
        // The CHIEF term mirrors `solve_reciprocal_hrtfs_impl`, so each leg solves
        // the production system for its frequency rather than an unregularized one.
        let run = |k: f64,
                   use_cuda: bool,
                   max_iters: usize,
                   forced: Option<BemOperator>,
                   pol: &BemOperatorPolicy|
         -> (BemOperatorChoice, GmresReport, u64, u64) {
            let alpha = solver.chief_alpha(k);
            let chief_mat = if alpha > 0.0 {
                solver.chief_matrix(k)
            } else {
                Vec::new()
            };
            let solves_before = bem_device_gmres_solves();
            let attempts_before = bem_device_gmres_attempts();
            let mut rep = GmresReport::default();
            let (_x, choice) = solver.solve_gmres_with_chief_cuda_impl(
                k,
                &rhs,
                true,
                true,
                1e-12,
                max_iters,
                alpha,
                &chief_mat,
                use_cuda,
                pol,
                forced,
                Some(&mut rep),
            );
            let solves_after = bem_device_gmres_solves();
            let attempts_after = bem_device_gmres_attempts();
            (
                choice,
                rep,
                solves_after - solves_before,
                attempts_after - attempts_before,
            )
        };

        // 1. Not opted in: `ABRAS_BEM_DEVICE_GMRES` / the thread pin is off.
        set_bem_device_gmres_enabled(false);
        let (choice, rep, entered, attempts) =
            run(low_k, true, 120, Some(BemOperator::FmmDipoleP1), &policy);
        assert_eq!(choice.operator, BemOperator::FmmDipoleP1);
        assert_eq!(
            attempts, 0,
            "the device GMRES entry point ran while the engine was not opted in"
        );
        assert_eq!(entered, 0);
        assert!(
            rep.iterations > 0,
            "the host loop must have solved the excluded system"
        );

        // 2. Zero iteration cap: no device call at all.
        set_bem_device_gmres_enabled(true);
        let (choice, rep, entered, attempts) =
            run(low_k, true, 0, Some(BemOperator::FmmDipoleP1), &policy);
        assert_eq!(choice.operator, BemOperator::FmmDipoleP1);
        assert_eq!(
            attempts, 0,
            "a zero-cap solve reached the device GMRES entry point; the iteration-cap \
             exclusion must keep it on the host"
        );
        assert_eq!(entered, 0);
        assert_eq!(rep.iterations, 0);

        // 3. ACA H-matrix operator: its bit-exact CPU/GPU contract requires the host
        //    loop even though a device ACA operator exists.
        let (choice, rep, entered, attempts) = run(high_k, true, 120, None, &policy);
        assert_eq!(
            choice.operator,
            BemOperator::AcaHMatrix,
            "the ACA leg must actually select the ACA operator"
        );
        assert_eq!(
            attempts, 0,
            "the device GMRES entry point ran on the ACA H-matrix operator, whose \
             bit-exact CPU/GPU contract requires the host loop"
        );
        assert_eq!(entered, 0);
        assert!(
            rep.iterations > 0,
            "the host loop must have solved the ACA system"
        );

        // 4. Host-GMRES pin (test-only benchmark switch).
        set_bem_force_host_gmres(true);
        let (choice, rep, entered, attempts) =
            run(low_k, true, 120, Some(BemOperator::FmmDipoleP1), &policy);
        set_bem_force_host_gmres(false);
        assert_eq!(choice.operator, BemOperator::FmmDipoleP1);
        assert_eq!(
            attempts, 0,
            "the device GMRES entry point ran despite the host-GMRES pin"
        );
        assert_eq!(entered, 0);
        assert!(
            rep.iterations > 0,
            "the host loop must have solved the pinned system"
        );

        // 5. No device operator built (`use_cuda = false`).
        let (choice, rep, entered, attempts) =
            run(low_k, false, 120, Some(BemOperator::FmmDipoleP1), &policy);
        assert_eq!(choice.operator, BemOperator::FmmDipoleP1);
        assert_eq!(
            attempts, 0,
            "the device GMRES entry point ran without a device-resident operator"
        );
        assert_eq!(entered, 0);
        assert!(
            rep.iterations > 0,
            "the host loop must have solved the CPU-only system"
        );
        set_bem_device_gmres_enabled(false);
    }

    /// End-to-end solve above the fused-MGS capacity: the fused kernel covers
    /// `n <= 8192` (16 slots), so a 8200-element mesh — the 8192-element sphere
    /// plus an 8-face disjoint shell — drives the per-row dot / subtract / norm
    /// orthogonalization in a full solver. Both engines solve the same p=1 FMM
    /// system; the device result must match the CPU reference.
    ///
    /// Sabotage leg: `ABRAS_SABOTAGE_BEM_DEVICE_GMRES=1` drops the first update
    /// term (`GpuGmresSabotage::DropFirstUpdateTerm`) and turns this test red; the
    /// per-row basis-offset invariant itself is pinned red at the kernel level by
    /// `abras_cuda::tests::per_row_mgs_offsets_match_the_host_reference_above_8192`
    /// under `ABRAS_SABOTAGE_GMRES_PER_ROW_OFFSET=1`.
    #[test]
    fn cuda_device_gmres_per_row_mgs_above_8192_matches_the_cpu_reference() {
        let Some(_rt) = shared_cuda_runtime_or_skip(
            "cuda_device_gmres_per_row_mgs_above_8192_matches_the_cpu_reference",
        ) else {
            return;
        };
        set_bem_device_gmres_enabled(true);
        let mut mesh = TriangleMesh::sphere(0.0875, 5);
        let bump = TriangleMesh::sphere(0.02, 0);
        let offset = mesh.vertices.len();
        mesh.vertices
            .extend(bump.vertices.iter().map(|v| [v[0] + 0.30, v[1], v[2]]));
        mesh.faces.extend(
            bump.faces
                .iter()
                .map(|&[a, b, c]| [a + offset, b + offset, c + offset]),
        );
        assert!(
            mesh.stats(343.0).is_watertight,
            "the two-shell fixture must be watertight"
        );
        let solver = FmmBemSolver::new(&mesh).expect("8200-element FMM-BEM solver");
        let n = solver.elements.len();
        assert!(n > 8192, "the per-row MGS path needs n > 8192, got n={n}");
        let k = 2.0 * PI * 2_500.0 / 344.85;
        let mut rhs = vec![Complex::ZERO; n];
        rhs[solver.left_ear_elem] = Complex::ONE;
        let policy = BemOperatorPolicy::default();
        let solves_before = bem_device_gmres_solves();
        let (cpu, cpu_choice) = solver.solve_gmres_with_chief_cuda_impl(
            k,
            &rhs,
            true,
            true,
            1e-12,
            120,
            0.0,
            &[],
            false,
            &policy,
            Some(BemOperator::FmmDipoleP1),
            None,
        );
        let (dev, dev_choice) = solver.solve_gmres_with_chief_cuda_impl(
            k,
            &rhs,
            true,
            true,
            1e-12,
            120,
            0.0,
            &[],
            true,
            &policy,
            Some(BemOperator::FmmDipoleP1),
            None,
        );
        set_bem_device_gmres_enabled(false);
        assert_eq!(cpu_choice.operator, BemOperator::FmmDipoleP1);
        assert_eq!(dev_choice.operator, BemOperator::FmmDipoleP1);
        assert!(
            bem_device_gmres_solves() > solves_before,
            "the device-resident GMRES did not run at n={n} (silent CPU fallback): \
             the per-row MGS path would only be compared against itself"
        );
        let rel = rel_l2(&dev, &cpu);
        assert!(
            rel < 1e-10,
            "per-row device GMRES n={n}: rel |device - cpu| = {rel:e} >= 1e-10 \
             (the per-row dot/subtract offsets diverged from the host loop)"
        );
        eprintln!("device GMRES per-row MGS n={n}: rel |device - cpu| = {rel:.3e}");
    }
}
