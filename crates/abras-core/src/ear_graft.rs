//! Ear-to-skull grafting for personalized BEM heads.
//!
//! A photogrammetry session reconstructs one pinna at a time: the two ears are
//! scanned in separate metric cubes and neither is a head, so neither can be
//! handed to [`FmmBemSolver`] on its own. This module fuses them onto an
//! anthropometric ellipsoid skull:
//!
//! 1. the skull is [`TriangleMesh::sphere`]`(1, 4)` scaled to the HUTUBS
//!    semi-axes `(x3/2, x1/2, x2/2)` — depth, width, height in cm — in the BEM
//!    frame (`+x` front, `+y` left, `+z` up);
//! 2. each pinna is rigidly mapped from its own [`SagittalHeadFrame`] onto the
//!    skull's (lateral, superior, anterior) axes. In plane it is translated so
//!    the concha-cavum landmark lands on the skull ear centre (`x5` behind and
//!    `x4` below the head origin), and laterally so the medial-most vertex of
//!    the attachment rim sits [`EAR_RIM_SINK_M`] inside the ellipsoid;
//! 3. the three surfaces are concatenated and repaired with the generalized
//!    winding number at the `w = 0.5` iso-surface, which turns the two open
//!    pinna patches into one closed manifold solid;
//! 4. the fused solid is remeshed with a two-band sizing field — the pinna
//!    footprints at the 0.8 mm floor, the cranium at the 8 mm acoustic bound —
//!    and [`FmmBemSolver::new`] is constructed, so a caller cannot accidentally
//!    solve an open, non-manifold or over-budget mesh.
//!
//! The right ear's fitted frame has its `z = x * y` axis pointing posteriorly,
//! so its anterior target is `-x`; mapping the right anterior onto `+x`
//! mirrors the pinna. The pinna face winding is fixed by the generalized
//! winding number at a medially offset probe point, not by
//! [`TriangleMesh::orient_outward`], whose signed-volume test is unreliable on
//! open patches.
//!
//! Sabotage (`cfg(test)` only): `ABRAS_SABOTAGE_EAR_GRAFT=nograft` returns the
//! raw concatenation without the winding repair, `=offset` translates both ears
//! by `+x1/2`, `=mirror` maps the right ear's anterior axis onto `+x`, and
//! `=sink` moves both ears 30 mm medially. The reader is compiled out of
//! production builds — a shipped binary always grafts with [`Sabotage::None`] —
//! and each value makes its named contract test fail.

use std::collections::{HashMap, HashSet};

use crate::bem::{
    AdaptiveRemeshParams, FmmBemSolver, TriangleMesh,
    adaptive_acoustic_remesh_with_sizing_and_budget, generalized_winding_number, v3_add, v3_scale,
    v3_sub, watertight_winding_repair,
};
use crate::error::{Error, Result};
use crate::scan::{EAR_LANDMARK_NAMES, EarLandmarkCloud, SagittalHeadFrame};

/// Default winding-number repair grid for [`graft_ears_to_skull`] (`96^3`).
///
/// This equals the ceiling [`watertight_winding_repair`] accepts
/// ([`crate::bem::REPAIR_MAX_GRID`]); the shared constant is deliberately not
/// raised for grafting.
pub const EAR_GRAFT_DEFAULT_GRID: usize = 96;

/// Index of the concha-cavum landmark in [`EAR_LANDMARK_NAMES`], the
/// anthropometric anchor of the in-plane ear translation.
pub const EAR_GRAFT_CONCHA_LANDMARK: usize = 9;

/// HUTUBS `x5`: the skull ear centre sits this far posterior to the head
/// origin, in meters.
pub const EAR_CENTRE_BACK_M: f64 = 3.9e-3;

/// HUTUBS `x4`: the skull ear centre sits this far below the head origin, in
/// meters.
pub const EAR_CENTRE_DOWN_M: f64 = 2.7e-3;

/// How far the medial-most attachment-rim vertex sits inside the skull, in
/// meters. Deep enough to fuse the open rim into the skull without burying the
/// concha bowl.
pub const EAR_RIM_SINK_M: f64 = 2.0e-3;

/// Required minimum lateral clearance of the pinna's lateral extreme outside
/// the ellipsoid, in meters. Below this the skull has swallowed the pinna.
pub const EAR_MIN_LATERAL_EXCESS_M: f64 = 2.0e-3;

/// Acoustic edge bound used for the post-graft remesh, in meters.
///
/// `8 mm` is the roadmap recipe's skull band. The pinna footprints are refined
/// to [`AdaptiveRemeshParams::min_edge_m`] (`0.8 mm`) by the graft's region
/// sizing field, reproducing the 0.8 mm ears / 8 mm skull split (~9k faces on
/// the synthetic fixture, ~18-20k on a HUTUBS pinna).
pub const EAR_GRAFT_ACOUSTIC_EDGE_M: f64 = 8.0e-3;

/// Margin beyond the placed landmark extent that still counts as pinna
/// footprint for the remesh sizing field, in meters.
pub const EAR_GRAFT_FOOTPRINT_MARGIN_M: f64 = 3.0e-3;

/// Speed of sound used for the fused-mesh diagnostics, matching `bem.rs`.
pub const EAR_GRAFT_SPEED_OF_SOUND_M_S: f64 = 344.8;

/// Distance the orientation probe is moved medially from the concha landmark,
/// in meters.
const EAR_ORIENT_PROBE_M: f64 = 3.0e-3;

/// Extra medial displacement applied by the `=sink` sabotage leg, in meters.
const EAR_SINK_SABOTAGE_M: f64 = 30.0e-3;

/// One ear's scanned pinna patch plus the anthropometric data needed to place
/// it on the skull.
#[derive(Debug, Clone)]
pub struct EarGraft {
    /// Open pinna surface in the scan's world frame (meters). The face winding
    /// need not be consistent: [`place_ear`] fixes it from the winding sign.
    pub mesh: TriangleMesh,
    /// The 11 triangulated pinna landmarks in the same world frame.
    pub landmarks: EarLandmarkCloud,
    /// The fitted sagittal head frame for this ear.
    pub frame: SagittalHeadFrame,
}

/// Test-only perturbation of the graft pipeline, read once from
/// `ABRAS_SABOTAGE_EAR_GRAFT` in `cfg(test)` builds only. Production compiles
/// the reader out: [`sabotage`] returns [`Sabotage::None`] unconditionally, so
/// a shipped binary cannot be perturbed by an environment variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sabotage {
    None,
    NoGraft,
    Offset,
    Mirror,
    Sink,
}

/// Parse the four documented values; exact match only.
///
/// `1`/`true`, case variants and padded text are rejected, so a profiler or
/// gate that exports every sabotage switch as `0`/`1` cannot perturb the graft.
/// Red legs: `ABRAS_SABOTAGE_EAR_GRAFT=mirror` turns
/// `placement_preserves_pinna_chirality` red, `=nograft` turns
/// `graft_fuses_into_one_watertight_genus_zero_solid` red.
#[cfg(test)]
fn sabotage_from(value: Option<&str>) -> Sabotage {
    match value {
        Some("nograft") => Sabotage::NoGraft,
        Some("offset") => Sabotage::Offset,
        Some("mirror") => Sabotage::Mirror,
        Some("sink") => Sabotage::Sink,
        _ => Sabotage::None,
    }
}

#[cfg(test)]
fn sabotage() -> Sabotage {
    static FLAG: std::sync::OnceLock<Sabotage> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_from(std::env::var("ABRAS_SABOTAGE_EAR_GRAFT").ok().as_deref()))
}

#[cfg(not(test))]
#[inline]
fn sabotage() -> Sabotage {
    Sabotage::None
}

/// Anatomical side of a placed pinna.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EarSide {
    Left,
    Right,
}

impl EarSide {
    /// Skull-frame direction out of the pinna plane (`+y` left, `-y` right).
    fn lateral(self) -> [f64; 3] {
        match self {
            Self::Left => [0.0, 1.0, 0.0],
            Self::Right => [0.0, -1.0, 0.0],
        }
    }

    /// Skull-frame superior direction (`+z` up).
    fn superior(self) -> [f64; 3] {
        [0.0, 0.0, 1.0]
    }

    /// Skull-frame anterior target of the ear frame's third axis.
    ///
    /// The fitted `z = x * y` axis is anterior for a left ear and posterior for
    /// a right ear, so the right target is `-x`; mapping it onto `+x` mirrors
    /// the pinna.
    fn anterior(self, sabotage: Sabotage) -> [f64; 3] {
        if self == Self::Right && sabotage != Sabotage::Mirror {
            [-1.0, 0.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        }
    }
}

/// A pinna after placement in the skull frame, before fusion.
struct PlacedEar {
    /// Oriented pinna patch in skull coordinates.
    mesh: TriangleMesh,
    /// Landmark positions in skull coordinates.
    points: [Option<[f64; 3]>; 11],
    /// Signed lateral clearance of the most lateral vertex (positive = outside).
    lateral_clearance_m: f64,
}

/// The fused watertight head plus the in-plane pinna footprints that drive the
/// remesh sizing field.
struct FusedEars {
    /// One closed genus-0 solid: skull and both pinnae after the winding repair.
    mesh: TriangleMesh,
    /// Per ear `(cx, cz, radius)` in the skull frame, for the region sizing field.
    ear_footprints: [[f64; 3]; 2],
}

/// Graft two separately scanned pinnae onto an anthropometric ellipsoid skull
/// and return the watertight, acoustically remeshed BEM head.
///
/// `x1_cm`, `x2_cm`, `x3_cm` are the HUTUBS Table 2 head width, height and
/// depth in **centimetres** (e.g. `16.8`, `20.96`, `21.3`). The skull is an
/// ellipsoid with semi-axes `(x3/2, x1/2, x2/2)` cm in the BEM frame; the ears
/// are placed with the concha on the skull ear centre and fused by
/// [`watertight_winding_repair`] on a [`EAR_GRAFT_DEFAULT_GRID`] grid.
///
/// Returns an error when a concha landmark is missing, when the ellipsoid
/// swallows a pinna, or when the fused surface is not one closed genus-0
/// solid — never a silently degraded mesh.
pub fn graft_ears_to_skull(
    left: &EarGraft,
    right: &EarGraft,
    x1_cm: f64,
    x2_cm: f64,
    x3_cm: f64,
) -> Result<TriangleMesh> {
    graft_ears_to_skull_with_grid(left, right, x1_cm, x2_cm, x3_cm, EAR_GRAFT_DEFAULT_GRID)
}

/// [`graft_ears_to_skull`] with an explicit winding-repair grid resolution.
///
/// `grid_res` is clamped by [`watertight_winding_repair`] to `8..=96`; finer
/// grids resolve the concha bowl at a cubic cost.
pub fn graft_ears_to_skull_with_grid(
    left: &EarGraft,
    right: &EarGraft,
    x1_cm: f64,
    x2_cm: f64,
    x3_cm: f64,
    grid_res: usize,
) -> Result<TriangleMesh> {
    let sabotage = sabotage();
    let fused = fuse_ears_to_skull(left, right, x1_cm, x2_cm, x3_cm, grid_res, sabotage)?;

    // Stage 4b analog: acoustic remesh within the shared face budget, then the
    // in-memory FMM-BEM handoff. The stock curvature field is not used here:
    // the winding repair's marching-tetrahedra faceting is ~500 1/m of
    // curvature noise, which the feature test reads as pinna and refines about
    // half the cranium to 0.8 mm (measured: 82 702 faces at grid 48, 149 242 at
    // grid 96). The graft knows where the pinnae are, so a two-band region field
    // — footprint at the 0.8 mm floor, cranium at the 8 mm acoustic bound —
    // reproduces the roadmap recipe deterministically. The 60 degree feature
    // angle is likewise calibrated for smooth inputs; voxel stair-steps exceed
    // it and lock every affected vertex against collapse (measured: 111 144 ->
    // 53 108 faces, budget miss), while the pinna footprint is already pinned
    // at 0.8 mm by the region field, so only near-perpendicular folds need
    // protection. A budget miss is an explicit error, never a silently clamped
    // target.
    let params = AdaptiveRemeshParams {
        feature_angle_deg: 120.0,
        ..AdaptiveRemeshParams::default()
    };
    let footprints = fused.ear_footprints;
    let region = |p: [f64; 3]| -> Option<f64> {
        for [cx, cz, radius] in footprints {
            let dx = p[0] - cx;
            let dz = p[2] - cz;
            if dx * dx + dz * dz <= radius * radius {
                return Some(params.min_edge_m);
            }
        }
        Some(params.max_edge_m.min(EAR_GRAFT_ACOUSTIC_EDGE_M))
    };
    let (conditioned, report) = adaptive_acoustic_remesh_with_sizing_and_budget(
        &fused.mesh,
        EAR_GRAFT_ACOUSTIC_EDGE_M,
        params,
        &region,
    );
    if !report.target_met {
        return Err(Error::msg(format!(
            "ear graft: the fused head did not meet the {:.1} mm acoustic edge bound within \
             the {} face budget ({} faces after remeshing); the pinna footprint is too large \
             for the budget",
            EAR_GRAFT_ACOUSTIC_EDGE_M * 1e3,
            report.requested_max_faces,
            report.achieved_faces
        )));
    }
    FmmBemSolver::new(&conditioned)?;
    Ok(conditioned)
}

/// Place both ears, concatenate them with the skull and repair the open
/// patches into one watertight solid. Returns the fused solid and the ear
/// footprints before remeshing.
#[allow(clippy::too_many_arguments)]
fn fuse_ears_to_skull(
    left: &EarGraft,
    right: &EarGraft,
    x1_cm: f64,
    x2_cm: f64,
    x3_cm: f64,
    grid_res: usize,
    sabotage: Sabotage,
) -> Result<FusedEars> {
    let semi = skull_semi_axes(x1_cm, x2_cm, x3_cm)?;
    let skull = ellipsoid_skull(semi);
    let left_placed = place_ear(left, EarSide::Left, semi, x1_cm, sabotage)?;
    let right_placed = place_ear(right, EarSide::Right, semi, x1_cm, sabotage)?;
    let ear_footprints = [
        ear_footprint(&left_placed, EarSide::Left)?,
        ear_footprint(&right_placed, EarSide::Right)?,
    ];
    let raw = concat_meshes(&[skull, left_placed.mesh, right_placed.mesh]);

    let fused = if sabotage == Sabotage::NoGraft {
        raw
    } else {
        watertight_winding_repair(&raw, grid_res)
    };

    let stats = fused.stats(EAR_GRAFT_SPEED_OF_SOUND_M_S);
    if !stats.is_watertight {
        return Err(Error::msg(format!(
            "ear graft: the fused surface is not watertight ({} boundary edge(s)); the pinna \
             rims did not merge into the skull (lateral clearance: left {:.3} mm, right \
             {:.3} mm; rim sink {:.1} mm)",
            stats.boundary_edges,
            left_placed.lateral_clearance_m * 1e3,
            right_placed.lateral_clearance_m * 1e3,
            EAR_RIM_SINK_M * 1e3
        )));
    }
    let chi = euler_characteristic(&fused);
    if chi != 2 {
        return Err(Error::msg(format!(
            "ear graft: the fused surface has Euler characteristic {chi}, expected 2 for one \
             closed genus-0 solid (V={}, F={})",
            fused.vertices.len(),
            fused.faces.len()
        )));
    }
    Ok(FusedEars {
        mesh: fused,
        ear_footprints,
    })
}

/// Rigidly place one pinna on the skull ellipsoid.
///
/// The ear frame's lateral/superior/anterior coordinates are mapped onto the
/// skull's axes, the concha-cavum landmark is translated in `(x, z)` onto the
/// skull ear centre, and the ear is shifted laterally until the medial-most
/// attachment-rim vertex sits [`EAR_RIM_SINK_M`] inside the ellipsoid. The
/// patch winding is flipped when the medial orientation probe is negative.
fn place_ear(
    ear: &EarGraft,
    side: EarSide,
    semi: [f64; 3],
    x1_cm: f64,
    sabotage: Sabotage,
) -> Result<PlacedEar> {
    let concha = ear.landmarks.points[EAR_GRAFT_CONCHA_LANDMARK].ok_or_else(|| {
        Error::msg(format!(
            "ear graft: the `{}` landmark (index {EAR_GRAFT_CONCHA_LANDMARK}) did not \
             triangulate, so the {side:?} ear has no anthropometric anchor",
            EAR_LANDMARK_NAMES[EAR_GRAFT_CONCHA_LANDMARK]
        ))
    })?;
    let concha_head = ear.frame.to_head(concha);
    let lateral = side.lateral();
    let superior = side.superior();
    let anterior = side.anterior(sabotage);

    // In-plane (x, z): the concha lands on the skull ear centre, which sits x5
    // behind (+x is anterior) and x4 below the head origin.
    let mut tx = -EAR_CENTRE_BACK_M - concha_head[2] * anterior[0];
    let tz = -EAR_CENTRE_DOWN_M - concha_head[1] * superior[2];
    if sabotage == Sabotage::Offset {
        tx += x1_cm * 0.005;
    }

    let map = |q: [f64; 3], lateral_shift: f64| -> [f64; 3] {
        let p = [tx, 0.0, tz];
        let p = v3_add(p, v3_scale(lateral, q[0] + lateral_shift));
        let p = v3_add(p, v3_scale(superior, q[1]));
        v3_add(p, v3_scale(anterior, q[2]))
    };

    let head_points: Vec<[f64; 3]> = ear
        .mesh
        .vertices
        .iter()
        .map(|&v| ear.frame.to_head(v))
        .collect();
    let unshifted: Vec<[f64; 3]> = head_points.iter().map(|&q| map(q, 0.0)).collect();

    // Lateral placement: the medial-most point of the open attachment rim goes
    // EAR_RIM_SINK_M inside the ellipsoid, so the winding repair fuses the rim
    // into the skull while the concha bowl stays outside.
    let boundary = boundary_vertices(&ear.mesh);
    let has_boundary = boundary.iter().any(|&b| b);
    let mut min_clearance = f64::INFINITY;
    for (i, &p) in unshifted.iter().enumerate() {
        if has_boundary && !boundary[i] {
            continue;
        }
        if let Some(clearance) = lateral_clearance(semi, p) {
            min_clearance = min_clearance.min(clearance);
        }
    }
    if !min_clearance.is_finite() {
        // No rim vertex projects into the ellipsoid cross-section; fall back to
        // the whole patch so a wildly misplaced ear still fails with a reason.
        for &p in &unshifted {
            if let Some(clearance) = lateral_clearance(semi, p) {
                min_clearance = min_clearance.min(clearance);
            }
        }
    }
    if !min_clearance.is_finite() {
        return Err(Error::msg(format!(
            "ear graft: the {side:?} pinna does not overlap the skull ellipsoid's lateral \
             surface (x1 = {x1_cm} cm)"
        )));
    }
    let mut lateral_shift = -EAR_RIM_SINK_M - min_clearance;
    if sabotage == Sabotage::Sink {
        lateral_shift -= EAR_SINK_SABOTAGE_M;
    }
    let placed: Vec<[f64; 3]> = head_points.iter().map(|&q| map(q, lateral_shift)).collect();

    // The lateral extreme must stay outside the ellipsoid; otherwise a too-wide
    // skull has swallowed the pinna and the graft would be a smooth bump.
    let lateral_clearance_m = placed
        .iter()
        .filter_map(|&p| lateral_clearance(semi, p))
        .fold(f64::NEG_INFINITY, f64::max);
    if lateral_clearance_m.is_nan() || lateral_clearance_m < EAR_MIN_LATERAL_EXCESS_M {
        return Err(Error::msg(format!(
            "ear graft: the {side:?} pinna's lateral extreme is {:.3} mm outside the skull \
             ellipsoid, below the required {:.1} mm; x1 = {x1_cm} cm is too large and the \
             ellipsoid swallows the ear",
            lateral_clearance_m * 1e3,
            EAR_MIN_LATERAL_EXCESS_M * 1e3
        )));
    }

    let mut mesh = TriangleMesh {
        vertices: placed,
        faces: ear.mesh.faces.clone(),
    };
    // Orientation probe: a point just medial of the concha sits behind the
    // outward pinna normal, so an outward-oriented patch reports positive
    // winding there. A negative sign means the patch is inside-out.
    let concha_placed = map(concha_head, lateral_shift);
    let probe = v3_sub(concha_placed, v3_scale(lateral, EAR_ORIENT_PROBE_M));
    let winding = generalized_winding_number(&mesh, probe);
    if winding.abs() < 1e-6 {
        return Err(Error::msg(format!(
            "ear graft: the {side:?} pinna's orientation probe is degenerate (solid angle \
             {winding:.3e}); the patch is too small or too far from the concha landmark"
        )));
    }
    if winding < 0.0 {
        for face in &mut mesh.faces {
            face.swap(1, 2);
        }
    }

    let mut points = [None; 11];
    for (i, point) in ear.landmarks.points.iter().enumerate() {
        points[i] = point.map(|p| map(ear.frame.to_head(p), lateral_shift));
    }
    Ok(PlacedEar {
        mesh,
        points,
        lateral_clearance_m,
    })
}

/// In-plane `(cx, cz, radius)` footprint of one placed pinna in the skull
/// frame.
///
/// The centre is the placed concha landmark — the translation target — and the
/// radius covers the farthest landmark plus [`EAR_GRAFT_FOOTPRINT_MARGIN_M`],
/// so the remesh's `min_edge_m` band follows the actual pinna extent instead of
/// a constant guess. When the ear carries no landmark beyond the concha, the
/// scanned surface extent is used instead.
fn ear_footprint(placed: &PlacedEar, side: EarSide) -> Result<[f64; 3]> {
    let concha = placed.points[EAR_GRAFT_CONCHA_LANDMARK].ok_or_else(|| {
        Error::msg(format!(
            "ear graft: the {side:?} pinna lost its concha landmark before fusion"
        ))
    })?;
    let in_plane = |p: [f64; 3]| ((p[0] - concha[0]).powi(2) + (p[2] - concha[2]).powi(2)).sqrt();
    let mut radius = placed
        .points
        .iter()
        .flatten()
        .map(|&p| in_plane(p))
        .fold(0.0_f64, f64::max);
    if radius <= 0.0 {
        radius = placed
            .mesh
            .vertices
            .iter()
            .map(|&p| in_plane(p))
            .fold(0.0_f64, f64::max);
    }
    Ok([concha[0], concha[2], radius + EAR_GRAFT_FOOTPRINT_MARGIN_M])
}

/// Plausible HUTUBS head-dimension envelope, in centimetres.
///
/// These dimensions are centimetres, while the CLI flags are millimetres: a missed `/10`
/// arrives here as e.g. `x1 = 162` and would build a 10x skull. The envelope catches any such
/// unit slip without rejecting a real head — the 96-subject fixture spans 13.5-17.0 cm (x1),
/// 18.3-23.4 cm (x2) and 17.9-22.1 cm (x3).
const HEAD_DIMENSION_CM_RANGE: (f64, f64) = (5.0, 40.0);

/// HUTUBS head dimensions (cm) to the skull ellipsoid's semi-axes in meters:
/// `(x3/2, x1/2, x2/2)` — depth, width, height.
fn skull_semi_axes(x1_cm: f64, x2_cm: f64, x3_cm: f64) -> Result<[f64; 3]> {
    let (lo, hi) = HEAD_DIMENSION_CM_RANGE;
    for (name, value) in [("x1", x1_cm), ("x2", x2_cm), ("x3", x3_cm)] {
        if !(value.is_finite() && (lo..=hi).contains(&value)) {
            return Err(Error::msg(format!(
                "ear graft: HUTUBS head {name} = {value} cm is outside the plausible \
                 {lo:.0}..={hi:.0} cm envelope; these dimensions are centimetres — a \
                 millimetre value such as 162 would build a 10x skull"
            )));
        }
    }
    Ok([x3_cm * 5e-3, x1_cm * 5e-3, x2_cm * 5e-3])
}

/// Pinna-free ellipsoid skull in the BEM frame, outward-oriented.
fn ellipsoid_skull(semi: [f64; 3]) -> TriangleMesh {
    let mut mesh = TriangleMesh::sphere(1.0, 4);
    for v in &mut mesh.vertices {
        v[0] *= semi[0];
        v[1] *= semi[1];
        v[2] *= semi[2];
    }
    mesh
}

/// Half the ellipsoid's lateral extent at `(x, z)`, or `None` when `(x, z)`
/// lies outside the ellipse cross-section.
fn ellipsoid_half_width(semi: [f64; 3], x: f64, z: f64) -> Option<f64> {
    let q = 1.0 - (x / semi[0]).powi(2) - (z / semi[2]).powi(2);
    (q > 0.0).then(|| semi[1] * q.sqrt())
}

/// Signed distance of `p` from the ellipsoid along the lateral direction at its
/// own `(x, z)`: positive outside, negative inside.
fn lateral_clearance(semi: [f64; 3], p: [f64; 3]) -> Option<f64> {
    ellipsoid_half_width(semi, p[0], p[2]).map(|half_width| p[1].abs() - half_width)
}

/// Vertices incident to an edge used by exactly one face (the open patch rim).
fn boundary_vertices(mesh: &TriangleMesh) -> Vec<bool> {
    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
    for &[a, b, c] in &mesh.faces {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *edge_counts.entry((u.min(v), u.max(v))).or_insert(0) += 1;
        }
    }
    let mut flags = vec![false; mesh.vertices.len()];
    for (&(u, v), &count) in &edge_counts {
        if count == 1 {
            flags[u] = true;
            flags[v] = true;
        }
    }
    flags
}

/// Concatenate meshes without merging vertices (the winding repair only reads
/// faces, and the pinna rims are deliberately disjoint from the skull mesh).
fn concat_meshes(meshes: &[TriangleMesh]) -> TriangleMesh {
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    for mesh in meshes {
        let base = vertices.len();
        vertices.extend_from_slice(&mesh.vertices);
        faces.extend(
            mesh.faces
                .iter()
                .map(|face| [face[0] + base, face[1] + base, face[2] + base]),
        );
    }
    TriangleMesh { vertices, faces }
}

/// Euler characteristic `V - E + F`, with each undirected edge counted once.
fn euler_characteristic(mesh: &TriangleMesh) -> i64 {
    let mut edges: HashSet<(usize, usize)> = HashSet::new();
    for &[a, b, c] in &mesh.faces {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            edges.insert((u.min(v), u.max(v)));
        }
    }
    mesh.vertices.len() as i64 - edges.len() as i64 + mesh.faces.len() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// HUTUBS Table 2 dimensions of the recorded capture (cm).
    const X1: f64 = 16.8;
    const X2: f64 = 20.96;
    const X3: f64 = 21.3;

    /// A non-trivial proper rotation, so the fixture exercises the frame
    /// transform instead of the identity.
    fn frame_rotation() -> [[f64; 3]; 3] {
        let (s, c) = 0.37_f64.sin_cos();
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
    }

    fn frame_origin() -> [f64; 3] {
        [0.012, -0.008, 0.021]
    }

    /// Frame coordinates -> scan world coordinates: `p = origin + R^T q`.
    fn to_world(q: [f64; 3]) -> [f64; 3] {
        let rot = frame_rotation();
        let mut p = frame_origin();
        for (axis, coordinate) in rot.iter().zip(q) {
            p = v3_add(p, v3_scale(*axis, coordinate));
        }
        p
    }

    /// The 11 landmarks in frame coordinates. The right ear's fitted third axis
    /// points posteriorly, so anatomical anterior is `-q_ant` there.
    fn landmark_q(side: EarSide) -> [Option<[f64; 3]>; 11] {
        let ant = match side {
            EarSide::Left => 1.0,
            EarSide::Right => -1.0,
        };
        let mut q = [None; 11];
        q[0] = Some([0.004, 0.012, 0.0]); // superaurale
        q[1] = Some([0.004, -0.012, 0.0]); // subaurale
        q[2] = Some([0.004, 0.0, 0.010 * ant]); // preaurale
        q[3] = Some([0.002, 0.002, -0.012 * ant]); // postaurale
        q[6] = Some([0.006, -0.002, 0.004 * ant]); // tragus
        q[9] = Some([0.005, -0.003, 0.0]); // concha cavum
        q
    }

    /// Open hemisphere cap in frame coordinates: dome apex toward `+lat`, open
    /// rim on the `lat = 0` plane. Faces keep the sphere's outward winding.
    fn hemisphere_cap(radius_m: f64, subdivisions: usize) -> TriangleMesh {
        let sphere = TriangleMesh::sphere(1.0, subdivisions);
        let mut used = vec![false; sphere.vertices.len()];
        let mut source_faces = Vec::new();
        for &[a, b, c] in &sphere.faces {
            if sphere.vertices[a][2] >= -1e-12
                && sphere.vertices[b][2] >= -1e-12
                && sphere.vertices[c][2] >= -1e-12
            {
                source_faces.push([a, b, c]);
                used[a] = true;
                used[b] = true;
                used[c] = true;
            }
        }
        let mut remap = vec![usize::MAX; sphere.vertices.len()];
        let mut vertices = Vec::new();
        for (i, &keep) in used.iter().enumerate() {
            if keep {
                remap[i] = vertices.len();
                let [sx, sy, sz] = sphere.vertices[i];
                // Unit-sphere +z becomes lateral, +x superior, +y anterior; the
                // cyclic axis permutation has determinant +1, so the cap stays
                // outward-oriented.
                vertices.push([sz * radius_m, sx * radius_m, sy * radius_m]);
            }
        }
        let faces = source_faces
            .iter()
            .map(|face| [remap[face[0]], remap[face[1]], remap[face[2]]])
            .collect();
        TriangleMesh { vertices, faces }
    }

    fn synthetic_ear(side: EarSide, radius_m: f64, subdivisions: usize, flip: bool) -> EarGraft {
        let cap = hemisphere_cap(radius_m, subdivisions);
        let vertices = cap.vertices.iter().map(|&q| to_world(q)).collect();
        let mut faces = cap.faces;
        if flip {
            for face in &mut faces {
                face.swap(1, 2);
            }
        }
        let mut points = [None; 11];
        let mut scores = [f64::NEG_INFINITY; 11];
        for (i, q) in landmark_q(side).iter().enumerate() {
            if let Some(q) = q {
                points[i] = Some(to_world(*q));
                scores[i] = 1.0;
            }
        }
        EarGraft {
            mesh: TriangleMesh { vertices, faces },
            landmarks: EarLandmarkCloud { points, scores },
            frame: SagittalHeadFrame {
                rot: frame_rotation(),
                origin: frame_origin(),
            },
        }
    }

    fn small_head() -> ([f64; 3], f64, f64, f64) {
        // A compact head keeps the repair grid and the O(n^2) solid-angle
        // assembly cheap; the placement geometry is scale-consistent.
        ([0.065, 0.05, 0.06], 10.0, 12.0, 13.0)
    }

    /// The core takes centimetres; a CLI that forgot the mm -> cm division would hand over
    /// `x1 = 162` and build a 10x skull. The anatomical envelope must reject that, while a
    /// real HUTUBS head still maps to the documented semi-axes.
    #[test]
    fn skull_dimensions_reject_millimetre_values_in_the_centimetre_envelope() {
        for (x1, x2, x3) in [
            (162.0, X2, X3), // width in mm
            (X1, 210.0, X3), // height in mm
            (X1, X2, 200.0), // depth in mm
            (0.162, X2, X3), // width in metres
            (X1, X2, 0.2),   // depth in metres
        ] {
            let err =
                skull_semi_axes(x1, x2, x3).expect_err("a unit-slipped dimension must be rejected");
            assert!(
                err.to_string().contains("centimetres"),
                "the error must name the unit: {err}"
            );
        }

        let semi = skull_semi_axes(X1, X2, X3).expect("a real HUTUBS head");
        assert!((semi[0] - X3 * 5e-3).abs() < 1e-15, "x3/2: {}", semi[0]);
        assert!((semi[1] - X1 * 5e-3).abs() < 1e-15, "x1/2: {}", semi[1]);
        assert!((semi[2] - X2 * 5e-3).abs() < 1e-15, "x2/2: {}", semi[2]);
    }

    #[test]
    fn placement_lands_the_concha_on_the_skull_ear_centre() {
        let semi = skull_semi_axes(X1, X2, X3).expect("HUTUBS dimensions are valid");
        for side in [EarSide::Left, EarSide::Right] {
            let ear = synthetic_ear(side, 0.012, 2, false);
            let placed = place_ear(&ear, side, semi, X1, sabotage()).expect("the pinna must place");
            let concha = placed.points[EAR_GRAFT_CONCHA_LANDMARK].expect("concha landmark");
            let dx = (concha[0] + EAR_CENTRE_BACK_M) * 1e3;
            let dz = (concha[2] + EAR_CENTRE_DOWN_M) * 1e3;
            assert!(
                dx.abs() < 1.0 && dz.abs() < 1.0,
                "{side:?} concha misses the skull ear centre by ({dx:.3}, {dz:.3}) mm"
            );
        }
    }

    #[test]
    fn placement_preserves_pinna_chirality() {
        let semi = skull_semi_axes(X1, X2, X3).expect("HUTUBS dimensions are valid");
        for side in [EarSide::Left, EarSide::Right] {
            let ear = synthetic_ear(side, 0.012, 2, false);
            let placed = place_ear(&ear, side, semi, X1, sabotage()).expect("the pinna must place");
            let superaurale = placed.points[0].expect("superaurale");
            let subaurale = placed.points[1].expect("subaurale");
            let postaurale = placed.points[3].expect("postaurale");
            let tragus = placed.points[6].expect("tragus");
            assert!(
                superaurale[2] > subaurale[2],
                "{side:?} superaurale z {:.4} must be above subaurale z {:.4}",
                superaurale[2],
                subaurale[2]
            );
            assert!(
                postaurale[0] < tragus[0],
                "{side:?} postaurale x {:.4} must be posterior of tragus x {:.4}",
                postaurale[0],
                tragus[0]
            );
        }
    }

    #[test]
    fn placement_keeps_the_lateral_extreme_outside_the_skull() {
        let semi = skull_semi_axes(X1, X2, X3).expect("HUTUBS dimensions are valid");
        for side in [EarSide::Left, EarSide::Right] {
            let ear = synthetic_ear(side, 0.012, 2, false);
            let placed = place_ear(&ear, side, semi, X1, sabotage())
                .expect("the lateral extreme must stay outside the skull");
            assert!(
                placed.lateral_clearance_m >= EAR_MIN_LATERAL_EXCESS_M,
                "{side:?} lateral extreme {:.3} mm outside, need {:.1} mm",
                placed.lateral_clearance_m * 1e3,
                EAR_MIN_LATERAL_EXCESS_M * 1e3
            );
        }
    }

    #[test]
    fn placed_ears_sit_at_the_head_width_half_axis() {
        let semi = skull_semi_axes(X1, X2, X3).expect("HUTUBS dimensions are valid");
        let left = place_ear(
            &synthetic_ear(EarSide::Left, 0.012, 2, false),
            EarSide::Left,
            semi,
            X1,
            sabotage(),
        )
        .expect("left pinna places");
        let right = place_ear(
            &synthetic_ear(EarSide::Right, 0.012, 2, false),
            EarSide::Right,
            semi,
            X1,
            sabotage(),
        )
        .expect("right pinna places");

        // The attachment rim (minimum |y|) should sit near the ellipsoid's
        // lateral half-axis x1/2, less the 2 mm burial.
        let half_width = X1 * 0.005;
        for (side, placed) in [("left", &left), ("right", &right)] {
            let rim = placed
                .mesh
                .vertices
                .iter()
                .map(|v| v[1].abs())
                .fold(f64::INFINITY, f64::min);
            assert!(
                (rim - half_width).abs() < 4.0e-3,
                "{side} rim |y| {:.2} mm is not within 4 mm of x1/2 = {:.2} mm",
                rim * 1e3,
                half_width * 1e3
            );
        }

        // The two pinnae must reach opposite sides of the head, not stack on
        // one side: the lateral extremes differ by more than 0.7 * x1.
        let left_lateral = left
            .mesh
            .vertices
            .iter()
            .map(|v| v[1])
            .fold(f64::NEG_INFINITY, f64::max);
        let right_lateral = right
            .mesh
            .vertices
            .iter()
            .map(|v| v[1])
            .fold(f64::INFINITY, f64::min);
        let span = left_lateral - right_lateral;
        assert!(
            span > 0.7 * X1 * 0.01,
            "pinna lateral extremes span {:.1} mm, need > {:.1} mm",
            span * 1e3,
            0.7 * X1 * 0.01 * 1e3
        );
    }

    #[test]
    fn graft_fuses_into_one_watertight_genus_zero_solid() {
        let (_, x1, x2, x3) = small_head();
        let left = synthetic_ear(EarSide::Left, 0.012, 2, false);
        let right = synthetic_ear(EarSide::Right, 0.012, 2, false);
        let fused = fuse_ears_to_skull(&left, &right, x1, x2, x3, 48, sabotage())
            .expect("the grafted surface must be one closed solid")
            .mesh;
        let stats = fused.stats(EAR_GRAFT_SPEED_OF_SOUND_M_S);
        assert!(
            stats.is_watertight,
            "fused mesh has {} boundary edges",
            stats.boundary_edges
        );
        assert_eq!(
            euler_characteristic(&fused),
            2,
            "fused mesh must be one closed genus-0 solid"
        );
        let (mn, mx) = fused.bounds();
        assert!(
            mx[1] > 0.0 && mn[1] < 0.0,
            "both pinnae must appear on the fused mesh: y in [{:.4}, {:.4}]",
            mn[1],
            mx[1]
        );
    }

    #[test]
    fn grafted_head_remeshes_and_constructs_the_bem_solver() {
        let (_, x1, x2, x3) = small_head();
        let left = synthetic_ear(EarSide::Left, 0.012, 2, false);
        let right = synthetic_ear(EarSide::Right, 0.012, 2, false);
        let mesh = graft_ears_to_skull_with_grid(&left, &right, x1, x2, x3, 96)
            .expect("graft, acoustic remesh and FmmBemSolver construction must all succeed");
        let stats = mesh.stats(EAR_GRAFT_SPEED_OF_SOUND_M_S);
        assert!(
            stats.is_watertight,
            "remeshed graft must stay watertight: {} boundary edges",
            stats.boundary_edges
        );
        assert_eq!(
            euler_characteristic(&mesh),
            2,
            "remeshed graft must stay one closed genus-0 solid"
        );
        let (mn, mx) = mesh.bounds();
        assert!(
            mx[1] > 0.055 && mn[1] < -0.055,
            "both pinnae must survive the remesh: y in [{:.4}, {:.4}]",
            mn[1],
            mx[1]
        );
    }

    #[test]
    fn reversed_ear_patch_is_reoriented_by_the_winding_probe() {
        let semi = skull_semi_axes(X1, X2, X3).expect("HUTUBS dimensions are valid");
        for side in [EarSide::Left, EarSide::Right] {
            let ear = synthetic_ear(side, 0.012, 2, true);
            let placed = place_ear(&ear, side, semi, X1, sabotage()).expect("the pinna must place");
            let concha = placed.points[EAR_GRAFT_CONCHA_LANDMARK].expect("concha landmark");
            let probe = v3_sub(concha, v3_scale(side.lateral(), EAR_ORIENT_PROBE_M));
            let winding = generalized_winding_number(&placed.mesh, probe);
            assert!(
                winding > 0.0,
                "{side:?} ear must end up outward-oriented, probe winding {winding:.4}"
            );
        }
    }

    /// `ABRAS_SABOTAGE_EAR_GRAFT` is an exact-value switch, not a truthiness
    /// flag: only the four documented strings perturb the graft. A profiling
    /// matrix that exports every switch as `0`/`1`, or a typo/case variant,
    /// must leave the placement and fusion untouched.
    #[test]
    fn ear_graft_sabotage_accepts_only_the_four_documented_exact_strings() {
        assert_eq!(sabotage_from(None), Sabotage::None);
        assert_eq!(sabotage_from(Some("")), Sabotage::None);
        assert_eq!(sabotage_from(Some("nograft")), Sabotage::NoGraft);
        assert_eq!(sabotage_from(Some("offset")), Sabotage::Offset);
        assert_eq!(sabotage_from(Some("mirror")), Sabotage::Mirror);
        assert_eq!(sabotage_from(Some("sink")), Sabotage::Sink);
        for rejected in ["0", "1", "true", "Mirror", " mirror", "mirror ", "no-graft"] {
            assert_eq!(
                sabotage_from(Some(rejected)),
                Sabotage::None,
                "{rejected:?} must not perturb the graft"
            );
        }
    }
}
