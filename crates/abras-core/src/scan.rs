//! 4-Stage `abras-scan` Photogrammetry-to-FMM-BEM Pipeline (Pure Rust + Blackwell CUDA).
//!
//! Turns handheld smartphone captures (DNG 1.7 / v7.0 unmerged 50MP `RAW10` + OIS/IMU bursts)
//! directly into a watertight, isotropically remeshed (`h <= lambda_min / 6`), FMM-BEM-ready
//! personalized 3D head & pinna acoustic mesh:
//!
//! - **Stage 1**: Dense skin-proof correlation matching + **square fiducial (AprilTag3/ChArUco-
//!   style outer quad; optional tag36h11 payload decode)** + **Russian Debit Card (GOST R ISO/IEC
//!   7810-2006 ID-1 `85.60 × 53.98 mm`)** metric anchor with `3.18 mm` rounded-corner
//!   tangent-intersection compensation, ISO/IEC 7816-2 contact-chip orientation landmark,
//!   horizontal/vertical support, and automatic card-face privacy masking.
//! - **Stage 2**: **GLOMAP** (Pan et al., ECCV 2024) global `SO(3)` Lie-algebra rotation averaging
//!   and **Rolling-Shutter Bundle Adjustment** (Hedborg et al., CVPR 2012) solving the sparse
//!   **Schur Complement** `(U - W V^-1 W^T) dc = g` on **Ozaki-II CRT FP4 (E2M1 Base-13) → FP64**
//!   with per-frame VCM focus-breathing Tikhonov prior & metric gauge constraints!
//! - **Stage 3**: **Surfel photometric refinement (2DGS/PGSR-inspired)** — oriented planar
//!   surface disks refined by coordinate descent on multi-view photometric variance with
//!   depth-distortion & surface-normal consistency losses, then dense **TSDF** Marching
//!   Tetrahedra surface extraction. This is not the papers' differentiable rasterizer.
//! - **Stage 4**: **Generalized Winding Numbers** (Jacobson et al., SIGGRAPH 2013) watertight
//!   manifold conditioning + **Isotropic Acoustic Remeshing** (`h <= lambda_min / 6`) → direct
//!   in-memory handoff into `crate::bem::FmmBemSolver` without touching disk!

use std::collections::HashMap;
use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::apriltag36h11::{DecodedTag36h11, decode_tag36h11};
use crate::bem::{
    AdaptiveRemeshParams, BemMeshStats, DEFAULT_MAX_REMESH_FACES, FmmBemSolver, RemeshBudgetReport,
    TriangleMesh, extract_isosurface_marching_tetrahedra, try_adaptive_acoustic_remesh_with_budget,
    v3_add, v3_cross, v3_dot, v3_norm, v3_scale, v3_sub, watertight_winding_repair,
};
use crate::blackwell::{CudaTensorPrecision, TensorBackend, ozaki2_crt_gemm_with_cuda_precision};
use crate::burst3d::{
    MAT3_ID, Mat3, estimate_gravity_body0, interpolate_ois_at_scanline, mat3_mul, mat3_transpose,
    mat3_vec, preintegrate_imu_manifold_with_gravity,
    separate_specular_and_micro_depth_tiled_with_rot, separate_specular_and_micro_depth_with_rot,
    so3_exp, so3_log, wronski_oissr_zero_demosaic_fuse,
};
use crate::dng::{
    CfaPattern, ImuAccelSample, ImuGyroSample, OisSample, WarpRectilinearOpcode,
    demosaic_malvar_he_cutler,
};
use crate::error::{Error, Result};

// ============================================================================
// Stage 1: Metric Anchors — Square Fiducial (optional tag36h11 decode) + Payment Card (ISO/IEC 7810 ID-1)
// ============================================================================

/// Exact **ISO/IEC 7810 ID-1** payment-card body dimensions (mm), shared by US CR80, EU
/// ISO/IEC 7810 ID-1 and Russian GOST R ISO/IEC 7810-2006 cards: `85.60 × 53.98 mm`,
/// corner radius `3.18 mm`.
pub const ID1_WIDTH_MM: f64 = 85.60;
pub const ID1_HEIGHT_MM: f64 = 53.98;
pub const ID1_CORNER_RADIUS_MM: f64 = 3.18;
pub const ID1_ASPECT: f64 = ID1_WIDTH_MM / ID1_HEIGHT_MM; // 1.5857725...

/// Maximum relative aspect error of a rectangle hypothesis for the ID-1 card. 0.12 admits the
/// card (1.586) with margin for perspective foreshortening but rejects a 16:9 monitor
/// (1.778 = 12.1% error), whose larger perimeter otherwise wins the edge-support ranking.
pub const CARD_ASPECT_TOLERANCE: f64 = 0.12;

/// Exact **ISO/IEC 7816-2** EMV/NSPK contact chip pad centroid & size (mm from top-left).
pub const ISO7816_CHIP_CENTER_X_MM: f64 = 16.25;
pub const ISO7816_CHIP_CENTER_Y_MM: f64 = 23.89;
pub const ISO7816_CHIP_WIDTH_MM: f64 = 12.00;
pub const ISO7816_CHIP_HEIGHT_MM: f64 = 9.32;

/// Regional payment-card standard labeling the ID-1 body used as the metric anchor.
///
/// US CR80, EU ISO/IEC 7810 ID-1 and Russian GOST R ISO/IEC 7810-2006 cards share the
/// `85.60 × 53.98 mm` ID-1 body and the ISO/IEC 7816-2 contact-chip landmark, so detection
/// and calibration are one code path; the region only names the roster entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CardRegion {
    /// GOST R ISO/IEC 7810-2006 (Russia).
    Russia,
    /// CR80 / ISO/IEC 7810 ID-1 (United States).
    UnitedStates,
    /// ISO/IEC 7810 ID-1 (European Union).
    EuropeanUnion,
}

impl std::fmt::Display for CardRegion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Russia => write!(f, "Russia (GOST R ISO/IEC 7810-2006)"),
            Self::UnitedStates => write!(f, "United States (CR80, ISO/IEC 7810 ID-1)"),
            Self::EuropeanUnion => write!(f, "European Union (ISO/IEC 7810 ID-1)"),
        }
    }
}

/// Metric calibration anchor target type supported by `abras-scan`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum MetricAnchorKind {
    /// Square fiducial board (AprilTag3/ChArUco-style outer quad) of the given outer
    /// black-border side length (mm). The detector fits the four outer edges and, when the
    /// board is a `tag36h11` tag, optionally decodes its payload; the known side length is
    /// what supplies the metric scale either way.
    SquareFiducial { side_mm: f64 },
    /// Payment card (**ISO/IEC 7810 ID-1**, `85.60 × 53.98 mm`, `r = 3.18 mm` rounded-corner
    /// tangent compensation + ISO/IEC 7816-2 chip landmark), horizontal or vertical layout,
    /// with automatic PAN/CVV face privacy masking. The body geometry is identical for US
    /// CR80, EU ISO/IEC 7810 ID-1 and Russian GOST R ISO/IEC 7810-2006 cards; `region` labels
    /// which standard the capture used.
    PaymentCardId1 {
        region: CardRegion,
        vertical_layout: bool,
    },
}

impl std::fmt::Display for MetricAnchorKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SquareFiducial { side_mm } => {
                write!(f, "square fiducial, side {side_mm:.2} mm")
            }
            Self::PaymentCardId1 {
                region,
                vertical_layout,
            } => write!(
                f,
                "ID-1 payment card, {region}, {} layout",
                if *vertical_layout {
                    "vertical"
                } else {
                    "horizontal"
                }
            ),
        }
    }
}

/// Rigid anchor-plane pose in **camera-0 coordinates** (metres).
///
/// A metric card-plane point `(X, Y, 0)` (origin at the TL corner, X along the top edge, Y
/// down the card) maps to camera-0 coordinates as `R * [X, Y, 0]^T + t`. Recovered from the
/// card-plane homography `K^-1 H = lambda * [r1 r2 t]`: the rotation columns are
/// `[r1, r2, r1 x r2]` and `trans` is the camera-frame position of the plane origin. This is
/// the full tilted-plane geometry the SfM gauge needs (not one depth scalar): the plane is
/// `n . (X - t) = 0` with `n = R[:, 2]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CardPose {
    pub rot: [[f64; 3]; 3],
    pub trans: [f64; 3],
}

impl CardPose {
    /// Unit plane normal in camera-0 coordinates (third rotation column).
    pub fn normal(&self) -> [f64; 3] {
        [self.rot[0][2], self.rot[1][2], self.rot[2][2]]
    }

    /// Signed depth of the card plane origin along the plane normal (`n . t`, metres).
    pub fn plane_offset(&self) -> f64 {
        let n = self.normal();
        n[0] * self.trans[0] + n[1] * self.trans[1] + n[2] * self.trans[2]
    }
}

/// Detected metric anchor with sub-pixel sharp corners, scale, and privacy mask bounding box.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedMetricAnchor {
    pub kind: MetricAnchorKind,
    /// Four sub-pixel **virtual sharp** corners `[TL, TR, BR, BL]` in image pixel coordinates.
    /// For ID-1 cards, these are extrapolated from the 4 straight edges to eliminate the
    /// `2.634 mm` (`2.60%`) rounded-corner diagonal bias!
    pub sharp_corners_px: [[f64; 2]; 4],
    /// Exact physical 3D corner coordinates `[TL, TR, BR, BL]` in the anchor plane (`z = 0`, meters).
    pub object_corners_m: [[f64; 3]; 4],
    /// Optional ISO/IEC 7816-2 contact-chip centroid `(u, v)` in pixels resolving 180° ambiguity.
    pub chip_center_px: Option<[f64; 2]>,
    /// Derived physical metric scale at the anchor plane (`meters / pixel`).
    pub meters_per_pixel: f64,
    /// Optional rigid anchor-plane pose in camera-0 coordinates. `Some` when the anchor scale
    /// came from the perspective homography with known intrinsics; enables the contact-patch
    /// metric gauge. `None` (side-length average or synthetic anchors) keeps the legacy
    /// median-depth gauge.
    #[serde(default)]
    pub pose: Option<CardPose>,
    /// Reprojection / aspect-ratio consistency residual (`mm`).
    pub fit_residual_mm: f64,
    /// Whether the interior card face (PAN/name/CVV region) is masked out of feature matching.
    pub privacy_masked: bool,
    /// Optional decoded AprilTag3 `tag36h11` payload (square-fiducial anchors only).
    #[serde(default)]
    pub tag36h11: Option<DecodedTag36h11>,
}

/// Fit a 2D straight line `a*x + b*y + c = 0` (`a^2 + b^2 = 1`) via exact 2×2 covariance
/// eigenvector (total least squares) to a set of sub-pixel edge points.
pub fn fit_line_tls(pts: &[[f64; 2]]) -> Result<[f64; 3]> {
    if pts.len() < 2 {
        return Err(Error::msg("need at least 2 points to fit a straight edge"));
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = pts.iter().map(|p| p[1]).sum::<f64>() / n;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    let mut syy = 0.0_f64;
    for p in pts {
        let dx = p[0] - mx;
        let dy = p[1] - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    // Smallest-eigenvalue eigenvector of 2x2 symmetric matrix [[sxx, sxy], [sxy, syy]]
    let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let nx = -theta.sin();
    let ny = theta.cos();
    // Pick eigenvector corresponding to smaller variance
    let v1 = nx * nx * sxx + 2.0 * nx * ny * sxy + ny * ny * syy;
    let tx = theta.cos();
    let ty = theta.sin();
    let v2 = tx * tx * sxx + 2.0 * tx * ty * sxy + ty * ty * syy;
    let (a, b) = if v1 <= v2 { (nx, ny) } else { (tx, ty) };
    let c = -(a * mx + b * my);
    Ok([a, b, c])
}

/// Robust 2-point RANSAC line fit for card edges, followed by total least squares on the
/// inliers.
///
/// A finger or shadow crossing one side replaces a contiguous stretch of true edge points
/// with a parallel cluster several pixels away; plain TLS splits the difference and tilts the
/// fitted line (measured 4.4 deg for a 20% cluster), which propagates directly into the
/// sharp-corner intersections and the metric scale. 50 deterministic 2-point hypotheses pick
/// the model with the most points within `inlier_band`; ties break on lower inlier RMS.
pub fn fit_line_tls_ransac(pts: &[[f64; 2]], inlier_band: f64) -> Result<[f64; 3]> {
    if pts.len() < 2 {
        return Err(Error::msg("need at least 2 points to fit a straight edge"));
    }
    if pts.len() <= 4 {
        return fit_line_tls(pts);
    }
    const ITERS: usize = 50;
    let n = pts.len();
    // Deterministic LCG so the fit (and every gate built on it) is reproducible.
    let mut state = 0x9E37_79B9_7F4A_7C15_u64 ^ (n as u64);
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize
    };
    let mut best_count = 0usize;
    let mut best_err = f64::INFINITY;
    let mut best_model = fit_line_tls(pts)?;
    for _ in 0..ITERS {
        let i = next() % n;
        let mut j = next() % n;
        if i == j {
            j = (j + 1) % n;
        }
        let (p, q) = (pts[i], pts[j]);
        let dx = q[0] - p[0];
        let dy = q[1] - p[1];
        let len = dx.hypot(dy);
        if len < 1e-9 {
            continue;
        }
        let a = -dy / len;
        let b = dx / len;
        let c = -(a * p[0] + b * p[1]);
        let mut count = 0usize;
        let mut err = 0.0_f64;
        for r in pts {
            let d = (a * r[0] + b * r[1] + c).abs();
            if d <= inlier_band {
                count += 1;
                err += d * d;
            }
        }
        if count > best_count || (count == best_count && err < best_err) {
            best_count = count;
            best_err = err;
            best_model = [a, b, c];
        }
    }
    let inliers: Vec<[f64; 2]> = pts
        .iter()
        .copied()
        .filter(|r| {
            (best_model[0] * r[0] + best_model[1] * r[1] + best_model[2]).abs() <= inlier_band
        })
        .collect();
    if inliers.len() < 2 {
        return fit_line_tls(pts);
    }
    fit_line_tls(&inliers)
}

/// Exact intersection of two 2D lines `l1 = [a1, b1, c1]` and `l2 = [a2, b2, c2]`.
pub fn intersect_lines(l1: [f64; 3], l2: [f64; 3]) -> Result<[f64; 2]> {
    let det = l1[0] * l2[1] - l1[1] * l2[0];
    if det.abs() < 1e-12 {
        return Err(Error::msg("parallel card edges cannot intersect"));
    }
    let x = (l1[1] * l2[2] - l2[1] * l1[2]) / det;
    let y = (l2[0] * l1[2] - l1[0] * l2[2]) / det;
    Ok([x, y])
}

/// Pinhole intrinsics needed to decompose the card-plane homography into a metric pose.
#[derive(Debug, Clone, Copy)]
pub struct CardIntrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

/// Detect and calibrate an **ISO/IEC 7810 ID-1** payment-card metric anchor from sub-pixel
/// points sampled along its 4 straight edges `[top, right, bottom, left]` (excluding the
/// `3.18 mm` rounded corner arcs!) plus an optional ISO/IEC 7816-2 contact-chip detection
/// `(chip_u, chip_v)` to resolve 180° orientation ambiguity.
///
/// The ID-1 body is shared by US CR80, EU ISO/IEC 7810 ID-1 and Russian GOST R ISO/IEC
/// 7810-2006 cards, so one geometry serves all three; `region` only labels the returned
/// [`MetricAnchorKind`] and never affects the fit.
///
/// Extrapolates the 4 straight edge tangents to their exact **virtual sharp corners**, completely
/// eliminating the `2.634 mm` (`2.60%`) diagonal scale bias of rounded plastic cards,
/// and automatically flags the card interior for PAN/CVV privacy masking!
///
/// When the camera intrinsics are known, prefer
/// [`calibrate_payment_card_id1_with_intrinsics`]: the side-length averaging used here is
/// biased under perspective (3.8% depth error at a 22 deg card tilt).
pub fn calibrate_payment_card_id1(
    edge_samples: [&[[f64; 2]]; 4], // [top, right, bottom, left]
    chip_px: Option<[f64; 2]>,
    vertical_layout: bool,
    region: CardRegion,
) -> Result<DetectedMetricAnchor> {
    calibrate_payment_card_id1_impl(edge_samples, chip_px, vertical_layout, region, None, None)
}

/// Perspective-correct variant of [`calibrate_payment_card_id1`].
///
/// Decomposes the card-plane homography `H` (known metric object corners -> observed sharp
/// corners) as `K^-1 H = lambda * [r1 r2 t]`, validates `r1 . r2 ~ 0` and
/// `||K^-1 h1|| / ||K^-1 h2|| ~ 1`, and reports `meters_per_pixel = z_center / fx`, where
/// `z_center` is the camera-frame depth of the card centre from the recovered pose. This is the
/// scale consumed by `z_anchor_m = fx * meters_per_pixel` in the SfM pipeline, so a tilted card
/// no longer biases the scene gauge by its foreshortened side lengths.
pub fn calibrate_payment_card_id1_with_intrinsics(
    edge_samples: [&[[f64; 2]]; 4],
    chip_px: Option<[f64; 2]>,
    vertical_layout: bool,
    region: CardRegion,
    k: CardIntrinsics,
) -> Result<DetectedMetricAnchor> {
    calibrate_payment_card_id1_impl(
        edge_samples,
        chip_px,
        vertical_layout,
        region,
        Some(k),
        None,
    )
}

/// Normalization frame of `WarpRectilinearOpcode`, matching [`WarpRectilinearOpcode::cancel_lateral_ca_px`]:
/// `(cx_px, cy_px, m)` with `m = hypot(max(cx, W-cx), max(cy, H-cy))`.
fn warp_pixel_frame(op: &WarpRectilinearOpcode, width: usize, height: usize) -> (f64, f64, f64) {
    let cx = op.cx_hat * width as f64;
    let cy = op.cy_hat * height as f64;
    let mx = cx.max(width as f64 - cx);
    let my = cy.max(height as f64 - cy);
    (cx, cy, (mx * mx + my * my).sqrt().max(1e-12))
}

/// Map a distorted sensor pixel to the pinhole (rectilinear) pixel frame of the same focal
/// length using the DNG OpcodeList3 `WarpRectilinear` model (green plane).
fn undistort_pixel(
    op: &WarpRectilinearOpcode,
    width: usize,
    height: usize,
    p: [f64; 2],
) -> [f64; 2] {
    let (cx, cy, m) = warp_pixel_frame(op, width, height);
    let plane = if op.planes.len() >= 2 { 1 } else { 0 };
    let (xu, yu) = op.undistort_norm((p[0] - cx) / m, (p[1] - cy) / m, plane);
    [cx + xu * m, cy + yu * m]
}

/// Inverse of [`undistort_pixel`]: rectilinear pixel -> distorted sensor pixel (needed because
/// `sharp_corners_px` must stay in raw sensor coordinates for the in-place privacy scrub).
fn distort_pixel(op: &WarpRectilinearOpcode, width: usize, height: usize, p: [f64; 2]) -> [f64; 2] {
    let (cx, cy, m) = warp_pixel_frame(op, width, height);
    let plane = if op.planes.len() >= 2 { 1 } else { 0 };
    let (xd, yd) = op.distort_norm((p[0] - cx) / m, (p[1] - cy) / m, plane);
    [cx + xd * m, cy + yd * m]
}

/// Barrel/perspective distortion context for the card fit: opcode + sensor dimensions.
type CardWarp<'a> = (&'a WarpRectilinearOpcode, usize, usize);

fn calibrate_payment_card_id1_impl(
    edge_samples: [&[[f64; 2]]; 4], // [top, right, bottom, left]
    chip_px: Option<[f64; 2]>,
    vertical_layout: bool,
    region: CardRegion,
    intrinsics: Option<CardIntrinsics>,
    warp: Option<CardWarp<'_>>,
) -> Result<DetectedMetricAnchor> {
    // A lens-distorted image curves the card's straight edges; fitting a straight line in raw
    // sensor pixels biases the intersections (and therefore the metric scale). When the DNG
    // WarpRectilinear opcode is known, fit in the rectilinear pixel frame instead and map only
    // the returned sharp corners back to sensor pixels for the privacy scrub.
    let rectified: Option<[Vec<[f64; 2]>; 4]> = warp.map(|(op, w, h)| {
        [0, 1, 2, 3].map(|i| {
            edge_samples[i]
                .iter()
                .map(|p| undistort_pixel(op, w, h, *p))
                .collect()
        })
    });
    let samples: [&[[f64; 2]]; 4] = match &rectified {
        Some(r) => [&r[0], &r[1], &r[2], &r[3]],
        None => edge_samples,
    };
    // Card-scale inlier band: 0.4% of the long image extent of the sampled quad. Rounded
    // corners are already excluded by the caller, so this only rejects occluders that land
    // on an otherwise straight side.
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for side in samples {
        for p in side {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
    }
    let card_extent = (max_x - min_x).max(max_y - min_y);
    let inlier_band = (0.004 * card_extent).clamp(0.6, 24.0);

    let l_top = fit_line_tls_ransac(samples[0], inlier_band)?;
    let l_right = fit_line_tls_ransac(samples[1], inlier_band)?;
    let l_bot = fit_line_tls_ransac(samples[2], inlier_band)?;
    let l_left = fit_line_tls_ransac(samples[3], inlier_band)?;

    let mut tl = intersect_lines(l_top, l_left)?;
    let mut tr = intersect_lines(l_top, l_right)?;
    let mut br = intersect_lines(l_bot, l_right)?;
    let mut bl = intersect_lines(l_bot, l_left)?;

    let (w_mm, h_mm) = if vertical_layout {
        (ID1_HEIGHT_MM, ID1_WIDTH_MM)
    } else {
        (ID1_WIDTH_MM, ID1_HEIGHT_MM)
    };

    // If contact chip is visible, verify orientation (chip sits in upper/left quadrant);
    // rotate quad 180° if the card was held upside-down. The chip is a sensor-frame pixel, so
    // compare it in the same (rectified) frame as the fitted corners.
    if let Some(chip) = chip_px {
        let chip_cmp = match warp {
            Some((op, w, h)) => undistort_pixel(op, w, h, chip),
            None => chip,
        };
        let d_tl = (chip_cmp[0] - tl[0]).hypot(chip_cmp[1] - tl[1]);
        let d_br = (chip_cmp[0] - br[0]).hypot(chip_cmp[1] - br[1]);
        if d_br < d_tl {
            std::mem::swap(&mut tl, &mut br);
            std::mem::swap(&mut tr, &mut bl);
        }
    }

    let px_w = 0.5 * ((tr[0] - tl[0]).hypot(tr[1] - tl[1]) + (br[0] - bl[0]).hypot(br[1] - bl[1]));
    let px_h = 0.5 * ((bl[0] - tl[0]).hypot(bl[1] - tl[1]) + (br[0] - tr[0]).hypot(br[1] - tr[1]));
    if card_debug_enabled() {
        eprintln!(
            "[card-debug] fitted TL/TR/BR/BL: {} px_w={px_w:.2} px_h={px_h:.2} aspect={:.3} expected={:.3}",
            card_debug_quad(&[tl, tr, br, bl]),
            px_w / px_h,
            w_mm / h_mm
        );
    }
    if px_w < 8.0 || px_h < 8.0 {
        return Err(Error::msg("detected ID-1 card quad is too small (< 8 px)"));
    }

    let expected_aspect = w_mm / h_mm;
    let measured_aspect = px_w / px_h;
    // Allow perspective foreshortening up to ~35°, reject gross aspect mismatches
    if (measured_aspect / expected_aspect - 1.0).abs() > 0.45 {
        return Err(Error::msg(format!(
            "quad aspect ratio {measured_aspect:.3} incompatible with ISO/IEC 7810 ID-1 payment card ({expected_aspect:.3})"
        )));
    }

    let w_m = w_mm * 1e-3;
    let h_m = h_mm * 1e-3;
    let (meters_per_pixel, fit_residual_mm, pose) = match intrinsics {
        Some(k) => {
            let (m, residual, pose) =
                metric_scale_from_card_homography(&[tl, tr, br, bl], w_m, h_m, k)?;
            (m, residual, Some(pose))
        }
        None => {
            let m_per_px_w = w_m / px_w;
            let m_per_px_h = h_m / px_h;
            let m = 0.5 * (m_per_px_w + m_per_px_h);
            let residual = ((px_w * m * 1e3) - w_mm)
                .abs()
                .max(((px_h * m * 1e3) - h_mm).abs());
            (m, residual, None)
        }
    };
    // The metric scale above is computed in the rectilinear frame (pinhole-correct); the
    // reported sharp corners must be sensor pixels again so the in-place privacy scrub masks
    // the raw frame.
    let out_corners = match warp {
        Some((op, w, h)) => [
            distort_pixel(op, w, h, tl),
            distort_pixel(op, w, h, tr),
            distort_pixel(op, w, h, br),
            distort_pixel(op, w, h, bl),
        ],
        None => [tl, tr, br, bl],
    };
    Ok(DetectedMetricAnchor {
        kind: MetricAnchorKind::PaymentCardId1 {
            region,
            vertical_layout,
        },
        sharp_corners_px: out_corners,
        object_corners_m: [
            [0.0, 0.0, 0.0],
            [w_m, 0.0, 0.0],
            [w_m, h_m, 0.0],
            [0.0, h_m, 0.0],
        ],
        chip_center_px: chip_px,
        meters_per_pixel,
        pose,
        fit_residual_mm,
        privacy_masked: true,
        tag36h11: None,
    })
}

/// Perspective-correct card scale from the metric-plane homography.
///
/// `H` maps metric object coordinates `(X, Y)` on the card plane (metres, origin at the TL
/// corner) to image pixels. With `K` the known intrinsic matrix,
/// `K^-1 H = lambda * [r1 r2 t]`; `lambda` is removed by normalising the first two columns,
/// which must be unit and orthogonal for a rigid planar pose. The card-centre depth is
/// `z_c = r1_z * W/2 + r2_z * H/2 + t_z`, and `meters_per_pixel = z_c / fx` is exactly the
/// quantity the SfM gauge needs (`z_anchor_m = fx * meters_per_pixel`). For a fronto-parallel
/// card this equals the side-length average; at a 22 deg tilt the average is 3.8% high.
fn metric_scale_from_card_homography(
    corners: &[[f64; 2]; 4],
    w_m: f64,
    h_m: f64,
    k: CardIntrinsics,
) -> Result<(f64, f64, CardPose)> {
    let h = crate::apriltag36h11::homography_unit_to_quad(corners)
        .ok_or_else(|| Error::msg("card quad homography is degenerate"))?;
    // Hn = K^-1 * H_unit * diag(1/W, 1/H, 1): metric object plane -> normalized camera coords.
    let kinv = |v: [f64; 3]| -> [f64; 3] {
        [
            (v[0] - k.cx * v[2]) / k.fx,
            (v[1] - k.cy * v[2]) / k.fy,
            v[2],
        ]
    };
    let c1 = kinv([h[0] / w_m, h[3] / w_m, h[6] / w_m]);
    let c2 = kinv([h[1] / h_m, h[4] / h_m, h[7] / h_m]);
    let c3 = kinv([h[2], h[5], 1.0]);
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let n1 = norm(c1);
    let n2 = norm(c2);
    if !n1.is_finite() || !n2.is_finite() || n1 < 1e-12 || n2 < 1e-12 {
        return Err(Error::msg(
            "card homography has a degenerate rotation column",
        ));
    }
    let lambda = 0.5 * (n1 + n2);
    let r1 = [c1[0] / lambda, c1[1] / lambda, c1[2] / lambda];
    let r2 = [c2[0] / lambda, c2[1] / lambda, c2[2] / lambda];
    let t = [c3[0] / lambda, c3[1] / lambda, c3[2] / lambda];
    let dot = r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2];
    let ratio = n1 / n2;
    if card_debug_enabled() {
        eprintln!(
            "[card-debug] homography |r1.r2|={:.4} col_norm_ratio={ratio:.4} fx={:.2} cx={:.2} cy={:.2}",
            dot.abs(),
            k.fx,
            k.cx,
            k.cy
        );
    }
    // Rigid planar-pose checks. A genuine homography of a rectangle under any tilt satisfies
    // these to numerical precision; violations mean the quad is not a perspective image of
    // the assumed card (misordered corners or a misfitted edge).
    let rigidity_enforced = !card_rigidity_sabotage();
    if rigidity_enforced && dot.abs() > 0.1 {
        return Err(Error::msg(format!(
            "card homography is not a rigid planar pose: |r1.r2| = {:.3} > 0.1",
            dot.abs()
        )));
    }
    if rigidity_enforced && (ratio - 1.0).abs() > 0.15 {
        return Err(Error::msg(format!(
            "card homography column norms disagree: ||h1||/||h2|| = {ratio:.3}"
        )));
    }
    let z_center = r1[2] * w_m * 0.5 + r2[2] * h_m * 0.5 + t[2];
    if !z_center.is_finite() || z_center <= 1e-4 {
        return Err(Error::msg(format!(
            "card pose places the centre behind the camera (z = {z_center:.4} m)"
        )));
    }
    let meters_per_pixel = z_center / k.fx;
    if card_debug_enabled() {
        eprintln!(
            "[card-debug] pose z_center={z_center:.4} m meters_per_pixel={meters_per_pixel:.6e}"
        );
    }
    // Pose-consistency residual expressed as millimetres of card-scale error.
    let fit_residual_mm = (dot.abs() + (ratio - 1.0).abs()) * 0.5 * (w_m + h_m) * 1e3;
    // Full rigid pose: [r1 r2 r3] with r3 = r1 x r2 (the metric plane normal), t as recovered.
    // r1/r2 are unit after the lambda normalisation, so r3 is normalised only for the residual
    // non-orthogonality the rigidity checks above already bound.
    let cross = [
        r1[1] * r2[2] - r1[2] * r2[1],
        r1[2] * r2[0] - r1[0] * r2[2],
        r1[0] * r2[1] - r1[1] * r2[0],
    ];
    let n3 = norm(cross);
    if !n3.is_finite() || n3 < 1e-9 {
        return Err(Error::msg("card homography has a degenerate plane normal"));
    }
    let r3 = [cross[0] / n3, cross[1] / n3, cross[2] / n3];
    let pose = CardPose {
        rot: [
            [r1[0], r2[0], r3[0]],
            [r1[1], r2[1], r3[1]],
            [r1[2], r2[2], r3[2]],
        ],
        trans: t,
    };
    Ok((meters_per_pixel, fit_residual_mm, pose))
}

/// Dilation of the card quad (fraction of the card size about its centroid) that defines the
/// contact-patch region: the card face plus the skin band touching its border.
const CONTACT_PATCH_DILATION: f64 = 1.08;
/// A contact-patch gauge whose per-point scale IQR exceeds this fraction is rejected: the
/// selected points are then not coplanar with the card and their median is not trustworthy.
const CONTACT_PATCH_MAX_SPREAD: f64 = 0.05;
/// Minimum number of triangulated points on the contact patch for the plane gauge to be used.
const CONTACT_PATCH_MIN_POINTS: usize = 8;

/// Metrics of the contact-patch metric-scale estimate.
#[derive(Debug, Clone, Copy)]
struct ContactPatchScale {
    /// Metric metres per SfM unit: median of `s_i = (n . t) / (n . X_i)` over the patch.
    scale: f64,
    /// Normalised inter-quartile spread of the per-point scales, `(q75 - q25) / median`.
    spread: f64,
    /// Number of triangulated points that fell inside the contact-patch region.
    points: usize,
}

/// `true` when `p` lies inside the convex quad `quad` (boundary points are excluded).
fn point_in_convex_quad(quad: &[[f64; 2]; 4], p: [f64; 2]) -> bool {
    let mut pos = 0;
    let mut neg = 0;
    for i in 0..4 {
        let a = quad[i];
        let b = quad[(i + 1) % 4];
        let cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
        if cross > 0.0 {
            pos += 1;
        } else if cross < 0.0 {
            neg += 1;
        }
    }
    pos == 4 || neg == 4
}

/// Metric scale from the card's **contact patch** on the full tilted plane.
///
/// The SfM cloud is known only up to a scale `s`; the card-plane pose gives the metric plane
/// `n . (X - t) = 0` (`n = R[:, 2]`). Each triangulated point `X` projects into frame 0; when
/// the projection falls inside the card quad dilated by `dilate` (the card face and the skin
/// band in contact with its border), the ray is intersected with that plane: the metric point
/// `s * X` lies on the plane for `s_i = (n . t) / (n . X)`. Points that genuinely sit on the
/// contact plane all give the same `s_i` regardless of where on the tilted plane they are, so
/// the median is the metric gauge and the normalised IQR is its spread. This replaces the
/// single median-depth ratio `z_anchor / med_z`, which a background-dominated scene can set
/// to the background's depth.
///
/// Returns `None` when fewer than [`CONTACT_PATCH_MIN_POINTS`] points fall on the patch; the
/// caller then keeps the median-depth gauge.
fn contact_patch_metric_scale(
    pts: &[[f64; 3]],
    pose: &CardPose,
    quad_px: &[[f64; 2]; 4],
    k: CardIntrinsics,
    dilate: f64,
) -> Option<ContactPatchScale> {
    let n = pose.normal();
    let nt = pose.plane_offset();
    if !nt.is_finite() || nt <= 1e-9 {
        return None;
    }
    let cx = 0.25 * quad_px.iter().map(|p| p[0]).sum::<f64>();
    let cy = 0.25 * quad_px.iter().map(|p| p[1]).sum::<f64>();
    let mut outer = [[0.0_f64; 2]; 4];
    for (i, c) in quad_px.iter().enumerate() {
        outer[i] = [cx + dilate * (c[0] - cx), cy + dilate * (c[1] - cy)];
    }
    let mut scales: Vec<f64> = Vec::new();
    for p in pts {
        if p[2] <= 1e-9 || !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let u = k.fx * (p[0] / p[2]) + k.cx;
        let v = k.fy * (p[1] / p[2]) + k.cy;
        if !point_in_convex_quad(&outer, [u, v]) {
            continue;
        }
        let denom = n[0] * p[0] + n[1] * p[1] + n[2] * p[2];
        if denom <= 1e-12 {
            continue;
        }
        let s = nt / denom;
        if s.is_finite() && s > 0.0 {
            scales.push(s);
        }
    }
    if scales.len() < CONTACT_PATCH_MIN_POINTS {
        return None;
    }
    scales.sort_by(|a, b| a.total_cmp(b));
    let quantile = |q: f64| -> f64 {
        let x = q * (scales.len() - 1) as f64;
        let i = x.floor() as usize;
        let t = x - i as f64;
        let hi = (i + 1).min(scales.len() - 1);
        scales[i] * (1.0 - t) + scales[hi] * t
    };
    let med = quantile(0.5);
    if !med.is_finite() || med <= 0.0 {
        return None;
    }
    Some(ContactPatchScale {
        scale: med,
        spread: (quantile(0.75) - quantile(0.25)) / med,
        points: scales.len(),
    })
}

/// Point-in-quad privacy mask predicate: returns `true` if pixel `(px, py)` lies inside the
/// sensitive interior of a detected debit card (inset 4% from the border) so PAN/name/CVV
/// pixels are excluded from dense matching and debug outputs!
pub fn is_inside_card_privacy_mask(anchor: &DetectedMetricAnchor, px: f64, py: f64) -> bool {
    if !anchor.privacy_masked {
        return false;
    }
    let c = anchor.sharp_corners_px;
    let cx = 0.25 * (c[0][0] + c[1][0] + c[2][0] + c[3][0]);
    let cy = 0.25 * (c[0][1] + c[1][1] + c[2][1] + c[3][1]);
    // Shrink quad by 4% inward so outer metric border remains matchable while card face is masked
    let mut inset = [[0.0_f64; 2]; 4];
    for i in 0..4 {
        inset[i] = [cx + 0.96 * (c[i][0] - cx), cy + 0.96 * (c[i][1] - cy)];
    }
    let mut pos = 0usize;
    let mut neg = 0usize;
    for i in 0..4 {
        let a = inset[i];
        let b = inset[(i + 1) % 4];
        let cross = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
        if cross >= 0.0 {
            pos += 1;
        } else {
            neg += 1;
        }
    }
    pos == 4 || neg == 4
}

/// Calibrate a **square fiducial** (AprilTag3/ChArUco-style board) from its four sub-pixel
/// outer corners `[TL, TR, BR, BL]`.
///
/// This is a pure geometric fit: the side length must be known in advance, and no tag ID,
/// payload, or chessboard layout is decoded. The measured mean side in pixels times the known
/// side in metres gives `meters_per_pixel`; the aspect residual is reported as an honesty check.
pub fn calibrate_square_fiducial_anchor(
    corners_px: [[f64; 2]; 4],
    side_mm: f64,
) -> Result<DetectedMetricAnchor> {
    let px_w = 0.5
        * ((corners_px[1][0] - corners_px[0][0]).hypot(corners_px[1][1] - corners_px[0][1])
            + (corners_px[2][0] - corners_px[3][0]).hypot(corners_px[2][1] - corners_px[3][1]));
    let px_h = 0.5
        * ((corners_px[3][0] - corners_px[0][0]).hypot(corners_px[3][1] - corners_px[0][1])
            + (corners_px[2][0] - corners_px[1][0]).hypot(corners_px[2][1] - corners_px[1][1]));
    if px_w < 4.0 || px_h < 4.0 {
        return Err(Error::msg(
            "square fiducial quad too small (need >= 4 px per side)",
        ));
    }
    let s_m = side_mm * 1e-3;
    let meters_per_pixel = s_m / (0.5 * (px_w + px_h));
    let fit_residual_mm = ((px_w - px_h).abs() * meters_per_pixel * 1e3) * 0.5;
    Ok(DetectedMetricAnchor {
        kind: MetricAnchorKind::SquareFiducial { side_mm },
        sharp_corners_px: corners_px,
        object_corners_m: [
            [0.0, 0.0, 0.0],
            [s_m, 0.0, 0.0],
            [s_m, s_m, 0.0],
            [0.0, s_m, 0.0],
        ],
        chip_center_px: None,
        meters_per_pixel,
        pose: None,
        fit_residual_mm,
        privacy_masked: false,
        tag36h11: None,
    })
}

// ============================================================================
// Stage 2: GLOMAP Global SO(3) Rotation Averaging + Rolling-Shutter
//          Ozaki-II FP4 -> FP64 Schur-Complement Bundle Adjustment
// ============================================================================

/// Pairwise relative rotation measurement `R_ij ≈ R_j * R_i^T` for GLOMAP global SfM.
#[derive(Debug, Clone, Copy)]
pub struct RelativeRotationEdge {
    pub cam_i: usize,
    pub cam_j: usize,
    pub r_ij: Mat3,
    pub weight: f64,
}

/// `ABRAS_SABOTAGE_GLOMAP_NO_CONJUGATION=1|true`: drop the `R_ij^T` conjugation from
/// the camera-i tangent gradient, restoring the pre-fix update. Red leg for
/// `glomap_landmark_correspondences_recover_a_two_radian_rotation`. Unit-test only.
#[cfg(test)]
#[inline]
fn glomap_no_conjugation_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_GLOMAP_NO_CONJUGATION")
                .ok()
                .as_deref(),
        )
    })
}

/// Production twin: the diagnostic switch is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn glomap_no_conjugation_sabotage() -> bool {
    false
}

/// **GLOMAP (Pan et al., ECCV 2024)** Global `SO(3)` Lie-Algebra Rotation Averaging.
///
/// Minimizes the Huber-weighted geodesic residual `sum_(i,j) rho(||Log(R_j * R_i^T * R_ij^T)||)`
/// on `SO(3)` via iteratively reweighted least-squares (IRLS) tangent-space updates, pinning
/// camera `0` at identity `I` to fix gauge freedom.
pub fn glomap_so3_rotation_averaging(
    num_cams: usize,
    edges: &[RelativeRotationEdge],
    init_rots: &[Mat3],
    iters: usize,
) -> Vec<Mat3> {
    let mut rots = if init_rots.len() == num_cams {
        init_rots.to_vec()
    } else {
        vec![MAT3_ID; num_cams]
    };
    if num_cams <= 1 || edges.is_empty() {
        return rots;
    }

    let huber_delta = 0.1_f64;
    for _ in 0..iters {
        let mut grad = vec![[0.0_f64; 3]; num_cams];
        let mut w_sum = vec![0.0_f64; num_cams];

        for e in edges {
            // Residual rotation: R_err = R_ij * R_i * R_j^T (should be I!)
            let ri = rots[e.cam_i];
            let rj_t = mat3_transpose(&rots[e.cam_j]);
            let r_pred = mat3_mul(&e.r_ij, &ri);
            let r_err = mat3_mul(&r_pred, &rj_t);
            let phi = so3_log(&r_err);
            let mag = (phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2]).sqrt();
            let irls_w = e.weight
                * if mag > huber_delta {
                    huber_delta / mag
                } else {
                    1.0
                };

            // Tangent update for the left perturbations `R_c <- Exp(d_c) R_c` used
            // below: `Exp(d_i) R_i` rotates the residual into `Exp(R_ij d_i) R_err`,
            // so the camera-i descent direction is `-R_ij^T phi`. Using `phi` there
            // is only correct when `R_ij = I`; for large relative rotations the
            // camera-i step points into the wrong frame and the iteration diverges.
            let phi_i = if glomap_no_conjugation_sabotage() {
                phi
            } else {
                mat3_vec(&mat3_transpose(&e.r_ij), phi)
            };
            for a in 0..3 {
                grad[e.cam_j][a] += irls_w * phi[a];
                grad[e.cam_i][a] -= irls_w * phi_i[a];
            }
            w_sum[e.cam_j] += irls_w;
            w_sum[e.cam_i] += irls_w;
        }

        // Camera 0 pinned to gauge origin
        for c in 1..num_cams {
            if w_sum[c] > 1e-12 {
                let step = [
                    0.5 * grad[c][0] / w_sum[c],
                    0.5 * grad[c][1] / w_sum[c],
                    0.5 * grad[c][2] / w_sum[c],
                ];
                let d_rot = so3_exp(step);
                rots[c] = mat3_mul(&d_rot, &rots[c]);
            }
        }
    }
    rots
}

/// Rolling-shutter camera model with continuous velocity `(omega, vel)`, VCM focus breathing
/// (`focal_scale`), OIS principal-point shift, and optional DNG `WarpRectilinear` prior.
#[derive(Debug, Clone)]
pub struct RollingShutterCamera {
    pub rot: Mat3,
    pub trans: [f64; 3],
    /// Angular velocity `rad/s` during rolling-shutter scanline sweep (Hedborg et al., CVPR 2012).
    pub omega_rad_s: [f64; 3],
    /// Linear velocity `m/s` during rolling-shutter sweep.
    pub vel_m_s: [f64; 3],
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub width: f64,
    pub height: f64,
    /// Per-frame VCM focus-breathing focal-length multiplier (regularized by Tikhonov prior toward 1.0).
    pub vcm_focal_scale: f64,
    pub rolling_shutter_skew_s: f64,
    pub ois_shift_px: [f64; 2],
}

impl RollingShutterCamera {
    /// Project a 3D world point `X` through the continuous rolling-shutter pose at scanline `row_y`,
    /// including OIS principal-point shift and VCM focus-breathing scale!
    pub fn project_at_row(
        &self,
        x_world: [f64; 3],
        row_y: f64,
        warp: Option<&WarpRectilinearOpcode>,
    ) -> [f64; 2] {
        let dt = ((row_y / self.height.max(1.0)) - 0.5) * self.rolling_shutter_skew_s;
        let d_rot = so3_exp([
            self.omega_rad_s[0] * dt,
            self.omega_rad_s[1] * dt,
            self.omega_rad_s[2] * dt,
        ]);
        let r_row = mat3_mul(&d_rot, &self.rot);
        let t_row = [
            self.trans[0] + self.vel_m_s[0] * dt,
            self.trans[1] + self.vel_m_s[1] * dt,
            self.trans[2] + self.vel_m_s[2] * dt,
        ];
        let pc = v3_add(mat3_vec(&r_row, x_world), t_row);
        let z = pc[2].max(1e-4);
        let mut xn = pc[0] / z;
        let mut yn = pc[1] / z;
        if let Some(w) = warp {
            let (xd, yd) = w.distort_norm(xn, yn, 1); // Green analytical optical model
            xn = xd;
            yn = yd;
        }
        [
            self.fx * self.vcm_focal_scale * xn + self.cx + self.ois_shift_px[0],
            self.fy * self.vcm_focal_scale * yn + self.cy + self.ois_shift_px[1],
        ]
    }
}

/// 2D observation of 3D point `pt_idx` in camera `cam_idx` at measured unwarped pixel `(u, v)`.
#[derive(Debug, Clone, Copy)]
pub struct BaObservation {
    pub cam_idx: usize,
    pub pt_idx: usize,
    pub u_px: f64,
    pub v_px: f64,
}

/// Metric distance gauge constraint between two 3D landmarks (e.g., a square-fiducial corner
/// pair or Russian Debit Card GOST ID-1 virtual sharp corners `85.60 mm` / `53.98 mm`).
#[derive(Debug, Clone, Copy)]
pub struct MetricGaugeConstraint {
    pub pt_a: usize,
    pub pt_b: usize,
    pub target_dist_m: f64,
    pub weight: f64,
}

/// Arithmetic substrate that actually produced the Schur-complement product `W * (V^-1 W^T)`
/// in a [`BundleAdjustmentReport`].
///
/// The CPU reference always runs Ozaki-II CRT on FP4 E2M1 Base-13. On the GPU the runtime
/// resolves `Auto` and downgrades unsupported formats for the detected compute capability, so
/// the report records what actually ran rather than what was requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchurBackend {
    /// Deterministic CPU Ozaki-II CRT reference on FP4 E2M1 Base-13.
    CpuFp4Base13,
    /// Live GPU Tensor Core Ozaki-II CRT at the runtime-selected precision.
    Gpu(CudaTensorPrecision),
}

impl SchurBackend {
    /// The GPU precision that actually ran, or `None` when the CPU reference produced the
    /// Schur product.
    pub fn gpu_precision(self) -> Option<CudaTensorPrecision> {
        match self {
            Self::CpuFp4Base13 => None,
            Self::Gpu(p) => Some(p),
        }
    }
}

impl std::fmt::Display for SchurBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CpuFp4Base13 => write!(f, "CPU FP4 E2M1 Base-13 reference"),
            Self::Gpu(CudaTensorPrecision::Auto) => write!(f, "GPU Auto (unresolved)"),
            Self::Gpu(p) => write!(f, "GPU {}", p.short_tag()),
        }
    }
}

/// Compare the recorded substrate against a CPU [`TensorBackend`] label. Equality holds only
/// when the same low-precision arithmetic really ran: the CPU reference is FP4 E2M1 Base-13,
/// and a GPU dispatch equals it only at NVFP4 E2M1 (also Base-13). A GPU run at FP8, INT8, or
/// FP16 therefore never compares equal to `Fp4E2m1Base13`.
impl PartialEq<TensorBackend> for SchurBackend {
    fn eq(&self, other: &TensorBackend) -> bool {
        matches!(
            (self, other),
            (Self::CpuFp4Base13, TensorBackend::Fp4E2m1Base13)
                | (
                    Self::Gpu(CudaTensorPrecision::Nvfp4E2m1),
                    TensorBackend::Fp4E2m1Base13
                )
                | (
                    Self::Gpu(CudaTensorPrecision::Fp8E4m3),
                    TensorBackend::Fp8E4m3
                )
                | (Self::Gpu(CudaTensorPrecision::Int8), TensorBackend::Int8)
        )
    }
}

/// Summary report from Stage 2 Ozaki-II FP4→FP64 Schur-Complement Bundle Adjustment.
#[derive(Debug, Clone, Copy)]
pub struct BundleAdjustmentReport {
    pub initial_rms_px: f64,
    pub final_rms_px: f64,
    pub max_vcm_breathing_pct: f64,
    pub metric_scale_error_mm: f64,
    /// Substrate that actually ran the Schur product (GPU precision, or the CPU reference).
    pub schur_backend: SchurBackend,
    /// Levenberg–Marquardt steps that were accepted (reduced RMS), not the iteration budget.
    pub iterations: usize,
}

/// Solve **Rolling-Shutter Bundle Adjustment** (camera 6-DoF pose, per-frame VCM focus breathing,
/// 3D point cloud, and metric gauge constraints) via Levenberg–Marquardt with exact **Schur
/// Complement** `(U - W V^-1 W^T) dc = g` where the matrix products `W * (V^-1 W^T)` are computed
/// on **Blackwell FP4 (E2M1 Base-13) Tensor Cores via Ozaki-II CRT → IEEE-754 FP64**!
pub fn bundle_adjust_ozaki2_fp4_schur(
    cams: &mut [RollingShutterCamera],
    points: &mut [[f64; 3]],
    obs: &[BaObservation],
    gauges: &[MetricGaugeConstraint],
    warp: Option<&WarpRectilinearOpcode>,
    vcm_tikhonov_weight: f64,
    iters: usize,
) -> BundleAdjustmentReport {
    bundle_adjust_ozaki2_fp4_schur_with_cuda(
        cams,
        points,
        obs,
        gauges,
        warp,
        vcm_tikhonov_weight,
        iters,
        false,
        CudaTensorPrecision::Auto,
    )
}

/// Same as [`bundle_adjust_ozaki2_fp4_schur`] with opt-in GPU Tensor Core offload for the
/// Ozaki-II CRT Schur product `W * (V^-1 W^T)` (Blackwell NVFP4 / Hopper-Ada FP8 / Ampere-Turing INT8/FP16 → FP64).
#[allow(clippy::too_many_arguments)]
pub fn bundle_adjust_ozaki2_fp4_schur_with_cuda(
    cams: &mut [RollingShutterCamera],
    points: &mut [[f64; 3]],
    obs: &[BaObservation],
    gauges: &[MetricGaugeConstraint],
    warp: Option<&WarpRectilinearOpcode>,
    vcm_tikhonov_weight: f64,
    iters: usize,
    use_cuda: bool,
    cuda_precision: CudaTensorPrecision,
) -> BundleAdjustmentReport {
    let n_cams = cams.len();
    let n_pts = points.len();
    let cam_dof = 7usize; // [d_rx, d_ry, d_rz, d_tx, d_ty, d_tz, d_vcm_scale]
    let n_cam_vars = n_cams * cam_dof;

    let compute_rms = |cs: &[RollingShutterCamera], ps: &[[f64; 3]]| -> f64 {
        if obs.is_empty() {
            return 0.0;
        }
        let mut s = 0.0_f64;
        for o in obs {
            let pred = cs[o.cam_idx].project_at_row(ps[o.pt_idx], o.v_px, warp);
            let du = pred[0] - o.u_px;
            let dv = pred[1] - o.v_px;
            s += du * du + dv * dv;
        }
        (s / ((2 * obs.len()) as f64)).sqrt()
    };

    let initial_rms_px = compute_rms(cams, points);
    let mut lambda = 1e-2_f64;
    let eps = 1e-6_f64;
    let mut accepted_steps = 0usize;
    let mut schur_backend = SchurBackend::CpuFp4Base13;

    for _ in 0..iters {
        let mut u_mat = vec![vec![0.0_f64; n_cam_vars]; n_cam_vars];
        let mut w_mat = vec![vec![0.0_f64; n_pts * 3]; n_cam_vars];
        let mut v_blocks = vec![[[0.0_f64; 3]; 3]; n_pts];
        let mut g_cam = vec![0.0_f64; n_cam_vars];
        let mut g_pt = vec![[0.0_f64; 3]; n_pts];

        for o in obs {
            let c = &cams[o.cam_idx];
            let p = points[o.pt_idx];
            let pred0 = c.project_at_row(p, o.v_px, warp);
            let res = [pred0[0] - o.u_px, pred0[1] - o.v_px];

            // Finite-difference Jacobians wrt camera (7 params) and 3D point (3 params)
            let mut jc = [[0.0_f64; 7]; 2];
            let (jc0, jc1) = jc.split_at_mut(1);
            for (k, (j0, j1)) in jc0[0].iter_mut().zip(jc1[0].iter_mut()).enumerate() {
                let mut c_pert = c.clone();
                match k {
                    0 => c_pert.rot = mat3_mul(&so3_exp([eps, 0.0, 0.0]), &c.rot),
                    1 => c_pert.rot = mat3_mul(&so3_exp([0.0, eps, 0.0]), &c.rot),
                    2 => c_pert.rot = mat3_mul(&so3_exp([0.0, 0.0, eps]), &c.rot),
                    3 => c_pert.trans[0] += eps,
                    4 => c_pert.trans[1] += eps,
                    5 => c_pert.trans[2] += eps,
                    _ => c_pert.vcm_focal_scale += eps,
                }
                let pred_p = c_pert.project_at_row(p, o.v_px, warp);
                *j0 = (pred_p[0] - pred0[0]) / eps;
                *j1 = (pred_p[1] - pred0[1]) / eps;
            }

            let mut jp = [[0.0_f64; 3]; 2];
            for k in 0..3 {
                let mut p_pert = p;
                p_pert[k] += eps;
                let pred_p = c.project_at_row(p_pert, o.v_px, warp);
                jp[0][k] = (pred_p[0] - pred0[0]) / eps;
                jp[1][k] = (pred_p[1] - pred0[1]) / eps;
            }

            let cb = o.cam_idx * cam_dof;
            let pb = o.pt_idx * 3;
            for r in 0..2 {
                for a in 0..cam_dof {
                    g_cam[cb + a] -= jc[r][a] * res[r];
                    for b in 0..cam_dof {
                        u_mat[cb + a][cb + b] += jc[r][a] * jc[r][b];
                    }
                    for b in 0..3 {
                        w_mat[cb + a][pb + b] += jc[r][a] * jp[r][b];
                    }
                }
                for a in 0..3 {
                    g_pt[o.pt_idx][a] -= jp[r][a] * res[r];
                    for b in 0..3 {
                        v_blocks[o.pt_idx][a][b] += jp[r][a] * jp[r][b];
                    }
                }
            }
        }

        // Tikhonov prior on per-frame VCM focus breathing (keeps vcm_focal_scale anchored to 1.0)
        // + pin camera 0 pose to fix world gauge freedom (6 DoF).
        for (ci, cam) in cams.iter().enumerate() {
            let cb = ci * cam_dof;
            let vcm_err = cam.vcm_focal_scale - 1.0;
            u_mat[cb + 6][cb + 6] += vcm_tikhonov_weight;
            g_cam[cb + 6] -= vcm_tikhonov_weight * vcm_err;
            if ci == 0 {
                for a in 0..6 {
                    u_mat[cb + a][cb + a] += 1e8;
                }
            }
            for a in 0..cam_dof {
                u_mat[cb + a][cb + a] += lambda * u_mat[cb + a][cb + a].max(1.0);
            }
        }

        // Metric gauge constraints (square fiducial / Russian Debit Card GOST ID-1 exact mm scale!)
        for g in gauges {
            if g.pt_a >= n_pts || g.pt_b >= n_pts {
                continue;
            }
            let diff = v3_sub(points[g.pt_a], points[g.pt_b]);
            let dist = v3_norm(diff).max(1e-9);
            let dir = v3_scale(diff, 1.0 / dist);
            let err = dist - g.target_dist_m;
            for a in 0..3 {
                g_pt[g.pt_a][a] -= g.weight * dir[a] * err;
                g_pt[g.pt_b][a] += g.weight * dir[a] * err;
                for b in 0..3 {
                    v_blocks[g.pt_a][a][b] += g.weight * dir[a] * dir[b];
                    v_blocks[g.pt_b][a][b] += g.weight * dir[a] * dir[b];
                }
            }
        }

        // Invert 3x3 point Hessian blocks V_j^{-1} with LM damping
        let mut v_inv = vec![[[0.0_f64; 3]; 3]; n_pts];
        for j in 0..n_pts {
            let mut vb = v_blocks[j];
            for (a, row) in vb.iter_mut().enumerate() {
                row[a] += lambda * row[a].max(1.0) + 1e-6;
            }
            v_inv[j] = invert_3x3(vb);
        }

        // Form Y = V^{-1} W^T (size [3*n_pts x n_cam_vars]) and V^{-1} g_pt
        let mut y_mat = vec![vec![0.0_f64; n_cam_vars]; n_pts * 3];
        let mut v_inv_g = vec![[0.0_f64; 3]; n_pts];
        for j in 0..n_pts {
            let pb = j * 3;
            v_inv_g[j] = mat3_vec(&v_inv[j], g_pt[j]);
            for col in 0..n_cam_vars {
                let w_col = [w_mat[col][pb], w_mat[col][pb + 1], w_mat[col][pb + 2]];
                let res = mat3_vec(&v_inv[j], w_col);
                y_mat[pb][col] = res[0];
                y_mat[pb + 1][col] = res[1];
                y_mat[pb + 2][col] = res[2];
            }
        }

        // SCHUR COMPLEMENT PRODUCT W * (V^{-1} W^T) ON OZAKI-II CRT (GPU Tensor Cores when --cuda active, else CPU FP4 E2M1 Base-13 reference)
        let w_vinv_wt = if n_pts > 0 && n_cam_vars > 0 {
            let (product, actual_precision) = ozaki2_crt_gemm_with_cuda_precision(
                &w_mat,
                &y_mat,
                TensorBackend::Fp4E2m1Base13,
                use_cuda,
                cuda_precision,
            );
            if let Some(p) = actual_precision {
                schur_backend = SchurBackend::Gpu(p);
            }
            product
        } else {
            vec![vec![0.0_f64; n_cam_vars]; n_cam_vars]
        };

        let mut schur_s = vec![vec![0.0_f64; n_cam_vars]; n_cam_vars];
        let mut schur_rhs = g_cam.clone();
        for i in 0..n_cam_vars {
            for j in 0..n_cam_vars {
                schur_s[i][j] = u_mat[i][j] - w_vinv_wt[i][j];
            }
            let mut acc = 0.0_f64;
            for (p_idx, vg) in v_inv_g.iter().enumerate() {
                let pb = p_idx * 3;
                acc += w_mat[i][pb] * vg[0] + w_mat[i][pb + 1] * vg[1] + w_mat[i][pb + 2] * vg[2];
            }
            schur_rhs[i] -= acc;
        }

        let dc = solve_linear_system_f64(&schur_s, &schur_rhs);

        // Back-substitute 3D point increments: dp_j = V_j^{-1} (g_pt_j - W_j^T dc)
        let mut cand_cams = cams.to_vec();
        for ci in 0..n_cams {
            let cb = ci * cam_dof;
            let d_rot = so3_exp([dc[cb], dc[cb + 1], dc[cb + 2]]);
            cand_cams[ci].rot = mat3_mul(&d_rot, &cams[ci].rot);
            cand_cams[ci].trans[0] += dc[cb + 3];
            cand_cams[ci].trans[1] += dc[cb + 4];
            cand_cams[ci].trans[2] += dc[cb + 5];
            cand_cams[ci].vcm_focal_scale =
                (cams[ci].vcm_focal_scale + dc[cb + 6]).clamp(0.85, 1.15);
        }
        let mut cand_pts = points.to_vec();
        for j in 0..n_pts {
            let pb = j * 3;
            let mut wtdc = [0.0_f64; 3];
            for i in 0..n_cam_vars {
                wtdc[0] += w_mat[i][pb] * dc[i];
                wtdc[1] += w_mat[i][pb + 1] * dc[i];
                wtdc[2] += w_mat[i][pb + 2] * dc[i];
            }
            let dp = mat3_vec(
                &v_inv[j],
                [
                    g_pt[j][0] - wtdc[0],
                    g_pt[j][1] - wtdc[1],
                    g_pt[j][2] - wtdc[2],
                ],
            );
            for a in 0..3 {
                cand_pts[j][a] += dp[a];
            }
        }

        let cur_rms = compute_rms(cams, points);
        let new_rms = compute_rms(&cand_cams, &cand_pts);
        if new_rms <= cur_rms + 1e-12 {
            cams.clone_from_slice(&cand_cams);
            points.clone_from_slice(&cand_pts);
            accepted_steps += 1;
            lambda = (lambda * 0.35).max(1e-7);
        } else {
            lambda = (lambda * 4.0).min(1e6);
        }
    }

    let final_rms_px = compute_rms(cams, points);
    let max_vcm_breathing_pct = cams
        .iter()
        .map(|c| (c.vcm_focal_scale - 1.0).abs() * 100.0)
        .fold(0.0_f64, f64::max);
    let metric_scale_error_mm = gauges
        .iter()
        .filter(|g| g.pt_a < n_pts && g.pt_b < n_pts)
        .map(|g| (v3_norm(v3_sub(points[g.pt_a], points[g.pt_b])) - g.target_dist_m).abs() * 1e3)
        .fold(0.0_f64, f64::max);

    BundleAdjustmentReport {
        initial_rms_px,
        final_rms_px,
        max_vcm_breathing_pct,
        metric_scale_error_mm,
        schur_backend,
        iterations: accepted_steps,
    }
}

fn invert_3x3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-24 {
        return [[0.0; 3]; 3];
    }
    let inv_d = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    [
        [c00 * inv_d, c10 * inv_d, c20 * inv_d],
        [c01 * inv_d, c11 * inv_d, c21 * inv_d],
        [c02 * inv_d, c12 * inv_d, c22 * inv_d],
    ]
}

fn solve_linear_system_f64(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    if n == 0 {
        return Vec::new();
    }
    let mut aug: Vec<Vec<f64>> = a
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.clone();
            r.push(b[i]);
            r
        })
        .collect();

    for col in 0..n {
        let mut piv = col;
        let mut best = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            if row[col].abs() > best {
                best = row[col].abs();
                piv = r;
            }
        }
        aug.swap(col, piv);
        let diag = aug[col][col];
        if diag.abs() < 1e-24 {
            continue;
        }
        let inv = 1.0 / diag;
        for val in &mut aug[col][col..=n] {
            *val *= inv;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = aug[r][col];
            if f == 0.0 {
                continue;
            }
            let (pivot, row) = if r < col {
                let (head, tail) = aug.split_at_mut(col);
                (&mut tail[0], &mut head[r])
            } else {
                let (head, tail) = aug.split_at_mut(r);
                (&mut head[col], &mut tail[0])
            };
            for (dst, &src) in row[col..=n].iter_mut().zip(&pivot[col..=n]) {
                *dst -= f * src;
            }
        }
    }
    aug.into_iter().map(|r| r[n]).collect()
}

// ============================================================================
// Stage 3: Surfel Photometric Refinement (2DGS/PGSR-inspired)
//          + Dense TSDF Fusion & Surface Extraction
// ============================================================================

/// Oriented 2D planar disk surfel primitive (2DGS/PGSR-inspired) collapsing volumetric 3D
/// blobs onto razor-sharp oriented ear cartilage surfaces.
#[derive(Debug, Clone, Copy)]
pub struct PlanarSurfel2D {
    pub center: [f64; 3],
    pub tangent_u: [f64; 3],
    pub tangent_v: [f64; 3],
    pub normal: [f64; 3],
    pub scale_u: f64,
    pub scale_v: f64,
    pub opacity: f64,
    pub albedo: [f64; 3],
}

impl PlanarSurfel2D {
    /// Construct an oriented 2D planar disk surfel from position `center`, outward `normal`,
    /// tangential radii `(scale_u, scale_v)`, opacity, and diffuse albedo.
    pub fn from_normal(
        center: [f64; 3],
        normal: [f64; 3],
        scale_u: f64,
        scale_v: f64,
        opacity: f64,
        albedo: [f64; 3],
    ) -> Self {
        let nl = v3_norm(normal).max(1e-12);
        let n = v3_scale(normal, 1.0 / nl);
        let up = if n[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let tu_raw = v3_cross(up, n);
        let tu = v3_scale(tu_raw, 1.0 / v3_norm(tu_raw).max(1e-12));
        let tv = v3_cross(n, tu);
        Self {
            center,
            tangent_u: tu,
            tangent_v: tv,
            normal: n,
            scale_u,
            scale_v,
            opacity,
            albedo,
        }
    }
}

/// Evaluate the **2DGS/PGSR-inspired** multi-view depth-distortion loss `L_d` and surface-normal
/// consistency loss `L_n` along a camera ray traversing sorted surfel hits `(t_i, alpha_i, n_i)`.
/// The loss formulas follow Huang et al. (ACM SIGGRAPH 2024) and Chen et al. (IEEE TVCG 2025);
/// the surrounding optimizer is coordinate descent, not their differentiable rasterizer.
pub fn evaluate_surfel_ray_losses(
    hits: &[(f64, f64, [f64; 3])],
    expected_surface_normal: [f64; 3],
) -> (f64, f64, f64) {
    let mut trans = 1.0_f64;
    let mut weights = Vec::with_capacity(hits.len());
    let mut depth_sum = 0.0_f64;
    let mut w_total = 0.0_f64;
    let mut l_normal = 0.0_f64;

    for &(t, alpha, n_i) in hits {
        let w = trans * alpha;
        weights.push((t, w));
        depth_sum += w * t;
        w_total += w;
        l_normal += w * (1.0 - v3_dot(n_i, expected_surface_normal).clamp(-1.0, 1.0));
        trans *= 1.0 - alpha;
    }

    // 2DGS depth-distortion loss: L_d = sum_{i,j} w_i w_j |t_i - t_j|
    let mut l_dist = 0.0_f64;
    for i in 0..weights.len() {
        for j in 0..weights.len() {
            l_dist += weights[i].1 * weights[j].1 * (weights[i].0 - weights[j].0).abs();
        }
    }
    let mean_depth = if w_total > 1e-12 {
        depth_sum / w_total
    } else {
        0.0
    };
    (mean_depth, l_dist, l_normal)
}

/// Hard ceiling on the dense TSDF lattice for [`fuse_surfels_tsdf_to_mesh`].
///
/// The fusion keeps two `f64` accumulators over `n^3` voxels, so 192^3 costs ~113 MiB.
/// That is enough for a 60 mm pinna sub-volume at 0.31 mm voxels (the acoustic ear-region
/// target is 0.3-0.4 mm). Callers that need a larger lattice raise the ceiling with
/// [`fuse_surfels_tsdf_to_mesh_with_budget`], which fails loudly instead of silently
/// clamping the resolution.
pub const MAX_TSDF_VOXELS: usize = 192 * 192 * 192;

/// Fuse a cloud of oriented surfels into a dense 3D **Truncated Signed Distance Field (TSDF)**
/// (`grid_res^3`) and extract the zero-level surface mesh (`TSDF = 0`) via exact Marching
/// Tetrahedra.
///
/// `grid_res` is honoured exactly (at least 4 voxels per axis; a smaller lattice is an error,
/// not a clamp), and every surfel's center, normal, scale and opacity must be finite; use
/// [`fuse_surfels_tsdf_to_mesh_with_budget`] to lift the [`MAX_TSDF_VOXELS`] ceiling.
pub fn fuse_surfels_tsdf_to_mesh(
    surfels: &[PlanarSurfel2D],
    grid_res: usize,
    trunc_dist_m: f64,
) -> Result<TriangleMesh> {
    fuse_surfels_tsdf_to_mesh_with_budget(surfels, grid_res, trunc_dist_m, MAX_TSDF_VOXELS)
}

/// [`fuse_surfels_tsdf_to_mesh`] with an explicit voxel budget.
///
/// The old implementation clamped `grid_res` to `10..=48`, which erased every feature smaller
/// than the implied voxel no matter what the caller asked for. Resolution is now caller-driven
/// and a lattice that would exceed `max_voxels` is an error instead of a silent downgrade.
///
/// Two properties keep high resolution affordable:
///
/// * **Narrow band.** Voxels are integrated only within `max(2.5 * surfel_scale, band)` of a
///   surfel, where `band` is three voxels capped by `trunc_dist_m`. The scatter is driven from
///   the surfels, so cost scales with surface area, not with `grid_res^3`.
/// * **Sign propagation.** Voxels the band never touched take the sign of the nearest
///   observed voxel, spread by a 6-connected multi-source breadth-first search seeded from
///   every band voxel (see the integration code). A flood fill from the grid border would
///   call the unobserved back of an open sheet "outside", and the extractor would emit a
///   spurious second, inward-facing surface there.
pub fn fuse_surfels_tsdf_to_mesh_with_budget(
    surfels: &[PlanarSurfel2D],
    grid_res: usize,
    trunc_dist_m: f64,
    max_voxels: usize,
) -> Result<TriangleMesh> {
    if surfels.len() < 8 {
        return Err(Error::msg(
            "need at least 8 oriented surfels for TSDF fusion",
        ));
    }
    // The field is a weighted mean of signed distances. One NaN normal turns its voxels NaN;
    // the extractor's `value >= iso` test reads NaN as "outside" and interpolates the crossing
    // at the edge midpoint, so a single bad surfel silently emits a spurious surface instead of
    // failing. Refuse the input rather than ship a corrupted mesh.
    if !scan_tsdf_nonfinite_sabotage() {
        for (i, s) in surfels.iter().enumerate() {
            let finite = s.center.iter().all(|v| v.is_finite())
                && s.normal.iter().all(|v| v.is_finite())
                && s.scale_u.is_finite()
                && s.scale_v.is_finite()
                && s.opacity.is_finite();
            if !finite {
                return Err(Error::msg(format!(
                    "TSDF fusion received a non-finite surfel at index {i}: center, normal, \
                     scale and opacity must all be finite (a NaN/Inf value corrupts the \
                     signed-distance field)"
                )));
            }
        }
    }
    // `grid_res` is caller-driven and honoured exactly: the extractor cannot form a cube on a
    // lattice below 4 voxels per axis, so that case is an explicit error instead of the old
    // silent `max(4)` clamp (which quietly changed the resolution the caller asked for).
    if !scan_tsdf_min_res_sabotage() && grid_res < 4 {
        return Err(Error::msg(format!(
            "TSDF lattice needs at least 4 voxels per axis, got {grid_res}; the resolution is \
             honoured exactly, not clamped"
        )));
    }
    let n = grid_res.max(4);
    let total = n
        .checked_mul(n)
        .and_then(|v| v.checked_mul(n))
        .ok_or_else(|| Error::msg(format!("TSDF lattice {n}^3 overflows usize")))?;
    if total > max_voxels {
        return Err(Error::msg(format!(
            "TSDF lattice {n}^3 = {total} voxels exceeds the {max_voxels}-voxel budget; \
             lower tsdf_res or fuse a smaller sub-volume"
        )));
    }

    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for s in surfels {
        for a in 0..3 {
            mn[a] = mn[a].min(s.center[a]);
            mx[a] = mx[a].max(s.center[a]);
        }
    }
    let span = v3_sub(mx, mn);
    let pad = v3_scale(span, 0.25);
    mn = v3_sub(mn, pad);
    mx = v3_add(mx, pad);
    let step = [
        (mx[0] - mn[0]) / ((n - 1) as f64),
        (mx[1] - mn[1]) / ((n - 1) as f64),
        (mx[2] - mn[2]) / ((n - 1) as f64),
    ];
    let step_max = step[0].max(step[1]).max(step[2]).max(1e-9);
    // Band half-width: wide enough that the zero crossing is always bracketed, never wider
    // than the caller's truncation distance, and never so narrow that a coarse grid has no
    // voxel inside it.
    let band_m = (3.0 * step_max)
        .min(trunc_dist_m.max(2.0 * step_max))
        .max(1e-9);

    let idx3 = |ix: usize, iy: usize, iz: usize| (ix * n + iy) * n + iz;
    // `sdf` holds the weighted signed-distance sum until normalisation, `w_acc` the weights.
    let mut sdf = vec![0.0_f64; total];
    let mut w_acc = vec![0.0_f64; total];

    // Signed distance convention for extract_isosurface_marching_tetrahedra(iso = 0.0):
    // INSIDE >= 0.0, OUTSIDE < 0.0  =>  sd = -dot(p - c, n)
    for s in surfels {
        let rad = (s.scale_u.max(s.scale_v) * 2.5).max(band_m);
        let rad2 = rad * rad;
        let mut i0 = [1usize; 3];
        let mut i1 = [1usize; 3];
        for a in 0..3 {
            let lo = ((s.center[a] - rad - mn[a]) / step[a]).ceil();
            let hi = ((s.center[a] + rad - mn[a]) / step[a]).floor();
            i0[a] = lo.clamp(1.0, (n - 2) as f64) as usize;
            i1[a] = hi.clamp(1.0, (n - 2) as f64) as usize;
        }
        for ix in i0[0]..=i1[0] {
            let px = mn[0] + (ix as f64) * step[0];
            for iy in i0[1]..=i1[1] {
                let py = mn[1] + (iy as f64) * step[1];
                for iz in i0[2]..=i1[2] {
                    let pz = mn[2] + (iz as f64) * step[2];
                    let rel = [px - s.center[0], py - s.center[1], pz - s.center[2]];
                    let d2 = v3_dot(rel, rel);
                    if d2 > rad2 {
                        continue;
                    }
                    let w = s.opacity * (-3.0 * d2 / rad2).exp();
                    let idx = idx3(ix, iy, iz);
                    w_acc[idx] += w;
                    sdf[idx] += w * (-v3_dot(rel, s.normal));
                }
            }
        }
    }

    for i in 0..total {
        sdf[i] = if w_acc[i] > 1e-9 {
            (sdf[i] / w_acc[i] / band_m).clamp(-1.0, 1.0)
        } else {
            -1.0 // provisional: outside until the flood fill proves otherwise
        };
    }

    // Sign propagation for voxels the band never touched. A flood fill from the border
    // would call the unobserved back of an open sheet "outside" and the extractor would
    // emit a spurious second surface there; the nearest observed voxel's sign is the same
    // rule as the old `best_sd` fallback, but O(n^3) instead of O(n^3 * surfels).
    let mut filled = vec![false; total];
    let mut queue: Vec<u32> = Vec::new();
    for (i, &w) in w_acc.iter().enumerate() {
        if w > 1e-9 {
            filled[i] = true;
            queue.push(i as u32);
        }
    }
    let mut head = 0usize;
    while head < queue.len() {
        let idx = queue[head] as usize;
        head += 1;
        let sign = if sdf[idx] >= 0.0 { 1.0 } else { -1.0 };
        let iz = idx % n;
        let iy = (idx / n) % n;
        let ix = idx / (n * n);
        let mut push = |jx: usize, jy: usize, jz: usize, queue: &mut Vec<u32>| {
            let j = idx3(jx, jy, jz);
            if !filled[j] {
                filled[j] = true;
                sdf[j] = sign;
                queue.push(j as u32);
            }
        };
        if ix > 0 {
            push(ix - 1, iy, iz, &mut queue);
        }
        if ix + 1 < n {
            push(ix + 1, iy, iz, &mut queue);
        }
        if iy > 0 {
            push(ix, iy - 1, iz, &mut queue);
        }
        if iy + 1 < n {
            push(ix, iy + 1, iz, &mut queue);
        }
        if iz > 0 {
            push(ix, iy, iz - 1, &mut queue);
        }
        if iz + 1 < n {
            push(ix, iy, iz + 1, &mut queue);
        }
    }

    Ok(extract_isosurface_marching_tetrahedra(
        &sdf, n, mn, step, 0.0,
    ))
}

// ============================================================================
// End-to-End 4-Stage Pipeline Orchestrator (Zero-Disk Handoff -> FmmBemSolver!)
// ============================================================================

/// Complete summary produced by the 4-stage `abras-scan` pipeline.
#[derive(Debug, Clone)]
pub struct ScanPipelineOutput {
    pub anchor: DetectedMetricAnchor,
    pub ba_report: BundleAdjustmentReport,
    pub mesh: TriangleMesh,
    pub mesh_stats: BemMeshStats,
    /// Face budget requested by the caller, face count achieved, and whether the `h_max_m`
    /// element bound was met. The pipeline only returns `Ok` when `target_met` is true; a
    /// budget that cannot meet the bound is an explicit error from Stage 4b.
    pub remesh_report: RemeshBudgetReport,
    pub solver: FmmBemSolver,
    /// Final bundle-adjusted metric cameras, one per input view (view 0 is the frame-0 gauge).
    /// Populated by the multi-view front end; empty when the output comes from a direct Stage-3
    /// entry point that has no cameras.
    pub cams: Vec<RollingShutterCamera>,
    /// Object centroid subtracted before Stage 3: the surfel set and the returned mesh live in
    /// this centred frame, so subtract it to map landmark points into the mesh frame.
    pub object_centroid: [f64; 3],
}

/// Run the full 4-stage `abras-scan` reconstruction pipeline from oriented surfels + calibrated
/// metric anchor + bundle-adjusted cameras directly into a watertight, curvature-adaptively
/// remeshed (`h <= h_max_m`; ~1 mm pinna/concha, 6-10 mm skull/torso) in-memory
/// `FmmBemSolver` without touching disk!
///
/// Uses [`DEFAULT_MAX_REMESH_FACES`] as the face budget. Call
/// [`run_stage3_to_stage4_to_fmm_bem_with_remesh_budget`] to choose the budget and read the
/// [`RemeshBudgetReport`] back from the returned [`ScanPipelineOutput`].
#[allow(clippy::too_many_arguments)]
pub fn run_stage3_to_stage4_to_fmm_bem(
    anchor: DetectedMetricAnchor,
    ba_report: BundleAdjustmentReport,
    surfels: &[PlanarSurfel2D],
    tsdf_res: usize,
    winding_res: usize,
    h_max_m: f64,
    c_m_s: f64,
    use_cuda: bool,
) -> Result<ScanPipelineOutput> {
    run_stage3_to_stage4_to_fmm_bem_with_remesh_budget(
        anchor,
        ba_report,
        surfels,
        tsdf_res,
        winding_res,
        h_max_m,
        c_m_s,
        use_cuda,
        DEFAULT_MAX_REMESH_FACES,
    )
}

/// [`run_stage3_to_stage4_to_fmm_bem`] with a caller-chosen face budget.
///
/// The budget is a hard ceiling. Stage 4b uses the curvature-adaptive remesher with
/// [`AdaptiveRemeshParams::default`] sizing (0.8 mm floor, 8 mm ceiling, 0.137 mm
/// approximation tolerance); `h_max_m` tightens the effective ceiling. An `h_max_m` below the
/// 0.8 mm floor is refused before any remeshing — the sizing band would be empty — instead of
/// being silently clamped or shipped under-resolved. If the acoustic element bound cannot be
/// met within the budget, the pipeline returns an explicit error carrying the achieved face
/// count and the worst edge instead of silently shipping an under-resolved mesh.
#[allow(clippy::too_many_arguments)]
pub fn run_stage3_to_stage4_to_fmm_bem_with_remesh_budget(
    anchor: DetectedMetricAnchor,
    ba_report: BundleAdjustmentReport,
    surfels: &[PlanarSurfel2D],
    tsdf_res: usize,
    winding_res: usize,
    h_max_m: f64,
    c_m_s: f64,
    use_cuda: bool,
    max_remesh_faces: usize,
) -> Result<ScanPipelineOutput> {
    // Stage 3: surfel photometric refinement (2DGS/PGSR-inspired) -> TSDF Marching Tetrahedra
    let tsdf_mesh = fuse_surfels_tsdf_to_mesh(surfels, tsdf_res, 0.025)?;
    // Stage 4a: Generalized Winding Number watertight manifold solid conditioning
    let watertight = if tsdf_mesh.stats(c_m_s).is_watertight {
        tsdf_mesh
    } else {
        watertight_winding_repair(&tsdf_mesh, winding_res)
    };
    // Stage 4b: curvature-adaptive acoustic remeshing enforcing h <= lambda_min / 6
    let (conditioned, remesh_report) = try_adaptive_acoustic_remesh_with_budget(
        &watertight,
        h_max_m,
        AdaptiveRemeshParams {
            max_faces: max_remesh_faces,
            ..AdaptiveRemeshParams::default()
        },
    )?;
    let mesh_stats = conditioned.stats(c_m_s);
    // Stage 4c: Direct in-memory / VRAM handoff into Gumerov FMM-BEM Helmholtz Solver!
    let solver = FmmBemSolver::new_with_cuda(&conditioned, use_cuda)?;
    Ok(ScanPipelineOutput {
        anchor,
        ba_report,
        mesh: conditioned,
        mesh_stats,
        remesh_report,
        solver,
        cams: Vec::new(),
        object_centroid: [0.0; 3],
    })
}

/// Helper to create a synthetic oriented surfel set sampled from a reference head/pinna
/// mesh (for CLI self-test, synthetic demo, and CI verification).
pub fn sample_surfels_from_mesh(mesh: &TriangleMesh) -> Vec<PlanarSurfel2D> {
    mesh.elements()
        .into_iter()
        .map(|e| {
            let r = (e.area / PI).sqrt().max(0.004);
            PlanarSurfel2D::from_normal(
                e.centroid,
                e.normal,
                r * 1.4,
                r * 1.4,
                0.96,
                [0.76, 0.58, 0.48],
            )
        })
        .collect()
}

// ============================================================================
// Stage 1b..3b: Real Image-Space Anchor Detection, Multi-View SfM & Surfel Refinement
// ============================================================================

/// Compute 3×3 Sobel gradient magnitude and components `(gx, gy, mag)` on a linear luminance buffer.
fn sobel_gradients(luma: &[f64], width: usize, height: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = width * height;
    let mut gx = vec![0.0_f64; n];
    let mut gy = vec![0.0_f64; n];
    let mut mag = vec![0.0_f64; n];
    if width < 3 || height < 3 {
        return (gx, gy, mag);
    }
    for y in 1..(height - 1) {
        for x in 1..(width - 1) {
            let p00 = luma[(y - 1) * width + (x - 1)];
            let p01 = luma[(y - 1) * width + x];
            let p02 = luma[(y - 1) * width + (x + 1)];
            let p10 = luma[y * width + (x - 1)];
            let p12 = luma[y * width + (x + 1)];
            let p20 = luma[(y + 1) * width + (x - 1)];
            let p21 = luma[(y + 1) * width + x];
            let p22 = luma[(y + 1) * width + (x + 1)];
            let dx = (-p00 + p02 - 2.0 * p10 + 2.0 * p12 - p20 + p22) * 0.25;
            let dy = (-p00 - 2.0 * p01 - p02 + p20 + 2.0 * p21 + p22) * 0.25;
            let idx = y * width + x;
            gx[idx] = dx;
            gy[idx] = dy;
            mag[idx] = dx.hypot(dy);
        }
    }
    (gx, gy, mag)
}

/// Block-average downsample by an integer `step` (output `width/step x height/step`).
fn box_downsample(src: &[f64], width: usize, height: usize, step: usize) -> Vec<f64> {
    let sw = width / step;
    let sh = height / step;
    let inv = 1.0 / (step * step) as f64;
    let mut out = vec![0.0_f64; sw * sh];
    for oy in 0..sh {
        for ox in 0..sw {
            let mut sum = 0.0_f64;
            for dy in 0..step {
                let row = (oy * step + dy) * width + ox * step;
                for dx in 0..step {
                    sum += src[row + dx];
                }
            }
            out[oy * sw + ox] = sum * inv;
        }
    }
    out
}

/// Subtract the least-squares brightness plane from a raster. ZNCC is invariant to a global
/// gain and offset, so this removes only the spatially varying illumination trend that the
/// pinna shading model does not contain; a local high-pass is deliberately not used because it
/// would put the image's silhouette edge and the template's inside-the-rim shadow out of phase.
fn flatten_illumination(src: &[f64], width: usize, height: usize) -> Vec<f64> {
    let n = (width * height) as f64;
    let (mut su, mut sv, mut sz) = (0.0_f64, 0.0, 0.0);
    for y in 0..height {
        let v = y as f64 / height.max(2) as f64 - 0.5;
        for x in 0..width {
            let u = x as f64 / width.max(2) as f64 - 0.5;
            su += u;
            sv += v;
            sz += src[y * width + x];
        }
    }
    let (mu, mv, mz) = (su / n, sv / n, sz / n);
    let (mut suu, mut suv, mut svv, mut suz, mut svz) = (0.0_f64, 0.0, 0.0, 0.0, 0.0);
    for y in 0..height {
        let v = y as f64 / height.max(2) as f64 - 0.5 - mv;
        for x in 0..width {
            let u = x as f64 / width.max(2) as f64 - 0.5 - mu;
            let z = src[y * width + x] - mz;
            suu += u * u;
            suv += u * v;
            svv += v * v;
            suz += u * z;
            svz += v * z;
        }
    }
    let det = suu * svv - suv * suv;
    let (cu, cv) = if det.abs() > 1e-12 {
        ((suz * svv - svz * suv) / det, (svz * suu - suz * suv) / det)
    } else {
        (0.0, 0.0)
    };
    let mut out = vec![0.0_f64; src.len()];
    for y in 0..height {
        let v = y as f64 / height.max(2) as f64 - 0.5 - mv;
        for x in 0..width {
            let u = x as f64 / width.max(2) as f64 - 0.5 - mu;
            let i = y * width + x;
            out[i] = src[i] - (mz + cu * u + cv * v);
        }
    }
    out
}

fn box_downsample_rgb(src: &[[f64; 3]], width: usize, height: usize, step: usize) -> Vec<[f64; 3]> {
    let sw = width / step;
    let sh = height / step;
    let inv = 1.0 / (step * step) as f64;
    let mut out = vec![[0.0_f64; 3]; sw * sh];
    for oy in 0..sh {
        for ox in 0..sw {
            let mut sum = [0.0_f64; 3];
            for dy in 0..step {
                let row = (oy * step + dy) * width + ox * step;
                for dx in 0..step {
                    let p = src[row + dx];
                    sum[0] += p[0];
                    sum[1] += p[1];
                    sum[2] += p[2];
                }
            }
            out[oy * sw + ox] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
        }
    }
    out
}

/// Per-pixel Sobel gradients from the RGB channel with the largest gradient magnitude.
///
/// Luma-weighted Sobel cancels chromatic edges whose channel deltas sum to zero
/// (`0.2126 dR + 0.7152 dG + 0.0722 dB = 0`); taking the strongest channel keeps those edges
/// visible for anchor detection (e.g. a bank card with the same average luma as the skin
/// behind it but different chroma).
fn color_sobel_gradients(
    rgb: &[[f64; 3]],
    width: usize,
    height: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = width * height;
    let mut gx = vec![0.0_f64; n];
    let mut gy = vec![0.0_f64; n];
    let mut mag = vec![0.0_f64; n];
    let mut plane = vec![0.0_f64; n];
    for c in 0..3 {
        for (i, p) in rgb.iter().take(n).enumerate() {
            plane[i] = p[c];
        }
        let (cx, cy, cm) = sobel_gradients(&plane, width, height);
        for i in 0..n {
            if cm[i] > mag[i] {
                mag[i] = cm[i];
                gx[i] = cx[i];
                gy[i] = cy[i];
            }
        }
    }
    (gx, gy, mag)
}

/// 2D Andrew's monotone-chain convex hull (counter-clockwise, no duplicate endpoints).
fn convex_hull_2d(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    p.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9);
    if p.len() <= 2 {
        return p;
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| -> f64 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower: Vec<[f64; 2]> = Vec::new();
    for &pt in &p {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], pt) <= 0.0 {
            lower.pop();
        }
        lower.push(pt);
    }
    let mut upper: Vec<[f64; 2]> = Vec::new();
    for &pt in p.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], pt) <= 0.0 {
            upper.pop();
        }
        upper.push(pt);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// `(center, u_axis, v_axis, half_w, half_h)` of a 2-D oriented bounding box.
type Obb2D = ([f64; 2], [f64; 2], [f64; 2], f64, f64);

/// Minimum-area oriented bounding rectangle of a 2D convex hull via edge-aligned calipers.
/// Returns the [`Obb2D`] with right-handed `(u_axis, v_axis)`.
fn min_area_obb_2d(hull: &[[f64; 2]]) -> Option<Obb2D> {
    if hull.len() < 3 {
        return None;
    }
    let mut best_area = f64::INFINITY;
    let mut best = None;
    let m = hull.len();
    for i in 0..m {
        let a = hull[i];
        let b = hull[(i + 1) % m];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        if len < 1e-9 {
            continue;
        }
        let u = [dx / len, dy / len];
        let v = [-u[1], u[0]];
        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &pt in hull {
            let pu = pt[0] * u[0] + pt[1] * u[1];
            let pv = pt[0] * v[0] + pt[1] * v[1];
            min_u = min_u.min(pu);
            max_u = max_u.max(pu);
            min_v = min_v.min(pv);
            max_v = max_v.max(pv);
        }
        let w = max_u - min_u;
        let h = max_v - min_v;
        let area = w * h;
        if area < best_area && w > 1e-6 && h > 1e-6 {
            best_area = area;
            let cu = 0.5 * (min_u + max_u);
            let cv = 0.5 * (min_v + max_v);
            let center = [cu * u[0] + cv * v[0], cu * u[1] + cv * v[1]];
            best = Some((center, u, v, 0.5 * w, 0.5 * h));
        }
    }
    best
}

/// Summed-area table (integral image) of `luma`, `(width + 1) x (height + 1)`, row-major.
fn luma_integral_image(luma: &[f64], width: usize, height: usize) -> Vec<f64> {
    let stride = width + 1;
    let mut ii = vec![0.0_f64; stride * (height + 1)];
    for y in 0..height {
        let mut row_sum = 0.0;
        for x in 0..width {
            row_sum += luma[y * width + x];
            ii[(y + 1) * stride + x + 1] = ii[y * stride + x + 1] + row_sum;
        }
    }
    ii
}

/// Box mean of half-width `radius` from an integral image; border windows are truncated.
fn box_mean_from_integral(ii: &[f64], width: usize, height: usize, radius: usize) -> Vec<f64> {
    let stride = width + 1;
    let mut mean = vec![0.0_f64; width * height];
    for y in 0..height {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(height);
        for x in 0..width {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(width);
            let sum = ii[y1 * stride + x1] - ii[y0 * stride + x1] - ii[y1 * stride + x0]
                + ii[y0 * stride + x0];
            let area = ((x1 - x0) * (y1 - y0)) as f64;
            mean[y * width + x] = sum / area;
        }
    }
    mean
}

/// Adaptive foreground mask: pixels that exceed their local box mean by `delta` (bright) or
/// fall below it by `delta` (dark). The local mean tracks illumination gradients that defeat
/// a single global luminance threshold.
fn adaptive_foreground_mask(luma: &[f64], mean: &[f64], delta: f64, bright: bool) -> Vec<bool> {
    luma.iter()
        .zip(mean.iter())
        .map(|(&l, &m)| if bright { l > m + delta } else { l < m - delta })
        .collect()
}

/// A rectangle hypothesis in image coordinates: corners in `[top-left, top-right,
/// bottom-right, bottom-left]` order, plus the aspect mismatch that produced it.
#[derive(Clone, Copy)]
struct QuadCandidate {
    corners: [[f64; 2]; 4],
    aspect_err: f64,
    score: f64,
    /// Expected sign of the outward luminance derivative (`-1` bright target on a darker
    /// background, `+1` dark target on a brighter background, `0` unknown). Set by the adaptive
    /// mask path, whose polarity loop knows which foreground class produced the quad; the LSD
    /// path leaves it `0`. The sub-pixel sampler uses it to reject opposite-polarity edges.
    contrast: f64,
}

impl QuadCandidate {
    fn from_corners(corners: [[f64; 2]; 4], aspect_err: f64, score: f64) -> Self {
        Self {
            corners,
            aspect_err,
            score,
            contrast: 0.0,
        }
    }

    /// Polarity as the sampler expects it, `None` when the hypothesis has no polarity evidence.
    fn polarity(&self) -> Option<f64> {
        (self.contrast != 0.0).then_some(self.contrast)
    }
}

/// `ABRAS_SCAN_CARD_DEBUG=1` triage for the automatic card detector. Candidate generation,
/// ranking and the fitted quad are silent on the success path, and a rejected quad reports
/// only its final gate value; a real capture therefore cannot be diagnosed from a failing run.
fn card_debug_enabled() -> bool {
    std::env::var_os("ABRAS_SCAN_CARD_DEBUG").is_some()
}

/// Optional `ABRAS_SCAN_CARD_PROBE="x0,y0,x1,y1,x2,y2,x3,y3"` quad sampled by the automatic
/// detector's debug path, in the pixel frame of the candidate-generation call. Used to ask
/// whether a known card's sides are present in the edge field at the detection scale.
fn card_debug_probe_quad() -> Option<[[f64; 2]; 4]> {
    let raw = std::env::var("ABRAS_SCAN_CARD_PROBE").ok()?;
    let v: Vec<f64> = raw
        .split(',')
        .filter_map(|s| s.trim().parse::<f64>().ok())
        .collect();
    if v.len() != 8 {
        return None;
    }
    Some([[v[0], v[1]], [v[2], v[3]], [v[4], v[5]], [v[6], v[7]]])
}

/// One-line corner dump for the debug output: `TL TR BR BL`.
fn card_debug_quad(corners: &[[f64; 2]; 4]) -> String {
    format!(
        "[{:.1},{:.1}] [{:.1},{:.1}] [{:.1},{:.1}] [{:.1},{:.1}]",
        corners[0][0],
        corners[0][1],
        corners[1][0],
        corners[1][1],
        corners[2][0],
        corners[2][1],
        corners[3][0],
        corners[3][1]
    )
}

/// Shoelace area of a polygon (absolute value).
fn polygon_area_2d(poly: &[[f64; 2]]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut acc = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        acc += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * acc.abs()
}

/// Connected-component segmentation of an adaptive mask, convex-hull minimum-area OBB
/// (rotating calipers), and aspect/fill scoring. Returns the best OBB as quad corners.
fn rect_candidate_from_mask(
    mask: &[bool],
    width: usize,
    height: usize,
    target_aspect: f64,
    aspect_tol: f64,
) -> Option<QuadCandidate> {
    let mut best: Option<QuadCandidate> = None;
    let mut visited = vec![false; width * height];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for sy in 1..(height - 1) {
        for sx in 1..(width - 1) {
            let sidx = sy * width + sx;
            if visited[sidx] || !mask[sidx] {
                continue;
            }
            visited[sidx] = true;
            stack.clear();
            stack.push((sx, sy));
            let mut boundary = Vec::new();
            let mut count = 0usize;
            let mut touches_border = false;
            while let Some((cx, cy)) = stack.pop() {
                count += 1;
                if cx <= 1 || cy <= 1 || cx >= width - 2 || cy >= height - 2 {
                    touches_border = true;
                }
                let mut on_boundary = false;
                for (nx, ny) in [
                    (cx.saturating_sub(1), cy),
                    ((cx + 1).min(width - 1), cy),
                    (cx, cy.saturating_sub(1)),
                    (cx, (cy + 1).min(height - 1)),
                ] {
                    let nidx = ny * width + nx;
                    if mask[nidx] {
                        if !visited[nidx] {
                            visited[nidx] = true;
                            stack.push((nx, ny));
                        }
                    } else {
                        on_boundary = true;
                    }
                }
                if on_boundary {
                    boundary.push([cx as f64, cy as f64]);
                }
            }
            let (mut x0, mut x1, mut y0, mut y1) = (usize::MAX, 0usize, usize::MAX, 0usize);
            for p in &boundary {
                x0 = x0.min(p[0] as usize);
                x1 = x1.max(p[0] as usize);
                y0 = y0.min(p[1] as usize);
                y1 = y1.max(p[1] as usize);
            }
            if touches_border || count < 100 || boundary.len() < 8 {
                if card_debug_enabled() && count >= 100 {
                    eprintln!(
                        "[card-debug] comp bbox=({x0},{y0})-({x1},{y1}) count={count} border={touches_border} boundary={} -> rejected",
                        boundary.len()
                    );
                }
                continue;
            }
            let hull = convex_hull_2d(&boundary);
            let Some((center, mut u_axis, mut v_axis, mut half_w, mut half_h)) =
                min_area_obb_2d(&hull)
            else {
                continue;
            };
            if 2.0 * half_w < 10.0 || 2.0 * half_h < 10.0 {
                continue;
            }
            let asp_direct = half_w / half_h;
            let asp_swapped = half_h / half_w;
            let err_direct = (asp_direct - target_aspect).abs() / target_aspect;
            let err_swapped = (asp_swapped - target_aspect).abs() / target_aspect;
            let aspect_err = if err_swapped < err_direct {
                std::mem::swap(&mut half_w, &mut half_h);
                u_axis = v_axis;
                err_swapped
            } else {
                err_direct
            };
            if u_axis[0] < 0.0 || (u_axis[0].abs() < 1e-6 && u_axis[1] < 0.0) {
                u_axis = [-u_axis[0], -u_axis[1]];
            }
            v_axis = [-u_axis[1], u_axis[0]];
            let obb_area = 4.0 * (half_w + 0.5) * (half_h + 0.5);
            // Hull-area fill (not pixel count): a small-window adaptive mask renders the card
            // as a boundary band, whose hull is still the solid card rectangle, while sparse
            // or line-like components are rejected.
            let fill = polygon_area_2d(&hull) / obb_area;
            if card_debug_enabled() {
                let admitted = fill > 0.72 && aspect_err <= aspect_tol;
                eprintln!(
                    "[card-debug] comp bbox=({x0},{y0})-({x1},{y1}) count={count} obb={:.1}x{:.1} aspect_err={aspect_err:.3} fill={fill:.3} -> {} (aspect_tol={aspect_tol:.3})",
                    2.0 * half_w,
                    2.0 * half_h,
                    if admitted { "admitted" } else { "rejected" }
                );
            }
            if fill <= 0.72 || aspect_err > aspect_tol {
                continue;
            }
            let score = (count as f64) * fill / (1.0 + 4.0 * aspect_err);
            if best.as_ref().map(|b| score > b.score).unwrap_or(true) {
                let corners = [
                    [
                        center[0] - half_w * u_axis[0] - half_h * v_axis[0],
                        center[1] - half_w * u_axis[1] - half_h * v_axis[1],
                    ],
                    [
                        center[0] + half_w * u_axis[0] - half_h * v_axis[0],
                        center[1] + half_w * u_axis[1] - half_h * v_axis[1],
                    ],
                    [
                        center[0] + half_w * u_axis[0] + half_h * v_axis[0],
                        center[1] + half_w * u_axis[1] + half_h * v_axis[1],
                    ],
                    [
                        center[0] - half_w * u_axis[0] + half_h * v_axis[0],
                        center[1] - half_w * u_axis[1] + half_h * v_axis[1],
                    ],
                ];
                best = Some(QuadCandidate::from_corners(corners, aspect_err, score));
            }
        }
    }
    best
}

/// 3x3 binomial smoothing, borders left at zero.
fn blur3x3(src: &[f64], width: usize, height: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; src.len()];
    for y in 1..(height - 1) {
        for x in 1..(width - 1) {
            let i = y * width + x;
            out[i] = (src[i - width - 1]
                + 2.0 * src[i - width]
                + src[i - width + 1]
                + 2.0 * src[i - 1]
                + 4.0 * src[i]
                + 2.0 * src[i + 1]
                + src[i + width - 1]
                + 2.0 * src[i + width]
                + src[i + width + 1])
                / 16.0;
        }
    }
    out
}

/// Canny-style edge map: non-maximum suppression along the quantized gradient direction,
/// then local-mean hysteresis. No absolute luminance threshold is used, so a low-contrast
/// image with a mild illumination gradient still produces closed edges.
fn adaptive_edge_map(
    gx: &[f64],
    gy: &[f64],
    mag: &[f64],
    width: usize,
    height: usize,
) -> Vec<bool> {
    let n = width * height;
    // Smooth the magnitude before suppression. A linear illumination ramp stays linear (all
    // neighbouring samples tie, so no edge survives), while a 1-2 px step becomes a strict
    // single-pixel peak instead of a flat plateau that a strict comparison would reject.
    let smooth = blur3x3(mag, width, height);
    let mut nms = vec![0.0_f64; n];
    for y in 1..(height - 1) {
        for x in 1..(width - 1) {
            let idx = y * width + x;
            let m = smooth[idx];
            if m <= 1e-12 {
                continue;
            }
            let ax = gx[idx].abs();
            let ay = gy[idx].abs();
            let (dx, dy): (isize, isize) = if ax >= 2.0 * ay {
                (1, 0)
            } else if ay >= 2.0 * ax {
                (0, 1)
            } else if (gx[idx] > 0.0) == (gy[idx] > 0.0) {
                (1, 1)
            } else {
                (1, -1)
            };
            let x0 = (x as isize - dx) as usize;
            let x1 = (x as isize + dx) as usize;
            let y0 = (y as isize - dy) as usize;
            let y1 = (y as isize + dy) as usize;
            // Plateau-aware suppression: at least one neighbour must be strictly smaller (a
            // monotonic ramp ties on both sides), but a symmetric 2 px edge plateau ties on
            // one side and is kept instead of being erased.
            let l = smooth[y0 * width + x0];
            let r = smooth[y1 * width + x1];
            if m >= l && m >= r && (m > 1.000001 * l || m > 1.000001 * r) {
                nms[idx] = m;
            }
        }
    }
    let vals: Vec<f64> = nms.iter().copied().filter(|&v| v > 1e-9).collect();
    if vals.len() < 16 {
        return vec![false; n];
    }
    let max_nms = vals.iter().copied().fold(0.0_f64, f64::max);
    // Local hysteresis: the strong threshold is a multiple of the local mean NMS magnitude
    // (plus a small global noise floor), so an edge dimmed by an illumination falloff is
    // still linked to its bright continuation instead of being cut by a global percentile.
    let ii = luma_integral_image(&nms, width, height);
    let radius = (width.min(height) / 16).max(6);
    let local = box_mean_from_integral(&ii, width, height, radius);
    let floor = 0.05 * max_nms;
    let high_at = |i: usize| (2.0 * local[i]).max(floor);
    let mut edge: Vec<bool> = (0..n)
        .map(|i| nms[i] > 0.0 && nms[i] >= high_at(i))
        .collect();
    let weak: Vec<bool> = (0..n)
        .map(|i| nms[i] > 0.0 && nms[i] < high_at(i) && nms[i] >= 0.45 * high_at(i))
        .collect();
    let mut stack: Vec<usize> = (0..n).filter(|&i| edge[i]).collect();
    while let Some(idx) = stack.pop() {
        let x = idx % width;
        let y = idx / width;
        for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
            for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                let nidx = ny * width + nx;
                if weak[nidx] && !edge[nidx] {
                    edge[nidx] = true;
                    stack.push(nidx);
                }
            }
        }
    }
    edge
}

/// Euclidean distance from `p` to the segment `a`-`b`.
fn point_segment_distance(p: &[f64; 2], a: &[f64; 2], b: &[f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 < 1e-12 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    (p[0] - (a[0] + t * dx)).hypot(p[1] - (a[1] + t * dy))
}

/// Total-least-squares line fit of an edge component, split recursively at the point of
/// maximum residual when a single line is a poor model (L-shaped or merged components).
fn fit_segments_recursive(
    pts: &[[f64; 2]],
    depth: usize,
    min_len: f64,
    out: &mut Vec<([f64; 2], [f64; 2])>,
) {
    if pts.len() < 8 {
        return;
    }
    let n = pts.len() as f64;
    let cx = pts.iter().map(|p| p[0]).sum::<f64>() / n;
    let cy = pts.iter().map(|p| p[1]).sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    for p in pts {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let d = [theta.cos(), theta.sin()];
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    let mut proj = Vec::with_capacity(pts.len());
    let mut worst = 0usize;
    let mut worst_dev = 0.0;
    for (i, p) in pts.iter().enumerate() {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        let t = dx * d[0] + dy * d[1];
        let perp = (-dx * d[1] + dy * d[0]).abs();
        proj.push(t);
        t_min = t_min.min(t);
        t_max = t_max.max(t);
        if perp > worst_dev {
            worst_dev = perp;
            worst = i;
        }
    }
    let len = t_max - t_min;
    let rms = (pts
        .iter()
        .map(|p| {
            let dx = p[0] - cx;
            let dy = p[1] - cy;
            let perp = -dx * d[1] + dy * d[0];
            perp * perp
        })
        .sum::<f64>()
        / n)
        .sqrt();
    if rms > 1.25 && depth < 3 && pts.len() >= 16 {
        let split_t = proj[worst];
        let mut left = Vec::new();
        let mut right = Vec::new();
        for (i, p) in pts.iter().enumerate() {
            if proj[i] <= split_t {
                left.push(*p);
            } else {
                right.push(*p);
            }
        }
        if !left.is_empty() && !right.is_empty() {
            fit_segments_recursive(&left, depth + 1, min_len, out);
            fit_segments_recursive(&right, depth + 1, min_len, out);
            return;
        }
    }
    if len >= min_len && rms <= 1.5 {
        out.push((
            [cx + t_min * d[0], cy + t_min * d[1]],
            [cx + t_max * d[0], cy + t_max * d[1]],
        ));
    }
}

/// LSD-style straight segments: edge pixels are grouped by quantized gradient orientation
/// (16 bins over a half-turn) before 8-connected component labelling, so a closed rectangular
/// outline separates into four straight sides instead of one loop. Each group gets a TLS fit
/// with recursive corner splitting, and the longest `max_segments` are returned.
///
/// The flood fill accepts a neighbour whose bin is within +-1 (circularly) of the *seed* bin,
/// not only an exact match: on the real 50 MP captures a straight card side sits on a bin
/// boundary, so its Sobel angles alternate between two adjacent bins pixel to pixel and an
/// exact-match fill shattered every side into 1-18 px fragments (measured: left frame top side
/// 74-83 deg -> bins 6/7, right side 160-175 deg -> bins 14/15). Comparing against the seed
/// rather than the current pixel keeps the orientation envelope closed at +-11.25 deg, so a
/// group cannot drift around a corner into an unrelated edge.
fn line_segments_from_edges(
    edge: &[bool],
    gx: &[f64],
    gy: &[f64],
    width: usize,
    height: usize,
    max_segments: usize,
) -> Vec<ImageSegment> {
    const N_BINS: usize = 16;
    let n = width * height;
    let bins: Vec<u8> = (0..n)
        .map(|i| {
            if !edge[i] {
                return u8::MAX;
            }
            let mut angle = gy[i].atan2(gx[i]);
            if angle < 0.0 {
                angle += std::f64::consts::PI;
            }
            if angle >= std::f64::consts::PI {
                angle -= std::f64::consts::PI;
            }
            (((angle / std::f64::consts::PI) * N_BINS as f64) as usize % N_BINS) as u8
        })
        .collect();
    let mut visited = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut segs: Vec<([f64; 2], [f64; 2])> = Vec::new();
    let min_len = (width.min(height) as f64 * 0.05).max(8.0);
    let bin_slack: i32 = if lsd_exact_bin_sabotage() { 0 } else { 1 };
    for start in 0..n {
        if !edge[start] || visited[start] {
            continue;
        }
        let bin = bins[start] as i32;
        visited[start] = true;
        stack.clear();
        stack.push(start);
        let mut pts: Vec<[f64; 2]> = Vec::new();
        while let Some(idx) = stack.pop() {
            let x = idx % width;
            let y = idx / width;
            pts.push([x as f64, y as f64]);
            for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let nidx = ny * width + nx;
                    if edge[nidx] && !visited[nidx] {
                        let nb = bins[nidx] as i32;
                        let d = (nb - bin).abs();
                        if d <= bin_slack || (bin_slack > 0 && d == N_BINS as i32 - 1) {
                            visited[nidx] = true;
                            stack.push(nidx);
                        }
                    }
                }
            }
        }
        if pts.len() > 4000 {
            let stride = pts.len() / 4000 + 1;
            pts = pts.into_iter().step_by(stride).collect();
        }
        // Emit every straight piece, however short: a long card side often splits into several
        // collinear pieces at the recursive fitter (the real left frame's top side came out as
        // three 55-83 px runs of one line), and a piece dropped here can never be recombined.
        // `merge_collinear_segments` joins them back into one side line below, and the merged
        // length is what must clear `min_len`.
        fit_segments_recursive(&pts, 0, 8.0, &mut segs);
    }
    let mut segs = merge_collinear_segments(segs);
    segs.retain(|s| (s.1[0] - s.0[0]).hypot(s.1[1] - s.0[1]) >= min_len);
    segs.sort_by(|a, b| {
        let la = (a.1[0] - a.0[0]).hypot(a.1[1] - a.0[1]);
        let lb = (b.1[0] - b.0[0]).hypot(b.1[1] - b.0[1]);
        lb.total_cmp(&la)
    });
    segs.truncate(max_segments);
    segs
}

/// Join collinear straight pieces into one side line.
///
/// A long card side is frequently split into several collinear runs — by the recursive TLS
/// splitter, by a texture break, or by a shadow crossing the edge — and every run is a valid
/// witness of the same infinite line. [`quad_from_line_segments`] pairs *sides*, so without
/// this merge a side fragmented into three runs contributes no usable side at all: on the real
/// left frame the top edge produced three collinear 55-83 px pieces and no rectangle was formed.
/// Runs merge when their directions agree within 3.4 deg, both endpoints of the shorter run lie
/// within 1.5 px of the longer run's line, and the runs are at most 12 px apart along it.
fn merge_collinear_segments(mut segs: Vec<ImageSegment>) -> Vec<ImageSegment> {
    if merge_collinear_sabotage() {
        return segs;
    }
    const ANGLE_TOL: f64 = 0.06;
    const OFFSET_TOL: f64 = 1.5;
    const GAP_TOL: f64 = 12.0;
    let unit = |s: &ImageSegment| -> ([f64; 2], f64) {
        let dx = s.1[0] - s.0[0];
        let dy = s.1[1] - s.0[1];
        let len = dx.hypot(dy).max(1e-9);
        ([dx / len, dy / len], len)
    };
    // Both endpoints of `b` on `a`'s line (within 1.5 px), directions within 3.4 deg, and the
    // projected intervals no more than 12 px apart.
    let collinear = |a: &ImageSegment, b: &ImageSegment| -> bool {
        let (da, _) = unit(a);
        let (db, _) = unit(b);
        let dot = (da[0] * db[0] + da[1] * db[1]).abs();
        if dot.clamp(-1.0, 1.0).acos() > ANGLE_TOL {
            return false;
        }
        let n = [-da[1], da[0]];
        for p in [b.0, b.1] {
            let off = (p[0] - a.0[0]) * n[0] + (p[1] - a.0[1]) * n[1];
            if off.abs() > OFFSET_TOL {
                return false;
            }
        }
        let ta1 = (a.1[0] - a.0[0]) * da[0] + (a.1[1] - a.0[1]) * da[1];
        let tb0 = (b.0[0] - a.0[0]) * da[0] + (b.0[1] - a.0[1]) * da[1];
        let tb1 = (b.1[0] - a.0[0]) * da[0] + (b.1[1] - a.0[1]) * da[1];
        let (tb_lo, tb_hi) = (tb0.min(tb1), tb0.max(tb1));
        // `a` spans [0, ta1] on its own direction; the runs are close when the projected
        // intervals overlap or sit no more than GAP_TOL apart.
        let gap = (tb_lo.max(0.0) - ta1.min(tb_hi)).max(0.0);
        gap <= GAP_TOL
    };
    let merge = |a: &ImageSegment, b: &ImageSegment| -> ImageSegment {
        let (da, _) = unit(a);
        let proj = |p: [f64; 2]| (p[0] - a.0[0]) * da[0] + (p[1] - a.0[1]) * da[1];
        let mut pts = [a.0, a.1, b.0, b.1];
        pts.sort_by(|p, q| proj(*p).total_cmp(&proj(*q)));
        (pts[0], pts[3])
    };
    let mut changed = true;
    while changed {
        changed = false;
        'pairs: for i in 0..segs.len() {
            for j in (i + 1)..segs.len() {
                if collinear(&segs[i], &segs[j]) {
                    let joined = merge(&segs[i], &segs[j]);
                    segs[i] = joined;
                    segs.remove(j);
                    changed = true;
                    break 'pairs;
                }
            }
        }
    }
    segs
}

/// Intersection of two infinite lines given as `(point, unit direction)`.
fn line_intersection(a: ([f64; 2], [f64; 2]), b: ([f64; 2], [f64; 2])) -> Option<[f64; 2]> {
    let denom = a.1[0] * b.1[1] - a.1[1] * b.1[0];
    if denom.abs() < 1e-9 {
        return None;
    }
    let t = ((b.0[0] - a.0[0]) * b.1[1] - (b.0[1] - a.0[1]) * b.1[0]) / denom;
    Some([a.0[0] + t * a.1[0], a.0[1] + t * a.1[1]])
}

/// Number of edge points within 1.75 px of any side of the quad.
fn quad_support(corners: &[[f64; 2]; 4], pts: &[[f64; 2]]) -> usize {
    pts.iter()
        .filter(|p| {
            (0..4).any(|i| point_segment_distance(p, &corners[i], &corners[(i + 1) % 4]) <= 1.75)
        })
        .count()
}

/// Edge support weighted by the weakest side's coverage. A rectangle whose side has no edge
/// along most of its length is a fragment of a larger structure (e.g. three sides of a
/// backdrop, closed off by an unrelated object's edge), not a calibration target. Without
/// this weight a reciprocal-aspect fragment (portrait 0.63 = 1/1.586) passes the symmetric
/// aspect gate and can outrank the card on raw support alone.
///
/// Coverage is sampled at 2 px spacing along each side and answered from a 2 px occupancy
/// grid, so it measures presence (a continuous edge) rather than point density — the edge
/// map is roughly twice as dense on horizontal as on vertical edges after NMS, which made a
/// density-ratio proxy score both card sides as half covered.
fn quad_rank_score(corners: &[[f64; 2]; 4], pts: &[[f64; 2]]) -> f64 {
    let support = quad_support(corners, pts) as f64;
    if support == 0.0 {
        return 0.0;
    }
    const CELL: f64 = 2.0;
    let key = |p: [f64; 2]| ((p[0] / CELL).floor() as i32, (p[1] / CELL).floor() as i32);
    let mut grid: HashMap<(i32, i32), Vec<[f64; 2]>> = HashMap::new();
    for &p in pts {
        grid.entry(key(p)).or_default().push(p);
    }
    let mut min_cov = 1.0_f64;
    for i in 0..4 {
        let a = corners[i];
        let b = corners[(i + 1) % 4];
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        let n = (len / 2.0).ceil().max(1.0) as usize;
        let mut hit = 0usize;
        for k in 0..n {
            let t = (k as f64 + 0.5) / n as f64;
            let s = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
            let (cx, cy) = key(s);
            let mut found = false;
            'cells: for dx in -1..=1 {
                for dy in -1..=1 {
                    if let Some(v) = grid.get(&(cx + dx, cy + dy)) {
                        for p in v {
                            if (p[0] - s[0]).hypot(p[1] - s[1]) <= 1.75 {
                                found = true;
                                break 'cells;
                            }
                        }
                    }
                }
            }
            if found {
                hit += 1;
            }
        }
        min_cov = min_cov.min(hit as f64 / n as f64);
    }
    support * min_cov
}

/// Signed distance from `p` to the nearest edge of convex quad `quad`, positive inside.
///
/// The orientation comes from the quad's own winding (shoelace sign), so the cyclic corner
/// order produced by the mask and LSD paths is accepted either way round.
fn quad_inside_margin(quad: &[[f64; 2]; 4], p: [f64; 2]) -> f64 {
    let area2: f64 = (0..4)
        .map(|i| {
            let a = quad[i];
            let b = quad[(i + 1) % 4];
            a[0] * b[1] - b[0] * a[1]
        })
        .sum();
    let orientation = if area2 >= 0.0 { 1.0 } else { -1.0 };
    let mut min_margin = f64::INFINITY;
    for i in 0..4 {
        let a = quad[i];
        let b = quad[(i + 1) % 4];
        let ex = b[0] - a[0];
        let ey = b[1] - a[1];
        let len = ex.hypot(ey);
        if len < 1e-9 {
            return f64::NEG_INFINITY;
        }
        let cross = ex * (p[1] - a[1]) - ey * (p[0] - a[0]);
        min_margin = min_margin.min(orientation * cross / len);
    }
    min_margin
}

/// True when every corner of `inner` lies at least `margin` px inside convex `outer`.
fn quad_encloses(outer: &[[f64; 2]; 4], inner: &[[f64; 2]; 4], margin: f64) -> bool {
    inner
        .iter()
        .all(|&p| quad_inside_margin(outer, p) >= margin)
}

/// A straight 2D edge segment as `(start_px, end_px)`.
type ImageSegment = ([f64; 2], [f64; 2]);

/// Fit a rectangle to LSD-style segments: pair near-parallel segments into opposite sides,
/// intersect perpendicular pairs into corners, and score hypotheses by edge-point support.
///
/// Returns the best four-side hypothesis and, when intrinsics are known, a list of three-side
/// completions ([`complete_quad_from_three_sides`]) for cases where one side produced no segment.
fn quad_from_line_segments(
    segs: &[ImageSegment],
    edge_pts: &[[f64; 2]],
    width: usize,
    height: usize,
    target_aspect: f64,
    aspect_tol: f64,
    intrinsics: Option<CardIntrinsics>,
) -> (Option<QuadCandidate>, Vec<[[f64; 2]; 4]>) {
    if segs.len() < 4 {
        return (None, Vec::new());
    }
    let (lines, angles): (Vec<ImageSegment>, Vec<f64>) = segs
        .iter()
        .map(|&(a, b)| {
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = dx.hypot(dy).max(1e-9);
            let d = [dx / len, dy / len];
            let mut angle = dy.atan2(dx);
            if angle < 0.0 {
                angle += std::f64::consts::PI;
            }
            if angle >= std::f64::consts::PI {
                angle -= std::f64::consts::PI;
            }
            ((a, d), angle)
        })
        .unzip();
    let angle_diff = |a: f64, b: f64| {
        let mut d = (a - b).abs();
        if d > std::f64::consts::FRAC_PI_2 {
            d = std::f64::consts::PI - d;
        }
        d
    };
    let m = lines.len();
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..m {
        for j in (i + 1)..m {
            if angle_diff(angles[i], angles[j]) > 0.35 {
                continue;
            }
            let nx = -lines[i].1[1];
            let ny = lines[i].1[0];
            let off =
                ((lines[j].0[0] - lines[i].0[0]) * nx + (lines[j].0[1] - lines[i].0[1]) * ny).abs();
            if off < 12.0 {
                continue;
            }
            pairs.push((i, j));
        }
    }
    let sample: Vec<[f64; 2]> = if edge_pts.len() > 1200 {
        let stride = edge_pts.len() / 1200 + 1;
        edge_pts.iter().step_by(stride).copied().collect()
    } else {
        edge_pts.to_vec()
    };
    let mut best: Option<QuadCandidate> = None;
    for (pi, &(i, j)) in pairs.iter().enumerate() {
        for &(k, l) in pairs.iter().skip(pi + 1) {
            if i == k || i == l || j == k || j == l {
                continue;
            }
            let cross = angle_diff(angles[i], angles[k]);
            if !(1.05..=2.10).contains(&cross) {
                continue;
            }
            let Some(p_ik) = line_intersection(lines[i], lines[k]) else {
                continue;
            };
            let Some(p_il) = line_intersection(lines[i], lines[l]) else {
                continue;
            };
            let Some(p_jk) = line_intersection(lines[j], lines[k]) else {
                continue;
            };
            let Some(p_jl) = line_intersection(lines[j], lines[l]) else {
                continue;
            };
            let cx = 0.25 * (p_ik[0] + p_il[0] + p_jk[0] + p_jl[0]);
            let cy = 0.25 * (p_ik[1] + p_il[1] + p_jk[1] + p_jl[1]);
            let mut ordered: Vec<([f64; 2], f64)> = [p_ik, p_il, p_jk, p_jl]
                .iter()
                .map(|p| (*p, (p[1] - cy).atan2(p[0] - cx)))
                .collect();
            ordered.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut corners = [ordered[0].0, ordered[1].0, ordered[2].0, ordered[3].0];
            let start = (0..4)
                .min_by(|&a, &b| {
                    (corners[a][0] + corners[a][1]).total_cmp(&(corners[b][0] + corners[b][1]))
                })
                .unwrap();
            corners.rotate_left(start);
            let limit_x = 0.2 * width as f64;
            let limit_y = 0.2 * height as f64;
            if corners.iter().any(|c| {
                c[0] < -limit_x
                    || c[0] > width as f64 + limit_x
                    || c[1] < -limit_y
                    || c[1] > height as f64 + limit_y
            }) {
                continue;
            }
            let mut sign = 0.0;
            let mut convex = true;
            for idx in 0..4 {
                let a = corners[idx];
                let b = corners[(idx + 1) % 4];
                let c = corners[(idx + 2) % 4];
                let cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
                if cr.abs() < 1e-9 {
                    convex = false;
                    break;
                }
                if sign == 0.0 {
                    sign = cr.signum();
                } else if cr.signum() != sign {
                    convex = false;
                    break;
                }
            }
            if !convex {
                continue;
            }
            let s0 = (corners[1][0] - corners[0][0]).hypot(corners[1][1] - corners[0][1]);
            let s1 = (corners[2][0] - corners[1][0]).hypot(corners[2][1] - corners[1][1]);
            let s2 = (corners[3][0] - corners[2][0]).hypot(corners[3][1] - corners[2][1]);
            let s3 = (corners[0][0] - corners[3][0]).hypot(corners[0][1] - corners[3][1]);
            let qw = 0.5 * (s0 + s2);
            let qh = 0.5 * (s1 + s3);
            if qw < 8.0 || qh < 8.0 {
                continue;
            }
            let area = 0.5
                * (0..4)
                    .map(|idx| {
                        let a = corners[idx];
                        let b = corners[(idx + 1) % 4];
                        a[0] * b[1] - b[0] * a[1]
                    })
                    .sum::<f64>()
                    .abs();
            if area < 0.001 * (width * height) as f64 {
                continue;
            }
            let err = ((qw / qh - target_aspect).abs() / target_aspect)
                .min((qh / qw - target_aspect).abs() / target_aspect);
            if err > aspect_tol {
                continue;
            }
            let support = quad_support(&corners, &sample);
            if support < 24 {
                continue;
            }
            let score = quad_rank_score(&corners, &sample) / (1.0 + 4.0 * err);
            if card_debug_enabled() {
                eprintln!(
                    "[card-debug] lsd hyp corners={} aspect_err={err:.3} support={support} score={score:.1}",
                    card_debug_quad(&corners)
                );
            }
            if best.as_ref().map(|b| score > b.score).unwrap_or(true) {
                best = Some(QuadCandidate::from_corners(corners, err, score));
            }
        }
    }
    // Three-side completions: every near-parallel pair plus a perpendicular segment defines a
    // rectangle whose fourth side is constructed from the metric constraint. This is the
    // fallback for a side that is occluded or texture-dominated (the real right capture's bottom
    // edge against the beard, whose gradient angles are uniform over all 16 bins).
    let mut completions: Vec<[[f64; 2]; 4]> = Vec::new();
    if let Some(k) = intrinsics {
        for &(i, j) in &pairs {
            for (s, &single) in segs.iter().enumerate() {
                if s == i || s == j {
                    continue;
                }
                let cross = angle_diff(angles[i], angles[s]);
                if !(1.05..=2.10).contains(&cross) {
                    continue;
                }
                if let Some(quad) =
                    complete_quad_from_three_sides(segs[i], segs[j], single, k, target_aspect)
                    && quad.iter().all(|c| c[0].is_finite() && c[1].is_finite())
                {
                    completions.push(quad);
                }
            }
        }
    }
    (best, completions)
}

/// Metric-plane rigidity of a quad under `k`: `(|r1 . r2|, |‖c1‖/‖c2‖ - 1|)` for the card
/// homography with object aspect `target_aspect` (only the ratio matters, so the object plane is
/// taken as `target_aspect x 1`). The two aspect assignments (long edge first or short edge
/// first) are both evaluated, and the better one is returned: the corner ordering that starts at
/// the quad's minimum `x + y` is orientation-independent, so it does not know which sampled side
/// is the card's long side.
fn quad_rigidity_residual(
    corners: &[[f64; 2]; 4],
    k: CardIntrinsics,
    target_aspect: f64,
) -> Option<(f64, f64)> {
    let h = crate::apriltag36h11::homography_unit_to_quad(corners)?;
    let kinv = |v: [f64; 3]| -> [f64; 3] {
        [
            (v[0] - k.cx * v[2]) / k.fx,
            (v[1] - k.cy * v[2]) / k.fy,
            v[2],
        ]
    };
    let eval = |w_m: f64, h_m: f64| -> Option<(f64, f64)> {
        let c1 = kinv([h[0] / w_m, h[3] / w_m, h[6] / w_m]);
        let c2 = kinv([h[1] / h_m, h[4] / h_m, h[7] / h_m]);
        let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let n1 = norm(c1);
        let n2 = norm(c2);
        if !n1.is_finite() || !n2.is_finite() || n1 < 1e-12 || n2 < 1e-12 {
            return None;
        }
        let lambda = 0.5 * (n1 + n2);
        let r1 = [c1[0] / lambda, c1[1] / lambda, c1[2] / lambda];
        let r2 = [c2[0] / lambda, c2[1] / lambda, c2[2] / lambda];
        let dot = (r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2]).abs();
        Some((dot, (n1 / n2 - 1.0).abs()))
    };
    let direct = eval(target_aspect, 1.0)?;
    let swapped = eval(1.0, target_aspect)?;
    Some(if direct.0 + direct.1 <= swapped.0 + swapped.1 {
        direct
    } else {
        swapped
    })
}

/// Homogeneous line `(n_x, n_y, c)` of a segment given as two endpoints.
fn segment_homog_line(seg: ImageSegment) -> [f64; 3] {
    let dx = seg.1[0] - seg.0[0];
    let dy = seg.1[1] - seg.0[1];
    let len = dx.hypot(dy).max(1e-9);
    let n = [-dy / len, dx / len];
    [n[0], n[1], -(n[0] * seg.0[0] + n[1] * seg.0[1])]
}

/// Homogeneous cross product of two points or two lines (unnormalized; `z` may be 0).
fn homog_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Euclidean intersection of two lines, or `None` when they are parallel.
fn homog_intersect(a: [f64; 3], b: [f64; 3]) -> Option<[f64; 2]> {
    let p = homog_cross(a, b);
    (p[2].abs() > 1e-9).then(|| [p[0] / p[2], p[1] / p[2]])
}

/// Polar line of `v` with respect to the image of the absolute conic `omega = K^-T K^-1`.
/// For a pinhole camera, the vanishing points of two perpendicular 3D directions are conjugate
/// under `omega`: `v1^T omega v2 = 0`.
fn absolute_conic_polar(k: CardIntrinsics, v: [f64; 3]) -> [f64; 3] {
    let ifx2 = 1.0 / (k.fx * k.fx);
    let ify2 = 1.0 / (k.fy * k.fy);
    [
        ifx2 * (v[0] - k.cx * v[2]),
        ify2 * (v[1] - k.cy * v[2]),
        -ifx2 * k.cx * v[0] - ify2 * k.cy * v[1]
            + (ifx2 * k.cx * k.cx + ify2 * k.cy * k.cy + 1.0) * v[2],
    ]
}

/// Complete a rectangle hypothesis from three of its sides using the camera intrinsics.
///
/// The missing side is not arbitrary: it is parallel in 3D to the known perpendicular side
/// (`single`), so its vanishing point lies on that side's image line and is conjugate to the
/// parallel pair's vanishing point under the image of the absolute conic. That fixes the missing
/// side's direction; its remaining freedom is one point along the pair, which is scanned for the
/// position that makes the metric homography decomposition rigid (`r1 . r2 = 0`,
/// `|c1| = |c2|`) for the ID-1 aspect. The result is a seed: the caller re-samples it at the
/// detection scale, because the constructed side is a few px off the true (possibly occluded)
/// edge by construction.
fn complete_quad_from_three_sides(
    pair_a: ImageSegment,
    pair_b: ImageSegment,
    single: ImageSegment,
    k: CardIntrinsics,
    target_aspect: f64,
) -> Option<[[f64; 2]; 4]> {
    if card_skip_3side_sabotage() {
        return None;
    }
    let la = segment_homog_line(pair_a);
    let lb = segment_homog_line(pair_b);
    let ls = segment_homog_line(single);
    let v_pair = homog_cross(la, lb);
    let polar = absolute_conic_polar(k, v_pair);
    let v_single = homog_intersect(ls, polar)?;
    let v_single_h = [v_single[0], v_single[1], 1.0];
    let (a, b) = (pair_a.0, pair_a.1);
    let mut best: Option<(f64, [[f64; 2]; 4])> = None;
    for i in 0..=120 {
        // Search a little beyond the pair segment's own extent: a merged side can stop short of
        // the true corner (the real left capture's left segment ends 17 px above the corner).
        let t = -0.5 + 2.0 * (i as f64) / 120.0;
        let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
        let l4 = homog_cross([p[0], p[1], 1.0], v_single_h);
        let (Some(p_as), Some(p_a4), Some(p_bs), Some(p_b4)) = (
            homog_intersect(la, ls),
            homog_intersect(la, l4),
            homog_intersect(lb, ls),
            homog_intersect(lb, l4),
        ) else {
            continue;
        };
        // Same corner convention as the four-side fit: cyclic order around the centroid, starting
        // at the corner with the smallest x + y.
        let cx = 0.25 * (p_as[0] + p_a4[0] + p_bs[0] + p_b4[0]);
        let cy = 0.25 * (p_as[1] + p_a4[1] + p_bs[1] + p_b4[1]);
        let mut ordered: Vec<([f64; 2], f64)> = [p_as, p_a4, p_bs, p_b4]
            .iter()
            .map(|p| (*p, (p[1] - cy).atan2(p[0] - cx)))
            .collect();
        ordered.sort_by(|u, w| u.1.total_cmp(&w.1));
        let mut corners = [ordered[0].0, ordered[1].0, ordered[2].0, ordered[3].0];
        let start = (0..4)
            .min_by(|&u, &w| {
                (corners[u][0] + corners[u][1]).total_cmp(&(corners[w][0] + corners[w][1]))
            })
            .unwrap();
        corners.rotate_left(start);
        let Some((dot, ratio)) = quad_rigidity_residual(&corners, k, target_aspect) else {
            continue;
        };
        let residual = dot + ratio;
        if best.as_ref().map(|(r, _)| residual < *r).unwrap_or(true) {
            best = Some((residual, corners));
        }
    }
    best.and_then(|(residual, corners)| (residual <= 0.03).then_some(corners))
}

/// Longest side of a quad, in pixels.
fn quad_longest_side(corners: &[[f64; 2]; 4]) -> f64 {
    (0..4)
        .map(|i| {
            let a = corners[i];
            let b = corners[(i + 1) % 4];
            (b[0] - a[0]).hypot(b[1] - a[1])
        })
        .fold(0.0_f64, f64::max)
}

/// Automatic-detection size gate: a quad whose longest side is under 10% of the image's long
/// side is a backdrop fragment, not a calibration target. (On the real 50 MP capture the
/// automatic path ranked an 85 x 133 px wall patch first on one frame; at the 741 px detection
/// scale that patch is still above this floor, so the per-side straight-edge gate remains the
/// decisive test.) Manual `--card-corners` seeding bypasses this check: the operator's clicks
/// are the evidence that the target occupies that quad.
fn quad_passes_size_gate(corners: &[[f64; 2]; 4], image_long_side: f64) -> bool {
    if card_size_gate_sabotage() {
        return true;
    }
    quad_longest_side(corners) >= 0.10 * image_long_side
}

/// Expected rectangle aspect (`target` = width / height) and the relative tolerance a candidate
/// may miss it by before it is discarded. Grouped so the detector entry points stay within the
/// argument-count limit without an `#[allow]`.
#[derive(Clone, Copy)]
struct AspectSpec {
    target: f64,
    tol: f64,
}

/// Extract the best rectangular quad matching `target_aspect` (`w / h`) at arbitrary in-plane
/// rotation from a linear luminance image. Detection combines two illumination-adaptive paths —
/// (a) connected components of local-mean adaptive masks scored by minimum-area OBB (rotating
/// calipers) and (b) Canny non-maximum-suppression edges grouped into LSD-style straight segments
/// and intersected into rectangle hypotheses — then ranks all hypotheses by sub-pixel edge support.
/// No single global luminance threshold is used, so illumination gradients, low contrast and
/// partially occluded sides do not suppress detection. Sub-pixel parabolic refinement runs along
/// the outward normals of all 4 straight sides (excluding corner rounding zones).
/// Returns `[top_pts, right_pts, bottom_pts, left_pts]`.
/// Card detector. `intrinsics` enables the three-side completion
/// ([`complete_quad_from_three_sides`]) when one card side produces no usable LSD segment;
/// without it the detector needs all four sides as segments.
fn detect_rect_edge_points(
    luma: &[f64],
    rgb: Option<&[[f64; 3]]>,
    width: usize,
    height: usize,
    target_aspect: f64,
    aspect_tol: f64,
    intrinsics: Option<CardIntrinsics>,
) -> Result<[Vec<[f64; 2]>; 4]> {
    detect_rect_edge_points_impl(
        luma,
        rgb,
        width,
        height,
        AspectSpec {
            target: target_aspect,
            tol: aspect_tol,
        },
        false,
        intrinsics,
    )
}

/// Square-fiducial variant: keeps candidates that enclose another admitted quad.
///
/// A fiducial is defined by its outer border and necessarily encloses its own dark payload
/// cells (a `tag36h11` data block is a small square inside the black ring). The card-oriented
/// backdrop suppression in [`detect_rect_edge_points_impl`] would delete the fiducial itself
/// and leave an interior payload-cell block, whose cell grid decodes to noise.
fn detect_rect_edge_points_keep_enclosing(
    luma: &[f64],
    rgb: Option<&[[f64; 3]]>,
    width: usize,
    height: usize,
    target_aspect: f64,
    aspect_tol: f64,
) -> Result<[Vec<[f64; 2]>; 4]> {
    detect_rect_edge_points_impl(
        luma,
        rgb,
        width,
        height,
        AspectSpec {
            target: target_aspect,
            tol: aspect_tol,
        },
        true,
        None,
    )
}

fn detect_rect_edge_points_impl(
    luma: &[f64],
    rgb: Option<&[[f64; 3]]>,
    width: usize,
    height: usize,
    aspect: AspectSpec,
    keep_enclosing: bool,
    intrinsics: Option<CardIntrinsics>,
) -> Result<[Vec<[f64; 2]>; 4]> {
    if width < 16 || height < 16 || luma.len() < width * height {
        return Err(Error::msg("image too small for metric anchor detection"));
    }
    // Coarse-to-fine on high-resolution frames: candidate generation (adaptive masks + LSD
    // segments) and the fixed +-4 px sub-pixel window are sized for ~1-2 MP previews. On a
    // 50 MP frame with 10-25 px optical blur the candidate quad is several pixels off and the
    // fixed window cannot reach the true ridge, so detect on a block-averaged downsample
    // (long side ~760 px), scale the fitted quad back, and refine at full resolution with a
    // proportional +-1.5% of card width window.
    let long_side = width.max(height);
    if long_side > 800 {
        let step = long_side.div_ceil(760);
        let (sw, sh) = (width / step, height / step);
        if sw >= 32 && sh >= 32 {
            let small_luma = box_downsample(luma, width, height, step);
            let small_rgb = rgb
                .filter(|r| r.len() >= width * height)
                .map(|r| box_downsample_rgb(r, width, height, step));
            // The coarse frame is a block average: output pixel (x, y) covers source
            // [x*step, x*step+step), so intrinsics scale as fx/step, cx -> (cx+0.5)/step-0.5.
            let coarse_intrinsics = intrinsics.map(|k| CardIntrinsics {
                fx: k.fx / step as f64,
                fy: k.fy / step as f64,
                cx: (k.cx + 0.5) / step as f64 - 0.5,
                cy: (k.cy + 0.5) / step as f64 - 0.5,
            });
            let coarse = match detect_rect_edge_points_impl(
                &small_luma,
                small_rgb.as_deref(),
                sw,
                sh,
                aspect,
                keep_enclosing,
                coarse_intrinsics,
            ) {
                Ok(coarse) => coarse,
                Err(e) => {
                    if card_debug_enabled() {
                        eprintln!(
                            "[card-debug] coarse {sw}x{sh} (step={step}) candidate generation failed: {e}"
                        );
                    }
                    return Err(e);
                }
            };
            let l_top = fit_line_tls(&coarse[0])?;
            let l_right = fit_line_tls(&coarse[1])?;
            let l_bot = fit_line_tls(&coarse[2])?;
            let l_left = fit_line_tls(&coarse[3])?;
            // Block-average output pixel (x, y) covers source [x*step, x*step+step), whose
            // centre sits at (x + 0.5) * step - 0.5 in source pixel coordinates.
            let scale = |p: [f64; 2]| {
                [
                    (p[0] + 0.5) * step as f64 - 0.5,
                    (p[1] + 0.5) * step as f64 - 0.5,
                ]
            };
            let corners = [
                scale(intersect_lines(l_top, l_left)?),
                scale(intersect_lines(l_top, l_right)?),
                scale(intersect_lines(l_bot, l_right)?),
                scale(intersect_lines(l_bot, l_left)?),
            ];
            // Signed gradients, not just magnitude: the refinement at full resolution must be
            // able to reject an opposite-polarity edge (highlight rim, printed border) whose
            // magnitude exceeds the card boundary's. Peak cost is one extra f64 plane.
            let (gx, gy) = match rgb {
                Some(rgb) if rgb.len() >= width * height => {
                    let (gx, gy, _) = color_sobel_gradients(rgb, width, height);
                    (gx, gy)
                }
                _ => {
                    let (gx, gy, _) = sobel_gradients(luma, width, height);
                    (gx, gy)
                }
            };
            let max_mag = gx
                .iter()
                .zip(&gy)
                .fold(0.0_f64, |m, (a, b)| m.max(a.hypot(*b)));
            if max_mag < 1e-3 {
                return Err(Error::msg(
                    "image has negligible gradient contrast — no visible calibration anchor",
                ));
            }
            let card_w = (0..4)
                .map(|i| {
                    let a = corners[i];
                    let b = corners[(i + 1) % 4];
                    (b[0] - a[0]).hypot(b[1] - a[1])
                })
                .fold(0.0_f64, f64::max);
            let search_rad = (0.015 * card_w).clamp(3.0, 0.05 * width.min(height) as f64);
            if card_debug_enabled() {
                eprintln!(
                    "[card-debug] coarse quad scaled to full res: corners={} card_w={card_w:.1} search_rad={search_rad:.1}",
                    card_debug_quad(&corners)
                );
            }
            let refined = sample_quad_edges(
                &gx,
                &gy,
                width,
                height,
                corners,
                search_rad,
                max_mag * 0.25,
                None,
            );
            if card_debug_enabled() {
                match &refined {
                    Ok(s) => eprintln!(
                        "[card-debug] full-res refine ok: sides={}/{}/{}/{}",
                        s[0].len(),
                        s[1].len(),
                        s[2].len(),
                        s[3].len()
                    ),
                    Err(e) => eprintln!("[card-debug] full-res refine failed: {e}"),
                }
            }
            return refined;
        }
    }
    // Chromatic edges can be invisible in luma (a card whose average luma matches the skin
    // behind it). When RGB is available, take each pixel's gradient from the channel with the
    // largest Sobel magnitude, so equal-luma chroma boundaries still form edges.
    let (gx, gy, mag) = match rgb {
        Some(rgb) if rgb.len() >= width * height => color_sobel_gradients(rgb, width, height),
        _ => sobel_gradients(luma, width, height),
    };
    let max_mag = mag.iter().copied().fold(0.0_f64, f64::max);
    if max_mag < 1e-3 {
        return Err(Error::msg(
            "image has negligible gradient contrast — no visible calibration anchor",
        ));
    }

    // Sub-pixel refinement gates on a gradient-magnitude floor; detection itself is adaptive
    // (local-mean masks + Canny/LSD edges), never a single global luminance threshold.
    let edge_thr = max_mag * 0.25;

    let edge = adaptive_edge_map(&gx, &gy, &mag, width, height);
    let edge_pts: Vec<[f64; 2]> = (0..width * height)
        .filter(|&i| edge[i])
        .map(|i| [(i % width) as f64, (i / width) as f64])
        .collect();
    if card_debug_enabled() {
        eprintln!(
            "[card-debug] edge points={} max_mag={max_mag:.4} edge_thr={edge_thr:.4} size={width}x{height}",
            edge_pts.len()
        );
        if let Some(probe) = card_debug_probe_quad() {
            eprintln!("[card-debug] probe quad {}", card_debug_quad(&probe));
            match sample_quad_edges(&gx, &gy, width, height, probe, 4.0, edge_thr, None) {
                Ok(s) => eprintln!(
                    "[card-debug] probe sides={}/{}/{}/{}",
                    s[0].len(),
                    s[1].len(),
                    s[2].len(),
                    s[3].len()
                ),
                Err(e) => eprintln!("[card-debug] probe sampling failed: {e}"),
            }
        }
    }

    let mut candidates: Vec<QuadCandidate> = Vec::new();
    // (a) Adaptive thresholding at two window scales and both polarities.
    let ii = luma_integral_image(luma, width, height);
    let min_dim = width.min(height);
    for radius in [(min_dim / 8).max(6), (min_dim / 3).max(10)] {
        let mean = box_mean_from_integral(&ii, width, height, radius);
        for bright in [true, false] {
            let mask = adaptive_foreground_mask(luma, &mean, 0.02, bright);
            if card_debug_enabled() {
                eprintln!("[card-debug] mask pass radius={radius} bright={bright}");
            }
            if let Some(mut candidate) =
                rect_candidate_from_mask(&mask, width, height, aspect.target, aspect.tol)
            {
                // Outward derivative of a bright interior is negative (`gy` is down-positive,
                // the top side's outward normal points up), so bright => -1, dark => +1.
                candidate.contrast = if bright { -1.0 } else { 1.0 };
                if card_debug_enabled() {
                    eprintln!(
                        "[card-debug] mask r={radius} bright={bright} best: corners={} aspect_err={:.3} score={:.1}",
                        card_debug_quad(&candidate.corners),
                        candidate.aspect_err,
                        candidate.score
                    );
                }
                candidates.push(candidate);
            }
        }
    }
    // (b) Canny/LSD-style straight segments + rectangle fit.
    // 72 segments: a cluttered card face (PAN digits, chip, hologram) contributes many short
    // LSD segments; 24 discarded real sides on dense 50 MP frames.
    let segs = line_segments_from_edges(&edge, &gx, &gy, width, height, 72);
    if card_debug_enabled() {
        eprintln!("[card-debug] lsd segments={}", segs.len());
        let mut longest = segs.clone();
        longest.sort_by(|a, b| {
            let la = (a.1[0] - a.0[0]).hypot(a.1[1] - a.0[1]);
            let lb = (b.1[0] - b.0[0]).hypot(b.1[1] - b.0[1]);
            lb.total_cmp(&la)
        });
        for &(a, b) in longest.iter() {
            eprintln!(
                "[card-debug] lsd seg len={:.1} ({:.1},{:.1})->({:.1},{:.1}) ang={:.1}",
                (b[0] - a[0]).hypot(b[1] - a[1]),
                a[0],
                a[1],
                b[0],
                b[1],
                (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees()
            );
        }
    }
    let (lsd_best, completions) = quad_from_line_segments(
        &segs,
        &edge_pts,
        width,
        height,
        aspect.target,
        aspect.tol,
        intrinsics,
    );
    match lsd_best {
        Some(candidate) => {
            if card_debug_enabled() {
                eprintln!(
                    "[card-debug] lsd best: corners={} aspect_err={:.3} score={:.1}",
                    card_debug_quad(&candidate.corners),
                    candidate.aspect_err,
                    candidate.score
                );
            }
            candidates.push(candidate);
        }
        None => {
            if card_debug_enabled() {
                eprintln!("[card-debug] lsd: no rectangle hypothesis passed");
            }
        }
    }
    // Three-side completions: the constructed side is a few px off by design (its position comes
    // from the metric rigidity, not the pixels), so sample it with a wider window, re-fit all
    // four lines, and let the normal ranking decide.
    for quad in completions {
        if card_debug_enabled() {
            eprintln!(
                "[card-debug] lsd 3-side completion: corners={}",
                card_debug_quad(&quad)
            );
        }
        let Ok(samples) = sample_quad_edges(&gx, &gy, width, height, quad, 10.0, edge_thr, None)
        else {
            if card_debug_enabled() {
                eprintln!("[card-debug] lsd 3-side completion: sampling failed");
            }
            continue;
        };
        let (Ok(l_top), Ok(l_right), Ok(l_bot), Ok(l_left)) = (
            fit_line_tls(&samples[0]),
            fit_line_tls(&samples[1]),
            fit_line_tls(&samples[2]),
            fit_line_tls(&samples[3]),
        ) else {
            continue;
        };
        let (Ok(tl), Ok(tr), Ok(br), Ok(bl)) = (
            intersect_lines(l_top, l_left),
            intersect_lines(l_top, l_right),
            intersect_lines(l_bot, l_right),
            intersect_lines(l_bot, l_left),
        ) else {
            continue;
        };
        let corners = [tl, tr, br, bl];
        let qw =
            0.5 * ((tr[0] - tl[0]).hypot(tr[1] - tl[1]) + (bl[0] - br[0]).hypot(bl[1] - br[1]));
        let qh =
            0.5 * ((br[0] - tr[0]).hypot(br[1] - tr[1]) + (tl[0] - bl[0]).hypot(tl[1] - bl[1]));
        if qw < 8.0 || qh < 8.0 {
            continue;
        }
        let err = ((qw / qh - aspect.target).abs() / aspect.target)
            .min((qh / qw - aspect.target).abs() / aspect.target);
        if err > aspect.tol {
            continue;
        }
        let score = quad_rank_score(&corners, &edge_pts) / (1.0 + 4.0 * err);
        if card_debug_enabled() {
            eprintln!(
                "[card-debug] lsd 3-side refit: corners={} aspect_err={err:.3} score={score:.1}",
                card_debug_quad(&corners)
            );
        }
        candidates.push(QuadCandidate::from_corners(corners, err, score));
    }

    // Rank all hypotheses by the same criterion: sub-pixel edge support of the 4 sides,
    // weighted by the weakest side's coverage so backdrop fragments cannot win on raw count.
    let mut candidates: Vec<QuadCandidate> = candidates
        .into_iter()
        .filter(|c| {
            let admitted = quad_passes_size_gate(&c.corners, long_side as f64);
            if !admitted && card_debug_enabled() {
                eprintln!(
                    "[card-debug] size gate rejects corners={} longest={:.1} < {:.1}",
                    card_debug_quad(&c.corners),
                    quad_longest_side(&c.corners),
                    0.10 * long_side as f64
                );
            }
            admitted
        })
        .collect();
    if card_debug_enabled() {
        eprintln!(
            "[card-debug] candidates after size gate: {}",
            candidates.len()
        );
    }
    // A larger admitted rectangle that strictly encloses another admitted rectangle is a
    // backdrop, not the calibration target: a card held in front of a monitor/backdrop has
    // its own boundary inside the backdrop's, while the backdrop's perimeter-length edge
    // support otherwise outranks the card even when both pass the aspect gate (16:10
    // monitor: aspect err 0.009, rank 2624 vs the card's 536 on the contract scene). The
    // area factor keeps duplicate detections of the same object from suppressing each
    // other, and the innermost admitted quad always survives, so the chain cannot empty.
    // The card path suppresses an enclosing same-aspect rectangle (a monitor or backdrop behind
    // the card). The square-fiducial path keeps it: a fiducial's outer border encloses its dark
    // payload cells by construction, and suppressing it leaves an interior cell block whose cell
    // grid decodes to noise.
    let suppress_enclosed = if keep_enclosing {
        fiducial_enclosure_sabotage()
    } else {
        !card_rank_area_sabotage()
    };
    if suppress_enclosed {
        let mut enclosed = vec![false; candidates.len()];
        for outer in 0..candidates.len() {
            let outer_area = polygon_area_2d(&candidates[outer].corners);
            for inner in 0..candidates.len() {
                if outer == inner {
                    continue;
                }
                let inner_area = polygon_area_2d(&candidates[inner].corners);
                if outer_area > 1.10 * inner_area
                    && quad_encloses(&candidates[outer].corners, &candidates[inner].corners, 2.0)
                {
                    if card_debug_enabled() {
                        eprintln!(
                            "[card-debug] enclosure suppresses corners={}",
                            card_debug_quad(&candidates[outer].corners)
                        );
                    }
                    enclosed[outer] = true;
                    break;
                }
            }
        }
        candidates = candidates
            .into_iter()
            .zip(enclosed)
            .filter_map(|(candidate, enclosed)| (!enclosed).then_some(candidate))
            .collect();
    }
    if card_debug_enabled() {
        eprintln!(
            "[card-debug] candidates entering rank: {}",
            candidates.len()
        );
        for c in &candidates {
            eprintln!(
                "[card-debug] rank cand corners={} aspect_err={:.3} score={:.1} contrast={:.1} rank={:.1}",
                card_debug_quad(&c.corners),
                c.aspect_err,
                c.score,
                c.contrast,
                quad_rank_score(&c.corners, &edge_pts) / (1.0 + 4.0 * c.aspect_err)
            );
        }
    }
    let quad = candidates
        .into_iter()
        .max_by(|a, b| {
            let sa = quad_rank_score(&a.corners, &edge_pts) / (1.0 + 4.0 * a.aspect_err);
            let sb = quad_rank_score(&b.corners, &edge_pts) / (1.0 + 4.0 * b.aspect_err);
            sa.total_cmp(&sb)
        })
        .ok_or_else(|| {
            Error::msg(format!(
                "no calibration target matching aspect ratio {:.3} detected in {width}x{height} image",
                aspect.target
            ))
        })?;
    if card_debug_enabled() {
        eprintln!(
            "[card-debug] winner corners={} aspect_err={:.3} contrast={:.1}",
            card_debug_quad(&quad.corners),
            quad.aspect_err,
            quad.contrast
        );
    }

    sample_quad_edges(
        &gx,
        &gy,
        width,
        height,
        quad.corners,
        4.0,
        edge_thr,
        quad.polarity(),
    )
}

/// Keep only the samples that lie on one straight line: deterministic 2-point-RANSAC + TLS fit,
/// then drop every sample farther than `inlier_px` from the fitted line.
///
/// The per-side sampler accepts every sub-pixel ridge above the side's contrast floor, so a
/// parallel distractor (printed border, specular streak, shadow line) can survive as a second
/// cluster and tilt the line used for the corner intersections. Samples are independent, so a
/// distance filter against the RANSAC line removes the cluster without biasing the edge.
fn straight_edge_inliers(pts: &[[f64; 2]], inlier_px: f64) -> Vec<[f64; 2]> {
    if pts.len() < 3 || card_no_ransac_sabotage() {
        return pts.to_vec();
    }
    let Ok([a, b, c]) = fit_line_tls_ransac(pts, inlier_px) else {
        return pts.to_vec();
    };
    pts.iter()
        .copied()
        .filter(|p| (a * p[0] + b * p[1] + c).abs() <= inlier_px)
        .collect()
}

/// Sample sub-pixel edge positions along the outward normal of each of the 4 oriented sides,
/// strictly excluding the outer 16% near each corner (excludes the 3.18 mm GOST ID-1 rounded
/// corner arcs). `search_rad` is the half-width of the gradient search in pixels; the automatic
/// path uses 4 px, the coarse-click / pyramid paths use a proportional window.
///
/// `polarity` selects which luminance transitions count as the target's boundary. The outward
/// normal points away from the quad interior, so a bright target on a darker background has a
/// negative outward directional derivative `d = gx*nx + gy*ny` on every side (`Some(-1.0)`), a
/// dark target on a brighter background has `Some(+1.0)`, and `None` accepts either sign with
/// the strongest `|d|` (the pre-polarity behaviour). With a known polarity an opposite-polarity
/// edge inside the search window — a specular highlight line, a printed border, the bright rim
/// above a contact shadow — is ineligible instead of pulling the sample off the true boundary.
/// When the polarity is unknown, one sign is voted over all four sides together (so a single
/// side carrying a stronger opposite edge cannot flip it) and every side is re-sampled
/// restricted to that sign; a side with fewer than 3 samples retries the opposite sign, so a
/// target that is brighter than one background and darker than another still keeps all four
/// sides, and a wrong-polarity candidate cannot veto its own quad.
///
/// Each side's acceptance floor is adaptive: `max(0.25 x the side's own strongest signed
/// response, 0.01)`. A single global `0.25 x max_mag` floor (still passed as `edge_thr` for the
/// diagnosis) lets one high-contrast line anywhere in the frame set the floor for every side;
/// on the real 50 MP captures the card's contact-shadowed bottom edge measured `d = 0.085`
/// while the global floors were `0.105` and `0.153`, so that side returned zero samples.
/// `ABRAS_SCAN_CARD_DEBUG=1` prints the post-RANSAC sample count of every side, so a real
/// capture can be triaged without a failing run (the success path is otherwise silent).
// The 8 parameters are the sampler contract itself: the signed gradient field and its
// geometry, the quad, the search window, the gradient floor, and the expected polarity.
#[allow(clippy::too_many_arguments)]
fn sample_quad_edges(
    gx: &[f64],
    gy: &[f64],
    width: usize,
    height: usize,
    corners: [[f64; 2]; 4],
    search_rad: f64,
    edge_thr: f64,
    polarity: Option<f64>,
) -> Result<[Vec<[f64; 2]>; 4]> {
    let refine_1d = |v_prev: f64, v_cur: f64, v_next: f64| -> f64 {
        let denom = v_prev - 2.0 * v_cur + v_next;
        if denom.abs() > 1e-12 {
            (0.5 * (v_prev - v_next) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    };

    // Signed directional derivative of the luminance along `n` at a sub-pixel position, from the
    // bilinear Sobel field. `sign == 0.0` scores by `|d|` (either polarity eligible); otherwise
    // only edges with `sign * d > 0` can reach the threshold.
    let score_at = |x: f64, y: f64, n: [f64; 2], sign: f64| -> (f64, f64) {
        let d = bilinear_luma(gx, width, height, x, y) * n[0]
            + bilinear_luma(gy, width, height, x, y) * n[1];
        (if sign == 0.0 { d.abs() } else { sign * d }, d)
    };

    // Per-side adaptive floor: one bright specular line or printed border anywhere in the
    // frame used to set the global floor for every side (`0.25 * max_mag` over the whole
    // image), so a genuine card edge in contact shadow (measured d = 0.085 on the bottom edge
    // of the real 50 MP capture) sat below it and produced zero samples. Each side now gates
    // on a quarter of its own strongest response, with a small absolute floor above 8-bit
    // quantisation noise (one gradient unit is one full-contrast step).
    const SIDE_EDGE_FLOOR: f64 = 0.01;
    let sample_side = |p_start: [f64; 2],
                       p_end: [f64; 2],
                       outward_n: [f64; 2],
                       sign: f64|
     -> (Vec<[f64; 2]>, f64) {
        let dx = p_end[0] - p_start[0];
        let dy = p_end[1] - p_start[1];
        let side_len = dx.hypot(dy);
        let n_steps = (side_len * 0.68).round().clamp(6.0, 200.0) as usize;
        let s_max = search_rad.ceil().max(1.0) as isize;
        // Pass 1: the strongest response on this side's own strip sets its floor.
        let mut rows: Vec<(f64, isize, f64, f64, f64)> = Vec::with_capacity(n_steps);
        let mut side_max = f64::NEG_INFINITY;
        for i in 0..n_steps {
            let frac = 0.16 + 0.68 * ((i as f64) / ((n_steps - 1).max(1) as f64));
            let bx = p_start[0] + frac * dx;
            let by = p_start[1] + frac * dy;
            let mut best_s = 0isize;
            let mut best_score = f64::NEG_INFINITY;
            let mut best_d = 0.0_f64;
            for s in -s_max..=s_max {
                let sx = bx + (s as f64) * outward_n[0];
                let sy = by + (s as f64) * outward_n[1];
                if sx >= 1.0 && sy >= 1.0 && sx < (width - 2) as f64 && sy < (height - 2) as f64 {
                    let (score, d) = score_at(sx, sy, outward_n, sign);
                    if score > best_score {
                        best_score = score;
                        best_s = s;
                        best_d = d;
                    }
                }
            }
            side_max = side_max.max(best_score);
            rows.push((best_score, best_s, best_d, bx, by));
        }
        let side_thr = if card_global_floor_sabotage() {
            edge_thr
        } else {
            (0.25 * side_max).max(SIDE_EDGE_FLOOR)
        };
        // Pass 2: accept against the side's own floor and refine the peak sub-pixel.
        let mut pts = Vec::with_capacity(n_steps);
        let mut vote = 0.0_f64;
        for (best_score, best_s, best_d, bx, by) in rows {
            if best_score >= side_thr {
                let sm = (best_s - 1) as f64;
                let s0 = best_s as f64;
                let sp = (best_s + 1) as f64;
                let (vm, _) = score_at(
                    bx + sm * outward_n[0],
                    by + sm * outward_n[1],
                    outward_n,
                    sign,
                );
                let (vp, _) = score_at(
                    bx + sp * outward_n[0],
                    by + sp * outward_n[1],
                    outward_n,
                    sign,
                );
                let ds = s0 + refine_1d(vm, best_score, vp);
                pts.push([bx + ds * outward_n[0], by + ds * outward_n[1]]);
                vote += best_d;
            }
        }
        (pts, vote)
    };

    let [tl, tr, br, bl] = corners;
    let u_len = (tr[0] - tl[0]).hypot(tr[1] - tl[1]).max(1e-9);
    let v_len = (bl[0] - tl[0]).hypot(bl[1] - tl[1]).max(1e-9);
    let u = [(tr[0] - tl[0]) / u_len, (tr[1] - tl[1]) / u_len];
    let v = [(bl[0] - tl[0]) / v_len, (bl[1] - tl[1]) / v_len];
    let sides = [
        (tl, tr, [-v[0], -v[1]]),
        (tr, br, u),
        (bl, br, v),
        (tl, bl, [-u[0], -u[1]]),
    ];
    // Polarity is a property of the object, not of one side: when the caller has no evidence,
    // the sign is voted over all four sides at once, so one side carrying a stronger opposite
    // edge (a highlight, a printed border, a backdrop line) cannot flip the decision — the
    // three clean sides outvote it.
    let sign = match polarity {
        Some(s) => s,
        None => {
            let vote: f64 = sides
                .iter()
                .map(|&(a, b, n)| sample_side(a, b, n, 0.0).1)
                .sum();
            if vote >= 0.0 { 1.0 } else { -1.0 }
        }
    };
    let mut sampled: [Vec<[f64; 2]>; 4] = Default::default();
    for (i, &(a, b, n)) in sides.iter().enumerate() {
        let mut kept = straight_edge_inliers(&sample_side(a, b, n, sign).0, 1.0);
        // A side whose contrast against its own background has the other sign (a card brighter
        // than the wall behind its top edge but darker than the desk below it) keeps its edges:
        // retry the opposite sign and take it when the chosen one has fewer straight inliers.
        if kept.len() < 3 {
            let alt = straight_edge_inliers(&sample_side(a, b, n, -sign).0, 1.0);
            if alt.len() > kept.len() {
                kept = alt;
            }
        }
        sampled[i] = kept;
    }
    let [top_pts, right_pts, bot_pts, left_pts] = sampled;

    if card_debug_enabled() {
        eprintln!(
            "[card-debug] side samples: top={} right={} bottom={} left={} quad={} search_rad={search_rad:.1} sign={sign:.1}",
            top_pts.len(),
            right_pts.len(),
            bot_pts.len(),
            left_pts.len(),
            card_debug_quad(&corners),
        );
    }

    if top_pts.len() < 3 || right_pts.len() < 3 || bot_pts.len() < 3 || left_pts.len() < 3 {
        return Err(Error::msg(format!(
            "detected candidate target lacks clean straight edges on all 4 sides \
             (top={}, right={}, bottom={}, left={}; tl=({:.1},{:.1}) tr=({:.1},{:.1}) \
             br=({:.1},{:.1}) bl=({:.1},{:.1}); edge_thr={:.4})",
            top_pts.len(),
            right_pts.len(),
            bot_pts.len(),
            left_pts.len(),
            tl[0],
            tl[1],
            tr[0],
            tr[1],
            br[0],
            br[1],
            bl[0],
            bl[1],
            edge_thr
        )));
    }

    Ok([top_pts, right_pts, bot_pts, left_pts])
}

/// Real image-space **ISO/IEC 7810 ID-1** payment-card detector (`85.60 × 53.98 mm`).
/// Extracts straight card edges excluding the 3.18 mm rounded corners, performs sub-pixel TLS line
/// intersections, and optionally localizes the ISO/IEC 7816-2 contact chip inside the card ROI.
/// `region` only labels the returned [`MetricAnchorKind`]; the geometry is shared by US CR80,
/// EU ISO/IEC 7810 ID-1 and Russian GOST R ISO/IEC 7810-2006 cards.
pub fn detect_payment_card_in_image(
    luma: &[f64],
    width: usize,
    height: usize,
    vertical_layout: bool,
    region: CardRegion,
) -> Result<DetectedMetricAnchor> {
    detect_payment_card_in_image_with_context(
        luma,
        None,
        width,
        height,
        vertical_layout,
        region,
        None,
    )
}

/// Card detector with optional colour planes and camera intrinsics.
///
/// `rgb` enables chroma-gradient detection for cards whose luma matches the background;
/// `intrinsics` switches the metric scale to the perspective-correct homography decomposition
/// (see [`calibrate_payment_card_id1_with_intrinsics`]).
pub fn detect_payment_card_in_image_with_context(
    luma: &[f64],
    rgb: Option<&[[f64; 3]]>,
    width: usize,
    height: usize,
    vertical_layout: bool,
    region: CardRegion,
    intrinsics: Option<CardIntrinsics>,
) -> Result<DetectedMetricAnchor> {
    detect_payment_card_in_image_with_warp(
        luma,
        rgb,
        width,
        height,
        vertical_layout,
        region,
        intrinsics,
        None,
    )
}

/// [`detect_payment_card_in_image_with_context`] with the DNG OpcodeList3
/// `WarpRectilinear` model applied analytically (zero resampling): edge samples are mapped to
/// the rectilinear pixel frame before the TLS/RANSAC line fit and the metric scale, while the
/// returned `sharp_corners_px` are mapped back to sensor pixels for the in-place privacy scrub.
#[allow(clippy::too_many_arguments)]
pub fn detect_payment_card_in_image_with_warp(
    luma: &[f64],
    rgb: Option<&[[f64; 3]]>,
    width: usize,
    height: usize,
    vertical_layout: bool,
    region: CardRegion,
    intrinsics: Option<CardIntrinsics>,
    warp: Option<&WarpRectilinearOpcode>,
) -> Result<DetectedMetricAnchor> {
    let warp_ctx: Option<CardWarp<'_>> = warp.map(|op| (op, width, height));
    let target_aspect = if vertical_layout {
        ID1_HEIGHT_MM / ID1_WIDTH_MM
    } else {
        ID1_ASPECT
    };
    let [top, right, bot, left] = detect_rect_edge_points(
        luma,
        rgb,
        width,
        height,
        target_aspect,
        CARD_ASPECT_TOLERANCE,
        intrinsics,
    )?;

    // Check expected ISO 7816-2 chip ROI for a high-contrast metallic contact pad centroid
    // (raw sensor pixels, matching sharp_corners_px).
    let prelim = calibrate_payment_card_id1_impl(
        [&top, &right, &bot, &left],
        None,
        vertical_layout,
        region,
        intrinsics,
        warp_ctx,
    )?;
    let [tl, tr, _, bl] = prelim.sharp_corners_px;
    let ux = (ISO7816_CHIP_CENTER_X_MM / ID1_WIDTH_MM).clamp(0.05, 0.95);
    let uy = (ISO7816_CHIP_CENTER_Y_MM / ID1_HEIGHT_MM).clamp(0.05, 0.95);
    let expected_chip = [
        tl[0] + ux * (tr[0] - tl[0]) + uy * (bl[0] - tl[0]),
        tl[1] + ux * (tr[1] - tl[1]) + uy * (bl[1] - tl[1]),
    ];
    let card_w = (tr[0] - tl[0]).hypot(tr[1] - tl[1]);
    let search_r = (card_w * 0.08).clamp(2.0, 24.0) as isize;
    let cx0 = expected_chip[0].round() as isize;
    let cy0 = expected_chip[1].round() as isize;

    // Measure interior median vs local chip ROI contrast.
    let center_x = ((tl[0] + tr[0] + bl[0]) / 3.0).clamp(0.0, (width - 1) as f64) as usize;
    let center_y = ((tl[1] + tr[1] + bl[1]) / 3.0).clamp(0.0, (height - 1) as f64) as usize;
    let card_bg = luma[center_y * width + center_x];
    let mut w_sum = 0.0_f64;
    let mut wx = 0.0_f64;
    let mut wy = 0.0_f64;
    for dy in -search_r..=search_r {
        for dx in -search_r..=search_r {
            let px = cx0 + dx;
            let py = cy0 + dy;
            if px >= 1 && py >= 1 && (px as usize) < width - 1 && (py as usize) < height - 1 {
                let diff = (luma[(py as usize) * width + (px as usize)] - card_bg).abs();
                if diff > 0.12 {
                    w_sum += diff;
                    wx += diff * (px as f64);
                    wy += diff * (py as f64);
                }
            }
        }
    }
    let chip_opt = if w_sum > 0.5 {
        Some([wx / w_sum, wy / w_sum])
    } else {
        None
    };

    calibrate_payment_card_id1_impl(
        [&top, &right, &bot, &left],
        chip_opt,
        vertical_layout,
        region,
        intrinsics,
        warp_ctx,
    )
}

/// Metric anchor from 4 coarse user clicks on the card's corners, ordered **TL, TR, BR, BL**
/// in the card's own frame (clockwise on screen; this also holds for a rolled or upside-down
/// card, and a negative winding is rejected as a click-order error).
///
/// The clicks only seed the quad: sub-pixel edge samples are taken along each of the 4 sides
/// with a proportional search window (`2%` of the longest side, clamped to `[3 px, 5%]` of the
/// shorter image dimension), then the same deterministic 2-point-RANSAC + TLS fit used by the
/// automatic path snaps the 4 edges. The metric scale comes from the card homography
/// decomposition when intrinsics are known (otherwise side-length averaging, as before).
///
/// `warp` (DNG OpcodeList3 `WarpRectilinear`) rectifies the edge samples before the line fit;
/// the returned corners stay in sensor pixels.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_card_from_coarse_corners(
    luma: &[f64],
    rgb: Option<&[[f64; 3]]>,
    width: usize,
    height: usize,
    corners: [[f64; 2]; 4],
    vertical_layout: bool,
    region: CardRegion,
    intrinsics: Option<CardIntrinsics>,
    warp: Option<&WarpRectilinearOpcode>,
) -> Result<DetectedMetricAnchor> {
    if width < 16 || height < 16 || luma.len() < width * height {
        return Err(Error::msg("image too small for metric anchor detection"));
    }
    for c in corners {
        if !c[0].is_finite() || !c[1].is_finite() {
            return Err(Error::msg("--card-corners contains non-finite coordinates"));
        }
    }
    // Reject a counter-clockwise click order outright: the outward edge normals would point
    // into the card and the snapper would sample the card face instead of its boundary.
    let winding: f64 = (0..4)
        .map(|i| {
            let a = corners[i];
            let b = corners[(i + 1) % 4];
            a[0] * b[1] - b[0] * a[1]
        })
        .sum();
    if winding <= 0.0 {
        return Err(Error::msg(
            "--card-corners must be clicked in TL,TR,BR,BL order (clockwise on screen)",
        ));
    }
    let (gx, gy, _) = match rgb {
        Some(rgb) if rgb.len() >= width * height => color_sobel_gradients(rgb, width, height),
        _ => sobel_gradients(luma, width, height),
    };
    let max_mag = gx
        .iter()
        .zip(&gy)
        .fold(0.0_f64, |m, (a, b)| m.max(a.hypot(*b)));
    if max_mag < 1e-3 {
        return Err(Error::msg(
            "image has negligible gradient contrast — no visible calibration anchor",
        ));
    }
    let side_max = (0..4)
        .map(|i| {
            let a = corners[i];
            let b = corners[(i + 1) % 4];
            (b[0] - a[0]).hypot(b[1] - a[1])
        })
        .fold(0.0_f64, f64::max);
    let search_rad = (0.02 * side_max).clamp(3.0, 0.05 * width.min(height) as f64);
    let edge_thr = max_mag * 0.25;
    // Manual corners carry no polarity evidence; the sampler self-estimates it per side.
    let [top, right, bot, left] =
        sample_quad_edges(&gx, &gy, width, height, corners, search_rad, edge_thr, None)?;
    calibrate_payment_card_id1_impl(
        [&top, &right, &bot, &left],
        None,
        vertical_layout,
        region,
        intrinsics,
        warp.map(|op| (op, width, height)),
    )
}

/// Real image-space **square fiducial detector** (AprilTag3/ChArUco-style board) using Sobel
/// edge extraction and 4-side TLS line intersections.
///
/// Fits the outer quadrilateral and optionally decodes a `tag36h11` payload. It does not
/// interpret a ChArUco chessboard layout; `side_mm` must be supplied by the caller.
pub fn detect_square_fiducial_in_image(
    luma: &[f64],
    width: usize,
    height: usize,
    side_mm: f64,
) -> Result<DetectedMetricAnchor> {
    let [top, right, bot, left] =
        detect_rect_edge_points_keep_enclosing(luma, None, width, height, 1.0, 0.12)?;
    let l_top = fit_line_tls(&top)?;
    let l_right = fit_line_tls(&right)?;
    let l_bot = fit_line_tls(&bot)?;
    let l_left = fit_line_tls(&left)?;
    let tl = intersect_lines(l_top, l_left)?;
    let tr = intersect_lines(l_top, l_right)?;
    let br = intersect_lines(l_bot, l_right)?;
    let bl = intersect_lines(l_bot, l_left)?;
    let mut anchor = calibrate_square_fiducial_anchor([tl, tr, br, bl], side_mm)?;
    anchor.tag36h11 = decode_tag36h11(luma, width, height, [tl, tr, br, bl]);
    Ok(anchor)
}

/// Permanently scrub all pixels inside the detected Russian debit card's privacy mask in-place
/// (zeroing PAN/CVV/holder name before SfM feature extraction or surfel photometric refinement).
pub fn scrub_card_privacy_in_place(
    rgb: &mut [[f64; 3]],
    luma: &mut [f64],
    width: usize,
    height: usize,
    anchor: &DetectedMetricAnchor,
) -> usize {
    if !anchor.privacy_masked {
        return 0;
    }
    // Bounding box of the four sharp card corners; the privacy quad is inset inside it.
    let corners = anchor.sharp_corners_px;
    let x0 = corners.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let x1 = corners
        .iter()
        .map(|p| p[0])
        .fold(f64::NEG_INFINITY, f64::max);
    let y0 = corners.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let y1 = corners
        .iter()
        .map(|p| p[1])
        .fold(f64::NEG_INFINITY, f64::max);
    let ix0 = (x0.floor().max(0.0) as usize).min(width);
    let iy0 = (y0.floor().max(0.0) as usize).min(height);
    let ix1 = (x1.ceil().max(0.0) as usize).min(width);
    let iy1 = (y1.ceil().max(0.0) as usize).min(height);
    let mut scrubbed = 0usize;
    for y in iy0..iy1 {
        for x in ix0..ix1 {
            if is_inside_card_privacy_mask(anchor, x as f64, y as f64) {
                let idx = y * width + x;
                if idx < rgb.len() {
                    rgb[idx] = [0.0, 0.0, 0.0];
                }
                if idx < luma.len() {
                    luma[idx] = 0.0;
                }
                scrubbed += 1;
            }
        }
    }
    scrubbed
}

/// Extract sub-pixel Harris-Stephens corner keypoints (`det(M) - 0.04 * tr(M)^2`) with
/// 5×5 non-maximum suppression.
pub fn extract_harris_keypoints(
    luma: &[f64],
    width: usize,
    height: usize,
    max_pts: usize,
) -> Vec<[f64; 2]> {
    extract_harris_keypoints_masked(luma, None, width, height, max_pts)
}

/// [`extract_harris_keypoints`] with a per-pixel exclusion mask: `mask[i] == true` means pixel
/// `i` must never seed a feature (the P1-5 Lab wall/card mask). A mask shorter than
/// `width * height` is ignored. Masked pixels are removed from the Harris response field before
/// the peak threshold and the 5×5 non-maximum suppression, so a masked strong corner neither
/// raises the acceptance threshold nor suppresses an unmasked neighbour.
pub fn extract_harris_keypoints_masked(
    luma: &[f64],
    mask: Option<&[bool]>,
    width: usize,
    height: usize,
    max_pts: usize,
) -> Vec<[f64; 2]> {
    if width < 12 || height < 12 || luma.len() < width * height {
        return Vec::new();
    }
    let (gx, gy, _) = sobel_gradients(luma, width, height);
    let mut resp = vec![0.0_f64; width * height];

    for y in 4..(height - 4) {
        for x in 4..(width - 4) {
            let mut sxx = 0.0_f64;
            let mut syy = 0.0_f64;
            let mut sxy = 0.0_f64;
            for oy in -1isize..=1 {
                for ox in -1isize..=1 {
                    let idx = ((y as isize + oy) as usize) * width + ((x as isize + ox) as usize);
                    let dx = gx[idx];
                    let dy = gy[idx];
                    sxx += dx * dx;
                    syy += dy * dy;
                    sxy += dx * dy;
                }
            }
            let det = sxx * syy - sxy * sxy;
            let tr = sxx + syy;
            let r = det - 0.04 * tr * tr;
            if r > 0.0 {
                resp[y * width + x] = r;
            }
        }
    }

    if let Some(m) = mask.filter(|m| m.len() >= width * height) {
        for (r, &excluded) in resp.iter_mut().zip(m) {
            if excluded {
                *r = 0.0;
            }
        }
    }
    let max_r = resp.iter().copied().fold(0.0_f64, f64::max);
    if max_r <= 1e-12 {
        return Vec::new();
    }
    let thr = max_r * 0.005;
    let mut candidates: Vec<(f64, [f64; 2])> = Vec::new();
    for y in 5..(height - 5) {
        for x in 5..(width - 5) {
            let r = resp[y * width + x];
            if r < thr {
                continue;
            }
            let mut is_max = true;
            'nms: for oy in -2isize..=2 {
                for ox in -2isize..=2 {
                    if ox == 0 && oy == 0 {
                        continue;
                    }
                    let nr =
                        resp[((y as isize + oy) as usize) * width + ((x as isize + ox) as usize)];
                    if nr > r {
                        is_max = false;
                        break 'nms;
                    }
                }
            }
            if is_max {
                // Parabolic sub-pixel peak refinement.
                let rx_m = resp[y * width + (x - 1)];
                let rx_p = resp[y * width + (x + 1)];
                let ry_m = resp[(y - 1) * width + x];
                let ry_p = resp[(y + 1) * width + x];
                let dx = {
                    let d = rx_m - 2.0 * r + rx_p;
                    if d.abs() > 1e-18 {
                        (0.5 * (rx_m - rx_p) / d).clamp(-0.5, 0.5)
                    } else {
                        0.0
                    }
                };
                let dy = {
                    let d = ry_m - 2.0 * r + ry_p;
                    if d.abs() > 1e-18 {
                        (0.5 * (ry_m - ry_p) / d).clamp(-0.5, 0.5)
                    } else {
                        0.0
                    }
                };
                candidates.push((r, [(x as f64) + dx, (y as f64) + dy]));
            }
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    candidates
        .into_iter()
        .take(max_pts)
        .map(|(_, p)| p)
        .collect()
}

fn bilinear_luma(img: &[f64], width: usize, height: usize, x: f64, y: f64) -> f64 {
    let xc = x.clamp(0.0, (width - 1) as f64);
    let yc = y.clamp(0.0, (height - 1) as f64);
    let x0 = xc.floor() as usize;
    let y0 = yc.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = xc - (x0 as f64);
    let ty = yc - (y0 as f64);
    let v00 = img[y0 * width + x0];
    let v10 = img[y0 * width + x1];
    let v01 = img[y1 * width + x0];
    let v11 = img[y1 * width + x1];
    let top = v00 + tx * (v10 - v00);
    let bot = v01 + tx * (v11 - v01);
    top + ty * (bot - top)
}

/// Contrast-limited adaptive histogram equalisation (Zuiderveld 1994) on a `[0, 1]` luminance
/// plane.
///
/// The plane is split into `tiles x tiles` regions; each tile's 256-bin histogram is clipped at
/// `clip_limit` times its uniform share and the excess redistributed uniformly across the bins,
/// which caps the local slope so sensor noise in a flat region is not amplified into texture.
/// Pixel values are mapped through the four nearest tile CDFs with bilinear interpolation, so
/// tile boundaries do not produce seams. `clip_limit <= 0` falls back to plain per-tile
/// equalisation (no clipping).
///
/// This is the local-contrast normalisation the ear-landmark ZNCC patch and the oriented
/// matcher consume: ZNCC is affine-invariant, but a shadowed patch that a global histogram
/// leaves at two or three grey levels carries no texture until CLAHE recovers it.
pub fn clahe_equalize(
    luma: &[f64],
    width: usize,
    height: usize,
    tiles: usize,
    clip_limit: f64,
) -> Vec<f64> {
    let n = width.saturating_mul(height);
    if width < 2 || height < 2 || luma.len() < n || tiles == 0 {
        return luma.iter().take(n).copied().collect();
    }
    let tiles = tiles.min(32).min(width).min(height);
    let tw = width as f64 / tiles as f64;
    let th = height as f64 / tiles as f64;
    let bin_of = |v: f64| -> usize { (v.clamp(0.0, 1.0) * 255.0).round() as usize };
    // Per-tile clipped CDF, indexed [ty * tiles + tx][bin].
    let mut luts = vec![0.0_f64; tiles * tiles * 256];
    for ty in 0..tiles {
        let y0 = (ty as f64 * th).floor() as usize;
        let y1 = (((ty + 1) as f64 * th).ceil() as usize).min(height);
        for tx in 0..tiles {
            let x0 = (tx as f64 * tw).floor() as usize;
            let x1 = (((tx + 1) as f64 * tw).ceil() as usize).min(width);
            let mut hist = [0u32; 256];
            for y in y0..y1 {
                for x in x0..x1 {
                    hist[bin_of(luma[y * width + x])] += 1;
                }
            }
            let count = (x1 - x0).max(1) as u32 * (y1 - y0).max(1) as u32;
            if clip_limit > 0.0 {
                let limit = ((clip_limit * count as f64 / 256.0).max(1.0)) as u32;
                let mut excess = 0u32;
                for h in hist.iter_mut() {
                    if *h > limit {
                        excess += *h - limit;
                        *h = limit;
                    }
                }
                let share = excess / 256;
                let rem = excess % 256;
                for (i, h) in hist.iter_mut().enumerate() {
                    *h += share + u32::from((i as u32) < rem);
                }
            }
            let mut cdf = 0u32;
            let base = (ty * tiles + tx) * 256;
            for i in 0..256 {
                cdf += hist[i];
                luts[base + i] = cdf as f64 / count as f64;
            }
        }
    }
    let mut out = vec![0.0_f64; n];
    for y in 0..height {
        let fy = ((y as f64 + 0.5) / th - 0.5).clamp(0.0, (tiles - 1) as f64);
        let ty0 = fy.floor() as usize;
        let ty1 = (ty0 + 1).min(tiles - 1);
        let ay = fy - ty0 as f64;
        for x in 0..width {
            let fx = ((x as f64 + 0.5) / tw - 0.5).clamp(0.0, (tiles - 1) as f64);
            let tx0 = fx.floor() as usize;
            let tx1 = (tx0 + 1).min(tiles - 1);
            let ax = fx - tx0 as f64;
            let v = luma[y * width + x].clamp(0.0, 1.0) * 255.0;
            let b0 = v.floor().min(254.0) as usize;
            let w = v - b0 as f64;
            let lut = |tx: usize, ty: usize| -> f64 {
                let base = (ty * tiles + tx) * 256;
                luts[base + b0] * (1.0 - w) + luts[base + b0 + 1] * w
            };
            let top = lut(tx0, ty0) * (1.0 - ax) + lut(tx1, ty0) * ax;
            let bot = lut(tx0, ty1) * (1.0 - ax) + lut(tx1, ty1) * ax;
            out[y * width + x] = (top * (1.0 - ay) + bot * ay).clamp(0.0, 1.0);
        }
    }
    out
}

/// CIE L*a*b* (D65) of an sRGB-encoded `[0, 1]` colour, in the 8-bit encoding OpenCV uses:
/// `L` spans 0..255 for L* 0..100, and `a`/`b` carry a +128 offset.
pub fn srgb_to_lab8(rgb: [f64; 3]) -> [f64; 3] {
    let lin = |c: f64| -> f64 {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let (r, g, b) = (lin(rgb[0]), lin(rgb[1]), lin(rgb[2]));
    // D65 white point, so a neutral grey maps to a* = b* = 0.
    let x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.950_47;
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.088_83;
    let f = |t: f64| -> f64 {
        if t > 0.008_856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    let l = 116.0 * fy - 16.0;
    let a = 500.0 * (fx - fy);
    let bb = 200.0 * (fy - fz);
    [l * 2.55, a + 128.0, bb + 128.0]
}

/// Background mask for feature extraction: `true` where the pixel must not seed a match.
///
/// Two cuts, in the order the reference pipeline applies them: (a) the **wall cut**
/// `L8 > 152 && a8 < 134`, which removes bright neutral surfaces while keeping bright but
/// chromatic skin (a lit forehead has `a8` well above 134); (b) everything inside the card
/// polygon or within `dilate_px` of it, so the identity document and the few pixels around its
/// edge never become SfM features. `rgb` must be sRGB-encoded (the DNG linear planes need the
/// transfer function applied first); a short buffer masks everything.
pub fn background_mask(
    rgb: &[[f64; 3]],
    width: usize,
    height: usize,
    card_quad: Option<&[[f64; 2]; 4]>,
    dilate_px: f64,
) -> Vec<bool> {
    background_mask_with(rgb, width, height, card_quad, dilate_px, srgb_to_lab8)
}

/// Pure predicate for this module's sabotage switches: only the exact strings `1` and `true`
/// enable a leg. `0`, empty, padded or any other value is disabled, so a gate or profiling
/// matrix that exports every sabotage flag as `0` cannot perturb the scan paths.
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Define one test-only `ABRAS_SABOTAGE_*` leg: a cached predicate for `cfg(test)` builds plus
/// a `false` stub in the shipped library. Same contract as `pipeline.rs`'s `sabotage_leg!`.
macro_rules! sabotage_leg {
    ($(#[$doc:meta])* $name:ident, $env:literal) => {
        $(#[$doc])*
        #[cfg(test)]
        #[inline]
        fn $name() -> bool {
            static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FLAG.get_or_init(|| {
                sabotage_flag_enabled(std::env::var($env).ok().as_deref())
            })
        }

        $(#[$doc])*
        #[cfg(not(test))]
        #[inline]
        fn $name() -> bool {
            false
        }
    };
}

sabotage_leg!(
    /// `ABRAS_SABOTAGE_BG_MASK_LINEAR=1|true` drops the linear -> sRGB encode (the exact defect
    /// `background_mask_linear` exists to prevent). Unit-test only.
    bg_mask_linear_sabotage,
    "ABRAS_SABOTAGE_BG_MASK_LINEAR"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_SKIP_SCAN_PREPROC=1|true` disables the whole P1-5 preprocessing stage.
    /// Unit-test only.
    scan_preprocess_skipped,
    "ABRAS_SABOTAGE_SKIP_SCAN_PREPROC"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_PRIVACY_MASK=1|true` disables the frame-0 privacy scrub branch. Unit-test
    /// only.
    privacy_mask_skipped,
    "ABRAS_SABOTAGE_PRIVACY_MASK"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_SCAN_MEDIAN_GAUGE=1|true` forces the legacy median-depth gauge instead of
    /// the contact-patch scale. Unit-test only.
    scan_median_gauge_sabotage,
    "ABRAS_SABOTAGE_SCAN_MEDIAN_GAUGE"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_SCAN_HINT_RETAIN=1|true` restores the pre-fix unconditional dense-hint
    /// consistency retain. With an unusable hint (`hint_scale == 0.0`) the gate's tolerance
    /// collapses to 5 mm and rejects every valid sparse point, emptying the cloud. Unit-test
    /// only.
    scan_hint_retain_sabotage,
    "ABRAS_SABOTAGE_SCAN_HINT_RETAIN"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_CARD_GLOBAL_FLOOR=1|true` restores the pre-fix global edge floor in
    /// [`sample_quad_edges`] (`side_thr = edge_thr`, one `0.25 x max|grad|` threshold for every
    /// side), which zeroed the contact-shadowed bottom edge on the real card captures.
    /// Unit-test only.
    card_global_floor_sabotage,
    "ABRAS_SABOTAGE_CARD_GLOBAL_FLOOR"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_CARD_NO_RANSAC=1|true` makes [`straight_edge_inliers`] return every
    /// sample unfiltered (the pre-RANSAC behaviour that kept a parallel distractor cluster).
    /// Unit-test only.
    card_no_ransac_sabotage,
    "ABRAS_SABOTAGE_CARD_NO_RANSAC"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_CARD_SIZE_GATE=1|true` makes [`quad_passes_size_gate`] accept every quad
    /// (the pre-fix automatic path that could rank a backdrop fragment). Unit-test only.
    card_size_gate_sabotage,
    "ABRAS_SABOTAGE_CARD_SIZE_GATE"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_CARD_RIGIDITY=1|true` disables the rigid planar-pose rejection in
    /// [`metric_scale_from_card_homography`] (`|r1 . r2| <= 0.1` and
    /// `|column-norm ratio - 1| <= 0.15`), so a convex non-rectangular quad that passes the
    /// aspect gate is accepted as an ID-1 card. Turns
    /// `metric_pose_rigidity_rejects_a_convex_non_rectangular_card_quad` red. Unit-test only.
    card_rigidity_sabotage,
    "ABRAS_SABOTAGE_CARD_RIGIDITY"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_FIDUCIAL_ENCLOSURE=1|true` restores the card-oriented enclosure
    /// suppression on the square-fiducial path: the tag's outer border quad is deleted, an
    /// interior payload-cell block wins the ranking, and no payload decodes. Unit-test only.
    fiducial_enclosure_sabotage,
    "ABRAS_SABOTAGE_FIDUCIAL_ENCLOSURE"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_SCAN_BURST_WINDOW=1|true` skips the burst depth sweep-window
    /// validation in [`estimate_burst_dense_depth`], restoring the unchecked path where an
    /// inverted or NaN `z_min_m`/`z_max_m` reaches the plane sweep's final `f64::clamp` and
    /// panics. Unit-test only.
    scan_burst_window_sabotage,
    "ABRAS_SABOTAGE_SCAN_BURST_WINDOW"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_SCAN_HINT_TOL_RAW=1|true` forms the dense-hint consistency tolerance
    /// from the raw (unscaled) hint median, restoring the pre-fix unit mismatch where a
    /// `hint_scale` of 0.5 halved the metric depth but the band stayed at 3% of the raw value.
    /// Unit-test only.
    scan_hint_tol_raw_sabotage,
    "ABRAS_SABOTAGE_SCAN_HINT_TOL_RAW"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_SCAN_TSDF_NONFINITE=1|true` skips the non-finite surfel guard in
    /// [`fuse_surfels_tsdf_to_mesh_with_budget`], restoring the pre-fix path where one NaN
    /// normal made a voxel NaN, the extractor read NaN as "outside", and the crossing was
    /// emitted at the edge midpoint as a spurious surface. Unit-test only.
    scan_tsdf_nonfinite_sabotage,
    "ABRAS_SABOTAGE_SCAN_TSDF_NONFINITE"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_SCAN_TSDF_MIN_RES=1|true` restores the pre-fix silent
    /// `grid_res.max(4)` clamp instead of refusing a sub-4 lattice. Unit-test only.
    scan_tsdf_min_res_sabotage,
    "ABRAS_SABOTAGE_SCAN_TSDF_MIN_RES"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_SCAN_ESSENTIAL_SUPPORT=1|true` skips the cheirality/consensus guard in
    /// [`estimate_essential_ransac_and_pose`], restoring the pre-fix path that returned
    /// `Ok((I, t), [])` (a made-up identity pose) when no correspondence triangulated in front
    /// of both cameras. Unit-test only.
    scan_essential_support_sabotage,
    "ABRAS_SABOTAGE_SCAN_ESSENTIAL_SUPPORT"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_SCAN_RING_FALLBACK=1|true` makes the ring accept the first candidate
    /// pair with >= 8 raw matches without falling through when its Essential estimate has no
    /// support, restoring the pre-fix selection. Unit-test only.
    scan_ring_fallback_sabotage,
    "ABRAS_SABOTAGE_SCAN_RING_FALLBACK"
);

/// `ABRAS_SABOTAGE_CARD_RANK_AREA=1|true` disables the enclosure suppression in
/// [`detect_rect_edge_points`], restoring the pre-fix ranking in which a larger
/// same-aspect rectangle (a 16:10 monitor/backdrop) outranks the card on edge support.
///
/// Form C (policy §1.3): the reader exists in unit-test and `test-support` builds only;
/// the shipped twin is `false`. `card_detect_contract` links the core without `cfg(test)`,
/// so that contract run must build with `--features test-support`.
#[cfg(any(test, feature = "test-support"))]
fn card_rank_area_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_CARD_RANK_AREA")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped library always takes the fixed ranking.
#[cfg(not(any(test, feature = "test-support")))]
fn card_rank_area_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_LSD_EXACT_BIN=1|true` restores the pre-fix exact bin equality in
/// [`line_segments_from_edges`]: a straight side whose per-pixel Sobel angles straddle an
/// orientation bin boundary (the real captures' sides sit exactly on bin edges) shatters into
/// 1-18 px fragments and the LSD rectangle path finds nothing. Turns
/// `lsd_groups_a_straight_side_across_a_bin_boundary` red.
///
/// Form C (policy §1.3) for the same reason as [`card_rank_area_sabotage`]: unit-test
/// and `test-support` builds carry the reader, the shipped twin is `false`.
#[cfg(any(test, feature = "test-support"))]
fn lsd_exact_bin_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_LSD_EXACT_BIN")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped library always takes the tolerance-comparison bin.
#[cfg(not(any(test, feature = "test-support")))]
fn lsd_exact_bin_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_CARD_SKIP_3SIDE=1|true` disables [`complete_quad_from_three_sides`], so a
/// card side with no LSD segment (texture-dominated, e.g. the real right capture's bottom edge
/// against the beard) can never be completed. Turns
/// `three_side_completion_recovers_the_occluded_bottom_edge` red.
///
/// Form C (policy §1.3) for the same reason as [`card_rank_area_sabotage`]: unit-test
/// and `test-support` builds carry the reader, the shipped twin is `false`.
#[cfg(any(test, feature = "test-support"))]
fn card_skip_3side_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_CARD_SKIP_3SIDE")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped library always attempts three-side completion.
#[cfg(not(any(test, feature = "test-support")))]
fn card_skip_3side_sabotage() -> bool {
    false
}

sabotage_leg!(
    /// `ABRAS_SABOTAGE_MERGE_COLLINEAR=1|true` skips [`merge_collinear_segments`], so a card
    /// side split by a shadow or texture break contributes no usable side. Turns
    /// `merge_collinear_segments_joins_a_shadow_split_card_side` red. Unit-test only.
    merge_collinear_sabotage,
    "ABRAS_SABOTAGE_MERGE_COLLINEAR"
);

/// `ABRAS_SABOTAGE_CLEAR_SCAN_CAMS=1|true` clears the returned camera list, so the scan handoff
/// sidecar has no poses to re-triangulate against and `abras-cli` refuses to persist it.
///
/// Form C (policy §1.3): the CLI's sidecar refusal documents this state as a core sabotage
/// run (`ABRAS_SABOTAGE_CLEAR_SCAN_CAMS=1 abras-scan ...`), and `abras-scan` links the core
/// without `cfg(test)`, so that run must build the CLI with `--features test-support`.
#[cfg(any(test, feature = "test-support"))]
fn clear_scan_cams_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_CLEAR_SCAN_CAMS")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped scan always returns its camera list.
#[cfg(not(any(test, feature = "test-support")))]
fn clear_scan_cams_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_SCAN_SCALE_RATIO=1|true` forces the fixed-scale matcher branch.
///
/// Form C (policy §1.3/§1.4): the reader and its literal exist only in unit-test and
/// `test-support` builds. The oriented-multiscale contract
/// (`crates/abras-core/tests/oriented_multiscale_contract.rs`) links the core without
/// `cfg(test)`, so that contract must be built with `--features test-support`; the default
/// release twin is `false`.
#[cfg(any(test, feature = "test-support"))]
fn scan_scale_ratio_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_SCAN_SCALE_RATIO")
                .ok()
                .as_deref(),
        )
    })
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn scan_scale_ratio_sabotage() -> bool {
    false
}

/// [`background_mask`] for the decoder's **linear** RGB planes (the production scan path).
///
/// The sRGB transfer function is applied per pixel instead of materializing a full encoded
/// copy of the frame first: at 50 MP that copy was 1.2 GB per view. The per-pixel result is
/// bit-identical to encoding the frame and calling [`background_mask`].
fn background_mask_linear(
    rgb: &[[f64; 3]],
    width: usize,
    height: usize,
    card_quad: Option<&[[f64; 2]; 4]>,
    dilate_px: f64,
) -> Vec<bool> {
    let encode = !bg_mask_linear_sabotage();
    background_mask_with(rgb, width, height, card_quad, dilate_px, move |c| {
        if encode {
            srgb_to_lab8(linear_rgb_to_srgb(c))
        } else {
            srgb_to_lab8(c)
        }
    })
}

fn background_mask_with(
    rgb: &[[f64; 3]],
    width: usize,
    height: usize,
    card_quad: Option<&[[f64; 2]; 4]>,
    dilate_px: f64,
    lab_of: impl Fn([f64; 3]) -> [f64; 3],
) -> Vec<bool> {
    let n = width.saturating_mul(height);
    if rgb.len() < n {
        return vec![true; n];
    }
    let seg_dist = |p: [f64; 2], a: [f64; 2], b: [f64; 2]| -> f64 {
        let v = [b[0] - a[0], b[1] - a[1]];
        let l2 = v[0] * v[0] + v[1] * v[1];
        if l2 < 1e-12 {
            return (p[0] - a[0]).hypot(p[1] - a[1]);
        }
        let t = (((p[0] - a[0]) * v[0] + (p[1] - a[1]) * v[1]) / l2).clamp(0.0, 1.0);
        (p[0] - (a[0] + t * v[0])).hypot(p[1] - (a[1] + t * v[1]))
    };
    let mut mask = vec![false; n];
    for (i, m) in mask.iter_mut().enumerate() {
        let p = [(i % width) as f64, (i / width) as f64];
        let lab = lab_of(rgb[i]);
        let wall = lab[0] > 152.0 && lab[1] < 134.0;
        let near_card = card_quad.is_some_and(|q| {
            point_in_convex_quad(q, p)
                || (0..4).any(|k| seg_dist(p, q[k], q[(k + 1) % 4]) <= dilate_px)
        });
        *m = wall || near_card;
    }
    mask
}

/// sRGB transfer function (linear -> sRGB-encoded), clamped to `[0, 1]`.
///
/// The scan decoders hand the pipeline **linear** RGB (`dng::DecodedDngImage::rgb`), while
/// [`background_mask`] is defined on sRGB-encoded values (it applies the EOTF inside
/// [`srgb_to_lab8`]). Masking the raw linear planes would double-darken them and skew every
/// Lab cut, so the production helper encodes each frame first.
fn linear_to_srgb_channel(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn linear_rgb_to_srgb(rgb: [f64; 3]) -> [f64; 3] {
    rgb.map(linear_to_srgb_channel)
}

/// Production P1-5 preprocessing: per-frame CLAHE luma plus per-frame Lab background mask.
///
/// For every frame this returns `clahe_equalize(luma, width, height, 8, 2.0)` and
/// `background_mask(rgb, width, height, quad, 20.0)`, where `quad` is `card_quad` on frame 0
/// only: later frames have no per-frame card quad, so they receive the wall cut alone. Frame 0's
/// mask therefore also excludes the identity document and a 20 px band around it. `frames_rgb`
/// is the decoder's linear RGB and is sRGB-encoded before masking (see
/// [`linear_to_srgb_channel`]). A frame with a short RGB plane gets an empty mask (no
/// exclusions).
///
/// `skip` is the sabotage/test leg: it returns the input luma unchanged and empty masks, so
/// none of the applied preprocessing can influence the caller. Production reads it once via
/// [`scan_preprocess_skipped`] so tests never race on the process environment.
fn scan_preprocess_frames(
    frames_rgb: &[&[[f64; 3]]],
    frames_luma: &[&[f64]],
    width: usize,
    height: usize,
    card_quad: Option<&[[f64; 2]; 4]>,
    skip: bool,
) -> (Vec<Vec<f64>>, Vec<Vec<bool>>) {
    let mut luma_out = Vec::with_capacity(frames_luma.len());
    let mut masks = Vec::with_capacity(frames_luma.len());
    for (i, &luma) in frames_luma.iter().enumerate() {
        if skip {
            luma_out.push(luma.to_vec());
            masks.push(Vec::new());
            continue;
        }
        luma_out.push(clahe_equalize(luma, width, height, 8, 2.0));
        let mask = match frames_rgb.get(i) {
            Some(rgb) if rgb.len() >= width.saturating_mul(height) => {
                let quad = if i == 0 { card_quad } else { None };
                background_mask_linear(rgb, width, height, quad, 20.0)
            }
            _ => Vec::new(),
        };
        masks.push(mask);
    }
    (luma_out, masks)
}

/// Descriptor radius used by the SfM keypoint fallback ([`match_keypoints_oriented`]): a 21 px
/// patch covers the 9x9 ZNCC neighbourhood with enough context for a stable orientation.
const ORIENTED_MATCH_SCALE_PX: f64 = 10.0;
/// Lowe's ratio for the oriented fallback (SIFT's 0.75).
const ORIENTED_MATCH_RATIO: f64 = 0.75;
/// Gaussian weighting factor (times the orientation-window radius) for the half-octave grid
/// descriptor's orientation histogram ([`oriented_descriptor_multiscale`]). SIFT weights its
/// orientation histogram by a Gaussian centred on the keypoint for the same reason: the vector
/// mean of a multi-modal gradient histogram must not be dominated by the window's outer modes.
const ORIENTED_GRID_ORIENT_SIGMA: f64 = 2.0 / 3.0;
/// Leading keypoints used for the joint scale-ratio search. The caller's order is kept (no
/// sorting, no RNG); the final match still uses every keypoint.
const ORIENTED_SCALE_SEARCH_KEYS: usize = 64;
/// Scale-ratio grid for view B: `scale_b = scale_a * rho`, step 0.01. The range covers a
/// 0.90x..1.60x distance change between the two frames.
const ORIENTED_SCALE_RHO_MIN: f64 = 0.90;
const ORIENTED_SCALE_RHO_MAX: f64 = 1.60;
const ORIENTED_SCALE_RHO_STEP: f64 = 0.01;
/// A rho hypothesis enters the mean-distance tie-break only when its consensus count reaches
/// this fraction of the best count: at near-equal support the lower mean rejects the
/// wrong-scale consensus that a count-first rule prefers (probe zoom 1.00: count-first picks
/// rho 0.99 mean 0.0347 over rho 1.01 mean 0.0147).
const ORIENTED_SCALE_CONSENSUS_BAND: f64 = 0.80;
/// Below the Essential-matrix minimum a rho estimate cannot be viable; the search is skipped
/// and the fixed-scale matcher is used unchanged.
const ORIENTED_SCALE_MIN_KEYS: usize = 8;
/// Keypoints closer than this many pixels are one feature detected twice; the first in caller
/// order is kept and the duplicate is dropped before it can double-count consensus.
const ORIENTED_SCALE_DUP_EPS_PX: f64 = 0.5;

/// Rotation-normalised patch descriptor at a keypoint, used by
/// [`match_oriented_descriptors`].
#[derive(Debug, Clone)]
pub struct OrientedDescriptor {
    pub uv: [f64; 2],
    /// Dominant gradient orientation in radians (36-bin magnitude-weighted histogram over a
    /// circular window of radius `scale`).
    pub angle: f64,
    /// Sampling radius in pixels: the keypoint's scale. The 8x8 grid spans `+-scale`, so a
    /// keypoint detected at a coarser pyramid level compares with one at a finer level.
    pub scale: f64,
    /// 64 samples in the rotated frame, zero-mean and unit-norm.
    pub data: [f64; 64],
}

/// Orientation-histogram weighting inside [`oriented_descriptor_impl`].
#[derive(Clone, Copy)]
enum OrientationWeighting {
    /// Every gradient inside the circular window contributes equally. This is the single-scale
    /// descriptor the joint-ratio search ([`match_keypoints_oriented_scaled`]) and its measured
    /// rho steps were calibrated on; it is left bit-identical.
    Uniform,
    /// Gaussian weight `exp(-r^2 / (2 sigma^2))` with `sigma = sigma_factor * scale`. The
    /// half-octave grid descriptor uses this to keep the circular moment stable at coarse levels.
    Gaussian { sigma_factor: f64 },
}

/// Extract the rotation/scale-normalised descriptor at `uv`.
///
/// The dominant orientation is the first circular moment of a 36-bin magnitude-weighted
/// gradient-orientation histogram over a circular window of radius `scale` (with 3-bin circular
/// smoothing, so a single strong line does not dominate the mean). The 8x8 descriptor samples
/// are taken in the frame rotated by that
/// angle at spacing `scale / 4`, then zero-meaned and unit-normalised, which makes the
/// descriptor invariant to in-plane rotation, to the sampling scale, and (through the
/// normalisation) to affine intensity changes. Returns `None` for a flat patch.
///
/// The histogram is uniformly weighted; [`oriented_descriptor_multiscale`] is the Gaussian
/// variant used by the half-octave grid.
pub fn oriented_descriptor(
    luma: &[f64],
    width: usize,
    height: usize,
    uv: [f64; 2],
    scale: f64,
) -> Option<OrientedDescriptor> {
    oriented_descriptor_impl(
        luma,
        width,
        height,
        uv,
        scale,
        OrientationWeighting::Uniform,
    )
}

/// Half-octave grid descriptor used by [`match_keypoints_oriented_multiscale`].
///
/// Same 8x8 rotation-normalised sample grid as [`oriented_descriptor`], but the dominant
/// orientation histogram is Gaussian-weighted with `sigma = 2/3 * scale`. The unweighted
/// circular moment is stable at the fine level and unstable at the coarse levels (measured on
/// the F1 fixture: same-key `1 - dot` 0.06..0.14 at 7.07 px but 0.91..1.28 at 14.14 px),
/// because the radius-`scale` window holds several gradient modes whose vector mean moves with
/// the window size. The min-over-level-pairs rule then picks the least discriminative level and
/// Lowe's ratio rejects the correct pair. The Gaussian window down-weights the outer modes and
/// keeps the moment consistent across the grid (F1 key-0 ratio 0.915 -> 0.659, max distance
/// 0.2952, all six keys recovered).
///
/// **Verification-only.** The consumer is the F1 contract in
/// `crates/abras-core/tests/oriented_multiscale_contract.rs`; the ring-SfM fallback remains
/// [`match_keypoints_oriented_scaled`] with its joint per-pair ratio. Perturbation:
/// `ABRAS_SABOTAGE_SCAN_MULTISCALE_ORIENT=1` restores the unweighted histogram and turns the F1
/// gate red.
pub fn oriented_descriptor_multiscale(
    luma: &[f64],
    width: usize,
    height: usize,
    uv: [f64; 2],
    scale: f64,
) -> Option<OrientedDescriptor> {
    let weighting = if scan_multiscale_orientation_sabotage() {
        OrientationWeighting::Uniform
    } else {
        OrientationWeighting::Gaussian {
            sigma_factor: ORIENTED_GRID_ORIENT_SIGMA,
        }
    };
    oriented_descriptor_impl(luma, width, height, uv, scale, weighting)
}

/// `ABRAS_SABOTAGE_SCAN_MULTISCALE_ORIENT=1|true` restores the unweighted orientation histogram
/// in [`oriented_descriptor_multiscale`]: the inadequate-grid behavior the F1 gate measured
/// (key-0 Lowe ratio 0.915, five of six keys recovered).
///
/// Form C (policy §1.3/§1.4): the reader and its literal exist only in unit-test and
/// `test-support` builds. `oriented_multiscale_contract` links the core without `cfg(test)`,
/// so that contract must be built with `--features test-support`; the default release twin is
/// `false`.
#[cfg(any(test, feature = "test-support"))]
fn scan_multiscale_orientation_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_SCAN_MULTISCALE_ORIENT")
                .ok()
                .as_deref(),
        )
    })
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn scan_multiscale_orientation_sabotage() -> bool {
    false
}

/// Shared body of [`oriented_descriptor`] and [`oriented_descriptor_multiscale`].
fn oriented_descriptor_impl(
    luma: &[f64],
    width: usize,
    height: usize,
    uv: [f64; 2],
    scale: f64,
    weighting: OrientationWeighting,
) -> Option<OrientedDescriptor> {
    let scale = scale.max(2.0);
    let rad = scale.ceil() as isize;
    let mut hist = [0.0_f64; 36];
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            let r2 = (dx * dx + dy * dy) as f64;
            if r2.sqrt() > scale {
                continue;
            }
            let x = uv[0] + dx as f64;
            let y = uv[1] + dy as f64;
            if x < 1.0 || y < 1.0 || x >= width as f64 - 1.0 || y >= height as f64 - 1.0 {
                continue;
            }
            let gx = (bilinear_luma(luma, width, height, x + 1.0, y)
                - bilinear_luma(luma, width, height, x - 1.0, y))
                * 0.5;
            let gy = (bilinear_luma(luma, width, height, x, y + 1.0)
                - bilinear_luma(luma, width, height, x, y - 1.0))
                * 0.5;
            let m = gx.hypot(gy);
            if m < 1e-12 {
                continue;
            }
            let bin = (gy.atan2(gx) / std::f64::consts::TAU * 36.0).round() as isize;
            let weight = match weighting {
                OrientationWeighting::Uniform => 1.0,
                OrientationWeighting::Gaussian { sigma_factor } => {
                    let sigma = (scale * sigma_factor).max(0.5);
                    (-r2 / (2.0 * sigma * sigma)).exp()
                }
            };
            hist[bin.rem_euclid(36) as usize] += m * weight;
        }
    }
    // The sampling frame is the first circular moment of the smoothed 36-bin histogram, not its
    // argmax: the moment is a continuous function of the gradient field, while an argmax can
    // flip between two near-tied peaks between views and decorrelate the descriptors. Circular
    // smoothing rescales the first Fourier coefficient without rotating it, so it cannot bias
    // the mean direction.
    let (mut sum_c, mut sum_s, mut mass) = (0.0_f64, 0.0_f64, 0.0_f64);
    for b in 0..36 {
        let h = hist[(b + 35) % 36] + hist[b] + hist[(b + 1) % 36];
        let a = (b as f64 + 0.5) * std::f64::consts::TAU / 36.0;
        sum_c += h * a.cos();
        sum_s += h * a.sin();
        mass += h;
    }
    if !mass.is_finite() || mass <= 0.0 {
        return None;
    }
    let angle = sum_s.atan2(sum_c);
    let (ca, sa) = (angle.cos(), angle.sin());
    let step = scale / 4.0;
    let mut data = [0.0_f64; 64];
    let mut mean = 0.0_f64;
    for j in 0..8 {
        for i in 0..8 {
            let lx = (i as f64 - 3.5) * step;
            let ly = (j as f64 - 3.5) * step;
            let x = uv[0] + ca * lx - sa * ly;
            let y = uv[1] + sa * lx + ca * ly;
            let v = bilinear_luma(luma, width, height, x, y);
            data[j * 8 + i] = v;
            mean += v;
        }
    }
    mean /= 64.0;
    let mut norm = 0.0_f64;
    for v in data.iter_mut() {
        *v -= mean;
        norm += *v * *v;
    }
    norm = norm.sqrt();
    if !norm.is_finite() || norm < 1e-9 {
        return None;
    }
    for v in data.iter_mut() {
        *v /= norm;
    }
    Some(OrientedDescriptor {
        uv,
        angle,
        scale,
        data,
    })
}

/// Lowe-ratio matching between two oriented descriptor sets.
///
/// For every descriptor in `a`, keep the nearest descriptor in `b` only when its distance is
/// below `ratio` times the second-nearest (0.75 is Lowe's SIFT value). Distance is
/// `1 - dot` on the unit-norm descriptors, in `[0, 2]`. Returns `(index_a, index_b,
/// distance)`.
pub fn match_oriented_descriptors(
    a: &[OrientedDescriptor],
    b: &[OrientedDescriptor],
    ratio: f64,
) -> Vec<(usize, usize, f64)> {
    let mut out = Vec::new();
    for (i, da) in a.iter().enumerate() {
        let mut best = (usize::MAX, f64::INFINITY);
        let mut second = f64::INFINITY;
        for (j, db) in b.iter().enumerate() {
            let mut dot = 0.0_f64;
            for k in 0..64 {
                dot += da.data[k] * db.data[k];
            }
            let d = 1.0 - dot;
            if d < best.1 {
                second = best.1;
                best = (j, d);
            } else if d < second {
                second = d;
            }
        }
        if best.0 != usize::MAX && best.1 < ratio * second {
            out.push((i, best.0, best.1));
        }
    }
    out
}

fn zncc_patch_score(
    img_a: &[f64],
    img_b: &[f64],
    width: usize,
    height: usize,
    pa: [f64; 2],
    pb: [f64; 2],
    rad: isize,
) -> f64 {
    let mut vals_a = Vec::with_capacity(((2 * rad + 1) * (2 * rad + 1)) as usize);
    let mut vals_b = Vec::with_capacity(vals_a.capacity());
    let mut ma = 0.0_f64;
    let mut mb = 0.0_f64;
    for oy in -rad..=rad {
        for ox in -rad..=rad {
            let a = bilinear_luma(
                img_a,
                width,
                height,
                pa[0] + (ox as f64),
                pa[1] + (oy as f64),
            );
            let b = bilinear_luma(
                img_b,
                width,
                height,
                pb[0] + (ox as f64),
                pb[1] + (oy as f64),
            );
            ma += a;
            mb += b;
            vals_a.push(a);
            vals_b.push(b);
        }
    }
    let n = vals_a.len() as f64;
    ma /= n;
    mb /= n;
    let mut num = 0.0_f64;
    let mut va = 0.0_f64;
    let mut vb = 0.0_f64;
    for (&a, &b) in vals_a.iter().zip(vals_b.iter()) {
        let da = a - ma;
        let db = b - mb;
        num += da * db;
        va += da * da;
        vb += db * db;
    }
    if va < 1e-10 || vb < 1e-10 {
        return -1.0;
    }
    num / (va * vb).sqrt()
}

/// Per-frame Harris keypoint budget.
///
/// A fixed 120/frame starves large sensors: a 50 MP frame gets the same number of track
/// candidates as a 0.02 MP preview, so the SfM cloud stays sparse exactly where the
/// resolution could support detail. The budget targets one candidate per 400 pixels,
/// keeps the old 120-candidate floor for small images, and stops at 1500 because the
/// bidirectional ZNCC matcher is `O(N^2)` per view pair.
pub fn harris_keypoint_cap(width: usize, height: usize) -> usize {
    (width.saturating_mul(height) / 400).clamp(120, 1500)
}

/// Bidirectional (left-right consistency verified) Zero-Mean Normalized Cross-Correlation
/// (`ZNCC`) feature matcher between two frames.
#[allow(clippy::too_many_arguments)]
pub fn match_keypoints_zncc(
    luma_a: &[f64],
    luma_b: &[f64],
    width: usize,
    height: usize,
    kp_a: &[[f64; 2]],
    kp_b: &[[f64; 2]],
    patch_rad: usize,
    min_zncc: f64,
) -> Vec<(usize, usize, f64)> {
    if kp_a.is_empty() || kp_b.is_empty() {
        return Vec::new();
    }
    let rad = patch_rad.clamp(2, 7) as isize;
    let mut best_b_for_a = vec![(usize::MAX, -2.0_f64); kp_a.len()];
    let mut best_a_for_b = vec![(usize::MAX, -2.0_f64); kp_b.len()];

    for (ia, &pa) in kp_a.iter().enumerate() {
        for (ib, &pb) in kp_b.iter().enumerate() {
            let sc = zncc_patch_score(luma_a, luma_b, width, height, pa, pb, rad);
            if sc > best_b_for_a[ia].1 {
                best_b_for_a[ia] = (ib, sc);
            }
            if sc > best_a_for_b[ib].1 {
                best_a_for_b[ib] = (ia, sc);
            }
        }
    }

    let mut matches = Vec::new();
    for (ia, &(ib, sc)) in best_b_for_a.iter().enumerate() {
        if ib != usize::MAX && sc >= min_zncc && best_a_for_b[ib].0 == ia {
            matches.push((ia, ib, sc));
        }
    }
    matches
}

/// Rotation/scale-normalised keypoint matching, the fallback for the axis-aligned ZNCC patch
/// matcher ([`match_keypoints_zncc`]) when a view pair is turned between frames (a ring scan
/// walks the head around its axis) and the square patch can no longer follow the rotation.
///
/// Every keypoint is described by [`oriented_descriptor`] at `scale` px and matched with
/// Lowe's ratio test. Keypoints on flat patches produce no descriptor and are skipped; the
/// returned indices stay indices into the supplied keypoint arrays.
// The 8 parameters mirror [`match_keypoints_zncc`]'s pair contract plus the descriptor scale and
// Lowe ratio, so the call sites stay symmetrical.
#[allow(clippy::too_many_arguments)]
pub fn match_keypoints_oriented(
    luma_a: &[f64],
    luma_b: &[f64],
    width: usize,
    height: usize,
    kp_a: &[[f64; 2]],
    kp_b: &[[f64; 2]],
    scale: f64,
    ratio: f64,
) -> Vec<(usize, usize, f64)> {
    let mut da = Vec::new();
    let mut ia = Vec::new();
    for (i, &p) in kp_a.iter().enumerate() {
        if let Some(d) = oriented_descriptor(luma_a, width, height, p, scale) {
            da.push(d);
            ia.push(i);
        }
    }
    let mut db = Vec::new();
    let mut ib = Vec::new();
    for (i, &p) in kp_b.iter().enumerate() {
        if let Some(d) = oriented_descriptor(luma_b, width, height, p, scale) {
            db.push(d);
            ib.push(i);
        }
    }
    match_oriented_descriptors(&da, &db, ratio)
        .into_iter()
        .map(|(i, j, d)| (ia[i], ib[j], d))
        .collect()
}

/// Lowe ratio plus mutual-nearest consensus: a forward match `(i, j, d)` survives only when
/// `i` is also `j`'s nearest descriptor in view A.
fn match_oriented_descriptors_mutual(
    a: &[OrientedDescriptor],
    b: &[OrientedDescriptor],
    ratio: f64,
) -> Vec<(usize, usize, f64)> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut row_best = vec![(usize::MAX, f64::INFINITY); a.len()];
    let mut row_second = vec![f64::INFINITY; a.len()];
    let mut col_best = vec![(usize::MAX, f64::INFINITY); b.len()];
    for (i, da) in a.iter().enumerate() {
        for (j, db) in b.iter().enumerate() {
            let mut dot = 0.0_f64;
            for k in 0..64 {
                dot += da.data[k] * db.data[k];
            }
            let d = 1.0 - dot;
            if !d.is_finite() {
                continue;
            }
            if d < row_best[i].1 {
                row_second[i] = row_best[i].1;
                row_best[i] = (j, d);
            } else if d < row_second[i] {
                row_second[i] = d;
            }
            if d < col_best[j].1 {
                col_best[j] = (i, d);
            }
        }
    }
    let mut out = Vec::new();
    for (i, &(j, d)) in row_best.iter().enumerate() {
        if j != usize::MAX && d < ratio * row_second[i] && col_best[j].0 == i {
            out.push((i, j, d));
        }
    }
    out
}

/// Descriptors for `kps` at `scale`, with the source keypoint index kept so flat patches can be
/// skipped without breaking the index mapping.
fn oriented_descriptors_indexed(
    luma: &[f64],
    width: usize,
    height: usize,
    kps: &[[f64; 2]],
    scale: f64,
) -> (Vec<OrientedDescriptor>, Vec<usize>) {
    let mut descriptors = Vec::new();
    let mut indices = Vec::new();
    let mut kept: Vec<[f64; 2]> = Vec::new();
    let eps2 = ORIENTED_SCALE_DUP_EPS_PX * ORIENTED_SCALE_DUP_EPS_PX;
    for (i, &p) in kps.iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite()) {
            continue;
        }
        if kept.iter().any(|q| {
            let dx = q[0] - p[0];
            let dy = q[1] - p[1];
            dx * dx + dy * dy <= eps2
        }) {
            continue;
        }
        if let Some(d) = oriented_descriptor(luma, width, height, p, scale)
            && d.data.iter().all(|v| v.is_finite())
        {
            kept.push(p);
            descriptors.push(d);
            indices.push(i);
        }
    }
    (descriptors, indices)
}

/// Rotation/scale-normalised keypoint matching with a joint per-pair scale-ratio estimate.
///
/// [`match_keypoints_oriented`] describes both views at one scale, which loses the pair when the
/// head moves toward or away from the camera between frames. This helper estimates one ratio
/// `rho` for the whole pair before matching:
///
/// 1. Describe the leading `ORIENTED_SCALE_SEARCH_KEYS` keypoints of both views at `scale * rho`
///    for view B and `scale` for view A, for every `rho` on the grid.
/// 2. Score each hypothesis by the count of Lowe + mutual-nearest consensus matches, then pick
///    the lowest mean distance among hypotheses within `ORIENTED_SCALE_CONSENSUS_BAND` of the
///    best count (ties: smaller rho).
/// 3. Run the final Lowe-ratio match over every keypoint with view A at `scale` and view B at
///    `scale * rho`.
///
/// `sabotage_single_scale` forces `rho = 1.0`, reproducing the fixed-scale matcher exactly so
/// the `ABRAS_SABOTAGE_SCAN_SCALE_RATIO=1` gate can turn a scale-recovery test red.
#[allow(clippy::too_many_arguments)]
pub fn match_keypoints_oriented_scaled(
    luma_a: &[f64],
    luma_b: &[f64],
    width: usize,
    height: usize,
    kp_a: &[[f64; 2]],
    kp_b: &[[f64; 2]],
    scale: f64,
    ratio: f64,
    sabotage_single_scale: bool,
) -> Vec<(usize, usize, f64)> {
    let search = ORIENTED_SCALE_SEARCH_KEYS.min(kp_a.len()).min(kp_b.len());
    if search < ORIENTED_SCALE_MIN_KEYS {
        return match_keypoints_oriented(luma_a, luma_b, width, height, kp_a, kp_b, scale, ratio);
    }
    let (da_search, _) =
        oriented_descriptors_indexed(luma_a, width, height, &kp_a[..search], scale);
    if da_search.len() < ORIENTED_SCALE_MIN_KEYS {
        return match_keypoints_oriented(luma_a, luma_b, width, height, kp_a, kp_b, scale, ratio);
    }

    let rho = if sabotage_single_scale {
        1.0
    } else {
        let steps = ((ORIENTED_SCALE_RHO_MAX - ORIENTED_SCALE_RHO_MIN) / ORIENTED_SCALE_RHO_STEP)
            .round() as usize;
        let mut best_count = 0usize;
        let mut hyps: Vec<(f64, usize, f64)> = Vec::with_capacity(steps + 1);
        for step in 0..=steps {
            let rho = ORIENTED_SCALE_RHO_MIN + step as f64 * ORIENTED_SCALE_RHO_STEP;
            let (db, _) =
                oriented_descriptors_indexed(luma_b, width, height, &kp_b[..search], scale * rho);
            let matches = match_oriented_descriptors_mutual(&da_search, &db, ratio);
            let count = matches.len();
            let mean = if count == 0 {
                f64::INFINITY
            } else {
                let mut sum = 0.0_f64;
                let mut finite = 0usize;
                for m in &matches {
                    if m.2.is_finite() {
                        sum += m.2;
                        finite += 1;
                    }
                }
                if finite == 0 {
                    f64::INFINITY
                } else {
                    sum / finite as f64
                }
            };
            best_count = best_count.max(count);
            hyps.push((rho, count, mean));
        }
        let floor = (best_count as f64 * ORIENTED_SCALE_CONSENSUS_BAND).ceil() as usize;
        hyps.iter()
            .filter(|h| h.1 >= floor && h.1 > 0)
            .min_by(|a, b| {
                a.2.partial_cmp(&b.2)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
            })
            .map(|h| h.0)
            .unwrap_or(1.0)
    };

    let (da, ia) = oriented_descriptors_indexed(luma_a, width, height, kp_a, scale);
    let (db, ib) = oriented_descriptors_indexed(luma_b, width, height, kp_b, scale * rho);
    match_oriented_descriptors(&da, &db, ratio)
        .into_iter()
        .map(|(i, j, d)| (ia[i], ib[j], d))
        .collect()
}

/// Descriptors for `kps` on the half-octave grid `{scale/sqrt(2), scale, scale*sqrt(2)}`, with
/// the source keypoint index kept so flat patches and duplicates do not break the index mapping.
fn oriented_descriptors_grid_indexed(
    luma: &[f64],
    width: usize,
    height: usize,
    kps: &[[f64; 2]],
    scale: f64,
) -> (Vec<[OrientedDescriptor; 3]>, Vec<usize>) {
    let levels = [
        scale / std::f64::consts::SQRT_2,
        scale,
        scale * std::f64::consts::SQRT_2,
    ];
    let mut descriptors = Vec::new();
    let mut indices = Vec::new();
    let mut kept: Vec<[f64; 2]> = Vec::new();
    let eps2 = ORIENTED_SCALE_DUP_EPS_PX * ORIENTED_SCALE_DUP_EPS_PX;
    for (i, &p) in kps.iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite()) {
            continue;
        }
        if kept.iter().any(|q| {
            let dx = q[0] - p[0];
            let dy = q[1] - p[1];
            dx * dx + dy * dy <= eps2
        }) {
            continue;
        }
        let describe = |level: f64| oriented_descriptor_multiscale(luma, width, height, p, level);
        match (
            describe(levels[0]),
            describe(levels[1]),
            describe(levels[2]),
        ) {
            (Some(d0), Some(d1), Some(d2))
                if d0.data.iter().all(|v| v.is_finite())
                    && d1.data.iter().all(|v| v.is_finite())
                    && d2.data.iter().all(|v| v.is_finite()) =>
            {
                kept.push(p);
                descriptors.push([d0, d1, d2]);
                indices.push(i);
            }
            _ => {}
        }
    }
    (descriptors, indices)
}

/// Half-octave grid keypoint matching: every keypoint gets descriptors at
/// `{scale/sqrt(2), scale, scale*sqrt(2)}` px, each candidate pair's distance is the minimum
/// over the nine level pairs, and Lowe's ratio is applied on those keypoint-level distances.
///
/// The design exists so the pair survives an inter-view scale change the single fixed scale
/// cannot follow, without estimating a joint ratio. It is **verification-only**: the consumer is
/// the F1 contract in `crates/abras-core/tests/oriented_multiscale_contract.rs`, which asserts
/// this function reproduces the measured min-over-level-pairs rule and holds at the 1.19x
/// worst-case grid mismatch. The ring-SfM fallback stays [`match_keypoints_oriented_scaled`],
/// whose joint ratio search is the production path; see [`oriented_descriptor_multiscale`] for
/// the orientation-stability defect the grid path fixes and its `ABRAS_SABOTAGE_*` leg.
// The 8 parameters mirror the pair contract of [`match_keypoints_oriented`] plus the Lowe ratio.
#[allow(clippy::too_many_arguments)]
pub fn match_keypoints_oriented_multiscale(
    luma_a: &[f64],
    luma_b: &[f64],
    width: usize,
    height: usize,
    kp_a: &[[f64; 2]],
    kp_b: &[[f64; 2]],
    scale: f64,
    ratio: f64,
) -> Vec<(usize, usize, f64)> {
    let (da, ia) = oriented_descriptors_grid_indexed(luma_a, width, height, kp_a, scale);
    let (db, ib) = oriented_descriptors_grid_indexed(luma_b, width, height, kp_b, scale);
    let mut out = Vec::new();
    for (i, levels_a) in da.iter().enumerate() {
        let mut best = (usize::MAX, f64::INFINITY);
        let mut second = f64::INFINITY;
        for (j, levels_b) in db.iter().enumerate() {
            let mut d = f64::INFINITY;
            for a in levels_a {
                for b in levels_b {
                    let mut dot = 0.0_f64;
                    for k in 0..64 {
                        dot += a.data[k] * b.data[k];
                    }
                    let candidate = 1.0 - dot;
                    if candidate < d {
                        d = candidate;
                    }
                }
            }
            if d < best.1 {
                second = best.1;
                best = (j, d);
            } else if d < second {
                second = d;
            }
        }
        if best.0 != usize::MAX && best.1 < ratio * second {
            out.push((ia[i], ib[best.0], best.1));
        }
    }
    out
}

/// Symmetric Jacobi eigendecomposition of an `n × n` real symmetric matrix `a`.
/// Returns `(eigenvalues, eigenvectors_as_columns)` sorted by ascending eigenvalue.
fn jacobi_symmetric_eigen(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut v = vec![vec![0.0_f64; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..(n * n * 12).max(40) {
        let mut p = 0usize;
        let mut q = 1usize.min(n - 1);
        let mut max_off = 0.0_f64;
        for (i, row) in a.iter().enumerate() {
            for (j, &aij) in row.iter().enumerate().skip(i + 1) {
                let val = aij.abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-14 || p == q {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        // Rows p and q are written while row k is read, so an iterator borrow is not usable.
        #[allow(clippy::needless_range_loop)]
        for k in 0..n {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                let np = c * akp - s * akq;
                let nq = s * akp + c * akq;
                a[k][p] = np;
                a[p][k] = np;
                a[k][q] = nq;
                a[q][k] = nq;
            }
        }
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for row in &mut v {
            let vp = row[p];
            let vq = row[q];
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }

    let mut pairs: Vec<(f64, Vec<f64>)> = (0..n)
        .map(|j| {
            let col: Vec<f64> = (0..n).map(|i| v[i][j]).collect();
            (a[j][j], col)
        })
        .collect();
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    let vals = pairs.iter().map(|(e, _)| *e).collect();
    let vecs = pairs.into_iter().map(|(_, c)| c).collect();
    (vals, vecs)
}

/// Triangulate a 3D point from two projection matrices `P1, P2` (`3×4`, `x ~ P [X, 1]^T`)
/// and image observations `(uv1, uv2)` via Direct Linear Transform (`DLT`).
pub fn triangulate_dlt(
    p1: &[[f64; 4]; 3],
    p2: &[[f64; 4]; 3],
    uv1: [f64; 2],
    uv2: [f64; 2],
) -> Option<[f64; 3]> {
    let mut rows = [[0.0_f64; 4]; 4];
    for j in 0..4 {
        rows[0][j] = uv1[0] * p1[2][j] - p1[0][j];
        rows[1][j] = uv1[1] * p1[2][j] - p1[1][j];
        rows[2][j] = uv2[0] * p2[2][j] - p2[0][j];
        rows[3][j] = uv2[1] * p2[2][j] - p2[1][j];
    }
    let mut ata = vec![vec![0.0_f64; 4]; 4];
    for r in &rows {
        for i in 0..4 {
            for j in 0..4 {
                ata[i][j] += r[i] * r[j];
            }
        }
    }
    let (_, vecs) = jacobi_symmetric_eigen(ata);
    let h = &vecs[0];
    if h[3].abs() < 1e-12 {
        return None;
    }
    let pt = [h[0] / h[3], h[1] / h[3], h[2] / h[3]];
    if pt.iter().all(|v| v.is_finite()) {
        Some(pt)
    } else {
        None
    }
}

/// Result of [`epipolar_zncc_triangulate_landmark`].
#[derive(Debug, Clone)]
pub struct EpipolarLandmark {
    /// Depth along the reference camera's ray (`X = depth * K^-1 [u,v,1]`), metres.
    pub depth: f64,
    /// Landmark position in reference-camera coordinates, metres.
    pub point: [f64; 3],
    /// ZNCC at the optimum for every neighbour that projected inside the frame, in
    /// `neighbours` order; out-of-frame neighbours are omitted.
    pub view_zncc: Vec<f64>,
    /// The maximised objective: the `r^2`-weighted mean of `view_zncc` (`sum r^3 / sum r^2`).
    pub score: f64,
}

/// Epipolar ZNCC landmark triangulation with no IMU prior.
///
/// For a landmark at `uv0` in the reference view, sweep `depth` along its ray
/// `K^-1 [u,v,1]`, map the candidate point into every neighbouring view through that view's
/// known rigid pose (`X_cam = R X_world + t`), and score the depth by the `r^2`-weighted mean
/// of the `(2*patch_rad+1)^2` ZNCC between the reference patch and the projected neighbour
/// patch (35x35 at `patch_rad = 17`). Only neighbours with `r >= min_zncc` contribute and at
/// least two must at the optimum, so a depth is never accepted from a single view. The grid
/// maximum is refined by a parabolic fit over the adjacent depths; on a 1 mm sweep that puts
/// the estimate well below the grid step.
///
/// The reference pose is applied as well (a pipeline that pins view 0 to the world origin
/// makes it the identity), so `depth` is the Z coordinate in the reference camera frame and
/// `point` is in that frame. ZNCC is invariant to affine patch intensity, so passing
/// CLAHE-equalised planes only helps through local-contrast normalisation; the estimator does
/// not depend on the intensity model.
///
/// The patch is axis-aligned, so a rotated baseline carries a small systematic bias: measured
/// 1.2 mm at 40 cm with a 3.4 deg yaw (0.03 px of disparity) against 0.13 mm for
/// translation-only baselines on the same fixture.
#[allow(clippy::too_many_arguments)]
pub fn epipolar_zncc_triangulate_landmark(
    reference: (&[f64], &RollingShutterCamera),
    neighbours: &[(&[f64], &RollingShutterCamera)],
    width: usize,
    height: usize,
    uv0: [f64; 2],
    depth_range: [f64; 2],
    sweep_steps: usize,
    patch_rad: usize,
    min_zncc: f64,
) -> Option<EpipolarLandmark> {
    let (ref_luma, ref_cam) = reference;
    let (depth_min, depth_max) = (depth_range[0], depth_range[1]);
    let margin = patch_rad as f64 + 2.0;
    if neighbours.is_empty()
        || !depth_min.is_finite()
        || depth_min <= 0.0
        || !depth_max.is_finite()
        || depth_max <= depth_min
        || sweep_steps == 0
        || !uv0.iter().all(|v| v.is_finite())
        || ref_luma.len() < width * height
        || uv0[0] < margin
        || uv0[1] < margin
        || uv0[0] >= width as f64 - margin
        || uv0[1] >= height as f64 - margin
    {
        return None;
    }
    let rad = patch_rad.max(2) as isize;
    let ray = [
        (uv0[0] - ref_cam.cx) / ref_cam.fx,
        (uv0[1] - ref_cam.cy) / ref_cam.fy,
        1.0,
    ];
    // Reference-camera point -> world. The transpose is the inverse for a proper rotation.
    let r_ref_t = mat3_transpose(&ref_cam.rot);
    let world_at = |z: f64| -> [f64; 3] {
        mat3_vec(
            &r_ref_t,
            [
                z * ray[0] - ref_cam.trans[0],
                z * ray[1] - ref_cam.trans[1],
                z * ray[2] - ref_cam.trans[2],
            ],
        )
    };
    let project = |world: [f64; 3], cam: &RollingShutterCamera| -> Option<[f64; 2]> {
        let xc = v3_add(mat3_vec(&cam.rot, world), cam.trans);
        if xc[2] <= 1e-6 {
            return None;
        }
        let u = cam.fx * (xc[0] / xc[2]) + cam.cx;
        let v = cam.fy * (xc[1] / xc[2]) + cam.cy;
        if !u.is_finite()
            || !v.is_finite()
            || u < margin
            || v < margin
            || u >= width as f64 - margin
            || v >= height as f64 - margin
        {
            return None;
        }
        Some([u, v])
    };
    // One depth: r^2-weighted mean of the neighbour ZNCCs clearing `min_zncc`, the per-view
    // values (in-frame neighbours only), and how many views qualified.
    let score_at = |z: f64| -> (f64, Vec<f64>, usize) {
        let world = world_at(z);
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        let mut used = 0usize;
        let mut zs = Vec::with_capacity(neighbours.len());
        for &(luma, cam) in neighbours {
            if luma.len() < width * height {
                continue;
            }
            let Some(uv) = project(world, cam) else {
                continue;
            };
            let r = zncc_patch_score(ref_luma, luma, width, height, uv0, uv, rad);
            zs.push(r);
            if r >= min_zncc {
                let w = r * r;
                num += w * r;
                den += w;
                used += 1;
            }
        }
        (
            if den > 0.0 {
                num / den
            } else {
                f64::NEG_INFINITY
            },
            zs,
            used,
        )
    };

    let step = (depth_max - depth_min) / sweep_steps as f64;
    let mut scores = Vec::with_capacity(sweep_steps + 1);
    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for k in 0..=sweep_steps {
        let (s, _, _) = score_at(depth_min + step * k as f64);
        scores.push(s);
        if s > best_score {
            best_score = s;
            best_idx = k;
        }
    }
    if !best_score.is_finite() || best_score < min_zncc {
        return None;
    }
    let mut depth = depth_min + step * best_idx as f64;
    if best_idx > 0 && best_idx < sweep_steps {
        let (vm, v0, vp) = (scores[best_idx - 1], scores[best_idx], scores[best_idx + 1]);
        if vm.is_finite() && vp.is_finite() {
            let denom = vm - 2.0 * v0 + vp;
            if denom.abs() > 1e-12 {
                depth += (0.5 * (vm - vp) / denom).clamp(-0.5, 0.5) * step;
            }
        }
    }
    let (score, view_zncc, used) = score_at(depth);
    let min_views = if ear_single_view_sabotage() { 1 } else { 2 };
    if used < min_views || !score.is_finite() || score < min_zncc {
        return None;
    }
    Some(EpipolarLandmark {
        depth,
        point: [depth * ray[0], depth * ray[1], depth],
        view_zncc,
        score,
    })
}

sabotage_leg!(
    /// `ABRAS_SABOTAGE_EAR_SINGLE_VIEW=1|true` weakens the consensus guard in
    /// [`epipolar_zncc_triangulate_landmark`] from `used < 2` to `used < 1`, so a landmark
    /// matched by a single neighbour is accepted with no stereo support. Turns
    /// `ear_landmark_triangulation_requires_two_views` red. Unit-test only.
    ear_single_view_sabotage,
    "ABRAS_SABOTAGE_EAR_SINGLE_VIEW"
);

/// The 11 pinna landmarks triangulated by [`triangulate_ear_landmarks`], in anthropometric
/// order. A seed is that landmark's pixel position in the reference view.
pub const EAR_LANDMARK_NAMES: [&str; 11] = [
    "superaurale",
    "subaurale",
    "preaurale",
    "postaurale",
    "otobasion_superius",
    "otobasion_inferius",
    "tragus",
    "antitragus",
    "intertragic_incisure",
    "concha_cavum",
    "scapha_midpoint",
];

/// Index of the tragus in [`EAR_LANDMARK_NAMES`]: the frame origin's anatomical anchor, and the
/// closest landmark to the ear canal.
pub const EAR_LANDMARK_TRAGUS: usize = 6;

/// Search parameters for [`triangulate_ear_landmarks`]. The defaults are the ear-landmark
/// stage's 35x35 ZNCC patch (`patch_rad = 17`) at the 0.88 acceptance score, over a 0.30-0.60 m
/// depth sweep in 96 steps (~3 mm).
#[derive(Debug, Clone, Copy)]
pub struct EarLandmarkSearch {
    pub depth_range: [f64; 2],
    pub sweep_steps: usize,
    pub patch_rad: usize,
    pub min_zncc: f64,
}

impl Default for EarLandmarkSearch {
    fn default() -> Self {
        Self {
            depth_range: [0.30, 0.60],
            sweep_steps: 96,
            patch_rad: 17,
            min_zncc: 0.88,
        }
    }
}

/// One ear's triangulated landmark cloud: an optional 3D point per landmark plus the ZNCC score
/// that accepted it (`NEG_INFINITY` when the landmark did not triangulate).
#[derive(Debug, Clone)]
pub struct EarLandmarkCloud {
    pub points: [Option<[f64; 3]>; 11],
    pub scores: [f64; 11],
}

impl EarLandmarkCloud {
    /// Number of landmarks that triangulated.
    pub fn found(&self) -> usize {
        self.points.iter().filter(|p| p.is_some()).count()
    }
}

/// Triangulate the 11 ear landmarks: for each seed, sweep depth along the reference view's ray
/// with the epipolar ZNCC search ([`epipolar_zncc_triangulate_landmark`]) and keep the depth
/// that best matches the neighbouring views. Landmarks whose best score stays below
/// `search.min_zncc` (or that fewer than two neighbours agree on) stay `None` rather than
/// producing a low-confidence point.
pub fn triangulate_ear_landmarks(
    reference: (&[f64], &RollingShutterCamera),
    neighbours: &[(&[f64], &RollingShutterCamera)],
    width: usize,
    height: usize,
    seeds_uv: &[[f64; 2]; 11],
    search: EarLandmarkSearch,
) -> EarLandmarkCloud {
    let mut points = [None; 11];
    let mut scores = [f64::NEG_INFINITY; 11];
    for (i, &uv) in seeds_uv.iter().enumerate() {
        if let Some(landmark) = epipolar_zncc_triangulate_landmark(
            reference,
            neighbours,
            width,
            height,
            uv,
            search.depth_range,
            search.sweep_steps,
            search.patch_rad,
            search.min_zncc,
        ) {
            points[i] = Some(landmark.point);
            scores[i] = landmark.score;
        }
    }
    EarLandmarkCloud { points, scores }
}

// ============================================================================
// Automatic pinna-landmark detection — frame-0 UV proposal for the ear graft
// ============================================================================

/// Canonical adult pinna landmark constellation in **ear coordinates**: `[anterior, superior]`
/// in units of the ear height (superaurale -> subaurale = 1.0), origin at the concha cavum.
///
/// The layout encodes the anthropometric definition of each [`EAR_LANDMARK_NAMES`] entry on a
/// mean adult pinna 61 mm tall whose preaurale-to-postaurale width is 36 mm (0.59 H):
/// superaurale is the highest point, subaurale the lowest, preaurale/postaurale the most
/// anterior/posterior points of the auricle, the otobasion points the upper/lower ends of the
/// anterior attachment, tragus/antitragus/intertragic incisure the structures around the ear
/// canal, concha cavum the bowl centre and scapha midpoint the midpoint of the scapha groove.
/// This is a fixed geometric prior, not a learned model: [`detect_pinna_landmarks`] aligns it
/// to the frame's own edge and shading structure (helix rim, antihelix ridge, concha bowl,
/// tragus).
pub const PINNA_CANONICAL_LANDMARKS: [[f64; 2]; 11] = [
    [0.00, 0.50],   // superaurale
    [0.02, -0.50],  // subaurale
    [0.30, 0.06],   // preaurale
    [-0.30, 0.04],  // postaurale
    [0.10, 0.40],   // otobasion superius
    [0.16, -0.18],  // otobasion inferius
    [0.24, -0.05],  // tragus
    [0.10, -0.22],  // antitragus
    [0.17, -0.145], // intertragic incisure
    [0.00, 0.00],   // concha cavum
    [-0.20, 0.30],  // scapha midpoint
];

/// Index of the concha cavum in [`PINNA_CANONICAL_LANDMARKS`] and [`EAR_LANDMARK_NAMES`].
const PINNA_CONCHA_CAVUM: usize = 9;

/// Tuning for [`detect_pinna_landmarks`]. The defaults are the values the annotated synthetic
/// fixture and the refusal fixtures were measured against; lowering the gates trades a typed
/// refusal for a low-confidence guess, which the ear graft cannot use.
#[derive(Debug, Clone, Copy)]
pub struct PinnaLandmarkDetectorOptions {
    /// Minimum zero-normalised cross-correlation of the winning template alignment. A frame
    /// whose best alignment correlates below this is refused rather than guessed.
    pub min_peak_zncc: f64,
    /// Minimum z-score of the winning alignment against the whole search population. This is
    /// the peak-to-sidelobe gate that separates a real pinna from a texture that merely
    /// correlates with the template somewhere.
    pub min_alignment_confidence: f64,
    /// Minimum per-landmark structural support in `0..=1`. Edge landmarks gain support from
    /// the local gradient, the concha cavum from the bowl's darkness against its surround.
    pub min_landmark_support: f64,
    /// Long side of the working raster the search runs on. The input may be a 50 MP burst
    /// frame; block-averaging to this size is what keeps the search bounded.
    pub working_long_side: usize,
}

impl Default for PinnaLandmarkDetectorOptions {
    fn default() -> Self {
        Self {
            min_peak_zncc: 0.45,
            min_alignment_confidence: 4.0,
            min_landmark_support: 0.30,
            working_long_side: 240,
        }
    }
}

/// One ear's automatically detected frame-0 pinna landmarks.
#[derive(Debug, Clone)]
pub struct PinnaLandmarkDetection {
    /// Normalised frame-0 UVs in `0..=1`, in [`EAR_LANDMARK_NAMES`] order.
    pub uv: [[f64; 2]; 11],
    /// Per-landmark structural support in `0..=1` (`>= min_landmark_support` on success).
    pub support: [f64; 11],
    /// Peak-to-sidelobe z-score of the winning alignment.
    pub confidence: f64,
    /// ZNCC of the winning alignment with the canonical pinna template.
    pub peak_zncc: f64,
    /// Estimated ear height (`superaurale -> subaurale`) in full-resolution pixels.
    pub ear_height_px: f64,
    /// Estimated rotation of the pinna's superior axis in degrees (positive = clockwise on
    /// screen, image `y` down).
    pub rotation_deg: f64,
    /// `true` when the anterior direction points toward image `-x` for this capture.
    pub mirrored: bool,
}

/// Why [`detect_pinna_landmarks`] refused to propose UVs. Every variant names the landmarks the
/// frame did not support, so the caller can hand the operator a specific fallback instead of a
/// generic failure.
#[derive(Debug, Clone, PartialEq)]
pub enum PinnaLandmarkRefusal {
    /// The frame itself is degenerate: wrong buffer size, non-finite samples, flat luma with no
    /// shading, or no measurable edge texture.
    UnusableImage { reason: String },
    /// The template search found no alignment clearing the ZNCC and peak-to-sidelobe gates.
    NoReliableAlignment {
        peak_zncc: f64,
        confidence: f64,
        missing: Vec<usize>,
    },
    /// An alignment was found, but these landmarks have no local structural support.
    WeakLandmarks {
        support: [f64; 11],
        missing: Vec<usize>,
    },
}

impl PinnaLandmarkRefusal {
    /// Indices into [`EAR_LANDMARK_NAMES`] of the landmarks the frame did not support.
    pub fn missing(&self) -> &[usize] {
        match self {
            Self::UnusableImage { .. } => &ALL_EAR_LANDMARKS,
            Self::NoReliableAlignment { missing, .. } | Self::WeakLandmarks { missing, .. } => {
                missing
            }
        }
    }

    /// Human-readable refusal naming every missing landmark; the ear-graft CLI quotes this
    /// verbatim and then points at the manual seed-file fallback.
    pub fn message(&self) -> String {
        let names = |idx: &[usize]| {
            idx.iter()
                .map(|&i| EAR_LANDMARK_NAMES[i])
                .collect::<Vec<_>>()
                .join(", ")
        };
        match self {
            Self::UnusableImage { reason } => format!(
                "frame is unusable for pinna-landmark detection: {reason}; missing all 11 \
                 landmarks ({})",
                names(&ALL_EAR_LANDMARKS)
            ),
            Self::NoReliableAlignment {
                peak_zncc,
                confidence,
                missing,
            } => format!(
                "no reliable pinna alignment (peak ZNCC {peak_zncc:.2}, confidence \
                 {confidence:.1}); missing {}",
                names(missing)
            ),
            Self::WeakLandmarks { support, missing } => {
                let detail = missing
                    .iter()
                    .map(|&i| format!("{} {:.2}", EAR_LANDMARK_NAMES[i], support[i]))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("landmark structural support below the gate; missing {detail}")
            }
        }
    }
}

/// Every landmark index, used by refusals that have no partial support to report.
const ALL_EAR_LANDMARKS: [usize; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

sabotage_leg!(
    /// `ABRAS_SABOTAGE_LANDMARK_DETECT_FLAT=1|true` replaces a **successful** detection's UVs
    /// with the fixed constellation `[[0.5, 0.5]; 11]` — the output of a detector that ignored
    /// the image and reported every landmark at the frame centre. The annotated-fixture test
    /// must go red; the refusal paths are unaffected, so the blank-frame test stays green.
    /// Unit-test only.
    landmark_detect_flat_sabotage,
    "ABRAS_SABOTAGE_LANDMARK_DETECT_FLAT"
);

/// Ear-coordinate -> image-pixel similarity transform used by the template search.
#[derive(Debug, Clone, Copy)]
struct PinnaPose {
    /// Projected concha cavum (the canonical origin), pixels.
    center: [f64; 2],
    /// Pixels per ear-height unit.
    scale: f64,
    /// Rotation from ear coordinates into image coordinates, radians. Image `y` points down,
    /// so a positive angle turns the pinna clockwise on screen.
    rot: f64,
    /// `+1` when the anterior direction points toward image `+x`, `-1` toward `-x`.
    mirror: f64,
    score: f64,
}

impl PinnaPose {
    fn project(&self, p: [f64; 2]) -> [f64; 2] {
        let ex = self.mirror * p[0];
        let ey = -p[1]; // ear "superior" is up; image y grows down
        let (c, s) = (self.rot.cos(), self.rot.sin());
        [
            self.center[0] + self.scale * (c * ex - s * ey),
            self.center[1] + self.scale * (s * ex + c * ey),
        ]
    }
}

/// One sample of the canonical pinna shading template: an ear-coordinate position, its expected
/// relative brightness (arbitrary affine scale, ZNCC is invariant to it) and the sample's local
/// contrast, used as its correlation weight.
struct PinnaTemplateSample {
    p: [f64; 2],
    value: f64,
    /// `|value - local mean|`: flat skin carries no alignment information, so it must not be
    /// allowed to pull the pose toward an unmodeled feature elsewhere in the pinna.
    weight: f64,
}

struct PinnaTemplate {
    landmarks: [[f64; 2]; 11],
    samples: Vec<PinnaTemplateSample>,
    /// Indices of the subset the coarse whole-frame sweep scores; the winners are re-scored on
    /// all samples during refinement.
    coarse: Vec<usize>,
    /// Every sample index, for full-resolution scoring.
    all: Vec<usize>,
}

/// Chaikin corner cutting: one iteration replaces every corner by the 1/4 and 3/4 points of its
/// two incident edges, turning a control polygon into a smooth curve.
fn chaikin(control: &[[f64; 2]], closed: bool, iterations: usize) -> Vec<[f64; 2]> {
    let mut pts = control.to_vec();
    for _ in 0..iterations {
        let n = pts.len();
        if n < 2 {
            break;
        }
        let segs = if closed { n } else { n - 1 };
        let mut out = Vec::with_capacity(n * 2);
        if !closed {
            out.push(pts[0]);
        }
        for i in 0..segs {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            out.push([0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]]);
            out.push([0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]]);
        }
        if !closed {
            out.push(pts[n - 1]);
        }
        pts = out;
    }
    pts
}

fn point_in_polygon(poly: &[[f64; 2]], p: [f64; 2]) -> bool {
    let n = poly.len();
    let mut inside = false;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let t = (p[1] - a[1]) / (b[1] - a[1]);
            if p[0] < a[0] + t * (b[0] - a[0]) {
                inside = !inside;
            }
        }
    }
    inside
}

fn polyline_distance(pts: &[[f64; 2]], closed: bool, p: [f64; 2]) -> f64 {
    let n = pts.len();
    let segs = if closed { n } else { n.saturating_sub(1) };
    let mut best = f64::INFINITY;
    for i in 0..segs {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        best = best.min(point_segment_distance(&p, &a, &b));
    }
    best
}

/// Canonical pinna shading: dark helix rim, slightly darker scapha groove, bright antihelix
/// ridge, dark concha bowl, bright tragus bump with a shadow behind it, dark intertragic
/// incisure. Values are relative; only their pattern is matched.
fn canonical_pinna_shading(
    p: [f64; 2],
    silhouette: &[[f64; 2]],
    antihelix: &[[f64; 2]],
    scapha: &[[f64; 2]],
) -> f64 {
    // Skin shading is smooth: every structure is a Gaussian-weighted band, not a hard step.
    // The fixture measurement is why: hard-edged bands made the ZNCC peak sit ~9 % off the
    // true ear scale on a smoothly shaded pinna, while these bands peak at the true scale.
    let gauss = |d: f64, sigma: f64| (-0.5 * (d / sigma) * (d / sigma)).exp();
    let mut v = 0.55; // skin
    v -= 0.32 * gauss(polyline_distance(silhouette, true, p), 0.048); // helix rim shadow
    v -= 0.09 * gauss(polyline_distance(scapha, false, p), 0.030); // scapha groove
    v += 0.08 * gauss(polyline_distance(antihelix, false, p), 0.035); // antihelix ridge
    let concha = PINNA_CANONICAL_LANDMARKS[PINNA_CONCHA_CAVUM];
    let angle = (-12.0_f64).to_radians();
    let (ca, sa) = (angle.cos(), angle.sin());
    let dx = p[0] - concha[0];
    let dy = p[1] - concha[1];
    let ex = ca * dx + sa * dy;
    let ey = -sa * dx + ca * dy;
    let e = ((ex / 0.13).powi(2) + (ey / 0.11).powi(2)).sqrt();
    v -= 0.34 * gauss(e, 1.0); // concha bowl
    let tragus = PINNA_CANONICAL_LANDMARKS[EAR_LANDMARK_TRAGUS];
    let d_tragus = (p[0] - tragus[0]).hypot(p[1] - tragus[1]);
    v += 0.06 * gauss(d_tragus, 0.055); // tragus bump
    v -= 0.08 * gauss(d_tragus - 0.070, 0.020); // shadow behind the tragus
    let notch = PINNA_CANONICAL_LANDMARKS[8];
    let d_notch = (p[0] - notch[0]).hypot(p[1] - notch[1]);
    v -= 0.20 * gauss(d_notch, 0.025); // intertragic incisure
    v
}

fn build_pinna_template() -> PinnaTemplate {
    let l = PINNA_CANONICAL_LANDMARKS;
    // Auricle silhouette: anterior root -> upper attachment -> top -> back -> lobule -> tragus.
    let silhouette_control = [
        l[2],
        l[4],
        l[0],
        [-0.17, 0.44],
        l[3],
        [-0.14, -0.34],
        l[1],
        [0.12, -0.39],
        l[6],
        [0.29, 0.00],
    ];
    let silhouette = chaikin(&silhouette_control, true, 2);
    let antihelix = chaikin(&[l[7], [-0.10, -0.16], [-0.16, 0.02], l[10]], false, 2);
    let scapha = chaikin(&[l[0], l[10], l[3]], false, 1);

    let mut samples = Vec::new();
    let mut coarse = Vec::new();
    for iy in 0..33 {
        let y = -0.56 + 0.035 * iy as f64;
        for ix in 0..23 {
            let x = -0.385 + 0.035 * ix as f64;
            let p = [x, y];
            if !point_in_polygon(&silhouette, p) {
                continue;
            }
            if samples.len() % 2 == 0 {
                coarse.push(samples.len());
            }
            samples.push(PinnaTemplateSample {
                p,
                value: canonical_pinna_shading(p, &silhouette, &antihelix, &scapha),
                weight: 0.0,
            });
        }
    }
    debug_assert!(coarse.len() > 100, "template coarse sample set too small");
    // Local-contrast weight per sample: the mean over a small canonical disc, so a band or rim
    // sample keeps full say while flat skin is down-weighted. The canonical radius (two grid
    // cells) is much smaller than any modeled structure.
    let contrast_radius = 0.07_f64;
    let weights: Vec<f64> = (0..samples.len())
        .map(|k| {
            let p = samples[k].p;
            let mut sum = 0.0;
            let mut count = 0usize;
            for other in &samples {
                let dx = p[0] - other.p[0];
                let dy = p[1] - other.p[1];
                if dx * dx + dy * dy <= contrast_radius * contrast_radius {
                    sum += other.value;
                    count += 1;
                }
            }
            let local_mean = sum / count.max(1) as f64;
            (samples[k].value - local_mean).abs() + 0.02
        })
        .collect();
    for (sample, weight) in samples.iter_mut().zip(weights) {
        sample.weight = weight;
    }
    let all = (0..samples.len()).collect();
    PinnaTemplate {
        landmarks: l,
        samples,
        coarse,
        all,
    }
}

/// Weighted ZNCC of the canonical template under `pose`, sampled at `idx` and bilinearly read
/// from the working luma raster. Samples carry their local-contrast weight, so flat skin does
/// not drag the alignment toward an unmodeled feature. Returns `NEG_INFINITY` when fewer than
/// 75 % of the samples land inside the frame, so a pose that pushes the pinna out of view
/// cannot win.
fn pinna_template_zncc(
    img: &[f64],
    w: usize,
    h: usize,
    template: &PinnaTemplate,
    idx: &[usize],
    pose: &PinnaPose,
) -> f64 {
    let mut count = 0usize;
    let (mut sw, mut st, mut si, mut stt, mut sii, mut sti) = (0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0);
    for &k in idx {
        let s = &template.samples[k];
        let p = pose.project(s.p);
        if p[0] < 0.0 || p[1] < 0.0 || p[0] > (w - 1) as f64 || p[1] > (h - 1) as f64 {
            continue;
        }
        let v = bilinear_luma(img, w, h, p[0], p[1]);
        count += 1;
        sw += s.weight;
        st += s.weight * s.value;
        si += s.weight * v;
        stt += s.weight * s.value * s.value;
        sii += s.weight * v * v;
        sti += s.weight * s.value * v;
    }
    if (count as f64) < 0.75 * idx.len() as f64 {
        return f64::NEG_INFINITY;
    }
    let vt = sw * stt - st * st;
    let vi = sw * sii - si * si;
    if vt <= 1e-12 || vi <= 1e-12 {
        return 0.0;
    }
    (sw * sti - st * si) / (vt.sqrt() * vi.sqrt())
}

fn insert_top_pose(top: &mut Vec<PinnaPose>, pose: PinnaPose, cap: usize) {
    if top.len() < cap {
        top.push(pose);
    } else if pose.score > top.last().map_or(f64::NEG_INFINITY, |p| p.score) {
        top.pop();
        top.push(pose);
    } else {
        return;
    }
    top.sort_by(|a, b| b.score.total_cmp(&a.score));
}

struct PinnaSearchStats {
    top: Vec<PinnaPose>,
    mean: f64,
    std: f64,
}

/// Bounded coarse-to-fine search: scale spans 18-92 % of the frame height in 10 geometric steps
/// (an earlier 7-step ladder skipped the true ear scale by up to 9 % on the fixture), rotation spans
/// +-24 degrees in 12-degree steps, both anterior-facing mirror states are tried, and the
/// concha-centre grid is capped at 24x24 cells per (scale, rotation, mirror).
fn search_pinna_poses(
    img: &[f64],
    w: usize,
    h: usize,
    template: &PinnaTemplate,
) -> PinnaSearchStats {
    let lo = (0.18 * h as f64).max(14.0);
    let hi = 0.92 * h as f64;
    let scales = 10usize;
    let mut top: Vec<PinnaPose> = Vec::new();
    let mut count = 0usize;
    let (mut sum, mut sumsq) = (0.0_f64, 0.0_f64);
    for k in 0..scales {
        let scale = lo * (hi / lo).powf(k as f64 / (scales - 1) as f64);
        for rot_idx in 0..5 {
            let rot = (-24.0 + 12.0 * rot_idx as f64).to_radians();
            for mirror in [1.0_f64, -1.0] {
                let mx = 0.38 * scale;
                let my = 0.56 * scale;
                if (w as f64) <= 2.0 * mx + 1.0 || (h as f64) <= 2.0 * my + 1.0 {
                    continue;
                }
                let avail_x = w as f64 - 2.0 * mx;
                let avail_y = h as f64 - 2.0 * my;
                let nx = ((avail_x / (0.09 * scale)).floor() as usize).clamp(1, 24);
                let ny = ((avail_y / (0.09 * scale)).floor() as usize).clamp(1, 24);
                for iy in 0..=ny {
                    let cy = my + avail_y * iy as f64 / ny as f64;
                    for ix in 0..=nx {
                        let cx = mx + avail_x * ix as f64 / nx as f64;
                        let pose = PinnaPose {
                            center: [cx, cy],
                            scale,
                            rot,
                            mirror,
                            score: 0.0,
                        };
                        let score =
                            pinna_template_zncc(img, w, h, template, &template.coarse, &pose);
                        if !score.is_finite() {
                            continue;
                        }
                        count += 1;
                        sum += score;
                        sumsq += score * score;
                        insert_top_pose(&mut top, PinnaPose { score, ..pose }, 6);
                    }
                }
            }
        }
    }
    let count = count.max(1) as f64;
    let mean = sum / count;
    let var = (sumsq / count - mean * mean).max(0.0);
    PinnaSearchStats {
        top,
        mean,
        std: var.sqrt(),
    }
}

/// Coordinate descent on (centre, scale, rotation) at the winning coarse pose, followed by a
/// joint fine sweep, re-scored on the full template sample set. Mirror is discrete and kept
/// from the coarse pass.
fn refine_pinna_pose(
    img: &[f64],
    w: usize,
    h: usize,
    template: &PinnaTemplate,
    pose: &mut PinnaPose,
) {
    let mut center_step = 0.05 * pose.scale;
    let mut scale_step = 0.07 * pose.scale;
    let mut rot_step = 4.0_f64.to_radians();
    pose.score = pinna_template_zncc(img, w, h, template, &template.coarse, pose);
    for _ in 0..10 {
        let base = *pose;
        let mut best = base;
        let consider = |candidate: PinnaPose, best: &mut PinnaPose| {
            let score = pinna_template_zncc(img, w, h, template, &template.coarse, &candidate);
            if score > best.score {
                *best = PinnaPose { score, ..candidate };
            }
        };
        for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
            let candidate = PinnaPose {
                center: [
                    base.center[0] + dx * center_step,
                    base.center[1] + dy * center_step,
                ],
                ..base
            };
            consider(candidate, &mut best);
        }
        for ds in [-1.0, 1.0] {
            let candidate = PinnaPose {
                scale: base.scale + ds * scale_step,
                ..base
            };
            consider(candidate, &mut best);
        }
        for dr in [-1.0, 1.0] {
            let candidate = PinnaPose {
                rot: base.rot + dr * rot_step,
                ..base
            };
            consider(candidate, &mut best);
        }
        if best.score > pose.score {
            *pose = best;
        }
        center_step *= 0.6;
        scale_step *= 0.6;
        rot_step *= 0.6;
    }
    // Joint fine sweep: coordinate descent can stop a fraction of a step short when two
    // parameters trade off. A small 3^4 grid around the winner (0.5 deg, 1 % scale, 1 %
    // centre, halved twice) settles the pose; it is evaluated on every sample.
    let mut rot_step = 0.5_f64.to_radians();
    let mut scale_step = 0.01 * pose.scale;
    let mut center_step = 0.01 * pose.scale;
    for _ in 0..3 {
        let base = *pose;
        let mut best = base;
        for dr in -1..=1 {
            for ds in -1..=1 {
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        if dr == 0 && ds == 0 && dx == 0 && dy == 0 {
                            continue;
                        }
                        let candidate = PinnaPose {
                            center: [
                                base.center[0] + dx as f64 * center_step,
                                base.center[1] + dy as f64 * center_step,
                            ],
                            scale: base.scale + ds as f64 * scale_step,
                            rot: base.rot + dr as f64 * rot_step,
                            ..base
                        };
                        let score =
                            pinna_template_zncc(img, w, h, template, &template.all, &candidate);
                        if score > best.score {
                            best = PinnaPose { score, ..candidate };
                        }
                    }
                }
            }
        }
        if best.score > pose.score {
            *pose = best;
        }
        rot_step *= 0.5;
        scale_step *= 0.5;
        center_step *= 0.5;
    }
    pose.score = pinna_template_zncc(img, w, h, template, &template.all, pose);
}

fn max_gradient_at(mag: &[f64], w: usize, h: usize, p: [f64; 2]) -> f64 {
    if p[0] < 0.0 || p[1] < 0.0 || p[0] > (w - 1) as f64 || p[1] > (h - 1) as f64 {
        return 0.0;
    }
    let xi = p[0].round() as isize;
    let yi = p[1].round() as isize;
    let mut best = 0.0_f64;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let (x, y) = (xi + dx, yi + dy);
            if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                best = best.max(mag[y as usize * w + x as usize]);
            }
        }
    }
    best
}

/// Concha-bowl support: mean luma in a small disc at the projected concha centre against a ring
/// at 0.17 H, normalised by twice the frame's luma standard deviation. A dark bowl scores ~1,
/// a flat frame 0.
fn concha_darkness_at(img: &[f64], w: usize, h: usize, pose: &PinnaPose, luma_std: f64) -> f64 {
    let c = pose.project(PINNA_CANONICAL_LANDMARKS[PINNA_CONCHA_CAVUM]);
    let (mut disc, mut ring) = (0.0_f64, 0.0_f64);
    let samples = 8usize;
    for k in 0..samples {
        let a = std::f64::consts::TAU * k as f64 / samples as f64;
        let d = [
            c[0] + 0.05 * pose.scale * a.cos(),
            c[1] + 0.05 * pose.scale * a.sin(),
        ];
        let r = [
            c[0] + 0.17 * pose.scale * a.cos(),
            c[1] + 0.17 * pose.scale * a.sin(),
        ];
        disc += bilinear_luma(img, w, h, d[0], d[1]);
        ring += bilinear_luma(img, w, h, r[0], r[1]);
    }
    let diff = (ring - disc) / samples as f64;
    (diff / (2.0 * luma_std.max(1e-9))).clamp(0.0, 1.0)
}

/// Detect the 11 frame-0 pinna landmarks in `luma` (row-major, `width * height`).
///
/// The detector is a geometric template matcher, not a learned model: a canonical adult pinna
/// constellation and its shading pattern (helix rim, antihelix ridge, scapha groove, dark
/// concha bowl, tragus bump, intertragic incisure) are aligned to the frame by a bounded
/// scale/rotation/mirror/translation search scored with zero-normalised cross-correlation,
/// then refined by coordinate descent. Each landmark must then carry local structural support
/// (gradient for edge landmarks, bowl darkness for the concha cavum); if the best alignment
/// misses the ZNCC/peak-to-sidelobe gates, **or any landmark lacks support**, the detector
/// returns a typed [`PinnaLandmarkRefusal`] naming the missing landmarks instead of guessing.
/// The ear graft needs all 11 seeds and cannot repair a low-confidence one downstream.
///
/// Returns UVs normalised to the **full-resolution** frame, in [`EAR_LANDMARK_NAMES`] order.
pub fn detect_pinna_landmarks(
    luma: &[f64],
    width: usize,
    height: usize,
    options: PinnaLandmarkDetectorOptions,
) -> std::result::Result<PinnaLandmarkDetection, PinnaLandmarkRefusal> {
    let full_px = width.saturating_mul(height);
    if width < 24 || height < 24 || luma.len() < full_px {
        return Err(PinnaLandmarkRefusal::UnusableImage {
            reason: format!(
                "frame {width}x{height} with {} samples is too small or short for detection",
                luma.len()
            ),
        });
    }
    if luma[..full_px].iter().any(|v| !v.is_finite()) {
        return Err(PinnaLandmarkRefusal::UnusableImage {
            reason: "frame contains non-finite luma samples".to_string(),
        });
    }

    let step =
        ((width.max(height) as f64 / options.working_long_side as f64).ceil() as usize).max(1);
    let w = width / step;
    let h = height / step;
    if w < 24 || h < 24 {
        return Err(PinnaLandmarkRefusal::UnusableImage {
            reason: format!(
                "working raster {w}x{h} after {step}x downsampling is too small for detection"
            ),
        });
    }
    let img = box_downsample(&luma[..full_px], width, height, step);
    let n = w * h;
    let mean = img.iter().sum::<f64>() / n as f64;
    let var = img.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
    let luma_std = var.sqrt();
    if !luma_std.is_finite() || luma_std < 0.004 {
        return Err(PinnaLandmarkRefusal::UnusableImage {
            reason: format!(
                "frame is flat (luma sigma {luma_std:.5}): a blank or uniform frame carries no \
                 pinna shading"
            ),
        });
    }
    let (_, _, mag) = sobel_gradients(&img, w, h);
    let gradient_scale = mag.iter().sum::<f64>() / n as f64;
    if !gradient_scale.is_finite() || gradient_scale < 1e-5 {
        return Err(PinnaLandmarkRefusal::UnusableImage {
            reason: format!(
                "frame has no measurable edge texture (mean gradient {gradient_scale:.2e})"
            ),
        });
    }

    // Flatten smooth illumination before template scoring: a linear brightness ramp is not part
    // of the pinna's shading model, and letting it into the ZNCC biases the pose (the fixture's
    // 18 % ramp moved rotation by ~0.7 deg and the worst landmark by ~0.5 px). A global plane
    // is used rather than a local high-pass because the template has no outside-the-silhouette
    // samples, so a high-pass would put the image edge and the template rim out of phase.
    // Support measurement keeps the raw raster, where absolute darkness matters.
    let flat = flatten_illumination(&img, w, h);

    let template = build_pinna_template();
    let search = search_pinna_poses(&flat, w, h, &template);
    let Some(mut pose) = search.top.first().copied() else {
        return Err(PinnaLandmarkRefusal::NoReliableAlignment {
            peak_zncc: 0.0,
            confidence: 0.0,
            missing: ALL_EAR_LANDMARKS.to_vec(),
        });
    };
    // Refine the four best distinct coarse winners; the concha-centre and scale grids are
    // coarse enough that the true optimum can sit between cells, and a lower-scoring cell can
    // win after refinement (an earlier 7-step ladder did exactly that).
    let mut best = pose;
    best.score = pinna_template_zncc(&flat, w, h, &template, &template.all, &best);
    for candidate in search.top.iter().take(4) {
        let mut refined = *candidate;
        refine_pinna_pose(&flat, w, h, &template, &mut refined);
        if refined.score > best.score {
            best = refined;
        }
    }
    pose = best;
    let confidence = (pose.score - search.mean) / search.std.max(1e-9);
    if pose.score < options.min_peak_zncc || confidence < options.min_alignment_confidence {
        return Err(PinnaLandmarkRefusal::NoReliableAlignment {
            peak_zncc: pose.score,
            confidence,
            missing: ALL_EAR_LANDMARKS.to_vec(),
        });
    }

    let mut support = [0.0_f64; 11];
    for (i, &landmark) in template.landmarks.iter().enumerate() {
        support[i] = if i == PINNA_CONCHA_CAVUM {
            concha_darkness_at(&img, w, h, &pose, luma_std)
        } else {
            let p = pose.project(landmark);
            let g = max_gradient_at(&mag, w, h, p);
            (1.0 - (-g / gradient_scale).exp()).clamp(0.0, 1.0)
        };
    }
    let missing: Vec<usize> = support
        .iter()
        .enumerate()
        .filter(|&(_, &s)| s < options.min_landmark_support)
        .map(|(i, _)| i)
        .collect();
    if !missing.is_empty() {
        return Err(PinnaLandmarkRefusal::WeakLandmarks { support, missing });
    }

    let step_f = step as f64;
    let half = 0.5 * (step as f64 - 1.0);
    let uv: [[f64; 2]; 11] = std::array::from_fn(|i| {
        let p = pose.project(template.landmarks[i]);
        [
            (p[0] * step_f + half) / width as f64,
            (p[1] * step_f + half) / height as f64,
        ]
    });
    let detection = PinnaLandmarkDetection {
        uv,
        support,
        confidence,
        peak_zncc: pose.score,
        ear_height_px: pose.scale * step_f,
        rotation_deg: pose.rot.to_degrees(),
        mirrored: pose.mirror < 0.0,
    };
    if landmark_detect_flat_sabotage() {
        // SABOTAGE (env-gated, test-only): report a detector that ignored the image and put
        // every landmark at the frame centre, so the annotated-fixture test goes red while the
        // typed-refusal paths above stay intact.
        return Ok(PinnaLandmarkDetection {
            uv: [[0.5, 0.5]; 11],
            ..detection
        });
    }
    Ok(detection)
}

/// The canonical sagittal head frame for one ear.
///
/// The rows of `rot` are the head axes in world coordinates: row 0 lateral (out of the pinna
/// plane, toward the scanned ear), row 1 superior, row 2 anterior. [`Self::to_head`] maps a
/// world point into this frame.
#[derive(Debug, Clone, Copy)]
pub struct SagittalHeadFrame {
    pub rot: [[f64; 3]; 3],
    pub origin: [f64; 3],
}

impl SagittalHeadFrame {
    /// World coordinates -> head coordinates.
    pub fn to_head(&self, p: [f64; 3]) -> [f64; 3] {
        let d = v3_sub(p, self.origin);
        [
            v3_dot(self.rot[0], d),
            v3_dot(self.rot[1], d),
            v3_dot(self.rot[2], d),
        ]
    }
}

sabotage_leg!(
    /// `ABRAS_SABOTAGE_SAGITTAL_ORIGIN=1|true` replaces the centroid fallback origin in
    /// [`sagittal_head_frame`] with the world origin when the tragus did not triangulate.
    /// Turns `sagittal_head_frame_falls_back_to_the_landmark_centroid_without_a_tragus` red.
    /// Unit-test only.
    sagittal_origin_sabotage,
    "ABRAS_SABOTAGE_SAGITTAL_ORIGIN"
);

/// Fit the sagittal head frame to one ear's landmark cloud.
///
/// The 90-degree-profile condition is structural: the lateral axis is the normal of the plane
/// fitted to the landmark cloud (smallest covariance eigenvector), so the pinna plane is
/// parallel to the sagittal (`y`-`z`) plane by construction. The superior axis is the pinna long
/// axis (subaurale -> superaurale) projected into that plane, and the anterior axis is the
/// right-handed cross product. The origin is the tragus when it triangulated, else the centroid.
///
/// The Frankfurt horizontal is not directly observable from the pinna: the true FH plane is
/// spanned by porion and orbitale, and neither a validated orbitale nor a separately measured
/// porion is among the 11 landmarks, so this frame uses the pinna long axis as its vertical. On
/// a real head that axis is tilted a few degrees posterior of the FH vertical, so the frame is
/// FH-aligned only up to that tilt — a bias this function reports by construction rather than
/// silently correcting with an assumed constant.
///
/// `lateral_hint` is a world-space direction toward the scanned ear (for example the reference
/// camera's image-right axis for a right ear); it only resolves the plane normal's sign.
/// Returns `None` when fewer than 4 landmarks triangulated or the cloud is degenerate.
pub fn sagittal_head_frame(
    cloud: &EarLandmarkCloud,
    lateral_hint: [f64; 3],
) -> Option<SagittalHeadFrame> {
    let pts: Vec<[f64; 3]> = cloud.points.iter().flatten().copied().collect();
    if pts.len() < 4 || v3_norm(lateral_hint) < 1e-12 {
        return None;
    }
    let n = pts.len() as f64;
    let mut centroid = [0.0_f64; 3];
    for p in &pts {
        centroid = v3_add(centroid, *p);
    }
    let centroid = v3_scale(centroid, 1.0 / n);
    let mut cov = [[0.0_f64; 3]; 3];
    for p in &pts {
        let d = v3_sub(*p, centroid);
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += d[i] * d[j];
            }
        }
    }
    let (vals, vecs) = jacobi_symmetric_eigen((0..3).map(|i| cov[i].to_vec()).collect());
    if vals.len() < 3 || !vals[0].is_finite() || !vals[2].is_finite() {
        return None;
    }
    let normal = [vecs[0][0], vecs[0][1], vecs[0][2]];
    let normal_norm = v3_norm(normal);
    if !normal_norm.is_finite() || normal_norm < 1e-12 {
        return None;
    }
    let x = v3_scale(normal, 1.0 / normal_norm);
    let x = if v3_dot(x, lateral_hint) >= 0.0 {
        x
    } else {
        v3_scale(x, -1.0)
    };
    // Superior axis: the long axis, or the in-plane direction of largest variance when the
    // superaurale or subaurale did not triangulate.
    let y_seed = match (cloud.points[0], cloud.points[1]) {
        (Some(superaurale), Some(subaurale)) => v3_sub(superaurale, subaurale),
        _ => [vecs[2][0], vecs[2][1], vecs[2][2]],
    };
    let y_plane = v3_sub(y_seed, v3_scale(x, v3_dot(y_seed, x)));
    let y_norm = v3_norm(y_plane);
    if !y_norm.is_finite() || y_norm < 1e-12 {
        return None;
    }
    let y = v3_scale(y_plane, 1.0 / y_norm);
    let z = v3_cross(x, y);
    // Re-derive y from z and x so the returned basis is orthonormal to round-off.
    let y = v3_cross(z, x);
    let fallback_origin = if sagittal_origin_sabotage() {
        [0.0; 3]
    } else {
        centroid
    };
    let origin = cloud.points[EAR_LANDMARK_TRAGUS].unwrap_or(fallback_origin);
    Some(SagittalHeadFrame {
        rot: [x, y, z],
        origin,
    })
}

/// Hartley (IEEE TPAMI 1997) isotropic normalization of a 2D point set so centroid = 0
/// and mean distance from origin = sqrt(2). Returns `(normalized_points, T)`.
fn hartley_normalize_2d(pts: &[[f64; 2]]) -> (Vec<[f64; 2]>, Mat3) {
    let n = pts.len().max(1) as f64;
    let mut mx = 0.0_f64;
    let mut my = 0.0_f64;
    for p in pts {
        mx += p[0];
        my += p[1];
    }
    mx /= n;
    my /= n;
    let mut mean_d = 0.0_f64;
    for p in pts {
        mean_d += (p[0] - mx).hypot(p[1] - my);
    }
    mean_d = (mean_d / n).max(1e-9);
    let s = std::f64::consts::SQRT_2 / mean_d;
    let t = [[s, 0.0, -s * mx], [0.0, s, -s * my], [0.0, 0.0, 1.0]];
    let out = pts
        .iter()
        .map(|p| [s * (p[0] - mx), s * (p[1] - my)])
        .collect();
    (out, t)
}

fn essential_from_8_normalized(a_pts: &[[f64; 2]], b_pts: &[[f64; 2]]) -> Mat3 {
    // Hartley isotropic pre-conditioning eliminates ill-conditioning in the 9x9 normal matrix.
    let (ha, ta) = hartley_normalize_2d(a_pts);
    let (hb, tb) = hartley_normalize_2d(b_pts);
    let mut ata = vec![vec![0.0_f64; 9]; 9];
    for (&pa, &pb) in ha.iter().zip(hb.iter()) {
        let row = [
            pb[0] * pa[0],
            pb[0] * pa[1],
            pb[0],
            pb[1] * pa[0],
            pb[1] * pa[1],
            pb[1],
            pa[0],
            pa[1],
            1.0,
        ];
        for i in 0..9 {
            for j in 0..9 {
                ata[i][j] += row[i] * row[j];
            }
        }
    }
    let (_, vecs) = jacobi_symmetric_eigen(ata);
    let e_vec = &vecs[0];
    let e_hat = [
        [e_vec[0], e_vec[1], e_vec[2]],
        [e_vec[3], e_vec[4], e_vec[5]],
        [e_vec[6], e_vec[7], e_vec[8]],
    ];
    // Unnormalize: E = T_b^T E_hat T_a
    let e_raw = mat3_mul(&mat3_mul(&mat3_transpose(&tb), &e_hat), &ta);
    // Project onto Essential manifold: E = U diag(1, 1, 0) V^T via eigendecomposition of E^T E.
    let et = mat3_transpose(&e_raw);
    let ete = mat3_mul(&et, &e_raw);
    let ete_vec: Vec<Vec<f64>> = (0..3).map(|i| ete[i].to_vec()).collect();
    let (_, v_cols) = jacobi_symmetric_eigen(ete_vec);
    // Ascending eigenvalues -> v_cols[2], v_cols[1] are the two non-zero singular directions.
    let mut v_mat = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        v_mat[r][0] = v_cols[2][r];
        v_mat[r][1] = v_cols[1][r];
        v_mat[r][2] = v_cols[0][r];
    }
    let ev0 = mat3_vec(&e_raw, [v_mat[0][0], v_mat[1][0], v_mat[2][0]]);
    let ev1 = mat3_vec(&e_raw, [v_mat[0][1], v_mat[1][1], v_mat[2][1]]);
    let u0 = v3_scale(ev0, 1.0 / v3_norm(ev0).max(1e-12));
    let u1_orth = v3_sub(ev1, v3_scale(u0, v3_dot(ev1, u0)));
    let u1 = v3_scale(u1_orth, 1.0 / v3_norm(u1_orth).max(1e-12));
    let u2 = v3_cross(u0, u1);
    let u_mat = [
        [u0[0], u1[0], u2[0]],
        [u0[1], u1[1], u2[1]],
        [u0[2], u1[2], u2[2]],
    ];
    let diag = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
    mat3_mul(&mat3_mul(&u_mat, &diag), &mat3_transpose(&v_mat))
}

fn mat3_det(m: &Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Decompose an Essential matrix into its four candidate poses and return the one that puts
/// the most of `inliers` in front of both cameras, with that count.
fn essential_pose_with_front_support(
    e: &Mat3,
    norm_a: &[[f64; 2]],
    norm_b: &[[f64; 2]],
    inliers: &[usize],
) -> (Mat3, [f64; 3], usize) {
    let et = mat3_transpose(e);
    let ete = mat3_mul(&et, e);
    let ete_v: Vec<Vec<f64>> = (0..3).map(|i| ete[i].to_vec()).collect();
    let (_, v_cols) = jacobi_symmetric_eigen(ete_v);
    let mut v_mat = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        v_mat[r][0] = v_cols[2][r];
        v_mat[r][1] = v_cols[1][r];
        v_mat[r][2] = v_cols[0][r];
    }
    if mat3_det(&v_mat) < 0.0 {
        for row in &mut v_mat {
            row[2] = -row[2];
        }
    }
    let ev0 = mat3_vec(e, [v_mat[0][0], v_mat[1][0], v_mat[2][0]]);
    let ev1 = mat3_vec(e, [v_mat[0][1], v_mat[1][1], v_mat[2][1]]);
    let u0 = v3_scale(ev0, 1.0 / v3_norm(ev0).max(1e-12));
    let u1_o = v3_sub(ev1, v3_scale(u0, v3_dot(ev1, u0)));
    let u1 = v3_scale(u1_o, 1.0 / v3_norm(u1_o).max(1e-12));
    let u2 = v3_cross(u0, u1);
    let mut u_mat = [
        [u0[0], u1[0], u2[0]],
        [u0[1], u1[1], u2[1]],
        [u0[2], u1[2], u2[2]],
    ];
    if mat3_det(&u_mat) < 0.0 {
        for row in &mut u_mat {
            row[2] = -row[2];
        }
    }
    let w_mat = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let wt_mat = mat3_transpose(&w_mat);
    let vt_mat = mat3_transpose(&v_mat);
    let r1 = mat3_mul(&mat3_mul(&u_mat, &w_mat), &vt_mat);
    let r2 = mat3_mul(&mat3_mul(&u_mat, &wt_mat), &vt_mat);
    let t_pos = [u_mat[0][2], u_mat[1][2], u_mat[2][2]];
    let t_neg = [-t_pos[0], -t_pos[1], -t_pos[2]];
    let p1 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    let mut best_pose = (MAT3_ID, t_pos);
    let mut best_cnt = 0usize;
    for &(rc, tc) in [(r1, t_pos), (r1, t_neg), (r2, t_pos), (r2, t_neg)].iter() {
        let p2 = [
            [rc[0][0], rc[0][1], rc[0][2], tc[0]],
            [rc[1][0], rc[1][1], rc[1][2], tc[1]],
            [rc[2][0], rc[2][1], rc[2][2], tc[2]],
        ];
        let mut ok = 0usize;
        for &i in inliers {
            if let Some(pt) = triangulate_dlt(&p1, &p2, norm_a[i], norm_b[i]) {
                let pc = v3_add(mat3_vec(&rc, pt), tc);
                if pt[2] > 1e-4 && pc[2] > 1e-4 {
                    ok += 1;
                }
            }
        }
        if ok > best_cnt {
            best_cnt = ok;
            best_pose = (rc, tc);
        }
    }
    (best_pose.0, best_pose.1, best_cnt)
}

/// Refit-adoption decision for [`estimate_essential_ransac_and_pose`]'s local optimization.
///
/// `robust_*` describe the MSAC consensus (`robust_front` of `robust_inliers` triangulate in
/// front of both cameras); `refit_*` describe the least-squares refit on that consensus. The
/// refit is adopted only when it repairs the in-front fraction (strictly better) and keeps
/// enough of the consensus:
///
/// - against a healthy robust model (at most a tenth of its consensus behind the cameras) the
///   refit must keep at least half the consensus. A refit that explains only a handful of the
///   correspondences is a collapsed consensus, not a repair, even when every survivor is in
///   front; a fraction-only comparison would prefer 8/8 over 999/1000.
/// - against a degenerate robust model (the near-planar signature: a large behind fraction
///   that a correct Essential cannot produce) the refit is what pins the motion down, so it
///   may keep less — but never below a quarter of the consensus, which still rejects the
///   collapsed-subset hazard.
fn adopt_essential_refit(
    robust_front: usize,
    robust_inliers: usize,
    refit_front: usize,
    refit_inliers: usize,
) -> bool {
    let refit_repairs = refit_front * robust_inliers > robust_front * refit_inliers;
    // A correct Essential triangulates essentially every inlier in front of both cameras:
    // cheirality is part of the model, so behind-points are mismatches or the planar-family
    // ambiguity. More than a tenth of the consensus behind therefore marks the robust model
    // as the degenerate one the refit exists to repair on near-planar scenes — not as a model
    // worth protecting.
    let robust_degenerate = robust_front * 10 < robust_inliers * 9;
    // Against a healthy robust model the refit must keep at least half the consensus, so a
    // collapsed 8/8 can never outrank a healthy 999/1000 on "8 * 1000 > 999 * 8".
    let refit_keeps_support = refit_inliers * 2 >= robust_inliers;
    // Even against a degenerate robust model the refit must retain a quarter of the
    // consensus; below that it has discarded the evidence rather than repaired it.
    let refit_keeps_quarter = refit_inliers * 4 >= robust_inliers;
    refit_repairs && (refit_keeps_support || (robust_degenerate && refit_keeps_quarter))
}

/// Estimate calibrated relative camera pose `(R, t_unit)` and RANSAC inlier indices from
/// `>= 8` 2D pixel correspondences using Hartley's normalized 8-point algorithm, Sampson
/// epipolar distance, Essential manifold projection, and 4-way Cheirality disambiguation.
///
/// Returns `Err` when the selected model has fewer than 8 correspondences in its Sampson
/// consensus or fewer than 8 that triangulate in front of both cameras. A model with no
/// supported triangulation is not a relative pose: the decomposition falls back to
/// `(I, u3)`, and chaining that into the ring would silently corrupt every downstream camera.
pub fn estimate_essential_ransac_and_pose(
    pts_a: &[[f64; 2]],
    pts_b: &[[f64; 2]],
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
) -> Result<(Mat3, [f64; 3], Vec<usize>)> {
    let n = pts_a.len().min(pts_b.len());
    if n < 8 {
        return Err(Error::msg(format!(
            "need at least 8 matched features for 8-point Essential estimation, got {n}"
        )));
    }
    let norm_a: Vec<[f64; 2]> = pts_a[..n]
        .iter()
        .map(|p| [(p[0] - cx) / fx, (p[1] - cy) / fy])
        .collect();
    let norm_b: Vec<[f64; 2]> = pts_b[..n]
        .iter()
        .map(|p| [(p[0] - cx) / fx, (p[1] - cy) / fy])
        .collect();

    let sampson_err = |e: &Mat3, pa: [f64; 2], pb: [f64; 2]| -> f64 {
        let xa = [pa[0], pa[1], 1.0];
        let xb = [pb[0], pb[1], 1.0];
        let exa = mat3_vec(e, xa);
        let etxb = mat3_vec(&mat3_transpose(e), xb);
        let num = v3_dot(xb, exa);
        let denom = exa[0] * exa[0] + exa[1] * exa[1] + etxb[0] * etxb[0] + etxb[1] * etxb[1];
        if denom < 1e-18 {
            1e6
        } else {
            (num * num) / denom
        }
    };

    // Deterministic PCG-style RANSAC over 8-point subsets, scored with MSAC (truncated
    // Sampson cost) instead of a raw inlier count. On a background-dominated pair where the
    // frame-0 card is masked, a degenerate forward-baseline E can collect more borderline
    // inliers than the true lateral-baseline model while explaining none of them tightly:
    // matches near the epipolar centreline pass either model at the 2.5 px threshold. MSAC
    // prefers the consensus whose residuals are near zero, which is the true motion.
    let thr = (2.5 / fx.max(1.0)).powi(2);
    let msac_cost = |e: &Mat3| -> f64 {
        (0..n)
            .map(|i| sampson_err(e, norm_a[i], norm_b[i]).min(thr))
            .sum()
    };
    let inliers_under = |e: &Mat3| -> Vec<usize> {
        (0..n)
            .filter(|&i| sampson_err(e, norm_a[i], norm_b[i]) <= thr)
            .collect()
    };
    let mut best_e = essential_from_8_normalized(&norm_a, &norm_b);
    let mut best_cost = msac_cost(&best_e);
    let mut best_inliers = inliers_under(&best_e);
    let mut rng = 0x5EED_CAFE_1234_5678u64;
    let iters = if n <= 12 { 32 } else { 96 };

    for it in 0..iters {
        let mut sub_a = Vec::with_capacity(8);
        let mut sub_b = Vec::with_capacity(8);
        if it == 0 {
            sub_a.extend_from_slice(&norm_a);
            sub_b.extend_from_slice(&norm_b);
        } else {
            let mut chosen = [usize::MAX; 8];
            let mut c = 0usize;
            while c < 8 {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let idx = ((rng >> 33) as usize) % n;
                if !chosen[..c].contains(&idx) {
                    chosen[c] = idx;
                    sub_a.push(norm_a[idx]);
                    sub_b.push(norm_b[idx]);
                    c += 1;
                }
            }
        }
        let e = essential_from_8_normalized(&sub_a, &sub_b);
        let cost = msac_cost(&e);
        if cost < best_cost {
            best_cost = cost;
            best_e = e;
            best_inliers = inliers_under(&e);
        }
    }

    // Local optimization: refit on the consensus set, then re-score. The least-squares fit over
    // the full consensus is the only thing that pins the Essential down on a near-planar scene:
    // any E = [t]x H in the planar family fits every correspondence, so a minimal-sample model
    // can sit anywhere in that family, while the least-squares fit uses the consensus depth
    // spread to select the true motion. Adopt it only when the robust model itself fails the
    // positive-depth test (a majority of its inliers triangulate behind the cameras — the
    // planar-family signature), the refit repairs that with a strictly better in-front fraction,
    // and the refit keeps at least half the robust consensus (see [`adopt_essential_refit`]).
    // Otherwise the robust model stands, so well-conditioned scenes keep their MSAC consensus
    // untouched and a collapsed refit can never win on a fraction alone. The inlier indices
    // always describe the returned model, never a pre-refit set.
    if best_inliers.len() >= 8 {
        let ia: Vec<[f64; 2]> = best_inliers.iter().map(|&i| norm_a[i]).collect();
        let ib: Vec<[f64; 2]> = best_inliers.iter().map(|&i| norm_b[i]).collect();
        let e_refit = essential_from_8_normalized(&ia, &ib);
        let refit_inliers = inliers_under(&e_refit);
        if refit_inliers.len() >= 8 {
            let (_, _, msac_support) =
                essential_pose_with_front_support(&best_e, &norm_a, &norm_b, &best_inliers);
            let (_, _, refit_support) =
                essential_pose_with_front_support(&e_refit, &norm_a, &norm_b, &refit_inliers);
            if adopt_essential_refit(
                msac_support,
                best_inliers.len(),
                refit_support,
                refit_inliers.len(),
            ) {
                best_e = e_refit;
                best_inliers = refit_inliers;
            }
        }
    }

    // SVD decomposition of E -> 4 candidate poses (U W V^T, ±u3) and (U W^T V^T, ±u3), keeping
    // the candidate with the most consensus inliers in front of both cameras.
    let (best_r, best_t, front_support) =
        essential_pose_with_front_support(&best_e, &norm_a, &norm_b, &best_inliers);
    // A pose is only usable when the consensus is large enough to define it and the chosen
    // decomposition actually triangulates that consensus in front of both cameras. Without
    // this, an aliased or degenerate pair returns `Ok` with an empty consensus and the default
    // `(I, u3)` pose, which the ring then chains as if it were measured.
    if !scan_essential_support_sabotage() && (best_inliers.len() < 8 || front_support < 8) {
        return Err(Error::msg(format!(
            "relative Essential explains {front_support} of {n} correspondences in front of \
             both cameras (Sampson consensus {}); need at least 8 supported correspondences",
            best_inliers.len()
        )));
    }
    Ok((best_r, best_t, best_inliers))
}

/// Surfel photometric refinement (2DGS/PGSR-inspired): minimizes multi-view planar-disk
/// photometric variance across observing cameras plus normal-depth consistency by coordinate
/// descent on each surfel's center depth along its normal and its tangent-plane normal
/// orientation (2-DOF tilt). This is not the published 2DGS/PGSR differentiable rasterizer;
/// the losses are evaluated at a 5-point stencil and each parameter is probed by finite
/// differences. Returns `(initial_loss, final_loss)`.
pub fn refine_surfels_photometric(
    surfels: &mut [PlanarSurfel2D],
    cams: &[RollingShutterCamera],
    frames_luma: &[&[f64]],
    width: usize,
    height: usize,
    iters: usize,
) -> (f64, f64) {
    if surfels.is_empty() || cams.len() < 2 || frames_luma.len() < cams.len() {
        return (0.0, 0.0);
    }

    let eval_surfel_loss = |s: &PlanarSurfel2D| -> f64 {
        // 5-point planar disk stencil on the surfel's tangent plane (PGSR-inspired multi-view patch consistency)
        let du = v3_scale(s.tangent_u, 0.5 * s.scale_u);
        let dv = v3_scale(s.tangent_v, 0.5 * s.scale_v);
        let stencil = [
            s.center,
            v3_add(s.center, du),
            v3_sub(s.center, du),
            v3_add(s.center, dv),
            v3_sub(s.center, dv),
        ];

        let mut patches: Vec<[f64; 5]> = Vec::with_capacity(cams.len());
        let mut ray_hits = Vec::with_capacity(cams.len());
        for (ci, cam) in cams.iter().enumerate() {
            let mut vals = [0.0_f64; 5];
            let mut ok = true;
            let mut z_center = 0.0_f64;
            for (si, &pt) in stencil.iter().enumerate() {
                let p_cam = v3_add(mat3_vec(&cam.rot, pt), cam.trans);
                if p_cam[2] <= 1e-4 {
                    ok = false;
                    break;
                }
                if si == 0 {
                    z_center = p_cam[2];
                }
                let u = cam.fx * cam.vcm_focal_scale * (p_cam[0] / p_cam[2])
                    + cam.cx
                    + cam.ois_shift_px[0];
                let v = cam.fy * cam.vcm_focal_scale * (p_cam[1] / p_cam[2])
                    + cam.cy
                    + cam.ois_shift_px[1];
                if u >= 2.0 && v >= 2.0 && u < (width as f64 - 2.0) && v < (height as f64 - 2.0) {
                    vals[si] = bilinear_luma(frames_luma[ci], width, height, u, v);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                patches.push(vals);
                ray_hits.push((z_center, s.opacity, s.normal));
            }
        }
        if patches.len() < 2 {
            return 0.0;
        }
        let inv_k = 1.0 / (patches.len() as f64);
        let mut photo_var = 0.0_f64;
        for si in 0..5 {
            let mean = patches.iter().map(|p| p[si]).sum::<f64>() * inv_k;
            photo_var += patches.iter().map(|p| (p[si] - mean).powi(2)).sum::<f64>() * inv_k;
        }
        photo_var *= 0.2;
        let (_, l_dist, l_norm) = evaluate_surfel_ray_losses(&ray_hits, s.normal);
        photo_var + 0.05 * l_dist + 0.02 * l_norm
    };

    let total_loss = |ss: &[PlanarSurfel2D]| -> f64 {
        ss.iter().map(eval_surfel_loss).sum::<f64>() / (ss.len().max(1) as f64)
    };
    let initial_loss = total_loss(surfels);

    let mut step = 0.0025_f64;
    let mut ang_step = 0.08_f64;
    for _ in 0..iters {
        for s in surfels.iter_mut() {
            // 1. Center depth refinement along surfel normal.
            let mut base = eval_surfel_loss(s);
            let orig_center = s.center;
            s.center = v3_add(orig_center, v3_scale(s.normal, step));
            let l_plus = eval_surfel_loss(s);
            s.center = v3_sub(orig_center, v3_scale(s.normal, step));
            let l_minus = eval_surfel_loss(s);
            if l_plus < base && l_plus <= l_minus {
                s.center = v3_add(orig_center, v3_scale(s.normal, step));
                base = l_plus;
            } else if l_minus < base {
                s.center = v3_sub(orig_center, v3_scale(s.normal, step));
                base = l_minus;
            } else {
                s.center = orig_center;
            }

            // 2. Joint 2-DOF tangent-plane normal orientation refinement (PGSR-inspired planar disk tilt).
            let axes = [s.tangent_u, s.tangent_v];
            for axis in axes {
                let n0 = s.normal;
                let try_tilt = |dir: f64| -> PlanarSurfel2D {
                    let cand_n = v3_add(n0, v3_scale(axis, dir * ang_step));
                    PlanarSurfel2D::from_normal(
                        s.center, cand_n, s.scale_u, s.scale_v, s.opacity, s.albedo,
                    )
                };
                let sp = try_tilt(1.0);
                let lp = eval_surfel_loss(&sp);
                let sm = try_tilt(-1.0);
                let lm = eval_surfel_loss(&sm);
                if lp < base && lp <= lm {
                    *s = sp;
                    base = lp;
                } else if lm < base {
                    *s = sm;
                    base = lm;
                }
            }

            // 3. Update diffuse albedo estimate from multi-view mean luminance.
            let mut sum_l = 0.0_f64;
            let mut cnt = 0usize;
            for (ci, cam) in cams.iter().enumerate() {
                let p_cam = v3_add(mat3_vec(&cam.rot, s.center), cam.trans);
                if p_cam[2] <= 1e-4 {
                    continue;
                }
                let u = cam.fx * (p_cam[0] / p_cam[2]) + cam.cx;
                let v = cam.fy * (p_cam[1] / p_cam[2]) + cam.cy;
                if u >= 1.0 && v >= 1.0 && u < (width as f64 - 1.0) && v < (height as f64 - 1.0) {
                    sum_l += bilinear_luma(frames_luma[ci], width, height, u, v);
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let g = (sum_l / (cnt as f64)).clamp(0.0, 1.0);
                s.albedo = [g, g, g];
            }
        }
        step *= 0.72;
        ang_step *= 0.72;
    }

    let final_loss = total_loss(surfels);
    (initial_loss, final_loss)
}

/// Real multi-view image reconstruction configuration.
#[derive(Debug, Clone)]
pub struct MultiViewScanConfig {
    pub anchor_kind: MetricAnchorKind,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub tsdf_res: usize,
    pub winding_res: usize,
    pub max_edge_m: f64,
    /// Conforming-subdivision face ceiling for the Stage 4b acoustic remesh. Use
    /// [`DEFAULT_MAX_REMESH_FACES`] for the historical default.
    pub max_remesh_faces: usize,
    pub speed_of_sound_m_s: f64,
    pub use_cuda: bool,
    pub cuda_tensor_precision: CudaTensorPrecision,
    /// Pixel stride for consuming the optional dense burst depth hint. `0` (recommended)
    /// selects the finest stride that keeps the injected cloud at or below
    /// [`MAX_DEPTH_HINT_POINTS`]; `1` forces every valid pixel. The historical fixed 16x16
    /// thinning discarded 255 of every 256 depth pixels, starving the TSDF once its
    /// resolution exceeded the old 48^3 clamp.
    pub depth_hint_stride: usize,
}

/// Upper bound on dense depth-hint points injected into the surfel cloud, so a full-resolution
/// 50 MP depth map cannot exhaust memory. At the cap, a 50 MP hint is consumed at stride 6.
pub const MAX_DEPTH_HINT_POINTS: usize = 1_500_000;

/// Resolve the depth-hint stride: explicit `>= 1`, or `0` for the finest stride whose point
/// count stays within [`MAX_DEPTH_HINT_POINTS`].
fn resolve_depth_hint_stride(requested: usize, width: usize, height: usize) -> usize {
    if requested >= 1 {
        return requested;
    }
    let n = width.saturating_mul(height).max(1);
    if n <= MAX_DEPTH_HINT_POINTS {
        return 1;
    }
    let mut stride = 1usize;
    while n / (stride * stride) > MAX_DEPTH_HINT_POINTS {
        stride += 1;
    }
    stride
}

/// Call-site decision for the dense depth-hint consistency retain: the gate compares sparse
/// depths against the `hint_scale`-scaled hint, so it is meaningful only when the hint itself
/// produced a usable metric cloud. With an unusable hint (`hint_scale == 0.0`) the tolerance
/// collapses to 5 mm and `|pc[2]| <= 0.005` would reject every valid sparse point.
fn hint_filter_enabled(hint_scale: f64) -> bool {
    // Sabotage: `ABRAS_SABOTAGE_SCAN_HINT_RETAIN=1` restores the pre-fix unconditional retain.
    scan_hint_retain_sabotage() || hint_scale > 0.0
}

/// Consistency tolerance for the dense-hint retain, metres.
///
/// [`hint_depth_consistent`] compares `pc[2]` against `hint_scale * depth_map[...]`, i.e. both
/// sides in the anchor-scaled frame, so the 3% band is taken on the **scaled** median depth
/// (`hint_scale * hint_med`). The pre-fix code formed it from the raw hint median, which
/// divides the effective band by `hint_scale` (the scale is allowed to reach 0.5..2.0): at
/// 0.5 the band doubled and admitted a double shell, at 2.0 it halved and rejected valid
/// sparse points. The 5 mm floor keeps a very near hint usable.
fn hint_consistency_tolerance_m(hint_scale: f64, hint_med: f64) -> f64 {
    let scaled_med = if scan_hint_tol_raw_sabotage() {
        hint_med
    } else {
        hint_scale * hint_med
    };
    (0.03 * scaled_med).max(0.005)
}

/// Whether one sparse point, projected into camera 0, is consistent with the dense hint.
///
/// Returns `true` (keep) whenever the point cannot be checked: behind the camera, outside the
/// image, or over a hint pixel with no valid depth (silhouettes, glare, out-of-range). Only a
/// valid hint pixel whose anchor-scaled depth disagrees with the point by more than `tol`
/// rejects it.
fn hint_depth_consistent(
    pc: [f64; 3],
    intrinsics: (f64, f64, f64, f64),
    depth_map: &[f64],
    width: usize,
    height: usize,
    hint_scale: f64,
    tol: f64,
) -> bool {
    let (fx, fy, cx, cy) = intrinsics;
    if !(pc[2].is_finite() && pc[2] > 1e-6) {
        return true;
    }
    let u = fx * pc[0] / pc[2] + cx;
    let v = fy * pc[1] / pc[2] + cy;
    let ui = u.round();
    let vi = v.round();
    if !(ui >= 0.0 && vi >= 0.0 && ui < width as f64 && vi < height as f64) {
        return true;
    }
    let zh = depth_map[vi as usize * width + ui as usize];
    if !(zh.is_finite() && zh > 0.0) {
        return true;
    }
    (pc[2] - hint_scale * zh).abs() <= tol
}

/// Apply the dense-hint consistency gate to the sparse cloud.
///
/// A no-op when the hint is unusable (the caller has already cleared the hint arrays): the
/// reconstruction then falls back to the sparse SfM cloud instead of rejecting it.
fn retain_cloud_consistent_with_hint(
    cloud: &mut Vec<[f64; 3]>,
    cam: &RollingShutterCamera,
    depth_map: &[f64],
    width: usize,
    height: usize,
    hint_scale: f64,
    tol: f64,
) {
    if !hint_filter_enabled(hint_scale) {
        return;
    }
    let intrinsics = (cam.fx, cam.fy, cam.cx, cam.cy);
    cloud.retain(|p| {
        let pc = v3_add(mat3_vec(&cam.rot, *p), cam.trans);
        hint_depth_consistent(pc, intrinsics, depth_map, width, height, hint_scale, tol)
    });
}

/// Register one verified `(va, ia) <-> (vb, ib)` keypoint correspondence in the track table.
///
/// Tracks are grown from **any** matched pair, not only frame-0 keypoints. A keypoint belongs
/// to at most one track: if its partner is already tracked, the new observation is appended to
/// that track; only when neither endpoint is tracked does this start a new track of length 2.
/// Two already-tracked endpoints are left in their existing (disjoint) tracks rather than
/// merged, so no observation is ever duplicated across tracks.
#[allow(clippy::too_many_arguments)]
fn register_track_pair(
    track_obs: &mut Vec<Vec<(usize, [f64; 2])>>,
    obs_track: &mut HashMap<(usize, usize), usize>,
    va: usize,
    ia: usize,
    pa: [f64; 2],
    vb: usize,
    ib: usize,
    pb: [f64; 2],
) {
    match (
        obs_track.get(&(va, ia)).copied(),
        obs_track.get(&(vb, ib)).copied(),
    ) {
        (Some(_), Some(_)) => {}
        (Some(t), None) => {
            track_obs[t].push((vb, pb));
            obs_track.insert((vb, ib), t);
        }
        (None, Some(t)) => {
            track_obs[t].push((va, pa));
            obs_track.insert((va, ia), t);
        }
        (None, None) => {
            let t = track_obs.len();
            track_obs.push(vec![(va, pa), (vb, pb)]);
            obs_track.insert((va, ia), t);
            obs_track.insert((vb, ib), t);
        }
    }
}

/// `3x4` projection matrix `[R | t]` for an already calibrated camera, applied to normalized
/// image coordinates (the intrinsic matrix is divided out).
fn camera_projection_matrix(cam: &RollingShutterCamera) -> [[f64; 4]; 3] {
    [
        [cam.rot[0][0], cam.rot[0][1], cam.rot[0][2], cam.trans[0]],
        [cam.rot[1][0], cam.rot[1][1], cam.rot[1][2], cam.trans[1]],
        [cam.rot[2][0], cam.rot[2][1], cam.rot[2][2], cam.trans[2]],
    ]
}

/// Estimate the relative pose for one ring-SfM candidate pair.
///
/// The candidate's raw match count says nothing about whether its matches agree on a single
/// Essential matrix: an anti-correlated ZNCC pair can supply eight matches whose best model
/// explains one of them. [`estimate_essential_ransac_and_pose`] rejects such a model, and the
/// caller then tries the next candidate pair instead of chaining an unsupported pose.
fn estimate_ring_pair_pose(
    base_view: usize,
    view: usize,
    base_kps: &[[f64; 2]],
    view_kps: &[[f64; 2]],
    matches: &[(usize, usize, f64)],
    cfg: &MultiViewScanConfig,
) -> Result<(Mat3, [f64; 3], Vec<usize>)> {
    let pa: Vec<[f64; 2]> = matches.iter().map(|&(ia, _, _)| base_kps[ia]).collect();
    let pb: Vec<[f64; 2]> = matches.iter().map(|&(_, ib, _)| view_kps[ib]).collect();
    estimate_essential_ransac_and_pose(&pa, &pb, cfg.fx, cfg.fy, cfg.cx, cfg.cy).map_err(|e| {
        Error::msg(format!(
            "view {view} relative pose (base view {base_view}): {e}"
        ))
    })
}

/// End-to-end **REAL** multi-view image photogrammetry pipeline (ZERO synthetic head fallback!):
///
/// 1. Detects the physical metric anchor (`GOST ID-1` debit card or a square fiducial outer
///    quad whose `tag36h11` payload is decoded when readable) directly on frame 0 luminance
///    pixels and scrubs card interior pixels in-place.
/// 2. Extracts Harris-Stephens keypoints + bidirectional ZNCC matches across all views.
/// 3. Estimates calibrated poses via normalized 8-point RANSAC Essential matrix plus
///    Cheirality, GLOMAP `SO(3)` rotation averaging, and DLT 3D triangulation (or fuses
///    optional dense `burst3d` micro-depth points from a RAW10 OIS/IMU burst).
/// 4. Scales the 3D cloud to metric meters from the detected anchor and refines cameras +
///    3D structure via **Ozaki-II FP4→FP64 Rolling-Shutter Schur Bundle Adjustment**.
/// 5. Builds oriented surfels (2DGS/PGSR-inspired) with outward PCA normals, refines them via
///    `refine_surfels_photometric`, fuses TSDF → Generalized Winding Repair → Isotropic
///    Acoustic Remesh → `FmmBemSolver`!
pub fn reconstruct_from_multiview_images(
    frames_rgb: &[Vec<[f64; 3]>],
    frames_luma_in: &[Vec<f64>],
    width: usize,
    height: usize,
    cfg: &MultiViewScanConfig,
    warp_prior: Option<&WarpRectilinearOpcode>,
    dense_depth_hint: Option<&[f64]>,
) -> Result<ScanPipelineOutput> {
    reconstruct_from_multiview_images_with_anchor(
        frames_rgb,
        frames_luma_in,
        width,
        height,
        cfg,
        warp_prior,
        dense_depth_hint,
        None,
    )
}

/// [`reconstruct_from_multiview_images`] with a caller-supplied metric anchor (e.g. the
/// `--card-corners` click-snapped quad). When `anchor_override` is `None` the anchor is
/// detected automatically on frame 0 exactly as before.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_from_multiview_images_with_anchor(
    frames_rgb: &[Vec<[f64; 3]>],
    frames_luma_in: &[Vec<f64>],
    width: usize,
    height: usize,
    cfg: &MultiViewScanConfig,
    warp_prior: Option<&WarpRectilinearOpcode>,
    dense_depth_hint: Option<&[f64]>,
    anchor_override: Option<DetectedMetricAnchor>,
) -> Result<ScanPipelineOutput> {
    if frames_luma_in.len() < 2 || frames_rgb.len() != frames_luma_in.len() {
        return Err(Error::msg(
            "3D reconstruction requires at least 2 multi-view images",
        ));
    }

    // 1. Real image-space metric anchor detection on frame 0 + privacy scrub!
    let anchor = match anchor_override {
        Some(a) => a,
        None => match cfg.anchor_kind {
            MetricAnchorKind::PaymentCardId1 {
                region,
                vertical_layout,
            } => detect_payment_card_in_image_with_warp(
                &frames_luma_in[0],
                Some(&frames_rgb[0]),
                width,
                height,
                vertical_layout,
                region,
                Some(CardIntrinsics {
                    fx: cfg.fx,
                    fy: cfg.fy,
                    cx: cfg.cx,
                    cy: cfg.cy,
                }),
                warp_prior,
            )?,
            MetricAnchorKind::SquareFiducial { side_mm } => {
                detect_square_fiducial_in_image(&frames_luma_in[0], width, height, side_mm)?
            }
        },
    };

    // Only frame 0 can be mutated (the privacy scrub). Copy just that frame and borrow every
    // other view from the caller: the old `to_vec()` deep-copied every RGB and luma plane,
    // which at 50 MP is 1.6 GB per view of pure duplication (frame 0 of the burst path is the
    // OISSR composite, so a single frame is all the scrub can ever touch).
    let mut scrubbed_rgb0: Option<Vec<[f64; 3]>> = None;
    let mut scrubbed_luma0: Option<Vec<f64>> = None;
    // `ABRAS_SABOTAGE_PRIVACY_MASK=1` disables this branch so the end-to-end privacy test can
    // show it is the only difference between the scrubbed and the raw frame-0 runs.
    let skip_privacy_mask = privacy_mask_skipped();
    if anchor.privacy_masked && !skip_privacy_mask {
        let mut rgb0 = frames_rgb[0].clone();
        let mut luma0 = frames_luma_in[0].clone();
        let _ = scrub_card_privacy_in_place(&mut rgb0, &mut luma0, width, height, &anchor);
        scrubbed_rgb0 = Some(rgb0);
        scrubbed_luma0 = Some(luma0);
    }
    let rgb_views: Vec<&[[f64; 3]]> = (0..frames_luma_in.len())
        .map(|i| match scrubbed_rgb0.as_deref() {
            Some(v) if i == 0 => v,
            _ => frames_rgb[i].as_slice(),
        })
        .collect();
    let luma_views: Vec<&[f64]> = (0..frames_luma_in.len())
        .map(|i| match scrubbed_luma0.as_deref() {
            Some(v) if i == 0 => v,
            _ => frames_luma_in[i].as_slice(),
        })
        .collect();

    // P1-5: CLAHE-normalised feature luma + Lab background mask (roadmap 2026-11-28, P1-5).
    // Anchor detection above stays on the raw luma, because the card contract constants are
    // calibrated there. Frame 0's mask excludes the card polygon (+20 px); later frames get the
    // wall cut alone. The (possibly scrubbed) luma views themselves stay raw for the
    // downstream surfel photometric refinement. This is the one sabotage switch for the whole
    // preprocessing stage.
    let skip_scan_preproc = scan_preprocess_skipped();
    let sabotage_scale_ratio = scan_scale_ratio_sabotage();
    let (luma_features, bg_masks) = scan_preprocess_frames(
        &rgb_views,
        &luma_views,
        width,
        height,
        Some(&anchor.sharp_corners_px),
        skip_scan_preproc,
    );

    // 2. Harris-Stephens keypoints + bidirectional ZNCC matching against reference frame 0.
    let n_views = luma_features.len();
    let harris_cap = harris_keypoint_cap(width, height);
    let kp0 = extract_harris_keypoints_masked(
        &luma_features[0],
        Some(&bg_masks[0]),
        width,
        height,
        harris_cap,
    );
    #[cfg(test)]
    eprintln!("DBG view 0: kp={}", kp0.len());
    if kp0.len() < 8 {
        return Err(Error::msg(format!(
            "insufficient textured Harris keypoints in view 0 ({} < 8) for multi-view SfM",
            kp0.len()
        )));
    }

    let mut cams = Vec::with_capacity(n_views);
    cams.push(RollingShutterCamera {
        rot: MAT3_ID,
        trans: [0.0, 0.0, 0.0],
        omega_rad_s: [0.0; 3],
        vel_m_s: [0.0; 3],
        fx: cfg.fx,
        fy: cfg.fy,
        cx: cfg.cx,
        cy: cfg.cy,
        width: width as f64,
        height: height as f64,
        vcm_focal_scale: 1.0,
        rolling_shutter_skew_s: 0.0,
        ois_shift_px: [0.0, 0.0],
    });

    // Track observations from any verified matched pair, not only frame-0 keypoints. The
    // per-keypoint index map lets a track grow whichever view sees the point next.
    let mut track_obs: Vec<Vec<(usize, [f64; 2])>> =
        kp0.iter().map(|&p| vec![(0usize, p)]).collect();
    let mut obs_track: HashMap<(usize, usize), usize> =
        (0..kp0.len()).map(|i| ((0usize, i), i)).collect();
    let mut rel_edges = Vec::new();
    let mut init_rots = vec![MAT3_ID];
    let mut all_kps: Vec<Vec<[f64; 2]>> = Vec::with_capacity(n_views);
    all_kps.push(kp0.clone());

    /// A ring-SfM candidate pair whose Essential estimate passed the support guard.
    struct RingPoseCandidate {
        base_view: usize,
        matches: Vec<(usize, usize, f64)>,
        rot: Mat3,
        trans: [f64; 3],
        inliers: Vec<usize>,
    }

    for vi in 1..n_views {
        let kpv = extract_harris_keypoints_masked(
            &luma_features[vi],
            Some(&bg_masks[vi]),
            width,
            height,
            harris_cap,
        );
        let direct = match_keypoints_zncc(
            &luma_features[0],
            &luma_features[vi],
            width,
            height,
            &kp0,
            &kpv,
            4,
            0.55,
        );
        // A ring scan can lose overlap between frame 0 and later frames. Candidate pairs are
        // tried in preference order: the wider (0, vi) ZNCC baseline, the adjacent (vi-1, vi)
        // pair, then the orientation/scale-invariant matchers that follow head rotation. A
        // pair is only accepted when its Essential has cheirality support: a pair that matches
        // >= 8 features but whose best model explains almost none of them is not a pose, and
        // the ring falls through to the next candidate instead of chaining it:
        //   R_v = R_{v-1->v} R_{v-1},  t_v = R_{v-1->v} t_{v-1} + t_{v-1->v}.
        let prev = vi - 1;
        let mut chosen: Option<RingPoseCandidate> = None;
        let mut rejected: Vec<String> = Vec::new();
        if direct.len() >= 8 {
            match estimate_ring_pair_pose(0, vi, &kp0, &kpv, &direct, cfg) {
                Ok((rot, trans, inliers)) => {
                    chosen = Some(RingPoseCandidate {
                        base_view: 0,
                        matches: direct,
                        rot,
                        trans,
                        inliers,
                    })
                }
                Err(e) => {
                    if scan_ring_fallback_sabotage() {
                        return Err(e);
                    }
                    rejected.push(e.to_string());
                }
            }
        } else {
            rejected.push(format!(
                "direct ZNCC matched {} features with view 0",
                direct.len()
            ));
        }
        if chosen.is_none() {
            let adjacent = match_keypoints_zncc(
                &luma_features[prev],
                &luma_features[vi],
                width,
                height,
                &all_kps[prev],
                &kpv,
                4,
                0.55,
            );
            if adjacent.len() >= 8 {
                match estimate_ring_pair_pose(prev, vi, &all_kps[prev], &kpv, &adjacent, cfg) {
                    Ok((rot, trans, inliers)) => {
                        chosen = Some(RingPoseCandidate {
                            base_view: prev,
                            matches: adjacent,
                            rot,
                            trans,
                            inliers,
                        })
                    }
                    Err(e) => {
                        if scan_ring_fallback_sabotage() {
                            return Err(e);
                        }
                        rejected.push(e.to_string());
                    }
                }
            } else {
                rejected.push(format!(
                    "adjacent ZNCC matched {} features with view {prev}",
                    adjacent.len()
                ));
            }
        }
        if chosen.is_none() {
            // Rotation/scale fallback: a ring scan turns the head between frames, and the
            // axis-aligned ZNCC patch cannot follow that rotation. Match the oriented
            // descriptors instead, preferring the wider (0, vi) baseline over the adjacent
            // pair when both are usable.
            let oriented_direct = match_keypoints_oriented_scaled(
                &luma_features[0],
                &luma_features[vi],
                width,
                height,
                &kp0,
                &kpv,
                ORIENTED_MATCH_SCALE_PX,
                ORIENTED_MATCH_RATIO,
                sabotage_scale_ratio,
            );
            if oriented_direct.len() >= 8 {
                match estimate_ring_pair_pose(0, vi, &kp0, &kpv, &oriented_direct, cfg) {
                    Ok((rot, trans, inliers)) => {
                        chosen = Some(RingPoseCandidate {
                            base_view: 0,
                            matches: oriented_direct,
                            rot,
                            trans,
                            inliers,
                        })
                    }
                    Err(e) => {
                        if scan_ring_fallback_sabotage() {
                            return Err(e);
                        }
                        rejected.push(e.to_string());
                    }
                }
            } else {
                rejected.push(format!(
                    "oriented direct matched {} features with view 0",
                    oriented_direct.len()
                ));
            }
            if chosen.is_none() {
                let oriented_adjacent = match_keypoints_oriented_scaled(
                    &luma_features[prev],
                    &luma_features[vi],
                    width,
                    height,
                    &all_kps[prev],
                    &kpv,
                    ORIENTED_MATCH_SCALE_PX,
                    ORIENTED_MATCH_RATIO,
                    sabotage_scale_ratio,
                );
                if oriented_adjacent.len() >= 8 {
                    match estimate_ring_pair_pose(
                        prev,
                        vi,
                        &all_kps[prev],
                        &kpv,
                        &oriented_adjacent,
                        cfg,
                    ) {
                        Ok((rot, trans, inliers)) => {
                            chosen = Some(RingPoseCandidate {
                                base_view: prev,
                                matches: oriented_adjacent,
                                rot,
                                trans,
                                inliers,
                            })
                        }
                        Err(e) => {
                            if scan_ring_fallback_sabotage() {
                                return Err(e);
                            }
                            rejected.push(e.to_string());
                        }
                    }
                } else {
                    rejected.push(format!(
                        "oriented adjacent matched {} features with view {prev}",
                        oriented_adjacent.len()
                    ));
                }
            }
        }
        let RingPoseCandidate {
            base_view,
            matches,
            rot: r_rel,
            trans: t_rel,
            inliers,
        } = match chosen {
            Some(candidate) => candidate,
            None => {
                return Err(Error::msg(format!(
                    "view {vi}: no candidate pair yields a supported relative pose; {}",
                    rejected.join("; ")
                )));
            }
        };
        rel_edges.push(RelativeRotationEdge {
            cam_i: base_view,
            cam_j: vi,
            r_ij: r_rel,
            weight: (inliers.len() as f64).max(1.0),
        });
        let (cam_rot, cam_trans) = if base_view == 0 {
            (r_rel, t_rel)
        } else {
            let base = &cams[base_view];
            (
                mat3_mul(&r_rel, &base.rot),
                v3_add(mat3_vec(&r_rel, base.trans), t_rel),
            )
        };
        init_rots.push(cam_rot);
        cams.push(RollingShutterCamera {
            rot: cam_rot,
            trans: cam_trans,
            omega_rad_s: [0.0; 3],
            vel_m_s: [0.0; 3],
            fx: cfg.fx,
            fy: cfg.fy,
            cx: cfg.cx,
            cy: cfg.cy,
            width: width as f64,
            height: height as f64,
            vcm_focal_scale: 1.0,
            rolling_shutter_skew_s: 0.0,
            ois_shift_px: [0.0, 0.0],
        });
        let base_kp: &[[f64; 2]] = if base_view == 0 {
            &kp0
        } else {
            &all_kps[base_view]
        };
        for &mi in &inliers {
            let (ia, ib, _) = matches[mi];
            let pa_px = base_kp[ia];
            let pb_px = kpv[ib];
            register_track_pair(
                &mut track_obs,
                &mut obs_track,
                base_view,
                ia,
                pa_px,
                vi,
                ib,
                pb_px,
            );
        }
        #[cfg(test)]
        eprintln!(
            "DBG view {vi}: kp={} base_view={} matches={} inliers={}",
            kpv.len(),
            base_view,
            matches.len(),
            inliers.len()
        );
        all_kps.push(kpv);
    }

    // Add adjacent-view and ring loop-closure rotation edges for genuine GLOMAP cycle averaging.
    if n_views >= 3 {
        let mut loop_pairs: Vec<(usize, usize)> = (1..(n_views - 1)).map(|i| (i, i + 1)).collect();
        loop_pairs.push((n_views - 1, 1));
        for (va, vb) in loop_pairs {
            let matches = match_keypoints_zncc(
                &luma_features[va],
                &luma_features[vb],
                width,
                height,
                &all_kps[va],
                &all_kps[vb],
                4,
                0.55,
            );
            if matches.len() >= 8 {
                let pa: Vec<[f64; 2]> = matches.iter().map(|&(ia, _, _)| all_kps[va][ia]).collect();
                let pb: Vec<[f64; 2]> = matches.iter().map(|&(_, ib, _)| all_kps[vb][ib]).collect();
                if let Ok((r_ab, _, inliers)) =
                    estimate_essential_ransac_and_pose(&pa, &pb, cfg.fx, cfg.fy, cfg.cx, cfg.cy)
                {
                    #[cfg(test)]
                    eprintln!(
                        "DBG loop ({va},{vb}): matches={} inliers={}",
                        matches.len(),
                        inliers.len()
                    );
                    if inliers.len() >= 8 {
                        rel_edges.push(RelativeRotationEdge {
                            cam_i: va,
                            cam_j: vb,
                            r_ij: r_ab,
                            weight: (inliers.len() as f64).max(1.0),
                        });
                        for &mi in &inliers {
                            let (ia, ib, _) = matches[mi];
                            let pa_px = all_kps[va][ia];
                            let pb_px = all_kps[vb][ib];
                            register_track_pair(
                                &mut track_obs,
                                &mut obs_track,
                                va,
                                ia,
                                pa_px,
                                vb,
                                ib,
                                pb_px,
                            );
                        }
                    }
                }
            }
        }
    }

    // 3. GLOMAP SO(3) global rotation averaging with cycle closure.
    let avg_rots = glomap_so3_rotation_averaging(n_views, &rel_edges, &init_rots, 20);
    for (ci, r) in avg_rots.into_iter().enumerate() {
        cams[ci].rot = r;
    }

    // 4. DLT triangulation in normalized camera coordinates, scaled to metric meters via anchor.
    #[cfg(test)]
    for (ci, c) in cams.iter().enumerate().skip(1) {
        eprintln!(
            "DBG cam {ci}: rot={:?} trans={:?}",
            c.rot.map(|r| r.map(|v| (v * 1000.0).round() / 1000.0)),
            c.trans.map(|v| (v * 1000.0).round() / 1000.0)
        );
    }
    let z_anchor_m = (cfg.fx * anchor.meters_per_pixel).clamp(0.10, 2.0);
    let mut raw_pts_3d = Vec::new();
    let mut raw_tracks: Vec<Vec<(usize, [f64; 2])>> = Vec::new();

    for obs_list in &track_obs {
        if obs_list.len() < 2 {
            continue;
        }
        // Triangulate from the first two observations taken from distinct views, building
        // both projection matrices from the observing cameras (frame 0 is no longer assumed
        // to be the first observation of every track).
        let (va, uv_a) = obs_list[0];
        let Some(&(vb, uv_b)) = obs_list.iter().skip(1).find(|(v, _)| *v != va) else {
            continue;
        };
        let ca = &cams[va];
        let cb = &cams[vb];
        let pa = camera_projection_matrix(ca);
        let pb = camera_projection_matrix(cb);
        let na = [(uv_a[0] - cfg.cx) / cfg.fx, (uv_a[1] - cfg.cy) / cfg.fy];
        let nb = [(uv_b[0] - cfg.cx) / cfg.fx, (uv_b[1] - cfg.cy) / cfg.fy];
        if let Some(pt) = triangulate_dlt(&pa, &pb, na, nb) {
            let za =
                ca.rot[2][0] * pt[0] + ca.rot[2][1] * pt[1] + ca.rot[2][2] * pt[2] + ca.trans[2];
            let zb =
                cb.rot[2][0] * pt[0] + cb.rot[2][1] * pt[1] + cb.rot[2][2] * pt[2] + cb.trans[2];
            if za > 1e-3 && zb > 1e-3 && pt.iter().all(|v| v.is_finite()) {
                raw_pts_3d.push(pt);
                raw_tracks.push(obs_list.clone());
            }
        }
    }

    if raw_pts_3d.len() < 8 {
        return Err(Error::msg(format!(
            "multi-view triangulation recovered only {} valid 3D points (need >= 8)",
            raw_pts_3d.len()
        )));
    }

    // Rescale camera translations and 3D points to metric meters.
    //
    // Preferred gauge: the card's contact patch — per-point ray/plane intersections with the
    // full tilted card plane (`CardPose`), whose median is immune to a background-dominated
    // scene. Fallback (no recovered pose, fewer than 8 patch points, or a patch whose scale
    // IQR exceeds 5%): the legacy single median-depth ratio `z_anchor_m / med_z`.
    let mut zs: Vec<f64> = raw_pts_3d.iter().map(|p| p[2]).collect();
    zs.sort_by(|a, b| a.total_cmp(b));
    let med_z = zs[zs.len() / 2].max(1e-4);
    let contact = anchor.pose.as_ref().and_then(|pose| {
        contact_patch_metric_scale(
            &raw_pts_3d,
            pose,
            &anchor.sharp_corners_px,
            CardIntrinsics {
                fx: cfg.fx,
                fy: cfg.fy,
                cx: cfg.cx,
                cy: cfg.cy,
            },
            CONTACT_PATCH_DILATION,
        )
    });
    // Sabotage: `ABRAS_SABOTAGE_SCAN_MEDIAN_GAUGE=1` forces the legacy median-depth fallback so
    // the contact-gauge test can be shown red on the fallback path.
    let sabotage_median_gauge = scan_median_gauge_sabotage();
    let metric_scale = if sabotage_median_gauge {
        z_anchor_m / med_z
    } else {
        match contact {
            Some(c)
                if c.points >= CONTACT_PATCH_MIN_POINTS && c.spread <= CONTACT_PATCH_MAX_SPREAD =>
            {
                c.scale
            }
            _ => z_anchor_m / med_z,
        }
    };
    // The gauge report is test instrumentation, but `ABRAS_SCAN_GAUGE_REPORT=1` also exposes
    // the chosen branch and gauge inputs in a production scan.
    if cfg!(test) || std::env::var_os("ABRAS_SCAN_GAUGE_REPORT").is_some() {
        eprintln!(
            "DBG gauge: tracks={} triangulated={} med_z={:.5} z_anchor={:.5} contact={:?} metric_scale={:.5}",
            track_obs.len(),
            raw_pts_3d.len(),
            med_z,
            z_anchor_m,
            contact,
            metric_scale
        );
    }
    for p in &mut raw_pts_3d {
        *p = v3_scale(*p, metric_scale);
    }
    for cam in &mut cams {
        cam.trans = v3_scale(cam.trans, metric_scale);
    }

    // Robust MAD/IQR 3D outlier filter before BA & TSDF fusion (eliminates distant triangulation
    // outliers that would otherwise explode the TSDF bounding box and remesh face count).
    let median_val = |vals: &mut [f64]| -> f64 {
        vals.sort_by(|a, b| a.total_cmp(b));
        vals[vals.len() / 2]
    };
    let mut xs: Vec<f64> = raw_pts_3d.iter().map(|p| p[0]).collect();
    let mut ys: Vec<f64> = raw_pts_3d.iter().map(|p| p[1]).collect();
    let mut zs_s: Vec<f64> = raw_pts_3d.iter().map(|p| p[2]).collect();
    let med_c = [
        median_val(&mut xs),
        median_val(&mut ys),
        median_val(&mut zs_s),
    ];
    let dists: Vec<f64> = raw_pts_3d
        .iter()
        .map(|&p| v3_norm(v3_sub(p, med_c)))
        .collect();
    let mut dists_sorted = dists.clone();
    let med_r = median_val(&mut dists_sorted);
    let mut devs: Vec<f64> = dists.iter().map(|&d| (d - med_r).abs()).collect();
    let mad_r = median_val(&mut devs).max(0.015);
    let max_r = (med_r + 3.5 * mad_r).clamp(0.18, 0.45);

    // Anchor-region gate: the metric scale and the BA gauge are only trustworthy for points
    // in the neighbourhood of the detected card/ear plane. Compute the card centroid's
    // frame-0 back-projection at the anchor depth (z_anchor_m from the card's pixel size) and
    // accept only points within +/-6 cm of that depth and +/-12 cm laterally. A scene that is
    // genuinely not near the anchor (e.g. an off-card synthetic fixture) keeps the previous
    // wider gate: if the clamp would leave fewer than 8 points for BA, the old predicate is
    // used unchanged. This is a deliberate escape hatch, not a silent disable: the clamp is
    // reported by the accepted-point count and only relaxes when BA has nothing to solve.
    let anchor_cx_px = 0.25 * anchor.sharp_corners_px.iter().map(|c| c[0]).sum::<f64>();
    let anchor_cy_px = 0.25 * anchor.sharp_corners_px.iter().map(|c| c[1]).sum::<f64>();
    let anchor_pt = [
        z_anchor_m * (anchor_cx_px - cfg.cx) / cfg.fx,
        z_anchor_m * (anchor_cy_px - cfg.cy) / cfg.fy,
        z_anchor_m,
    ];
    let near_anchor = |pt: &[f64; 3]| -> bool {
        (pt[2] - anchor_pt[2]).abs() <= 0.06
            && ((pt[0] - anchor_pt[0]).powi(2) + (pt[1] - anchor_pt[1]).powi(2)).sqrt() <= 0.12
    };
    let collect_accepted = |clamp: bool| -> (Vec<[f64; 3]>, Vec<BaObservation>) {
        let mut pts = Vec::with_capacity(raw_pts_3d.len());
        let mut obs = Vec::new();
        for (idx, (&pt, obs_list)) in raw_pts_3d.iter().zip(raw_tracks.iter()).enumerate() {
            let z_ok = pt[2] >= 0.25 * z_anchor_m && pt[2] <= 3.0 * z_anchor_m;
            if z_ok && dists[idx] <= max_r && (!clamp || near_anchor(&pt)) {
                let pt_idx = pts.len();
                pts.push(pt);
                for &(vi, uv) in obs_list {
                    obs.push(BaObservation {
                        cam_idx: vi,
                        pt_idx,
                        u_px: uv[0],
                        v_px: uv[1],
                    });
                }
            }
        }
        (pts, obs)
    };
    let (mut pts_3d, mut ba_obs) = collect_accepted(true);
    if pts_3d.len() < 8 {
        let (old_pts, old_obs) = collect_accepted(false);
        pts_3d = old_pts;
        ba_obs = old_obs;
    }
    if pts_3d.len() < 8 {
        // Fallback: retain the closest points to the median centroid so BA always has >= 8 points.
        let mut order: Vec<usize> = (0..raw_pts_3d.len()).collect();
        order.sort_by(|&a, &b| dists[a].total_cmp(&dists[b]));
        pts_3d.clear();
        ba_obs.clear();
        for &idx in order.iter().take(raw_pts_3d.len().min(16)) {
            let pt_idx = pts_3d.len();
            pts_3d.push(raw_pts_3d[idx]);
            for &(vi, uv) in &raw_tracks[idx] {
                ba_obs.push(BaObservation {
                    cam_idx: vi,
                    pt_idx,
                    u_px: uv[0],
                    v_px: uv[1],
                });
            }
        }
    }

    #[cfg(test)]
    {
        let (mut mn, mut mx) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in &pts_3d {
            for a in 0..3 {
                mn[a] = mn[a].min(p[a]);
                mx[a] = mx[a].max(p[a]);
            }
        }
        eprintln!(
            "DBG accepted: n={} x[{:.4},{:.4}] y[{:.4},{:.4}] z[{:.4},{:.4}]",
            pts_3d.len(),
            mn[0],
            mx[0],
            mn[1],
            mx[1],
            mn[2],
            mx[2]
        );
    }

    // Enforce metric gauge in Ozaki-II BA anchored to the calibrated physical scale (anchor width/height).
    let anchor_diag_m = match cfg.anchor_kind {
        MetricAnchorKind::PaymentCardId1 { .. } => {
            (ID1_WIDTH_MM * 1e-3).hypot(ID1_HEIGHT_MM * 1e-3)
        }
        MetricAnchorKind::SquareFiducial { side_mm } => (side_mm * 1e-3) * std::f64::consts::SQRT_2,
    };
    let mut gauge_a = 0usize;
    let mut gauge_b = 1usize;
    let mut max_d = 0.0_f64;
    for i in 0..pts_3d.len() {
        for j in (i + 1)..pts_3d.len() {
            let d = v3_norm(v3_sub(pts_3d[i], pts_3d[j]));
            if d > max_d {
                max_d = d;
                gauge_a = i;
                gauge_b = j;
            }
        }
    }
    let gauges = vec![MetricGaugeConstraint {
        pt_a: gauge_a,
        pt_b: gauge_b,
        target_dist_m: max_d.max(anchor_diag_m * 0.25),
        weight: 1e3,
    }];

    // 5. Real Ozaki-II FP4 -> FP64 Rolling-Shutter Schur Bundle Adjustment!
    let ba_report = bundle_adjust_ozaki2_fp4_schur_with_cuda(
        &mut cams,
        &mut pts_3d,
        &ba_obs,
        &gauges,
        warp_prior,
        5.0,
        8,
        cfg.use_cuda,
        cfg.cuda_tensor_precision,
    );

    // 6. Build oriented surfels from reconstructed 3D points (+ optional dense micro-depth),
    //    rejecting any post-BA stray outliers before computing the TSDF domain.
    let mut cloud: Vec<[f64; 3]> = Vec::with_capacity(pts_3d.len());
    {
        let mut pxs: Vec<f64> = pts_3d.iter().map(|p| p[0]).collect();
        let mut pys: Vec<f64> = pts_3d.iter().map(|p| p[1]).collect();
        let mut pzs: Vec<f64> = pts_3d.iter().map(|p| p[2]).collect();
        let post_med = [
            median_val(&mut pxs),
            median_val(&mut pys),
            median_val(&mut pzs),
        ];
        for &p in &pts_3d {
            if p.iter().all(|v| v.is_finite()) && v3_norm(v3_sub(p, post_med)) <= 0.35 {
                cloud.push(p);
            }
        }
        if cloud.len() < 8 {
            cloud = pts_3d.clone();
        }
    }
    #[cfg(test)]
    {
        let (mut mn, mut mx) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in &cloud {
            for a in 0..3 {
                mn[a] = mn[a].min(p[a]);
                mx[a] = mx[a].max(p[a]);
            }
        }
        eprintln!(
            "DBG cloud: n={} x[{:.4},{:.4}] y[{:.4},{:.4}] z[{:.4},{:.4}]",
            cloud.len(),
            mn[0],
            mx[0],
            mn[1],
            mx[1],
            mn[2],
            mx[2]
        );
    }
    let mut hint_normals: Vec<[f64; 3]> = Vec::new();
    if let Some(depth_map) = dense_depth_hint
        && depth_map.len() == width * height
    {
        let stride = resolve_depth_hint_stride(cfg.depth_hint_stride, width, height);
        // The burst depth is metric in camera 0 because the IMU-preintegrated baselines
        // are metric. The SfM world frame is not: the essential matrix normalises the
        // baseline, so triangulated depths are metric only up to an unknown factor, and
        // the anchor fixes that factor by putting the median scene depth at
        // `z_anchor_m`. The hint measures the median scene depth directly, so the factor
        // that maps metric to the anchor frame is `z_anchor_m / median(hint depth)`.
        // (Using the triangulated median instead would fold triangulation's own depth
        // error back into the accurate hint.) BA may then move camera 0, so finish with
        // `x_world = R0^T (x_cam0 - t0)`.
        let r0t = mat3_transpose(&cams[0].rot);
        let t0 = cams[0].trans;
        let mut hint_cloud: Vec<[f64; 3]> = Vec::new();
        let sample = |xx: usize, yy: usize| -> Option<[f64; 3]> {
            let zz = depth_map[yy * width + xx];
            if zz.is_finite() && (0.08..=1.5).contains(&zz) {
                Some([
                    ((xx as f64) - cfg.cx) * zz / cfg.fx,
                    ((yy as f64) - cfg.cy) * zz / cfg.fy,
                    zz,
                ])
            } else {
                None
            }
        };
        for y in (1..(height - 1)).step_by(stride) {
            for x in (1..(width - 1)).step_by(stride) {
                let z = depth_map[y * width + x];
                if !(z.is_finite() && (0.08..=1.5).contains(&z)) {
                    continue;
                }
                // Lift every valid depth pixel back to camera-0 metres. Skip silhouette
                // pixels whose 4-neighbour depth jumps by more than 15%: back-projecting
                // them places the surfel on the wrong side of the discontinuity.
                let consistent = [
                    depth_map[y * width + x - 1],
                    depth_map[y * width + x + 1],
                    depth_map[(y - 1) * width + x],
                    depth_map[(y + 1) * width + x],
                ]
                .iter()
                .all(|&zn| !zn.is_finite() || zn <= 0.0 || (zn - z).abs() <= 0.15 * z);
                if !consistent {
                    continue;
                }
                // Depth-derived normal via central differences. The centroid-radial
                // normal used for triangulated points is badly wrong near the silhouette;
                // a depth normal keeps the TSDF tangent planes honest there.
                let (Some(pl), Some(pr), Some(pu), Some(pd)) = (
                    sample(x - 1, y),
                    sample(x + 1, y),
                    sample(x, y - 1),
                    sample(x, y + 1),
                ) else {
                    continue;
                };
                let du = v3_sub(pr, pl);
                let dv = v3_sub(pd, pu);
                let mut n = [
                    du[1] * dv[2] - du[2] * dv[1],
                    du[2] * dv[0] - du[0] * dv[2],
                    du[0] * dv[1] - du[1] * dv[0],
                ];
                let nl = v3_norm(n);
                if nl < 1e-12 {
                    continue;
                }
                n = v3_scale(n, 1.0 / nl);
                // Camera-visible surfaces face the camera at the origin (normal z < 0).
                if n[2] > 0.0 {
                    n = [-n[0], -n[1], -n[2]];
                }
                let px = ((x as f64) - cfg.cx) * z / cfg.fx;
                let py = ((y as f64) - cfg.cy) * z / cfg.fy;
                hint_cloud.push([px, py, z]);
                hint_normals.push(n);
            }
        }
        // Factor mapping the metric hint into the anchor-scaled world frame, from the
        // hint's own median depth (see the derivation above).
        let mut zs: Vec<f64> = hint_cloud.iter().map(|p| p[2]).collect();
        zs.sort_by(|a, b| a.total_cmp(b));
        let hint_med = if zs.is_empty() { 0.0 } else { zs[zs.len() / 2] };
        let hint_scale = if hint_med.is_finite() && hint_med > 1e-6 {
            (z_anchor_m / hint_med).clamp(0.5, 2.0)
        } else {
            0.0
        };
        if hint_scale > 0.0 {
            for p in &mut hint_cloud {
                *p = mat3_vec(&r0t, v3_sub(v3_scale(*p, hint_scale), t0));
            }
            for n in &mut hint_normals {
                *n = mat3_vec(&r0t, *n);
            }
        } else {
            hint_cloud.clear();
            hint_normals.clear();
        }
        // Consistency gate: where the hint has a valid depth it is the stronger depth
        // measurement (per-pixel, metric, noise-averaged over the burst), so a sparse
        // point that disagrees with it by more than a few percent would only fuse a
        // double shell around the true surface. Sparse points over invalid hint pixels
        // (silhouettes, glare, out-of-range) are kept.
        //
        // Guarded on a usable hint (`hint_scale > 0.0`): when the hint yielded no points
        // the scale is 0.0 and the 5 mm tolerance would reject every valid sparse point,
        // emptying `cloud` instead of falling back to the sparse SfM cloud. The helper
        // no-ops in that case.
        let tol = hint_consistency_tolerance_m(hint_scale, hint_med);
        retain_cloud_consistent_with_hint(
            &mut cloud, &cams[0], depth_map, width, height, hint_scale, tol,
        );
        // Surfels are built from `cloud`; the trailing `hint_normals.len()` entries are
        // the depth-derived normals for these appended points.
        cloud.extend(hint_cloud);
    }

    if cloud.is_empty() {
        return Err(Error::msg(
            "dense hint and sparse cloud produced no oriented surfels",
        ));
    }
    let mut centroid = [0.0_f64; 3];
    for &p in &cloud {
        centroid = v3_add(centroid, p);
    }
    centroid = v3_scale(centroid, 1.0 / (cloud.len() as f64));

    // Surfel extent: the pixel footprint at the point's depth, but never smaller than one
    // TSDF voxel (otherwise coarse grids see no surfel at all). The old fixed 18 mm gave the
    // Gaussian splat a ~45 mm tail, so a dense front surface biased the unobserved back.
    let mut cloud_mn = [f64::INFINITY; 3];
    let mut cloud_mx = [f64::NEG_INFINITY; 3];
    for p in &cloud {
        for a in 0..3 {
            cloud_mn[a] = cloud_mn[a].min(p[a]);
            cloud_mx[a] = cloud_mx[a].max(p[a]);
        }
    }
    let cloud_span = (0..3)
        .map(|a| cloud_mx[a] - cloud_mn[a])
        .fold(0.0_f64, f64::max)
        .max(1e-3);
    let voxel_m = 1.25 * cloud_span / ((cfg.tsdf_res.max(2) - 1) as f64);
    let n_hint = hint_normals.len();
    let n_sfm = cloud.len().saturating_sub(n_hint);
    let mut surfels: Vec<PlanarSurfel2D> = cloud
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let centered = v3_sub(p, centroid);
            let n = if i >= n_sfm {
                hint_normals[i - n_sfm]
            } else if v3_norm(centered) > 1e-6 {
                v3_scale(centered, 1.0 / v3_norm(centered))
            } else {
                [0.0, 0.0, 1.0]
            };
            let footprint = (p[2].abs() / cfg.fx).max(voxel_m).clamp(1e-4, 0.05);
            PlanarSurfel2D::from_normal(centered, n, footprint, footprint, 0.94, [0.7, 0.55, 0.45])
        })
        .collect();

    // Shift cameras into the centered object frame for surfel photometric/normal refinement.
    let mut centered_cams = cams.clone();
    for cam in &mut centered_cams {
        cam.trans = v3_add(cam.trans, mat3_vec(&cam.rot, centroid));
    }
    let _ = refine_surfels_photometric(&mut surfels, &centered_cams, &luma_views, width, height, 4);

    // 7. Stage 3 -> Stage 4 -> FMM-BEM watertight acoustic mesh!
    let mut out = run_stage3_to_stage4_to_fmm_bem_with_remesh_budget(
        anchor,
        ba_report,
        &surfels,
        cfg.tsdf_res,
        cfg.winding_res,
        cfg.max_edge_m,
        cfg.speed_of_sound_m_s,
        cfg.use_cuda,
        cfg.max_remesh_faces,
    )?;
    // The CLI ear-graft bundle maps landmark points into the returned mesh frame using the
    // same cameras and centroid the multi-view front end used before Stage 3.
    out.cams = cams;
    out.object_centroid = centroid;
    // Sabotage switch for the field-population contract test.
    if clear_scan_cams_sabotage() {
        out.cams.clear();
    }
    Ok(out)
}

// ============================================================================
// Burst Dense-Micro-Depth Front End (burst3d.rs -> metric depth hint)
// ============================================================================

/// One CFA frame of a handheld burst plus the metadata that places it in time.
pub struct BurstFrame<'a> {
    /// Single-channel CFA (Bayer) plane, `width * height` samples.
    pub cfa: &'a [f64],
    /// Sensor start-of-exposure timestamp of this frame.
    pub timestamp_ns: i64,
    /// Rolling-shutter readout skew across the frame (`0` for a global shutter).
    pub rolling_shutter_skew_ns: i64,
    /// OIS Hall-sensor samples covering this frame.
    pub ois_samples: &'a [OisSample],
}

/// Inputs to [`estimate_burst_dense_depth`].
pub struct BurstDepthInputs<'a> {
    pub frames: &'a [BurstFrame<'a>],
    pub cfa_pattern: CfaPattern,
    /// 500 Hz uncalibrated gyroscope samples covering the burst.
    pub gyro: &'a [ImuGyroSample],
    /// 500 Hz uncalibrated accelerometer samples covering the burst.
    pub accel: &'a [ImuAccelSample],
    /// Focal length (pixels) at the burst's zoom/focus state.
    pub focal_px: f64,
    /// Principal point (pixels) of the same intrinsic matrix, used by the rotation homography
    /// `K * R_0k^T * K^-1` that rectifies inter-frame rotation before the baseline shift.
    pub cx_px: f64,
    pub cy_px: f64,
    /// Inverse-depth sweep bounds for the micro-baseline plane sweep (metres).
    pub z_min_m: f64,
    pub z_max_m: f64,
    pub n_depth_planes: usize,
    /// Anisotropic kernel width for the zero-demosaic OISSR fusion.
    pub oissr_kernel_sigma: f64,
    /// Below this IMU + OIS micro-baseline no metric depth is recoverable.
    pub min_baseline_m: f64,
    /// Single-pass pixel budget. Frames above it are swept in
    /// `floor(sqrt(max_pixels))`-sized tiles instead of being refused; budgets below
    /// 64 pixels cannot form a usable tile and still refuse.
    pub max_pixels: usize,
}

/// Result of the burst dense-depth front end.
pub struct BurstDepthEstimate {
    /// Dense metric depth in camera 0 (metres), or `None` when this burst cannot
    /// support a depth estimate.
    pub depth_m: Option<Vec<f64>>,
    /// Human-readable reason `depth_m` is `None`.
    pub skip_reason: Option<String>,
    /// Glare-free diffuse albedo from the diffuse/specular separation.
    pub diffuse: Vec<f64>,
    /// Isolated moving-specular layer.
    pub specular: Vec<f64>,
    /// Zero-demosaic OISSR-fused RGB for frame 0.
    pub fused_rgb: Vec<[f64; 3]>,
    /// Per-frame OIS principal-point shift relative to frame 0 (pixels).
    pub ois_shifts_px: Vec<(f64, f64)>,
    /// Per-frame IMU-preintegrated micro-baseline (metres, camera axes).
    pub baselines_m: Vec<(f64, f64)>,
    /// Per-frame preintegrated rotation `R_0k` (frame k -> frame 0 body axes) used to rectify
    /// rotation before the micro-depth plane sweep.
    pub rotations_body0: Vec<Mat3>,
    /// Gravity specific-force estimate in frame-0 body axes (`None` when the window has no
    /// usable IMU interval). Subtracted from every accelerometer sample before integration.
    pub gravity_body0_mps2: Option<[f64; 3]>,
    /// Number of micro-depth tiles swept (`1` = single pass, `0` = no depth pass ran).
    pub tiles: usize,
}

/// Run the full `burst3d.rs` front end and return the metric depth hint consumed by
/// [`reconstruct_from_multiview_images`].
///
/// Sequence (identical to the CLI's RAW-burst path):
/// 1. **Forster on-manifold SO(3) IMU preintegration** gives each frame's metric
///    micro-baseline relative to frame 0.
/// 2. **OIS Hall-sensor interpolation** gives each frame's principal-point shift at
///    mid-row, accounting for rolling-shutter skew.
/// 3. **Wronski/OISSR zero-demosaic fusion** combines the unmerged CFA frames into a
///    single glare-suppressed RGB reference for frame 0.
/// 4. **Chugunov diffuse/specular separation + plane sweep** produces the dense depth
///    map and the two albedo layers.
///
/// The burst is refused (`depth_m == None` with a reason) when the preintegrated
/// baseline is below `min_baseline_m` — sub-0.2 mm tremor carries no usable parallax —
/// or when the image exceeds `max_pixels` and that budget is too small to tile.
/// Images above the budget are swept in `floor(sqrt(max_pixels))`-sized tiles
/// (bit-identical per pixel to the single pass); `tiles` reports the count.
pub fn estimate_burst_dense_depth(
    width: usize,
    height: usize,
    inputs: &BurstDepthInputs<'_>,
) -> Result<BurstDepthEstimate> {
    let n_frames = inputs.frames.len();
    if n_frames < 2 {
        return Err(Error::msg("burst dense depth needs at least 2 CFA frames"));
    }
    let n_px = width
        .checked_mul(height)
        .ok_or_else(|| Error::msg("burst image dimensions overflow usize"))?;
    if width == 0 || height == 0 {
        return Err(Error::msg("burst image has a zero dimension"));
    }
    for (i, f) in inputs.frames.iter().enumerate() {
        if f.cfa.len() != n_px {
            return Err(Error::msg(format!(
                "burst frame {i} has {} samples, expected {n_px} ({width}x{height})",
                f.cfa.len()
            )));
        }
    }
    // The inverse-depth plane sweep's final depth clamp is `f64::clamp(z_min_m, z_max_m)`,
    // which panics on an inverted window or a NaN bound. `BurstDepthInputs` is a public
    // struct whose window the caller sets, so the front end owns this validation instead of
    // letting a bad depth window panic a library call.
    // `ABRAS_SABOTAGE_SCAN_BURST_WINDOW=1|true` skips the check (red leg for
    // `burst_depth_rejects_an_inverted_or_nan_sweep_window`).
    if !scan_burst_window_sabotage()
        && !(inputs.z_min_m.is_finite()
            && inputs.z_max_m.is_finite()
            && inputs.z_min_m > 0.0
            && inputs.z_min_m <= inputs.z_max_m)
    {
        return Err(Error::msg(format!(
            "burst depth sweep window must be finite with 0 < z_min <= z_max, got \
             z_min={} m, z_max={} m",
            inputs.z_min_m, inputs.z_max_m
        )));
    }

    let t_ref = inputs.frames[0].timestamp_ns;
    let t_last = inputs.frames[n_frames - 1].timestamp_ns.max(t_ref);
    let ois_ref = interpolate_ois_at_scanline(
        inputs.frames[0].ois_samples,
        t_ref,
        inputs.frames[0].rolling_shutter_skew_ns,
        height as f64 * 0.5,
        height as f64,
    );

    // One gravity estimate for the whole burst, in frame-0 body axes. Per-frame estimates
    // would add estimator noise to the baselines and make the reconstructed trajectory
    // inconsistent between frame pairs.
    let gravity_body0 = estimate_gravity_body0(inputs.gyro, inputs.accel, t_ref, t_last);

    let mut ois_shifts_px = Vec::with_capacity(n_frames);
    let mut baselines_m = Vec::with_capacity(n_frames);
    let mut rotations_body0 = Vec::with_capacity(n_frames);
    let mut cfa_frames: Vec<&[f64]> = Vec::with_capacity(n_frames);
    let mut luma_frames: Vec<Vec<f64>> = Vec::with_capacity(n_frames);
    for (fi, f) in inputs.frames.iter().enumerate() {
        let ois_mid = interpolate_ois_at_scanline(
            f.ois_samples,
            f.timestamp_ns,
            f.rolling_shutter_skew_ns,
            height as f64 * 0.5,
            height as f64,
        );
        ois_shifts_px.push((ois_mid.0 - ois_ref.0, ois_mid.1 - ois_ref.1));
        let pre = match gravity_body0 {
            Some(g) => preintegrate_imu_manifold_with_gravity(
                inputs.gyro,
                inputs.accel,
                t_ref,
                f.timestamp_ns,
                g,
            ),
            None => {
                // No usable IMU interval: keep the raw integral (zero-length window).
                crate::burst3d::preintegrate_imu_manifold(
                    inputs.gyro,
                    inputs.accel,
                    t_ref,
                    f.timestamp_ns,
                )
            }
        };
        baselines_m.push((pre.delta_p[0], pre.delta_p[1]));
        rotations_body0.push(pre.delta_r);
        cfa_frames.push(f.cfa);
        if fi == 0 {
            // Frame 0's luma is replaced below by the OISSR-fused frame's luma, so this
            // single-frame demosaic (1.2 GB of RGB at 50 MP) is never consumed.
            luma_frames.push(Vec::new());
            continue;
        }
        let rgb = demosaic_malvar_he_cutler(f.cfa, width, height, inputs.cfa_pattern);
        luma_frames.push(
            rgb.iter()
                .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
                .collect(),
        );
    }

    let fused_rgb = wronski_oissr_zero_demosaic_fuse(
        &cfa_frames,
        &ois_shifts_px,
        width,
        height,
        inputs.cfa_pattern,
        inputs.oissr_kernel_sigma,
    );
    // The fused zero-demosaic frame replaces frame 0 in the layer separation, exactly as
    // the CLI's RAW path does.
    luma_frames[0] = fused_rgb
        .iter()
        .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
        .collect();

    let max_baseline = baselines_m
        .iter()
        .map(|&(bx, by)| bx.hypot(by))
        .fold(0.0_f64, f64::max);
    let tile_px = (inputs.max_pixels as f64).sqrt().floor() as usize;
    let (depth_m, diffuse, specular, skip_reason, tiles) = if max_baseline <= inputs.min_baseline_m
    {
        (
            None,
            vec![0.0_f64; n_px],
            vec![0.0_f64; n_px],
            Some(format!(
                "IMU micro-baseline {:.3} mm <= {:.3} mm",
                max_baseline * 1e3,
                inputs.min_baseline_m * 1e3
            )),
            0,
        )
    } else if n_px <= inputs.max_pixels {
        let luma_refs: Vec<&[f64]> = luma_frames.iter().map(|v| v.as_slice()).collect();
        let sep = separate_specular_and_micro_depth_with_rot(
            &luma_refs,
            &baselines_m,
            &rotations_body0,
            inputs.cx_px,
            inputs.cy_px,
            width,
            height,
            inputs.focal_px,
            inputs.z_min_m,
            inputs.z_max_m,
            inputs.n_depth_planes,
        );
        (Some(sep.depth_m), sep.diffuse, sep.specular, None, 1)
    } else if tile_px >= 8 {
        // Above the single-pass budget: sweep floor(sqrt(max_pixels))-sized
        // tiles. Per-pixel the sweep is unchanged (bit-identical output).
        let luma_refs: Vec<&[f64]> = luma_frames.iter().map(|v| v.as_slice()).collect();
        let sep = separate_specular_and_micro_depth_tiled_with_rot(
            &luma_refs,
            &baselines_m,
            &rotations_body0,
            inputs.cx_px,
            inputs.cy_px,
            width,
            height,
            inputs.focal_px,
            inputs.z_min_m,
            inputs.z_max_m,
            inputs.n_depth_planes,
            tile_px,
        );
        let tiles = width.div_ceil(tile_px) * height.div_ceil(tile_px);
        (Some(sep.depth_m), sep.diffuse, sep.specular, None, tiles)
    } else {
        (
            None,
            vec![0.0_f64; n_px],
            vec![0.0_f64; n_px],
            Some(format!(
                "{width}x{height} exceeds the {}-pixel budget, which is too small to tile",
                inputs.max_pixels
            )),
            0,
        )
    };

    Ok(BurstDepthEstimate {
        depth_m,
        skip_reason,
        diffuse,
        specular,
        fused_rgb,
        ois_shifts_px,
        baselines_m,
        rotations_body0,
        gravity_body0_mps2: gravity_body0,
        tiles,
    })
}

/// [`reconstruct_from_multiview_images`] driven by a raw handheld burst: the depth hint
/// is produced in-module by [`estimate_burst_dense_depth`] (IMU preintegration, OIS
/// interpolation, zero-demosaic fusion, diffuse/specular separation) instead of being
/// supplied by the caller. When the burst cannot support a depth estimate the
/// reconstruction proceeds on the sparse SfM cloud alone.
pub fn reconstruct_from_multiview_images_with_burst_depth(
    frames_rgb: &[Vec<[f64; 3]>],
    frames_luma: &[Vec<f64>],
    width: usize,
    height: usize,
    cfg: &MultiViewScanConfig,
    warp_prior: Option<&WarpRectilinearOpcode>,
    burst: &BurstDepthInputs<'_>,
) -> Result<ScanPipelineOutput> {
    let mut estimate = estimate_burst_dense_depth(width, height, burst)?;
    // Keep only the depth hint. `fused_rgb` + `diffuse` + `specular` are 2.4 GB at 50 MP and
    // this entry point does not consume them; holding the estimate alive until the end of the
    // reconstruction would keep that memory resident through the whole SfM/BA/TSDF pipeline.
    let depth_m = estimate.depth_m.take();
    drop(estimate);
    reconstruct_from_multiview_images(
        frames_rgb,
        frames_luma,
        width,
        height,
        cfg,
        warp_prior,
        depth_m.as_deref(),
    )
}

#[cfg(test)]
mod tests;
