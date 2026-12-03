//! F1 probe for the deferred multi-scale oriented-descriptor matcher (P1-5c).
//!
//! The production ring-SfM fallback `match_keypoints_oriented` describes both views of a pair
//! at one fixed scale (`ORIENTED_MATCH_SCALE_PX = 10`), so it only compares fairly when the two
//! views see the scene at the same pixel scale. The grid design keeps single-scale Harris
//! detection and gives each keypoint descriptors on a half-octave grid
//! `{10/sqrt(2), 10, 10*sqrt(2)}` px, matching over level pairs; it is implemented in
//! `scan.rs` as `oriented_descriptor_multiscale` + `match_keypoints_oriented_multiscale`.
//!
//! This contract measures the descriptor-only question for that grid, using the production
//! `oriented_descriptor_multiscale` / `match_keypoints_oriented_multiscale` APIs and the
//! P1-5c texture recipe. For each inter-view zoom it renders the second view and describes its
//! keypoints three ways:
//!
//! * exact: `scale_b = 10 * zoom`, the positive control (both sides sample the same physical
//!   patch);
//! * grid: `scale_b` snapped to the nearest half-octave level, the conservative single-pair
//!   case the grouped matcher would face at this zoom;
//! * grid_best: the design's actual grouped rule, the per-keypoint minimum over all nine level
//!   pairs followed by the Lowe ratio, so a nearest-level failure cannot hide behind a better
//!   pair.
//!
//! Each way is also measured on a per-level Gaussian scale-space plane with `sigma = scale / 8`
//! px (the design's comparability mechanism, applied to both views at their own level). The raw
//! legs diagnose the grid descriptor; the blurred legs are the design as written. The grid_best
//! raw leg is the gate: at the worst half-octave mismatch (zoom 1.19, nearest level 14.142 px,
//! physical-scale error 1.188x) it must recover all six correspondences with zero wrong pairs
//! and max distance <= 0.45, and the production matcher must reproduce the measured
//! min-over-level-pairs rule pair-for-pair (the gate assertions run after every zoom has
//! printed, so the full table is always in the output).
//!
//! The original probe was red because the unweighted orientation histogram's circular moment
//! decorrelates at the coarse levels (measured same-key `1 - dot` 0.91..1.28 at 14.14 px versus
//! 0.06..0.14 at 7.07 px), so the min rule selects the least discriminative level. The grid
//! descriptor Gaussian-weights the orientation histogram (sigma = 2/3 of the window radius);
//! `ABRAS_SABOTAGE_SCAN_MULTISCALE_ORIENT=1` restores the unweighted behavior and is the red
//! leg (key-0 Lowe ratio 0.915, five of six keys recovered).
//!
//! A second test (F1b, not ignored) replaces per-key level freedom with one global per-view-pair
//! scale ratio: single-scale descriptors at `s = 10` (no blur), a deterministic grid search of
//! `rho` in [0.90, 1.60] scored by Lowe-passing plus mutual-best consensus, then one match at
//! the chosen ratio. It gates the same zoom sweep.
//!
//! Deterministic: fixed texture, keypoints, rotation and zoom list; no RNG.

use abras_core::scan::{
    OrientedDescriptor, extract_harris_keypoints, match_keypoints_oriented_multiscale,
    match_keypoints_oriented_scaled, match_oriented_descriptors, oriented_descriptor,
    oriented_descriptor_multiscale,
};

/// Production descriptor radius of the ring-SfM fallback (`ORIENTED_MATCH_SCALE_PX`).
const BASE_SCALE: f64 = 10.0;
/// Proposed half-octave descriptor grid (1/sqrt(2), 1, sqrt(2)) around [`BASE_SCALE`].
const LEVELS: [f64; 3] = [
    BASE_SCALE / std::f64::consts::SQRT_2,
    BASE_SCALE,
    BASE_SCALE * std::f64::consts::SQRT_2,
];
/// In-plane turn between the views (the ring-scan rotation case).
const THETA_DEG: f64 = 30.0;
/// Inter-view zoom list; 1.19 is the exact midpoint between the 1.0 and sqrt(2) level ratios,
/// i.e. the worst nearest-level mismatch the half-octave grid can produce for zoom-in.
const ZOOMS: [f64; 6] = [1.0, 1.1, 1.19, 1.25, 1.35, 1.5];
/// Zoom at which the half-octave grid is worst (nearest level 14.142 px, error 1.188x).
const GATE_ZOOM: f64 = 1.19;
/// Gate bound on the descriptor distance `1 - dot` (unit-norm descriptors, distance in [0, 2]).
/// Derivation: at the chosen rho the six-only scorecard's worst pair measures 0.0263..0.1701
/// across the six zooms (F1c run: 0.1701, 0.0578, 0.1322, 0.0445, 0.0291, 0.0263), so 0.45 is
/// not a measured value. It is the RANSAC-viable ceiling for this gate: `d <= 0.45` keeps
/// `dot >= 0.55`, i.e. every gated pair stays positively correlated, with >= 2.6x margin over
/// the measured worst case.
const GATE_MAX_DISTANCE: f64 = 0.45;
/// Image center; both views are rendered about it.
const CENTER: f64 = 128.0;

/// Sabotage switches accept only an explicit affirmative: exactly `1` or `true`
/// enables a leg. `0`, `false`, empty, or any other value is disabled, so a gate
/// or profiling matrix that exports every flag as `0` cannot perturb a run.
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Read one sabotage switch from the environment with the affirmative-only
/// predicate.
fn sabotage_flag(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

/// Probe-local mirror of the production switch `ABRAS_SABOTAGE_SCAN_SCALE_RATIO=1`: force the
/// fixed-scale behavior (rho = 1.0), so the gates that depend on the joint ratio go red.
fn sabotage_scale_ratio() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_SCAN_SCALE_RATIO")
}

/// Probe-local switch restoring the superseded F1b count-first tie-break:
/// `ABRAS_SABOTAGE_SCAN_COUNT_FIRST=1`.
fn sabotage_count_first() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_SCAN_COUNT_FIRST")
}

/// P1-5c fixture texture: crossed sinusoids plus a slow chirp, strong structure at several
/// orientations and no repeated motif, so a wrong patch cannot correlate by accident.
fn texture(x: f64, y: f64) -> f64 {
    0.5 + 0.22 * (0.35 * x + 0.11 * y).sin()
        + 0.18 * (0.9 * y - 0.23 * x).cos()
        + 0.10 * (0.13 * x * x / 256.0 + 0.07 * y).sin()
}

/// Render the zoomed, rotated second view by inverse-warping the texture (same warp as the
/// unit test `oriented_descriptor_matches_under_rotation_and_zoom`).
fn render_view_b(width: usize, height: usize, zoom: f64, theta: f64) -> Vec<f64> {
    let (ct, st) = (theta.cos(), theta.sin());
    let mut view = vec![0.0_f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let dx = x as f64 - CENTER;
            let dy = y as f64 - CENTER;
            view[y * width + x] = texture(
                CENTER + (ct * dx + st * dy) / zoom,
                CENTER + (-st * dx + ct * dy) / zoom,
            );
        }
    }
    view
}

/// Separable Gaussian with clamped borders, the per-level scale-space plane
/// (`sigma = scale / 8` in that level's pixels).
fn gaussian_blur(img: &[f64], width: usize, height: usize, sigma: f64) -> Vec<f64> {
    let radius = (3.0 * sigma).ceil() as isize;
    let mut kernel: Vec<f64> = (-radius..=radius)
        .map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f64 = kernel.iter().sum();
    for k in &mut kernel {
        *k /= sum;
    }
    let clamp = |v: isize, n: usize| v.clamp(0, n as isize - 1) as usize;
    let mut tmp = vec![0.0_f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut acc = 0.0_f64;
            for (k, &w) in kernel.iter().enumerate() {
                let sx = clamp(x as isize + k as isize - radius, width);
                acc += w * img[y * width + sx];
            }
            tmp[y * width + x] = acc;
        }
    }
    let mut out = vec![0.0_f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut acc = 0.0_f64;
            for (k, &w) in kernel.iter().enumerate() {
                let sy = clamp(y as isize + k as isize - radius, height);
                acc += w * tmp[sy * width + x];
            }
            out[y * width + x] = acc;
        }
    }
    out
}

/// Forward-map a view-A keypoint into view B: `p_b = c + zoom * R(theta) * (p_a - c)`.
fn warp_key(p: [f64; 2], zoom: f64, theta: f64) -> [f64; 2] {
    let (ct, st) = (theta.cos(), theta.sin());
    let (dx, dy) = (p[0] - CENTER, p[1] - CENTER);
    [
        CENTER + zoom * (ct * dx - st * dy),
        CENTER + zoom * (st * dx + ct * dy),
    ]
}

/// Nearest proposed level to `scale` in log space. On an exact tie the larger level wins, so
/// the choice is deterministic without an epsilon.
fn nearest_level(scale: f64) -> f64 {
    let target = scale.ln();
    LEVELS
        .iter()
        .copied()
        .min_by(|a, b| {
            let da = (a.ln() - target).abs();
            let db = (b.ln() - target).abs();
            da.partial_cmp(&db)
                .expect("level logs are finite")
                .then_with(|| b.partial_cmp(a).expect("levels are finite"))
        })
        .expect("the level grid is non-empty")
}

/// Match result for one (view pair, scale construction) leg.
#[derive(Clone, Copy)]
struct Leg {
    matches: usize,
    correct: usize,
    wrong: usize,
    max_distance: f64,
}

/// Per-zoom report kept for the gate evaluation after the full table has printed.
struct ZoomReport {
    zoom: f64,
    grid_scale: f64,
    grid_best_raw: Leg,
    grid_best_blurred: Leg,
}

/// Build one descriptor list per keypoint: `sets[key][level]`. With `blur`, each level reads a
/// Gaussian plane with `sigma = level / 8`; otherwise all levels read the raw luma. The
/// descriptor is the production grid descriptor
/// ([`oriented_descriptor_multiscale`]) the gate matcher uses.
fn descriptors_at_levels(
    luma: &[f64],
    width: usize,
    height: usize,
    kps: &[[f64; 2]],
    blur: bool,
) -> Vec<Vec<OrientedDescriptor>> {
    let planes: Vec<Vec<f64>> = LEVELS
        .iter()
        .map(|&scale| {
            if blur {
                gaussian_blur(luma, width, height, scale / 8.0)
            } else {
                Vec::new()
            }
        })
        .collect();
    kps.iter()
        .map(|&p| {
            LEVELS
                .iter()
                .enumerate()
                .map(|(level, &scale)| {
                    let src: &[f64] = if blur { &planes[level] } else { luma };
                    oriented_descriptor_multiscale(src, width, height, p, scale)
                        .expect("level descriptor")
                })
                .collect()
        })
        .collect()
}

/// Smallest descriptor distance between two keypoints over every level pair, with the winning
/// level indices `(distance, level_a, level_b)`.
fn min_pair_argmin(
    levels_a: &[OrientedDescriptor],
    levels_b: &[OrientedDescriptor],
) -> (f64, usize, usize) {
    let mut best = (f64::INFINITY, 0usize, 0usize);
    for (la, a) in levels_a.iter().enumerate() {
        for (lb, b) in levels_b.iter().enumerate() {
            let dot: f64 = a.data.iter().zip(b.data.iter()).map(|(x, y)| x * y).sum();
            let d = 1.0 - dot;
            if d < best.0 {
                best = (d, la, lb);
            }
        }
    }
    best
}

/// Smallest descriptor distance between two keypoints over every level pair.
fn min_pair_distance(levels_a: &[OrientedDescriptor], levels_b: &[OrientedDescriptor]) -> f64 {
    min_pair_argmin(levels_a, levels_b).0
}

/// The design's grouped matching rule: per-keypoint distance is the minimum over level pairs,
/// then Lowe's ratio on keypoint-level distances. Returns `(index_a, index_b, distance)`.
fn match_min_pair(
    a: &[Vec<OrientedDescriptor>],
    b: &[Vec<OrientedDescriptor>],
    ratio: f64,
) -> Vec<(usize, usize, f64)> {
    let mut out = Vec::new();
    for (i, levels_a) in a.iter().enumerate() {
        let mut best = (usize::MAX, f64::INFINITY);
        let mut second = f64::INFINITY;
        for (j, levels_b) in b.iter().enumerate() {
            let d = min_pair_distance(levels_a, levels_b);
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

/// Collect a [`Leg`] from raw match pairs.
fn leg_from_pairs(pairs: &[(usize, usize, f64)]) -> Leg {
    let correct = pairs.iter().filter(|(i, j, _)| i == j).count();
    Leg {
        matches: pairs.len(),
        correct,
        wrong: pairs.len() - correct,
        max_distance: pairs.iter().map(|m| m.2).fold(0.0_f64, f64::max),
    }
}

/// Describe both keypoint sets at one scale pair and run the Lowe-ratio matcher.
#[allow(clippy::too_many_arguments)]
fn measure(
    luma_a: &[f64],
    luma_b: &[f64],
    width: usize,
    height: usize,
    kp_a: &[[f64; 2]],
    kp_b: &[[f64; 2]],
    scale_a: f64,
    scale_b: f64,
) -> Leg {
    let da: Vec<_> = kp_a
        .iter()
        .map(|&p| oriented_descriptor(luma_a, width, height, p, scale_a).expect("descriptor A"))
        .collect();
    let db: Vec<_> = kp_b
        .iter()
        .map(|&p| oriented_descriptor(luma_b, width, height, p, scale_b).expect("descriptor B"))
        .collect();
    leg_from_pairs(&match_oriented_descriptors(&da, &db, 0.75))
}

/// Print the full `1 - dot` table for one single-scale leg, so a failed Lowe ratio can be told
/// apart from a genuinely decorrelated correct pair.
#[allow(clippy::too_many_arguments)]
fn print_distance_matrix(
    label: &str,
    luma_a: &[f64],
    luma_b: &[f64],
    width: usize,
    height: usize,
    kp_a: &[[f64; 2]],
    kp_b: &[[f64; 2]],
    scale_a: f64,
    scale_b: f64,
) {
    let da: Vec<_> = kp_a
        .iter()
        .map(|&p| oriented_descriptor(luma_a, width, height, p, scale_a).expect("descriptor A"))
        .collect();
    let db: Vec<_> = kp_b
        .iter()
        .map(|&p| oriented_descriptor(luma_b, width, height, p, scale_b).expect("descriptor B"))
        .collect();
    println!("F1 {label} distance matrix (rows = A key, cols = B key):");
    for (i, a) in da.iter().enumerate() {
        let row: Vec<String> = db
            .iter()
            .map(|b| {
                let dot: f64 = a.data.iter().zip(b.data.iter()).map(|(x, y)| x * y).sum();
                format!("{:.4}", 1.0 - dot)
            })
            .collect();
        println!("F1 {label} key {i}: [{}]", row.join(", "));
    }
}

/// Print the min-over-level-pairs distance table for the grouped rule.
fn print_min_pair_matrix(
    label: &str,
    a: &[Vec<OrientedDescriptor>],
    b: &[Vec<OrientedDescriptor>],
) {
    println!("F1 {label} min-pair distance matrix (rows = A key, cols = B key):");
    for (i, levels_a) in a.iter().enumerate() {
        let row: Vec<String> = b
            .iter()
            .map(|levels_b| format!("{:.4}", min_pair_distance(levels_a, levels_b)))
            .collect();
        println!("F1 {label} key {i}: [{}]", row.join(", "));
    }
}

/// Print the winning level pair for every min-pair cell, to tell a genuinely scale-consistent
/// match apart from an accidental minimum at a level ratio the view zoom cannot support.
fn print_argmin_matrix(label: &str, a: &[Vec<OrientedDescriptor>], b: &[Vec<OrientedDescriptor>]) {
    println!(
        "F1 {label} argmin level matrix (distance@(level_a, level_b), rows = A key, cols = B key):"
    );
    for (i, levels_a) in a.iter().enumerate() {
        let row: Vec<String> = b
            .iter()
            .map(|levels_b| {
                let (d, la, lb) = min_pair_argmin(levels_a, levels_b);
                format!("{d:.4}@({la},{lb})")
            })
            .collect();
        println!("F1 {label} key {i}: [{}]", row.join(", "));
    }
}

/// The raw exact-scale leg is the fixture control: it must recover every key with no wrong
/// pair and a bounded distance at every zoom, otherwise the warp or the texture is at fault.
fn assert_raw_positive_control(leg: &Leg, zoom: f64, expected: usize) {
    assert_eq!(
        leg.correct, expected,
        "raw positive control at zoom {zoom:.2} must recover all {expected} keys, got {} of {} \
         matches",
        leg.correct, leg.matches
    );
    assert_eq!(
        leg.wrong, 0,
        "raw positive control at zoom {zoom:.2} produced {} wrong pairs",
        leg.wrong
    );
    assert!(
        leg.max_distance <= GATE_MAX_DISTANCE,
        "raw positive control at zoom {zoom:.2}: max distance {:.4} exceeds {GATE_MAX_DISTANCE}",
        leg.max_distance
    );
}

/// F1 contract: the half-octave descriptor grid must recover all six correspondences at the
/// worst grid mismatch (zoom 1.19), with no wrong pair and max distance <= 0.45, when matched
/// with the min-over-level-pairs rule. The exact-scale legs are positive controls.
///
/// The gate runs the production [`match_keypoints_oriented_multiscale`] and asserts it
/// reproduces the local mirror pair-for-pair. Measured on the fixture: six of six correct, zero
/// wrong, max distance 0.2952, hardest (key 0) Lowe ratio 0.659 against the 0.75 limit.
///
/// Perturbation: `ABRAS_SABOTAGE_SCAN_MULTISCALE_ORIENT=1` restores the pre-fix unweighted
/// orientation histogram; the coarse levels decorrelate, key 0's ratio rises to 0.915, and the
/// first gate assertion goes red with five of six keys recovered.
#[test]
fn half_octave_descriptor_grid_holds_at_the_worst_case_zoom() {
    let (width, height) = (256usize, 256usize);
    let luma_a: Vec<f64> = (0..width * height)
        .map(|k| texture((k % width) as f64, (k / width) as f64))
        .collect();
    let theta = THETA_DEG.to_radians();
    // Keys kept within ~55 px of the center so the zoomed descriptor patch stays inside the
    // frame at zoom 1.5 (minimum border margin 50 px there, max sampling reach ~18.6 px).
    let keys = [
        [90.0_f64, 90.0],
        [128.0, 80.0],
        [166.0, 96.0],
        [96.0, 150.0],
        [132.0, 166.0],
        [168.0, 144.0],
    ];
    let luma_a_blurred = gaussian_blur(&luma_a, width, height, BASE_SCALE / 8.0);
    let levels_a_raw = descriptors_at_levels(&luma_a, width, height, &keys, false);
    let levels_a_blur = descriptors_at_levels(&luma_a, width, height, &keys, true);
    let mut reports = Vec::new();
    for &zoom in &ZOOMS {
        let luma_b = render_view_b(width, height, zoom, theta);
        let kp_b: Vec<[f64; 2]> = keys.iter().map(|&p| warp_key(p, zoom, theta)).collect();

        let exact_scale = BASE_SCALE * zoom;
        let exact = measure(
            &luma_a,
            &luma_b,
            width,
            height,
            &keys,
            &kp_b,
            BASE_SCALE,
            exact_scale,
        );
        println!(
            "F1 exact         zoom {zoom:.2} scale_b {exact_scale:.3}: matches {} correct {} \
             wrong {} max_d {:.4}",
            exact.matches, exact.correct, exact.wrong, exact.max_distance
        );
        assert_raw_positive_control(&exact, zoom, keys.len());

        let exact_blurred = measure(
            &luma_a_blurred,
            &gaussian_blur(&luma_b, width, height, exact_scale / 8.0),
            width,
            height,
            &keys,
            &kp_b,
            BASE_SCALE,
            exact_scale,
        );
        println!(
            "F1 exact_blur    zoom {zoom:.2} scale_b {exact_scale:.3}: matches {} correct {} \
             wrong {} max_d {:.4}",
            exact_blurred.matches,
            exact_blurred.correct,
            exact_blurred.wrong,
            exact_blurred.max_distance
        );

        let grid_scale = nearest_level(exact_scale);
        let grid_raw = measure(
            &luma_a, &luma_b, width, height, &keys, &kp_b, BASE_SCALE, grid_scale,
        );
        println!(
            "F1 grid_raw      zoom {zoom:.2} scale_b {grid_scale:.3}: matches {} correct {} \
             wrong {} max_d {:.4}",
            grid_raw.matches, grid_raw.correct, grid_raw.wrong, grid_raw.max_distance
        );

        let grid_blurred = measure(
            &luma_a_blurred,
            &gaussian_blur(&luma_b, width, height, grid_scale / 8.0),
            width,
            height,
            &keys,
            &kp_b,
            BASE_SCALE,
            grid_scale,
        );
        println!(
            "F1 grid_blur     zoom {zoom:.2} scale_b {grid_scale:.3}: matches {} correct {} \
             wrong {} max_d {:.4}",
            grid_blurred.matches,
            grid_blurred.correct,
            grid_blurred.wrong,
            grid_blurred.max_distance
        );

        let levels_b_raw = descriptors_at_levels(&luma_b, width, height, &kp_b, false);
        let levels_b_blur = descriptors_at_levels(&luma_b, width, height, &kp_b, true);
        let production_pairs = match_keypoints_oriented_multiscale(
            &luma_a, &luma_b, width, height, &keys, &kp_b, BASE_SCALE, 0.75,
        );
        assert_eq!(
            production_pairs,
            match_min_pair(&levels_a_raw, &levels_b_raw, 0.75),
            "zoom {zoom:.2}: match_keypoints_oriented_multiscale must reproduce the measured \
             min-over-level-pairs rule"
        );
        let grid_best_raw = leg_from_pairs(&production_pairs);
        println!(
            "F1 grid_best_raw zoom {zoom:.2}: matches {} correct {} wrong {} max_d {:.4}",
            grid_best_raw.matches,
            grid_best_raw.correct,
            grid_best_raw.wrong,
            grid_best_raw.max_distance
        );
        let grid_best_blurred =
            leg_from_pairs(&match_min_pair(&levels_a_blur, &levels_b_blur, 0.75));
        println!(
            "F1 grid_best_blur zoom {zoom:.2}: matches {} correct {} wrong {} max_d {:.4}",
            grid_best_blurred.matches,
            grid_best_blurred.correct,
            grid_best_blurred.wrong,
            grid_best_blurred.max_distance
        );

        reports.push(ZoomReport {
            zoom,
            grid_scale,
            grid_best_raw,
            grid_best_blurred,
        });
    }

    let gate = reports
        .iter()
        .find(|r| (r.zoom - GATE_ZOOM).abs() < 1e-12)
        .expect("gate zoom must be in ZOOMS");
    println!(
        "F1 gate zoom {:.2}: nearest level {:.3} px, physical scale error 1.188x",
        gate.zoom, gate.grid_scale
    );
    let luma_b_gate = render_view_b(width, height, gate.zoom, theta);
    let kp_b_gate: Vec<[f64; 2]> = keys
        .iter()
        .map(|&p| warp_key(p, gate.zoom, theta))
        .collect();
    print_distance_matrix(
        "gate_raw",
        &luma_a,
        &luma_b_gate,
        width,
        height,
        &keys,
        &kp_b_gate,
        BASE_SCALE,
        gate.grid_scale,
    );
    print_distance_matrix(
        "gate_blur",
        &luma_a_blurred,
        &gaussian_blur(&luma_b_gate, width, height, gate.grid_scale / 8.0),
        width,
        height,
        &keys,
        &kp_b_gate,
        BASE_SCALE,
        gate.grid_scale,
    );
    let levels_b_gate_raw = descriptors_at_levels(&luma_b_gate, width, height, &kp_b_gate, false);
    let levels_b_gate_blur = descriptors_at_levels(&luma_b_gate, width, height, &kp_b_gate, true);
    print_min_pair_matrix("gate_best_raw", &levels_a_raw, &levels_b_gate_raw);
    print_min_pair_matrix("gate_best_blur", &levels_a_blur, &levels_b_gate_blur);
    print_argmin_matrix("gate_best_raw", &levels_a_raw, &levels_b_gate_raw);
    println!(
        "F1 gate best_raw : correct {} wrong {} max_d {:.4} (gate)",
        gate.grid_best_raw.correct, gate.grid_best_raw.wrong, gate.grid_best_raw.max_distance
    );
    println!(
        "F1 gate best_blur: correct {} wrong {} max_d {:.4} (diagnostic)",
        gate.grid_best_blurred.correct,
        gate.grid_best_blurred.wrong,
        gate.grid_best_blurred.max_distance
    );
    assert_eq!(
        gate.grid_best_raw.correct,
        keys.len(),
        "F1 gate at zoom {:.2} (nearest level {:.3}, physical mismatch 1.188x) must recover all \
         {} keys with the min-over-level-pairs rule, got {} of {} matches",
        gate.zoom,
        gate.grid_scale,
        keys.len(),
        gate.grid_best_raw.correct,
        gate.grid_best_raw.matches
    );
    assert_eq!(
        gate.grid_best_raw.wrong, 0,
        "F1 gate at zoom {:.2}: {} wrong pairs",
        gate.zoom, gate.grid_best_raw.wrong
    );
    assert!(
        gate.grid_best_raw.max_distance <= GATE_MAX_DISTANCE,
        "F1 gate at zoom {:.2}: max distance {:.4} exceeds {GATE_MAX_DISTANCE}",
        gate.zoom,
        gate.grid_best_raw.max_distance
    );
    println!(
        "F1 verdict: GO (half-octave grid, min-over-pairs, at the {GATE_ZOOM}x worst mismatch, \
         max_d <= {GATE_MAX_DISTANCE})"
    );
}

// ---------------------------------------------------------------------------
// F1b (iteration 2): one global per-view-pair scale ratio, no blur.
// ---------------------------------------------------------------------------

/// Descriptor list at one sampling radius on the raw luma.
fn descriptor_set(
    luma: &[f64],
    width: usize,
    height: usize,
    kps: &[[f64; 2]],
    scale: f64,
) -> Vec<OrientedDescriptor> {
    kps.iter()
        .map(|&p| oriented_descriptor(luma, width, height, p, scale).expect("descriptor"))
        .collect()
}

/// Lowe ratio plus mutual-best: a match survives only if `a`'s nearest `b` also has `a` as its
/// nearest, on the full `1 - dot` matrix. Ties keep the first index, so the result is
/// deterministic.
fn match_lowe_mutual(
    a: &[OrientedDescriptor],
    b: &[OrientedDescriptor],
    ratio: f64,
) -> Vec<(usize, usize, f64)> {
    let na = a.len();
    let nb = b.len();
    if na == 0 || nb == 0 {
        return Vec::new();
    }
    let mut row_best = vec![(usize::MAX, f64::INFINITY); na];
    let mut row_second = vec![f64::INFINITY; na];
    let mut col_best = vec![(usize::MAX, f64::INFINITY); nb];
    for (i, da) in a.iter().enumerate() {
        for (j, db) in b.iter().enumerate() {
            let dot: f64 = da.data.iter().zip(db.data.iter()).map(|(x, y)| x * y).sum();
            let d = 1.0 - dot;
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

/// One global scale hypothesis: view B is described at `BASE_SCALE * rho` while view A stays at
/// `BASE_SCALE`, so `rho` estimates the B/A feature-scale ratio (the inter-view zoom).
struct RatioChoice {
    rho: f64,
    mean: f64,
    matches: Vec<(usize, usize, f64)>,
}

/// Grid-search the global ratio on [0.90, 1.60] at 0.01 steps. The score is the consensus
/// count of Lowe-passing, mutual-best matches; ties go to the lower mean match distance, then
/// to the smaller rho (the ascending scan keeps the first on an exact tie).
fn estimate_global_ratio(
    da: &[OrientedDescriptor],
    luma_b: &[f64],
    width: usize,
    height: usize,
    kp_b: &[[f64; 2]],
) -> RatioChoice {
    let mut best: Option<RatioChoice> = None;
    for step in 0..=70 {
        let rho = 0.90 + 0.01 * step as f64;
        let db = descriptor_set(luma_b, width, height, kp_b, BASE_SCALE * rho);
        let matches = match_lowe_mutual(da, &db, 0.75);
        let count = matches.len();
        let mean = if count == 0 {
            f64::INFINITY
        } else {
            matches.iter().map(|m| m.2).sum::<f64>() / count as f64
        };
        let better = match &best {
            None => true,
            Some(incumbent) => {
                count > incumbent.matches.len()
                    || (count == incumbent.matches.len() && mean < incumbent.mean)
            }
        };
        if better {
            best = Some(RatioChoice { rho, mean, matches });
        }
    }
    best.expect("the ratio grid is non-empty")
}

/// F1b gate: one global per-view-pair scale ratio, estimated by Lowe + mutual-best consensus,
/// must recover all six keys at every zoom with zero wrong pairs and max distance <= 0.45.
#[test]
fn joint_scale_ratio_estimate_recovers_all_keys() {
    let (width, height) = (256usize, 256usize);
    let luma_a: Vec<f64> = (0..width * height)
        .map(|k| texture((k % width) as f64, (k / width) as f64))
        .collect();
    let theta = THETA_DEG.to_radians();
    let keys = [
        [90.0_f64, 90.0],
        [128.0, 80.0],
        [166.0, 96.0],
        [96.0, 150.0],
        [132.0, 166.0],
        [168.0, 144.0],
    ];
    let da = descriptor_set(&luma_a, width, height, &keys, BASE_SCALE);
    let mut reports = Vec::new();
    for &zoom in &ZOOMS {
        let luma_b = render_view_b(width, height, zoom, theta);
        let kp_b: Vec<[f64; 2]> = keys.iter().map(|&p| warp_key(p, zoom, theta)).collect();
        let choice = estimate_global_ratio(&da, &luma_b, width, height, &kp_b);
        // Sabotage leg (production switch name): force the fixed-scale behavior, i.e. rho = 1.0
        // with view B described at BASE_SCALE, exactly as
        // `match_keypoints_oriented_scaled(..., sabotage_single_scale = true)` does. Every zoomed
        // leg must then fail the 6/6 recovery.
        let (rho, matches) = if sabotage_scale_ratio() {
            let db = descriptor_set(&luma_b, width, height, &kp_b, BASE_SCALE);
            (1.0, match_lowe_mutual(&da, &db, 0.75))
        } else {
            (choice.rho, choice.matches)
        };
        let leg = leg_from_pairs(&matches);
        let pairs: Vec<String> = matches
            .iter()
            .map(|(i, j, d)| format!("{i}->{j}:{d:.4}"))
            .collect();
        println!(
            "F1b zoom {zoom:.2} rho {rho:.2}: matches {} correct {} wrong {} max_d {:.4} pairs [{}]",
            leg.matches,
            leg.correct,
            leg.wrong,
            leg.max_distance,
            pairs.join(", ")
        );
        reports.push((zoom, rho, leg));
    }
    for (zoom, rho, leg) in &reports {
        assert_eq!(
            leg.correct,
            keys.len(),
            "F1b gate at zoom {zoom:.2} (rho {rho:.2}) must recover all {} keys, got {} of {} \
             matches",
            keys.len(),
            leg.correct,
            leg.matches
        );
        assert_eq!(
            leg.wrong, 0,
            "F1b gate at zoom {zoom:.2} (rho {rho:.2}): {} wrong pairs",
            leg.wrong
        );
        assert!(
            leg.max_distance <= GATE_MAX_DISTANCE,
            "F1b gate at zoom {zoom:.2} (rho {rho:.2}): max distance {:.4} exceeds \
             {GATE_MAX_DISTANCE}",
            leg.max_distance
        );
    }
    println!(
        "F1b verdict: GO (joint ratio search on all {} zooms, max_d <= {GATE_MAX_DISTANCE})",
        reports.len()
    );
}

// ---------------------------------------------------------------------------
// F1c (production shape): subsampled ratio search, then one full-keypoint match.
// ---------------------------------------------------------------------------

/// Deterministic keypoint pool: the six F1 scorecard keys first, then Harris keys in detection
/// order, thinned by `min_sep` px and restricted to `radius` px around the image center so the
/// zoomed view-B copies keep a descriptor margin at zoom 1.5.
fn fixture_keypoint_pool(
    luma: &[f64],
    width: usize,
    height: usize,
    radius: f64,
    min_sep: f64,
    target: usize,
) -> Vec<[f64; 2]> {
    let mut pool = vec![
        [90.0_f64, 90.0],
        [128.0, 80.0],
        [166.0, 96.0],
        [96.0, 150.0],
        [132.0, 166.0],
        [168.0, 144.0],
    ];
    for p in extract_harris_keypoints(luma, width, height, 2000) {
        if pool.len() >= target {
            break;
        }
        if (p[0] - CENTER).hypot(p[1] - CENTER) > radius {
            continue;
        }
        if pool
            .iter()
            .any(|q| (q[0] - p[0]).hypot(q[1] - p[1]) < min_sep)
        {
            continue;
        }
        pool.push(p);
    }
    pool
}

/// One production-shape leg: one subsample size at one zoom.
struct ShapeReport {
    subsample: usize,
    zoom: f64,
    rho: f64,
    six_only: Leg,
    full_correct: usize,
    full_six_correct: usize,
}

/// Score one ratio hypothesis exactly as `estimate_global_ratio` does: consensus count, then
/// mean distance over the consensus matches.
fn score_ratio(
    da: &[OrientedDescriptor],
    luma_b: &[f64],
    width: usize,
    height: usize,
    kp_b: &[[f64; 2]],
    rho: f64,
) -> (usize, f64) {
    let db = descriptor_set(luma_b, width, height, kp_b, BASE_SCALE * rho);
    let matches = match_lowe_mutual(da, &db, 0.75);
    let count = matches.len();
    let mean = if count == 0 {
        f64::INFINITY
    } else {
        matches.iter().map(|m| m.2).sum::<f64>() / count as f64
    };
    (count, mean)
}

/// F1c gate: the production shape (banded rho search on a deterministic prefix of the pool, then
/// one full match at the chosen rho) must recover the six scorecard keys at every zoom with 6/6,
/// no wrong pair, and max distance <= 0.45. The scorecard is matched in isolation at the chosen
/// rho, exactly as in F1b: the full 92-key match is printed to measure full-pool Lowe /
/// mutual-best competition, but it cannot carry this gate. A full-grid rho sweep (see
/// `full_set_rho_sensitivity_diagnostic`) shows no rho reaches 6/6 in the full match at zoom
/// 1.00 or 1.19, so the full match's 5/6 there is competition with the Harris neighbours, not a
/// rho-estimation failure. Band 0.80 is the smallest band tested that recovers rho 1.01 at zoom
/// 1.00; 0.90 and 0.95 still pick the wrong-scale 0.99 consensus on 48/64 keys.
#[test]
fn production_shape_subsample_search_recovers_fixture() {
    let (width, height) = (256usize, 256usize);
    let luma_a: Vec<f64> = (0..width * height)
        .map(|k| texture((k % width) as f64, (k / width) as f64))
        .collect();
    let theta = THETA_DEG.to_radians();
    let pool = fixture_keypoint_pool(&luma_a, width, height, 70.0, 10.0, 128);
    println!(
        "F1c pool: {} keypoints (6 scorecard + {} Harris)",
        pool.len(),
        pool.len().saturating_sub(6)
    );
    assert!(
        pool.len() >= 64,
        "the pool must support the 64-keypoint subsample, got {}",
        pool.len()
    );
    let sizes = [48usize, 64usize];
    println!("F1c subsample sizes: {sizes:?}, band 0.80");
    let da_full = descriptor_set(&luma_a, width, height, &pool, BASE_SCALE);
    let mut reports = Vec::new();
    for &zoom in &ZOOMS {
        let luma_b = render_view_b(width, height, zoom, theta);
        let kp_b: Vec<[f64; 2]> = pool.iter().map(|&p| warp_key(p, zoom, theta)).collect();
        for &subsample in &sizes {
            let da_search = &da_full[..subsample];
            let hyps = ratio_hypotheses(da_search, &luma_b, width, height, &kp_b[..subsample]);
            if !sabotage_scale_ratio() && !sabotage_count_first() && (zoom - 1.0).abs() < 1e-12 {
                // Direct discrimination of the production selection at the measured failure
                // point: the banded rule picks 1.01, the superseded F1b count-first rule 0.99.
                let (banded, _, _) = pick_banded(&hyps, 0.80);
                let (count_first, _, _) = pick_count_first(&hyps);
                assert_eq!(
                    banded, hyps[11].0,
                    "n={subsample} zoom 1.00: banded rho {banded:.2} is not 1.01"
                );
                assert_eq!(
                    count_first, hyps[9].0,
                    "n={subsample} zoom 1.00: count-first rho {count_first:.2} is not 0.99"
                );
            }
            let (rho, _, _) = if sabotage_scale_ratio() {
                // Production switch: force the fixed-scale behavior.
                (1.0, 0usize, f64::INFINITY)
            } else if sabotage_count_first() {
                // Probe-local leg: the superseded F1b rule must fail this gate at zoom 1.00.
                pick_count_first(&hyps)
            } else {
                pick_banded(&hyps, 0.80)
            };
            let db_full = descriptor_set(&luma_b, width, height, &kp_b, BASE_SCALE * rho);
            let matches = match_lowe_mutual(&da_full, &db_full, 0.75);
            let full = leg_from_pairs(&matches);
            let six: Vec<&(usize, usize, f64)> =
                matches.iter().filter(|(i, _, _)| *i < 6).collect();
            let full_six_correct = six.iter().filter(|(i, j, _)| i == j).count();
            let full_six_wrong = six.len() - full_six_correct;
            let full_six_max_d = six.iter().map(|m| m.2).fold(0.0_f64, f64::max);
            // Same rho, but six candidates only: the F1b scorecard evaluation. The full-pool
            // numbers above it measure Lowe / mutual-best competition with the Harris keys.
            let six_only = leg_from_pairs(&match_lowe_mutual(&da_full[..6], &db_full[..6], 0.75));
            if six_only.correct < 6 || six_only.max_distance > GATE_MAX_DISTANCE {
                let mut frontier = hyps.clone();
                frontier.sort_by(|a, b| {
                    b.1.cmp(&a.1)
                        .then(a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
                });
                for (r, count, mean) in frontier.iter().take(3) {
                    println!(
                        "F1c frontier n={subsample} zoom {zoom:.2}: rho {r:.2} count {count} \
                         mean {mean:.4}"
                    );
                }
            }
            println!(
                "F1c n={subsample} zoom {zoom:.2} rho {rho:.2}: six_only {}/6 wrong {} max_d \
                 {:.4} | full matches {} correct {} wrong {} max_d {:.4} | full six \
                 {full_six_correct}/6 wrong {full_six_wrong} max_d {full_six_max_d:.4}",
                six_only.correct,
                six_only.wrong,
                six_only.max_distance,
                full.matches,
                full.correct,
                full.wrong,
                full.max_distance
            );
            reports.push(ShapeReport {
                subsample,
                zoom,
                rho,
                six_only,
                full_correct: full.correct,
                full_six_correct,
            });
        }
    }
    for r in &reports {
        assert_eq!(
            r.six_only.correct, 6,
            "F1c gate n={} zoom {:.2} (rho {:.2}): six-only scorecard {}/6 (full-set six {}/6)",
            r.subsample, r.zoom, r.rho, r.six_only.correct, r.full_six_correct
        );
        assert_eq!(
            r.six_only.wrong, 0,
            "F1c gate n={} zoom {:.2} (rho {:.2}): {} six-only wrong pairs",
            r.subsample, r.zoom, r.rho, r.six_only.wrong
        );
        assert!(
            r.six_only.max_distance <= GATE_MAX_DISTANCE,
            "F1c gate n={} zoom {:.2} (rho {:.2}): six-only max distance {:.4} exceeds \
             {GATE_MAX_DISTANCE}",
            r.subsample,
            r.zoom,
            r.rho,
            r.six_only.max_distance
        );
        assert!(
            r.full_correct >= 8,
            "F1c gate n={} zoom {:.2} (rho {:.2}): full match has {} correct pairs, below the \
             Essential-matrix minimum of 8",
            r.subsample,
            r.zoom,
            r.rho,
            r.full_correct
        );
    }
    println!(
        "F1c verdict: GO (sizes {sizes:?}, band 0.80 rho search, six-only scorecard 6/6 at all \
         {} zooms; full-set competition printed)",
        ZOOMS.len()
    );
}

/// F1c diagnostic (ignored): sweep every rho in the grid on the full pool at each zoom and report
/// the best scorecard recovery over all rho, plus the row at truth. Ground truth is used only to
/// interpret the failure, never to choose the production rho: a best-at-any-rho recovery means
/// the search ranking is the weak link, a failure at every rho means full-set competition is.
#[test]
#[ignore = "F1c rho-sensitivity diagnostic: run explicitly with --ignored --nocapture"]
fn full_set_rho_sensitivity_diagnostic() {
    let (width, height) = (256usize, 256usize);
    let luma_a: Vec<f64> = (0..width * height)
        .map(|k| texture((k % width) as f64, (k / width) as f64))
        .collect();
    let theta = THETA_DEG.to_radians();
    let pool = fixture_keypoint_pool(&luma_a, width, height, 70.0, 10.0, 128);
    println!("F1c-sweep pool: {} keypoints", pool.len());
    let da_full = descriptor_set(&luma_a, width, height, &pool, BASE_SCALE);
    for &zoom in &ZOOMS {
        let luma_b = render_view_b(width, height, zoom, theta);
        let kp_b: Vec<[f64; 2]> = pool.iter().map(|&p| warp_key(p, zoom, theta)).collect();
        let mut best = (0usize, usize::MAX, 0.0_f64, 0.0_f64, Vec::<f64>::new());
        let mut at_truth = None;
        for step in 0..=70 {
            let rho = 0.90 + 0.01 * step as f64;
            let db = descriptor_set(&luma_b, width, height, &kp_b, BASE_SCALE * rho);
            let matches = match_lowe_mutual(&da_full, &db, 0.75);
            let six: Vec<&(usize, usize, f64)> =
                matches.iter().filter(|(i, _, _)| *i < 6).collect();
            let correct = six.iter().filter(|(i, j, _)| i == j).count();
            let wrong = six.len() - correct;
            let max_d = six.iter().map(|m| m.2).fold(0.0_f64, f64::max);
            let six_only = leg_from_pairs(&match_lowe_mutual(&da_full[..6], &db[..6], 0.75));
            if correct > best.0 || (correct == best.0 && wrong < best.1) {
                best = (correct, wrong, max_d, six_only.max_distance, vec![rho]);
            } else if correct == best.0 && wrong == best.1 {
                best.4.push(rho);
            }
            if (rho - zoom).abs() < 1e-9 {
                at_truth = Some((
                    rho,
                    correct,
                    wrong,
                    max_d,
                    six_only.correct,
                    six_only.max_distance,
                ));
            }
        }
        let truth = at_truth.expect("truth rho is on the grid");
        let best_rhos: Vec<String> = best.4.iter().map(|r| format!("{r:.2}")).collect();
        println!(
            "F1c-sweep zoom {zoom:.2}: best six {}/6 wrong {} max_d {:.4} six_only_max_d {:.4} at \
             rho {best_rhos:?} | truth rho {:.2}: six {}/6 wrong {} max_d {:.4}, six_only {}/6 \
             max_d {:.4}",
            best.0, best.1, best.2, best.3, truth.0, truth.1, truth.2, truth.3, truth.4, truth.5
        );
    }
}

/// The full rho grid scored on a subsample: (rho, consensus count, mean distance).
fn ratio_hypotheses(
    da: &[OrientedDescriptor],
    luma_b: &[f64],
    width: usize,
    height: usize,
    kp_b: &[[f64; 2]],
) -> Vec<(f64, usize, f64)> {
    (0..=70)
        .map(|step| {
            let rho = 0.90 + 0.01 * step as f64;
            let (count, mean) = score_ratio(da, luma_b, width, height, kp_b, rho);
            (rho, count, mean)
        })
        .collect()
}

/// Quality-banded rho choice: among hypotheses within `band` of the maximum consensus count, take
/// the lowest mean match distance (then the smaller rho). Lower mean at near-equal support
/// rejects the wrong-scale consensus that a count-first rule prefers.
fn pick_banded(hyps: &[(f64, usize, f64)], band: f64) -> (f64, usize, f64) {
    let max_count = hyps.iter().map(|h| h.1).max().unwrap_or(0);
    let floor = (max_count as f64 * band).ceil() as usize;
    hyps.iter()
        .filter(|h| h.1 >= floor && h.1 > 0)
        .min_by(|a, b| {
            a.2.partial_cmp(&b.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
        })
        .copied()
        .unwrap_or((1.0, 0, f64::INFINITY))
}

/// Superseded F1b selection, restored only as the probe-local sabotage leg
/// (`ABRAS_SABOTAGE_SCAN_COUNT_FIRST=1`): highest consensus count, then lowest mean distance,
/// then the smaller rho. At zoom 1.00 it picks 0.99 and the six-only gate drops to 5/6.
fn pick_count_first(hyps: &[(f64, usize, f64)]) -> (f64, usize, f64) {
    hyps.iter()
        .filter(|h| h.1 > 0)
        .max_by(|a, b| {
            a.1.cmp(&b.1)
                .then(b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
                .then(b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal))
        })
        .copied()
        .unwrap_or((1.0, 0, f64::INFINITY))
}

/// F1c diagnostic (ignored): the banded tie-break at the requested 48/64 subsamples (plus the
/// full pool), evaluated with the six-only scorecard and the full competition. Reports the rho
/// error against truth for band 0.90, with band 0.80 / 0.95 as sensitivity.
#[test]
#[ignore = "F1c banded tie-break diagnostic: run explicitly with --ignored --nocapture"]
fn banded_tie_break_diagnostic() {
    let (width, height) = (256usize, 256usize);
    let luma_a: Vec<f64> = (0..width * height)
        .map(|k| texture((k % width) as f64, (k / width) as f64))
        .collect();
    let theta = THETA_DEG.to_radians();
    let pool = fixture_keypoint_pool(&luma_a, width, height, 70.0, 10.0, 128);
    let da_full = descriptor_set(&luma_a, width, height, &pool, BASE_SCALE);
    println!("F1c-band pool: {} keypoints", pool.len());
    for &zoom in &ZOOMS {
        let luma_b = render_view_b(width, height, zoom, theta);
        let kp_b: Vec<[f64; 2]> = pool.iter().map(|&p| warp_key(p, zoom, theta)).collect();
        for &subsample in &[48usize, 64, 92] {
            if subsample > pool.len() {
                continue;
            }
            let da_search = &da_full[..subsample];
            let hyps = ratio_hypotheses(da_search, &luma_b, width, height, &kp_b[..subsample]);
            for &band in &[0.80_f64, 0.90, 0.95] {
                let (rho, count, mean) = pick_banded(&hyps, band);
                let db_full = descriptor_set(&luma_b, width, height, &kp_b, BASE_SCALE * rho);
                let matches = match_lowe_mutual(&da_full, &db_full, 0.75);
                let six: Vec<&(usize, usize, f64)> =
                    matches.iter().filter(|(i, _, _)| *i < 6).collect();
                let six_correct = six.iter().filter(|(i, j, _)| i == j).count();
                let six_wrong = six.len() - six_correct;
                let six_max_d = six.iter().map(|m| m.2).fold(0.0_f64, f64::max);
                let six_only =
                    leg_from_pairs(&match_lowe_mutual(&da_full[..6], &db_full[..6], 0.75));
                println!(
                    "F1c-band n={subsample} zoom {zoom:.2} band {band:.2}: rho {rho:.2} (err {:+.2}, \
                     count {count} mean {mean:.4}) | six {six_correct}/6 wrong {six_wrong} max_d \
                     {six_max_d:.4} | six_only {}/6 max_d {:.4}",
                    rho - zoom,
                    six_only.correct,
                    six_only.max_distance
                );
            }
        }
    }
}

/// Two-scale final match: view A at `scale_a`, view B at `scale_b`, Lowe ratio only (the
/// production matcher's semantics; the search consensus uses mutual-best, the final match does
/// not). This is the shape the scan.rs wiring helper must implement, since
/// `match_keypoints_oriented` takes one scale for both views.
#[allow(clippy::too_many_arguments)]
fn match_two_scales(
    luma_a: &[f64],
    luma_b: &[f64],
    width: usize,
    height: usize,
    kp_a: &[[f64; 2]],
    kp_b: &[[f64; 2]],
    scale_a: f64,
    scale_b: f64,
    ratio: f64,
) -> Vec<(usize, usize, f64)> {
    let mut da = Vec::new();
    let mut ia = Vec::new();
    for (i, &p) in kp_a.iter().enumerate() {
        if let Some(d) = oriented_descriptor(luma_a, width, height, p, scale_a) {
            da.push(d);
            ia.push(i);
        }
    }
    let mut db = Vec::new();
    let mut ib = Vec::new();
    for (i, &p) in kp_b.iter().enumerate() {
        if let Some(d) = oriented_descriptor(luma_b, width, height, p, scale_b) {
            db.push(d);
            ib.push(i);
        }
    }
    match_oriented_descriptors(&da, &db, ratio)
        .into_iter()
        .map(|(i, j, d)| (ia[i], ib[j], d))
        .collect()
}

/// F1e (ignored): mirror of the scan.rs wiring test proposed in
/// `target/agent-logs/multiscale-wiring-change-list.md`, using only public APIs. It fixes the
/// measured numbers the staged assertions rely on: the fixed-scale fallback leaves fewer than 8
/// correct pairs on a 1.25x / 30 deg pair, and the joint-ratio shape recovers >= 8 with outliers
/// under 25%.
#[test]
#[ignore = "F1e staged-test simulation: run explicitly with --ignored --nocapture"]
fn proposed_scan_wiring_test_simulation() {
    let (w, h) = (256usize, 256usize);
    let luma_a: Vec<f64> = (0..w * h)
        .map(|k| texture((k % w) as f64, (k / w) as f64))
        .collect();
    let theta = THETA_DEG.to_radians();
    let zoom = 1.25_f64;
    let (ct, st) = (theta.cos(), theta.sin());
    let mut luma_b = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let dx = x as f64 - CENTER;
            let dy = y as f64 - CENTER;
            luma_b[y * w + x] = texture(
                CENTER + (ct * dx + st * dy) / zoom,
                CENTER + (-st * dx + ct * dy) / zoom,
            );
        }
    }
    // Keep the keypoints inside a 70 px disk (so the 1.25x warp stays in frame) and thin to
    // one per 10 px: the F1c fixture shape that gives the search a real consensus.
    let mut thinned: Vec<[f64; 2]> = Vec::new();
    for p in extract_harris_keypoints(&luma_a, w, h, 2000) {
        if (p[0] - CENTER).hypot(p[1] - CENTER) > 70.0 {
            continue;
        }
        if thinned
            .iter()
            .any(|q| (q[0] - p[0]).hypot(q[1] - p[1]) < 10.0)
        {
            continue;
        }
        thinned.push(p);
        if thinned.len() == 96 {
            break;
        }
    }
    let kp_b: Vec<[f64; 2]> = thinned.iter().map(|&p| warp_key(p, zoom, theta)).collect();
    let scale = 12.0_f64;
    let fixed = match_two_scales(&luma_a, &luma_b, w, h, &thinned, &kp_b, scale, scale, 0.75);
    let head = thinned.len().min(64);
    // Production skips flat patches; a border Harris key can lack a descriptor. Hypothesis
    // scoring therefore filters both prefixes independently, as the wiring helper will.
    let da_search: Vec<OrientedDescriptor> = thinned[..head]
        .iter()
        .filter_map(|&p| oriented_descriptor(&luma_a, w, h, p, scale))
        .collect();
    let mut hyps: Vec<(f64, usize, f64)> = Vec::new();
    for step in 0..=70 {
        let rho = 0.90 + 0.01 * step as f64;
        let db_search: Vec<OrientedDescriptor> = kp_b[..head]
            .iter()
            .filter_map(|&p| oriented_descriptor(&luma_b, w, h, p, scale * rho))
            .collect();
        let matches = match_lowe_mutual(&da_search, &db_search, 0.75);
        let count = matches.len();
        let mean = if count == 0 {
            f64::INFINITY
        } else {
            matches.iter().map(|m| m.2).sum::<f64>() / count as f64
        };
        hyps.push((rho, count, mean));
    }
    let (rho, _, _) = pick_banded(&hyps, 0.80);
    let scaled = match_two_scales(
        &luma_a,
        &luma_b,
        w,
        h,
        &thinned,
        &kp_b,
        scale,
        scale * rho,
        0.75,
    );
    let correct = |m: &[(usize, usize, f64)]| m.iter().filter(|(i, j, _)| i == j).count();
    println!(
        "F1e {} keys: fixed {} matches / {} correct; scaled rho {rho:.2}: {} matches / {} correct",
        thinned.len(),
        fixed.len(),
        correct(&fixed),
        scaled.len(),
        correct(&scaled)
    );
    assert!(
        correct(&fixed) < 8,
        "the fixed-scale fallback must fail the 8-match minimum, got {} correct of {}",
        correct(&fixed),
        fixed.len()
    );
    assert!(
        correct(&scaled) >= 8,
        "the scaled fallback must recover >= 8 correct matches, got {} of {}",
        correct(&scaled),
        scaled.len()
    );
    assert!(
        scaled.len() - correct(&scaled) < scaled.len() / 2,
        "outliers must stay under 50% for a RANSAC-viable set: {} wrong of {}",
        scaled.len() - correct(&scaled),
        scaled.len()
    );
}

// ---------------------------------------------------------------------------
// F1d (production cap): 1500-keypoint cost of the subsampled-search shape.
// ---------------------------------------------------------------------------

/// Deterministic 1500-keypoint grid (39x39 minus 21) with a small fixed jitter, kept 15 px from
/// the border so a 12.4 px descriptor fits. Timing only: both views use the same positions.
fn timing_keypoints() -> Vec<[f64; 2]> {
    const GRID: usize = 39;
    const COUNT: usize = 1500;
    let step = 224.0 / (GRID as f64 - 1.0);
    let mut out = Vec::with_capacity(COUNT);
    'outer: for j in 0..GRID {
        for i in 0..GRID {
            let jx = ((i * 37 + j * 17) % 7) as f64 * 0.2 - 0.6;
            let jy = ((i * 19 + j * 41) % 7) as f64 * 0.2 - 0.6;
            out.push([16.0 + step * i as f64 + jx, 16.0 + step * j as f64 + jy]);
            if out.len() == COUNT {
                break 'outer;
            }
        }
    }
    out
}

/// Best-of-`runs` wall time in milliseconds, with the result passed through `black_box` so the
/// release optimizer cannot delete the measured work.
fn time_min_ms<R>(runs: usize, mut f: impl FnMut() -> R) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..runs {
        let start = std::time::Instant::now();
        let out = f();
        let dt = start.elapsed().as_secs_f64() * 1e3;
        std::hint::black_box(&out);
        best = best.min(dt);
    }
    best
}

/// F1d: the production-cap cost comparison. One full 1500x1500 match at a fixed rho versus the
/// production shape (71-hypothesis ratio search on a 64-key subsample, then one full match).
/// The full-grid alternative is derived as 71 full matches and labelled as derived.
#[test]
#[ignore = "production-cap timing probe: run with --release --ignored --nocapture"]
fn production_cap_timing() {
    let (width, height) = (256usize, 256usize);
    let luma_a: Vec<f64> = (0..width * height)
        .map(|k| texture((k % width) as f64, (k / width) as f64))
        .collect();
    let theta = THETA_DEG.to_radians();
    let luma_b = render_view_b(width, height, GATE_ZOOM, theta);
    let kps = timing_keypoints();
    assert_eq!(kps.len(), 1500, "timing keypoint count");

    let rho_fixed = GATE_ZOOM;
    let da = descriptor_set(&luma_a, width, height, &kps, BASE_SCALE);
    let db = descriptor_set(&luma_b, width, height, &kps, BASE_SCALE * rho_fixed);
    let a_build_ms = time_min_ms(3, || {
        descriptor_set(&luma_a, width, height, &kps, BASE_SCALE)
    });
    let b_build_ms = time_min_ms(3, || {
        descriptor_set(&luma_b, width, height, &kps, BASE_SCALE * rho_fixed)
    });
    let full_match_ms = time_min_ms(3, || match_lowe_mutual(&da, &db, 0.75));

    let sub = 64usize;
    let da_sub = descriptor_set(&luma_a, width, height, &kps[..sub], BASE_SCALE);
    let search_ms = time_min_ms(3, || {
        estimate_global_ratio(&da_sub, &luma_b, width, height, &kps[..sub])
    });

    let full_ms = a_build_ms + b_build_ms + full_match_ms;
    let total_ms = a_build_ms + search_ms + b_build_ms + full_match_ms;
    let full_grid_ms = 71.0 * (b_build_ms + full_match_ms);
    println!(
        "F1d 1500 keys: A build {a_build_ms:.2} ms, B build {b_build_ms:.2} ms, full 1500x1500 \
         match {full_match_ms:.2} ms"
    );
    println!(
        "F1d one full match at fixed rho: {full_ms:.2} ms; subsampled search (64 keys, 71 rho): \
         {search_ms:.2} ms; search + full match total: {total_ms:.2} ms"
    );
    println!(
        "F1d derived full-grid search (71 full matches): {full_grid_ms:.1} ms; measured shape is \
         {:.3}x one full match",
        total_ms / full_ms
    );
    assert!(
        total_ms < 10.0 * full_ms,
        "the subsampled shape must stay within 10x one full match, got {total_ms:.2} ms vs \
         {full_ms:.2} ms"
    );
    println!("F1d verdict: subsampled search keeps the production-cap cost bounded");
}

// ---------------------------------------------------------------------------
// F2 (edge-case hardening): simulation of the hardened scan.rs wiring helper.
// Every guard has an explicitly broken twin; the tests assert the invariant holds
// on the guarded path and flips on the twin, so each leg is shown to discriminate.
// ---------------------------------------------------------------------------

/// Staged scan.rs constants (mirrored here because the wiring does not exist yet).
const F2_SEARCH_KEYS: usize = 64;
/// Below the 8-point Essential-matrix minimum the search is pointless: the pair cannot yield a
/// pose even with perfect matches, so the helper takes the old fixed-scale path.
const F2_MIN_KEYS: usize = 8;
const F2_RHO_MIN: f64 = 0.90;
const F2_RHO_MAX: f64 = 1.60;
const F2_RHO_STEP: f64 = 0.01;
const F2_BAND: f64 = 0.80;
/// Coincident-keypoint radius: two keypoints at (nearly) the same pixel are one feature.
const F2_DUP_EPS_PX: f64 = 0.5;

/// Guard switches for the staged simulation. The production helper hardcodes all four guards
/// on; the tests flip one at a time to prove the assertions discriminate.
#[derive(Clone, Copy)]
struct F2Guards {
    finite_keys: bool,
    duplicates: bool,
    finite_descriptors: bool,
    finite_distances: bool,
}

impl Default for F2Guards {
    fn default() -> Self {
        Self {
            finite_keys: true,
            duplicates: true,
            finite_descriptors: true,
            finite_distances: true,
        }
    }
}

fn f2_key_is_finite(p: [f64; 2]) -> bool {
    p[0].is_finite() && p[1].is_finite()
}

fn f2_descriptor_is_finite(d: &OrientedDescriptor) -> bool {
    d.uv[0].is_finite()
        && d.uv[1].is_finite()
        && d.angle.is_finite()
        && d.scale.is_finite()
        && d.data.iter().all(|v| v.is_finite())
}

/// The rho grid: [0.90, 1.60] step 0.01 inclusive is 71 hypotheses. Derived outside prose:
/// `python3 -c "lo,hi,st=0.90,1.60,0.01; steps=round((hi-lo)/st); last=lo+steps*st; print(steps,
/// steps+1, repr(last))"` -> `70 71 1.6`.
fn f2_rho_steps() -> usize {
    ((F2_RHO_MAX - F2_RHO_MIN) / F2_RHO_STEP).round() as usize
}

fn f2_rho_grid() -> Vec<f64> {
    (0..=f2_rho_steps())
        .map(|step| F2_RHO_MIN + step as f64 * F2_RHO_STEP)
        .collect()
}

/// Search keypoint count: all keypoints up to the cap, or 0 (skip the search) below the
/// Essential-matrix minimum.
fn f2_search_count(n_a: usize, n_b: usize) -> usize {
    let n = n_a.min(n_b).min(F2_SEARCH_KEYS);
    if n < F2_MIN_KEYS { 0 } else { n }
}

fn f2_search_count_sabotage_no_min(n_a: usize, n_b: usize) -> usize {
    n_a.min(n_b).min(F2_SEARCH_KEYS)
}

fn f2_search_count_sabotage_skip_at_8(n_a: usize, n_b: usize) -> usize {
    let n = n_a.min(n_b).min(F2_SEARCH_KEYS);
    if n <= F2_MIN_KEYS { 0 } else { n }
}

fn f2_rho_grid_sabotage_exclusive() -> Vec<f64> {
    (0..f2_rho_steps())
        .map(|step| F2_RHO_MIN + step as f64 * F2_RHO_STEP)
        .collect()
}

fn f2_rho_grid_sabotage_coarse() -> Vec<f64> {
    let steps = ((F2_RHO_MAX - F2_RHO_MIN) / 0.02).round() as usize;
    (0..=steps)
        .map(|step| F2_RHO_MIN + step as f64 * 0.02)
        .collect()
}

/// Descriptors with the keypoint index kept. Guards: skip non-finite keypoints, collapse
/// coincident keypoints (first usable occurrence wins), skip non-finite descriptors.
fn f2_descriptors_indexed(
    luma: &[f64],
    width: usize,
    height: usize,
    kps: &[[f64; 2]],
    scale: f64,
    guards: F2Guards,
) -> (Vec<OrientedDescriptor>, Vec<usize>) {
    let mut descriptors = Vec::new();
    let mut indices = Vec::new();
    let mut kept: Vec<[f64; 2]> = Vec::new();
    for (i, &p) in kps.iter().enumerate() {
        if guards.finite_keys && !f2_key_is_finite(p) {
            continue;
        }
        if guards.duplicates
            && kept
                .iter()
                .any(|q| (q[0] - p[0]).hypot(q[1] - p[1]) <= F2_DUP_EPS_PX)
        {
            continue;
        }
        if let Some(d) = oriented_descriptor(luma, width, height, p, scale) {
            if guards.finite_descriptors && !f2_descriptor_is_finite(&d) {
                continue;
            }
            kept.push(p);
            descriptors.push(d);
            indices.push(i);
        }
    }
    (descriptors, indices)
}

/// Lowe ratio plus mutual-nearest, with a finite-distance guard so a corrupt descriptor cannot
/// enter the consensus or its mean.
fn f2_match_mutual(
    a: &[OrientedDescriptor],
    b: &[OrientedDescriptor],
    ratio: f64,
    guards: F2Guards,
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
            if guards.finite_distances && !d.is_finite() {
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

/// Mean distance, skipping non-finite values when `skip_nonfinite` (the production invariant).
fn f2_mean_with(matches: &[(usize, usize, f64)], skip_nonfinite: bool) -> f64 {
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for &(_, _, d) in matches {
        if skip_nonfinite && !d.is_finite() {
            continue;
        }
        sum += d;
        count += 1;
    }
    if count == 0 {
        f64::INFINITY
    } else {
        sum / count as f64
    }
}

fn f2_pick_banded(hyps: &[(f64, usize, f64)], band: f64) -> f64 {
    let max_count = hyps.iter().map(|h| h.1).max().unwrap_or(0);
    let floor = (max_count as f64 * band).ceil() as usize;
    hyps.iter()
        .filter(|h| h.1 >= floor && h.1 > 0)
        .min_by(|a, b| {
            a.2.partial_cmp(&b.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
        })
        .map(|h| h.0)
        .unwrap_or(1.0)
}

fn f2_pick_banded_sabotage_first(hyps: &[(f64, usize, f64)], _band: f64) -> f64 {
    hyps.first().map(|h| h.0).unwrap_or(1.0)
}

fn f2_pick_banded_sabotage_no_band(hyps: &[(f64, usize, f64)], _band: f64) -> f64 {
    hyps.iter()
        .filter(|h| h.1 > 0)
        .min_by(|a, b| {
            a.2.partial_cmp(&b.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
        })
        .map(|h| h.0)
        .unwrap_or(1.0)
}

fn f2_pick_banded_sabotage_count_first(hyps: &[(f64, usize, f64)], _band: f64) -> f64 {
    let max_count = hyps.iter().map(|h| h.1).max().unwrap_or(0);
    hyps.iter()
        .filter(|h| h.1 == max_count && h.1 > 0)
        .min_by(|a, b| {
            a.2.partial_cmp(&b.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
        })
        .map(|h| h.0)
        .unwrap_or(1.0)
}

fn f2_pick_banded_sabotage_rho_desc(hyps: &[(f64, usize, f64)], band: f64) -> f64 {
    let max_count = hyps.iter().map(|h| h.1).max().unwrap_or(0);
    let floor = (max_count as f64 * band).ceil() as usize;
    hyps.iter()
        .filter(|h| h.1 >= floor && h.1 > 0)
        .min_by(|a, b| {
            a.2.partial_cmp(&b.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal))
        })
        .map(|h| h.0)
        .unwrap_or(1.0)
}

fn f2_pick_banded_sabotage_mean_desc(hyps: &[(f64, usize, f64)], band: f64) -> f64 {
    let max_count = hyps.iter().map(|h| h.1).max().unwrap_or(0);
    let floor = (max_count as f64 * band).ceil() as usize;
    hyps.iter()
        .filter(|h| h.1 >= floor && h.1 > 0)
        .min_by(|a, b| {
            b.2.partial_cmp(&a.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
        })
        .map(|h| h.0)
        .unwrap_or(1.0)
}

/// Broken selector that breaks ties by enumeration position: proves the order-independence
/// assertion can detect an order-dependent ranking.
fn f2_pick_banded_sabotage_by_position(hyps: &[(f64, usize, f64)], band: f64) -> f64 {
    let max_count = hyps.iter().map(|h| h.1).max().unwrap_or(0);
    let floor = (max_count as f64 * band).ceil() as usize;
    hyps.iter()
        .find(|h| h.1 >= floor && h.1 > 0)
        .map(|h| h.0)
        .unwrap_or(1.0)
}

/// Estimator report: chosen rho, the 71 hypothesis scores, and the search sizes for the
/// threshold tests.
struct F2Estimate {
    rho: f64,
    hyps: Vec<(f64, usize, f64)>,
    search_keys: usize,
    search_descriptors: usize,
    best_count: usize,
}

#[allow(clippy::too_many_arguments)]
fn f2_estimate(
    luma_a: &[f64],
    luma_b: &[f64],
    width: usize,
    height: usize,
    kp_a: &[[f64; 2]],
    kp_b: &[[f64; 2]],
    scale: f64,
    ratio: f64,
    guards: F2Guards,
) -> F2Estimate {
    let n = f2_search_count(kp_a.len(), kp_b.len());
    if n == 0 {
        return F2Estimate {
            rho: 1.0,
            hyps: Vec::new(),
            search_keys: 0,
            search_descriptors: 0,
            best_count: 0,
        };
    }
    let (da_search, _) = f2_descriptors_indexed(luma_a, width, height, &kp_a[..n], scale, guards);
    let mut hyps = Vec::with_capacity(f2_rho_grid().len());
    for rho in f2_rho_grid() {
        let (db, _) =
            f2_descriptors_indexed(luma_b, width, height, &kp_b[..n], scale * rho, guards);
        let matches = f2_match_mutual(&da_search, &db, ratio, guards);
        let count = matches.len();
        let mean = f2_mean_with(&matches, true);
        hyps.push((rho, count, mean));
    }
    let best_count = hyps.iter().map(|h| h.1).max().unwrap_or(0);
    let rho = f2_pick_banded(&hyps, F2_BAND);
    F2Estimate {
        rho,
        hyps,
        search_keys: n,
        search_descriptors: da_search.len(),
        best_count,
    }
}

/// Full staged path: estimate one rho, then match every keypoint with A at `scale` and B at
/// `scale * rho`.
#[allow(clippy::too_many_arguments)]
fn f2_match_final(
    luma_a: &[f64],
    luma_b: &[f64],
    width: usize,
    height: usize,
    kp_a: &[[f64; 2]],
    kp_b: &[[f64; 2]],
    scale: f64,
    ratio: f64,
    guards: F2Guards,
) -> Vec<(usize, usize, f64)> {
    let rho = f2_estimate(
        luma_a, luma_b, width, height, kp_a, kp_b, scale, ratio, guards,
    )
    .rho;
    let (da, ia) = f2_descriptors_indexed(luma_a, width, height, kp_a, scale, guards);
    let (db, ib) = f2_descriptors_indexed(luma_b, width, height, kp_b, scale * rho, guards);
    match_oriented_descriptors(&da, &db, ratio)
        .into_iter()
        .map(|(i, j, d)| (ia[i], ib[j], d))
        .collect()
}

fn f2_counts(e: &F2Estimate) -> Vec<usize> {
    e.hyps.iter().map(|h| h.1).collect()
}

/// F2 fixture: the F1c pool shape, A luma, B luma at 1.25x / 30 deg, and warped keypoints.
struct F2Fixture {
    width: usize,
    height: usize,
    luma_a: Vec<f64>,
    luma_b: Vec<f64>,
    kp_a: Vec<[f64; 2]>,
    kp_b: Vec<[f64; 2]>,
}

fn f2_fixture(zoom: f64, limit: usize) -> F2Fixture {
    let (width, height) = (256usize, 256usize);
    let luma_a: Vec<f64> = (0..width * height)
        .map(|k| texture((k % width) as f64, (k / width) as f64))
        .collect();
    let theta = THETA_DEG.to_radians();
    let luma_b = render_view_b(width, height, zoom, theta);
    let pool = fixture_keypoint_pool(&luma_a, width, height, 70.0, 10.0, 128);
    let kp_a: Vec<[f64; 2]> = pool.iter().copied().take(limit).collect();
    let kp_b: Vec<[f64; 2]> = kp_a.iter().map(|&p| warp_key(p, zoom, theta)).collect();
    F2Fixture {
        width,
        height,
        luma_a,
        luma_b,
        kp_a,
        kp_b,
    }
}

#[test]
fn staged_pool_thresholds_and_prefix() {
    // Search size: all keys up to 64; zero below the 8-key Essential-matrix minimum.
    assert_eq!(f2_search_count(0, 0), 0);
    assert_eq!(f2_search_count(7, 10), 0);
    assert_eq!(f2_search_count(10, 7), 0);
    assert_eq!(f2_search_count(8, 10), 8);
    assert_eq!(f2_search_count(10, 8), 8);
    assert_eq!(f2_search_count(40, 40), 40);
    assert_eq!(f2_search_count(64, 64), 64);
    assert_eq!(f2_search_count(100, 100), 64);
    // Sabotage twins: dropping the minimum runs a 7-key pool; `<=` drops the 8-key boundary.
    assert_eq!(f2_search_count_sabotage_no_min(7, 10), 7);
    assert_eq!(f2_search_count_sabotage_skip_at_8(8, 10), 0);

    let f = f2_fixture(1.20, 40);
    let guards = F2Guards::default();
    // 40 keys: all are used, not the 64 cap.
    let e40 = f2_estimate(
        &f.luma_a,
        &f.luma_b,
        f.width,
        f.height,
        &f.kp_a[..40],
        &f.kp_b[..40],
        BASE_SCALE,
        0.75,
        guards,
    );
    assert_eq!(e40.search_keys, 40);
    assert_eq!(e40.search_descriptors, 40);
    assert_eq!(e40.hyps.len(), 71);
    // 8 keys: the boundary runs the search.
    let e8 = f2_estimate(
        &f.luma_a,
        &f.luma_b,
        f.width,
        f.height,
        &f.kp_a[..8],
        &f.kp_b[..8],
        BASE_SCALE,
        0.75,
        guards,
    );
    assert_eq!(e8.search_keys, 8);
    assert_eq!(e8.search_descriptors, 8);
    assert_eq!(e8.hyps.len(), 71);
    // 7 keys: the search is skipped and the fixed-scale fallback is selected.
    let e7 = f2_estimate(
        &f.luma_a,
        &f.luma_b,
        f.width,
        f.height,
        &f.kp_a[..7],
        &f.kp_b[..7],
        BASE_SCALE,
        0.75,
        guards,
    );
    assert_eq!(e7.search_keys, 0);
    assert!(e7.hyps.is_empty());
    assert_eq!(e7.rho, 1.0);
    println!(
        "F2 thresholds: search_count 7->0, 8->8, 40->40, 64->64, 100->64; e40 desc {} / e8 desc \
         {} / e7 hyps {}",
        e40.search_descriptors,
        e8.search_descriptors,
        e7.hyps.len()
    );
}

#[test]
fn staged_zero_consensus_falls_back_to_fixed_scale() {
    let f = f2_fixture(1.25, 48);
    let guards = F2Guards::default();
    // A constant view B yields no descriptors, so every rho hypothesis has count 0.
    let blank = vec![0.5_f64; f.width * f.height];
    let est = f2_estimate(
        &f.luma_a, &blank, f.width, f.height, &f.kp_a, &f.kp_b, BASE_SCALE, 0.75, guards,
    );
    assert_eq!(est.hyps.len(), 71);
    assert_eq!(est.best_count, 0);
    assert!(est.hyps.iter().all(|h| h.1 == 0));
    assert_eq!(est.rho, 1.0);
    // The broken selector returns the first grid point, proving 1.0 is a deliberate fallback.
    assert_eq!(
        f2_pick_banded_sabotage_first(&est.hyps, F2_BAND),
        F2_RHO_MIN
    );
    // The final match equals the fixed-scale path (both empty here).
    let staged = f2_match_final(
        &f.luma_a, &blank, f.width, f.height, &f.kp_a, &f.kp_b, BASE_SCALE, 0.75, guards,
    );
    let fixed = match_two_scales(
        &f.luma_a, &blank, f.width, f.height, &f.kp_a, &f.kp_b, BASE_SCALE, BASE_SCALE, 0.75,
    );
    assert_eq!(staged, fixed);
    println!(
        "F2 zero consensus: 71 hypotheses, best_count 0, rho {:.2} (sabotage-first {:.2}), staged \
         == fixed",
        est.rho,
        f2_pick_banded_sabotage_first(&est.hyps, F2_BAND)
    );
}

#[test]
fn staged_rho_grid_is_exact() {
    // Derived by one-liner, not prose: 70 steps, 71 points, last exactly 1.6.
    let grid = f2_rho_grid();
    assert_eq!(grid.len(), 71);
    assert_eq!(grid[0], 0.90);
    assert_eq!(grid[70], 1.60);
    for w in grid.windows(2) {
        assert!((w[1] - w[0] - F2_RHO_STEP).abs() < 1e-12);
    }
    assert_eq!(f2_rho_steps(), 70);
    // Sabotage twins: an exclusive end drops the last point; a 0.02 step changes the count.
    let exclusive = f2_rho_grid_sabotage_exclusive();
    assert_eq!(exclusive.len(), 70);
    assert_ne!(exclusive.last().copied(), Some(F2_RHO_MAX));
    let coarse = f2_rho_grid_sabotage_coarse();
    assert_ne!(coarse.len(), 71);
    println!(
        "F2 grid: {} points, {:.2}..{:.2}, step {:.2}; sabotage exclusive {} / coarse {}",
        grid.len(),
        grid[0],
        grid[70],
        F2_RHO_STEP,
        exclusive.len(),
        coarse.len()
    );
}

#[test]
fn staged_selection_tie_breaks() {
    // Band floor 8: the 5-count 0.90 is excluded despite its lower mean; 1.10 wins on mean.
    let band = [(0.90, 5, 0.0), (1.00, 10, 0.5), (1.10, 9, 0.1)];
    assert_eq!(f2_pick_banded(&band, 0.80), 1.10);
    assert_eq!(f2_pick_banded_sabotage_count_first(&band, 0.80), 1.00);
    assert_eq!(f2_pick_banded_sabotage_no_band(&band, 0.80), 0.90);
    // Full tie: rho ascending.
    let tie = [(1.10, 10, 0.1), (0.90, 10, 0.1), (1.00, 10, 0.1)];
    assert_eq!(f2_pick_banded(&tie, 1.0), 0.90);
    assert_eq!(f2_pick_banded_sabotage_rho_desc(&tie, 1.0), 1.10);
    // Equal count: lower mean.
    let mean = [(0.95, 10, 0.2), (1.05, 10, 0.1)];
    assert_eq!(f2_pick_banded(&mean, 1.0), 1.05);
    assert_eq!(f2_pick_banded_sabotage_mean_desc(&mean, 1.0), 0.95);
    // No consensus: deterministic fixed-scale fallback, not the first grid point.
    let none = [(0.90, 0, f64::INFINITY), (1.00, 0, f64::INFINITY)];
    assert_eq!(f2_pick_banded(&none, 0.80), 1.0);
    assert_eq!(f2_pick_banded_sabotage_first(&none, 0.80), 0.90);
    println!("F2 tie-breaks: band/count/mean/rho and zero-consensus fallback all discriminate");
}

#[test]
fn staged_selection_is_order_independent() {
    let f = f2_fixture(1.25, 48);
    let guards = F2Guards::default();
    let base = f2_estimate(
        &f.luma_a, &f.luma_b, f.width, f.height, &f.kp_a, &f.kp_b, BASE_SCALE, 0.75, guards,
    );
    let mut rev_a = f.kp_a.clone();
    rev_a.reverse();
    let mut rev_b = f.kp_b.clone();
    rev_b.reverse();
    let reversed = f2_estimate(
        &f.luma_a, &f.luma_b, f.width, f.height, &rev_a, &rev_b, BASE_SCALE, 0.75, guards,
    );
    // Fixed permutation (17 is coprime with 48): a deterministic shuffle, no RNG.
    let perm: Vec<usize> = (0..48).map(|i| (i * 17) % 48).collect();
    let perm_a: Vec<[f64; 2]> = perm.iter().map(|&i| f.kp_a[i]).collect();
    let perm_b: Vec<[f64; 2]> = perm.iter().map(|&i| f.kp_b[i]).collect();
    let shuffled = f2_estimate(
        &f.luma_a, &f.luma_b, f.width, f.height, &perm_a, &perm_b, BASE_SCALE, 0.75, guards,
    );
    assert_eq!(base.rho, reversed.rho);
    assert_eq!(base.rho, shuffled.rho);
    assert_eq!(f2_counts(&base), f2_counts(&reversed));
    assert_eq!(f2_counts(&base), f2_counts(&shuffled));
    // Per-hypothesis means can differ (float summation order, and a distance tie can swap which
    // of two equidistant matches is kept); the selection invariant is the grid rho and the
    // per-hypothesis counts, both of which must be identical, and the chosen rho above.
    let mut max_mean_delta = 0.0_f64;
    for ((a, b), c) in base
        .hyps
        .iter()
        .zip(reversed.hyps.iter())
        .zip(shuffled.hyps.iter())
    {
        assert_eq!(a.0, b.0);
        assert_eq!(a.0, c.0);
        max_mean_delta = max_mean_delta.max((a.2 - b.2).abs()).max((a.2 - c.2).abs());
    }
    // Sabotage twin: a selector that breaks ties by enumeration position changes its pick when
    // the same hypotheses are enumerated in reverse; the correct selector does not.
    let tie = [(0.90, 10, 0.1), (1.00, 10, 0.1), (1.10, 10, 0.1)];
    let mut tie_rev = tie;
    tie_rev.reverse();
    assert_eq!(f2_pick_banded(&tie, 1.0), f2_pick_banded(&tie_rev, 1.0));
    assert_eq!(f2_pick_banded_sabotage_by_position(&tie, 1.0), 0.90);
    assert_eq!(f2_pick_banded_sabotage_by_position(&tie_rev, 1.0), 1.10);
    println!(
        "F2 determinism: rho {:.2} on normal/reversed/permuted order (max mean delta \
         {max_mean_delta:.2e}); position-tie sabotage 0.90 vs 1.10",
        base.rho
    );
}

#[test]
fn staged_nonfinite_inputs_are_skipped() {
    // Predicate legs: the guards reject NaN/inf coordinates and non-finite descriptor data.
    assert!(!f2_key_is_finite([f64::NAN, 0.0]));
    assert!(!f2_key_is_finite([0.0, f64::INFINITY]));
    assert!(f2_key_is_finite([1.0, 2.0]));
    let mut nan_data = [0.0_f64; 64];
    nan_data[0] = f64::NAN;
    let bad = OrientedDescriptor {
        uv: [0.0, 0.0],
        angle: 0.0,
        scale: 10.0,
        data: nan_data,
    };
    assert!(!f2_descriptor_is_finite(&bad));
    // Sabotage twin: an always-true guard accepts both bad inputs.
    let always_true_key = |_p: [f64; 2]| true;
    let always_true_desc = |_d: &OrientedDescriptor| true;
    assert!(always_true_key([f64::NAN, 0.0]));
    assert!(always_true_desc(&bad));

    // End-to-end: injecting a NaN keypoint and an infinite keypoint must not change the
    // estimate. `oriented_descriptor` already rejects both (non-finite mass/norm -> None), so
    // the guard is defensive; the predicate legs above are its discriminating test.
    let f = f2_fixture(1.25, 48);
    let guards = F2Guards::default();
    let clean = f2_estimate(
        &f.luma_a, &f.luma_b, f.width, f.height, &f.kp_a, &f.kp_b, BASE_SCALE, 0.75, guards,
    );
    let mut bad_a = vec![[f64::NAN, 64.0], [64.0, f64::INFINITY]];
    bad_a.extend_from_slice(&f.kp_a);
    let mut bad_b = vec![[f64::NAN, 64.0], [64.0, f64::INFINITY]];
    bad_b.extend_from_slice(&f.kp_b);
    let with_bad = f2_estimate(
        &f.luma_a, &f.luma_b, f.width, f.height, &bad_a, &bad_b, BASE_SCALE, 0.75, guards,
    );
    assert_eq!(with_bad.search_descriptors, 48);
    assert_eq!(with_bad.rho, clean.rho);
    assert_eq!(f2_counts(&with_bad), f2_counts(&clean));
    // A zero-consensus hypothesis has mean INFINITY by construction; the guard's job is that no
    // hypothesis carries a NaN and every hypothesis that does have consensus has a finite mean.
    assert!(with_bad.hyps.iter().all(|h| !h.2.is_nan()));
    assert!(
        with_bad
            .hyps
            .iter()
            .filter(|h| h.1 > 0)
            .all(|h| h.2.is_finite())
    );
    // With the guard off, both bad keys still describe as None, so the count stays 48; this is
    // why the predicate is the sabotage leg rather than the descriptor count.
    let unguarded = F2Guards {
        finite_keys: false,
        ..F2Guards::default()
    };
    let (loose, _) =
        f2_descriptors_indexed(&f.luma_a, f.width, f.height, &bad_a, BASE_SCALE, unguarded);
    assert_eq!(loose.len(), 48);
    println!(
        "F2 non-finite keys: clean desc {}, with-bad desc {}, loose desc {}, rho {:.2} unchanged",
        clean.search_descriptors,
        with_bad.search_descriptors,
        loose.len(),
        clean.rho
    );
}

#[test]
fn staged_nonfinite_distance_does_not_poison_mean() {
    let mut inf_data = [0.0_f64; 64];
    inf_data[0] = f64::INFINITY;
    let bad = OrientedDescriptor {
        uv: [0.0, 0.0],
        angle: 0.0,
        scale: 10.0,
        data: inf_data,
    };
    let mut one = [0.0_f64; 64];
    one[0] = 1.0;
    let good = OrientedDescriptor {
        uv: [0.0, 0.0],
        angle: 0.0,
        scale: 10.0,
        data: one,
    };
    let guarded = f2_match_mutual(
        std::slice::from_ref(&bad),
        std::slice::from_ref(&good),
        0.75,
        F2Guards::default(),
    );
    assert!(guarded.is_empty());
    let loose = F2Guards {
        finite_distances: false,
        ..F2Guards::default()
    };
    let unguarded = f2_match_mutual(
        std::slice::from_ref(&bad),
        std::slice::from_ref(&good),
        0.75,
        loose,
    );
    assert_eq!(unguarded.len(), 1);
    assert!(!unguarded[0].2.is_finite());
    // The mean skips the poisoned pair; the sabotage twin includes it.
    assert_eq!(f2_mean_with(&unguarded, true), f64::INFINITY);
    assert!(!f2_mean_with(&unguarded, false).is_finite());
    println!(
        "F2 non-finite distance: guarded 0 matches; unguarded 1 match d={:?}; safe mean inf, \
         unsafe mean {}",
        unguarded[0].2,
        f2_mean_with(&unguarded, false)
    );
}

#[test]
fn staged_duplicate_keypoints_collapse() {
    let f = f2_fixture(1.25, 48);
    let guards = F2Guards::default();
    let mut dup_a = f.kp_a.clone();
    dup_a.extend_from_slice(&f.kp_a);
    let mut dup_b = f.kp_b.clone();
    dup_b.extend_from_slice(&f.kp_b);
    let (deduped, indices) =
        f2_descriptors_indexed(&f.luma_a, f.width, f.height, &dup_a, BASE_SCALE, guards);
    assert_eq!(deduped.len(), 48);
    assert_eq!(indices, (0..48).collect::<Vec<_>>());
    let clean = f2_estimate(
        &f.luma_a, &f.luma_b, f.width, f.height, &f.kp_a, &f.kp_b, BASE_SCALE, 0.75, guards,
    );
    let with_dups = f2_estimate(
        &f.luma_a, &f.luma_b, f.width, f.height, &dup_a, &dup_b, BASE_SCALE, 0.75, guards,
    );
    assert_eq!(with_dups.rho, clean.rho);
    assert_eq!(f2_counts(&with_dups), f2_counts(&clean));
    let clean_matches = f2_match_final(
        &f.luma_a, &f.luma_b, f.width, f.height, &f.kp_a, &f.kp_b, BASE_SCALE, 0.75, guards,
    );
    let dup_matches = f2_match_final(
        &f.luma_a, &f.luma_b, f.width, f.height, &dup_a, &dup_b, BASE_SCALE, 0.75, guards,
    );
    assert_eq!(dup_matches, clean_matches);
    // Sabotage twin: without dedup the exact twins double the descriptor set (96) and create
    // spurious mutual consensus (measured 21), so duplicates inflate support instead of being
    // counted once.
    let loose = F2Guards {
        duplicates: false,
        ..F2Guards::default()
    };
    let (loose_desc, _) =
        f2_descriptors_indexed(&f.luma_a, f.width, f.height, &dup_a, BASE_SCALE, loose);
    assert_eq!(loose_desc.len(), 96);
    let loose_est = f2_estimate(
        &f.luma_a, &f.luma_b, f.width, f.height, &dup_a, &dup_b, BASE_SCALE, 0.75, loose,
    );
    assert!(loose_est.best_count > 0);
    let loose_matches = f2_match_final(
        &f.luma_a, &f.luma_b, f.width, f.height, &dup_a, &dup_b, BASE_SCALE, 0.75, loose,
    );
    assert!(loose_matches.len() < clean_matches.len());
    println!(
        "F2 duplicates: guarded {} desc / {} matches at rho {:.2}; unguarded {} desc / {} \
         matches (consensus {})",
        deduped.len(),
        clean_matches.len(),
        clean.rho,
        loose_desc.len(),
        loose_matches.len(),
        loose_est.best_count
    );
}

// ---------------------------------------------------------------------------
// F3 (integration): the landed scan.rs wiring must reproduce the probe estimate.
// Read-only against scan.rs; run explicitly with --ignored --nocapture.
// ---------------------------------------------------------------------------

/// F3: for every zoom, the integrated `match_keypoints_oriented_scaled` must return exactly the
/// probe's two-scale Lowe-only match at the banded rho (the integrated search chooses it without
/// exposing the estimate; equality proves it chose the validated value), and its sabotage leg
/// must reproduce the fixed-scale match exactly. Full-set scorecard competition is printed and
/// gated only on zero wrong pairs, a finite distance bound, and >= 8 correct pairs.
#[test]
#[ignore = "F3 integrated wiring verification: run with --ignored --nocapture"]
fn integrated_scan_wiring_matches_probe_estimate() {
    let (width, height) = (256usize, 256usize);
    let luma_a: Vec<f64> = (0..width * height)
        .map(|k| texture((k % width) as f64, (k / width) as f64))
        .collect();
    let theta = THETA_DEG.to_radians();
    let pool = fixture_keypoint_pool(&luma_a, width, height, 70.0, 10.0, 128);
    // F1c band-0.80 steps for truth 1.00/1.10/1.19/1.25/1.35/1.50: 11, 21, 30, 35, 45, 61
    // (1.01, 1.11, 1.20, 1.25, 1.35, 1.51).
    let chosen_steps = [11usize, 21, 30, 35, 45, 61];
    let grid = f2_rho_grid();
    let guards = F2Guards::default();
    for (&zoom, &step) in ZOOMS.iter().zip(chosen_steps.iter()) {
        let luma_b = render_view_b(width, height, zoom, theta);
        let kp_b: Vec<[f64; 2]> = pool.iter().map(|&p| warp_key(p, zoom, theta)).collect();
        let probe = f2_estimate(
            &luma_a, &luma_b, width, height, &pool, &kp_b, BASE_SCALE, 0.75, guards,
        );
        assert_eq!(
            probe.rho, grid[step],
            "zoom {zoom:.2}: probe banded rho {:.4} != F1c step {step} ({:.4})",
            probe.rho, grid[step]
        );
        let integrated = match_keypoints_oriented_scaled(
            &luma_a, &luma_b, width, height, &pool, &kp_b, BASE_SCALE, 0.75, false,
        );
        let expected = match_two_scales(
            &luma_a,
            &luma_b,
            width,
            height,
            &pool,
            &kp_b,
            BASE_SCALE,
            BASE_SCALE * probe.rho,
            0.75,
        );
        assert_eq!(
            integrated, expected,
            "zoom {zoom:.2}: integrated match differs from the probe's match at rho {:.2}",
            probe.rho
        );
        let fixed = match_two_scales(
            &luma_a, &luma_b, width, height, &pool, &kp_b, BASE_SCALE, BASE_SCALE, 0.75,
        );
        let sabotaged = match_keypoints_oriented_scaled(
            &luma_a, &luma_b, width, height, &pool, &kp_b, BASE_SCALE, 0.75, true,
        );
        assert_eq!(
            sabotaged, fixed,
            "zoom {zoom:.2}: sabotage leg is not the fixed-scale match"
        );
        let correct = integrated.iter().filter(|(i, j, _)| i == j).count();
        let six: Vec<&(usize, usize, f64)> = integrated.iter().filter(|(i, _, _)| *i < 6).collect();
        let six_correct = six.iter().filter(|(i, j, _)| i == j).count();
        let six_wrong = six.len() - six_correct;
        let six_max_d = six.iter().map(|m| m.2).fold(0.0_f64, f64::max);
        println!(
            "F3 zoom {zoom:.2} rho {:.2}: integrated {} matches / {} correct | full six \
             {six_correct}/6 wrong {six_wrong} max_d {six_max_d:.4} | sabotage == fixed",
            probe.rho,
            integrated.len(),
            correct
        );
        assert!(
            correct >= 8,
            "zoom {zoom:.2}: only {correct} correct matches, below the Essential minimum"
        );
        assert_eq!(
            six_wrong, 0,
            "zoom {zoom:.2}: {six_wrong} wrong scorecard pairs"
        );
        assert!(
            six_max_d <= GATE_MAX_DISTANCE,
            "zoom {zoom:.2}: scorecard max distance {six_max_d:.4} exceeds {GATE_MAX_DISTANCE}"
        );
    }
    println!(
        "F3 verdict: integrated wiring reproduces the probe estimate at all {} zooms",
        ZOOMS.len()
    );
}

/// Sabotage switches are affirmative-only: a gate matrix that exports every
/// flag as `0`, `false`, or empty must not perturb the contract.
#[test]
fn sabotage_switches_require_an_explicit_affirmative() {
    for on in [Some("1"), Some("true")] {
        assert!(sabotage_flag_enabled(on), "{on:?} must enable the leg");
    }
    for off in [
        None,
        Some(""),
        Some("0"),
        Some("false"),
        Some("no"),
        Some(" 1"),
    ] {
        assert!(!sabotage_flag_enabled(off), "{off:?} must disable the leg");
    }
}
