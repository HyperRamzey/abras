//! Synthetic ID-1 contract test for the real image-space card detector.
//!
//! Every scene rasterizes a perspective-projected ISO/IEC 7810 ID-1 payment card
//! (`85.60 x 53.98 mm`) into a luma image at known sub-pixel corner coordinates and calls the
//! public [`detect_payment_card_in_image`] — the assertion is against geometry, not a fixture.
//!
//! Cases:
//! 1. frontal card: corner RMS <= 2 px, recovered metric long side within 3% of 85.60 mm;
//! 2. mild tilt (yaw 15 deg, pitch 4 deg, roll 5 deg): corner RMS <= 3 px, long side within 3%;
//! 3. a 16:9 backdrop rectangle strictly larger than the card: the card quad must win.
//!    This pins the aspect tolerance: `|16:9 / ID-1 - 1| = 0.1211`, which the old 0.22
//!    tolerance admitted (rejecting the backdrop requires <= 0.12). Sabotage: against the
//!    pre-fix detector (0.22) this scene returns the backdrop quad and the corner RMS fails;
//!    with 0.12 it passes. The `old_aspect_tolerance_sabotage` test pins both bands;
//! 4. a 16:10 backdrop (aspect_err 0.009, admitted by the 0.12 gate) that is larger than
//!    the card: the card quad must still win. The backdrop's perimeter-length edge support
//!    is ~4.9x the card's, so this pins the enclosure suppression in the hypothesis
//!    ranking (a larger admitted rectangle containing another admitted rectangle is a
//!    backdrop, not the target). Sabotage: `ABRAS_SABOTAGE_CARD_RANK_AREA=1` restores the
//!    old winner and this test goes red. A4/book covers (aspect_err 0.108) also pass 0.12,
//!    and only 16:9 (0.1211) is excluded by the gate, by 0.0017;
//! 5. blurred, low-contrast card (0.54 vs 0.46 luma, two 3x3 binomial passes): still detected,
//!    corner RMS <= 4 px, long side within 3%.
//!
//! Run: `cargo test -p abras-core --test card_detect_contract -- --nocapture`

use abras_core::scan::{
    CardRegion, DetectedMetricAnchor, ID1_ASPECT, ID1_HEIGHT_MM, ID1_WIDTH_MM,
    detect_payment_card_in_image,
};

/// A backdrop rectangle drawn before the card, with its own luma.
struct Backdrop {
    quad: [[f64; 2]; 4],
    luma: f64,
}

struct SceneSpec {
    width: usize,
    height: usize,
    f_px: f64,
    dist_mm: f64,
    yaw_deg: f64,
    pitch_deg: f64,
    roll_deg: f64,
    bg_luma: f64,
    card_luma: f64,
    backdrop: Option<Backdrop>,
    blur_passes: usize,
}

struct Scene {
    luma: Vec<f64>,
    width: usize,
    height: usize,
    /// Ground-truth sharp card corners `[TL, TR, BR, BL]` in image pixels.
    corners: [[f64; 2]; 4],
}

/// Exact pinhole projection of the four card corners. Object axes: `x` right, `y` down,
/// `z` into the scene; the card lies on `z = 0` centred at the camera axis at `dist_mm`.
fn project_card(
    yaw_deg: f64,
    pitch_deg: f64,
    roll_deg: f64,
    dist_mm: f64,
    f_px: f64,
    cx: f64,
    cy: f64,
) -> [[f64; 2]; 4] {
    let hw = 0.5 * ID1_WIDTH_MM;
    let hh = 0.5 * ID1_HEIGHT_MM;
    let object = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
    let (sy, cyaw) = yaw_deg.to_radians().sin_cos();
    let (sp, cpitch) = pitch_deg.to_radians().sin_cos();
    let (sr, croll) = roll_deg.to_radians().sin_cos();
    object.map(|[x, y]| {
        // yaw about the vertical (y) axis
        let (x1, y1, z1) = (cyaw * x, y, -sy * x);
        // pitch about the horizontal (x) axis
        let (x2, y2, z2) = (x1, cpitch * y1 - sp * z1, sp * y1 + cpitch * z1);
        // roll about the optical (z) axis
        let (x3, y3) = (croll * x2 - sr * y2, sr * x2 + croll * y2);
        let zc = z2 + dist_mm;
        [f_px * x3 / zc + cx, f_px * y3 / zc + cy]
    })
}

/// Point-in-convex-quad by consistent cross-product sign.
fn inside_quad(p: [f64; 2], quad: &[[f64; 2]; 4]) -> bool {
    let mut positive = false;
    let mut negative = false;
    for (i, a) in quad.iter().enumerate() {
        let b = quad[(i + 1) % 4];
        let cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
        if cross > 1e-9 {
            positive = true;
        } else if cross < -1e-9 {
            negative = true;
        }
    }
    !(positive && negative)
}

/// Composite `value` into the image where the quad covers each pixel, 4x4 supersampled so
/// the rendered edge lands on the true sub-pixel boundary instead of a pixel staircase.
fn fill_quad(luma: &mut [f64], width: usize, height: usize, quad: &[[f64; 2]; 4], value: f64) {
    for y in 0..height {
        for x in 0..width {
            let mut hits = 0u32;
            for sy in 0..4 {
                for sx in 0..4 {
                    let p = [
                        x as f64 + (sx as f64 + 0.5) / 4.0,
                        y as f64 + (sy as f64 + 0.5) / 4.0,
                    ];
                    if inside_quad(p, quad) {
                        hits += 1;
                    }
                }
            }
            if hits > 0 {
                let coverage = hits as f64 / 16.0;
                let idx = y * width + x;
                luma[idx] = luma[idx] * (1.0 - coverage) + value * coverage;
            }
        }
    }
}

/// Separable 3x3 binomial blur, one pass per call; borders are copied.
fn blur3(src: &[f64], width: usize, height: usize) -> Vec<f64> {
    let mut tmp = src.to_vec();
    for y in 0..height {
        for x in 1..width - 1 {
            let i = y * width + x;
            tmp[i] = 0.25 * src[i - 1] + 0.5 * src[i] + 0.25 * src[i + 1];
        }
    }
    let mut out = tmp.clone();
    for y in 1..height - 1 {
        for x in 0..width {
            let i = y * width + x;
            out[i] = 0.25 * tmp[i - width] + 0.5 * tmp[i] + 0.25 * tmp[i + width];
        }
    }
    out
}

fn render(spec: &SceneSpec) -> Scene {
    let cx = spec.width as f64 * 0.5;
    let cy = spec.height as f64 * 0.5;
    let corners = project_card(
        spec.yaw_deg,
        spec.pitch_deg,
        spec.roll_deg,
        spec.dist_mm,
        spec.f_px,
        cx,
        cy,
    );
    let mut luma = vec![spec.bg_luma; spec.width * spec.height];
    if let Some(backdrop) = &spec.backdrop {
        fill_quad(
            &mut luma,
            spec.width,
            spec.height,
            &backdrop.quad,
            backdrop.luma,
        );
    }
    fill_quad(&mut luma, spec.width, spec.height, &corners, spec.card_luma);
    for _ in 0..spec.blur_passes {
        luma = blur3(&luma, spec.width, spec.height);
    }
    Scene {
        luma,
        width: spec.width,
        height: spec.height,
        corners,
    }
}

/// Corner RMS over the best cyclic alignment, so a detector that reports the same quad from a
/// different starting corner is not penalised.
fn corner_rms(detected: &[[f64; 2]; 4], truth: &[[f64; 2]; 4]) -> f64 {
    let mut best = f64::INFINITY;
    for shift in 0..4 {
        let mut sum = 0.0;
        for (i, t) in truth.iter().enumerate() {
            let d = detected[(i + shift) % 4];
            sum += (d[0] - t[0]).powi(2) + (d[1] - t[1]).powi(2);
        }
        best = best.min((sum / 4.0).sqrt());
    }
    best
}

fn quad_center(quad: &[[f64; 2]; 4]) -> [f64; 2] {
    let mut c = [0.0; 2];
    for p in quad {
        c[0] += p[0] * 0.25;
        c[1] += p[1] * 0.25;
    }
    c
}

/// Physical long side implied by the detected quad and the detector's own metric scale.
fn recovered_long_side_mm(det: &DetectedMetricAnchor) -> f64 {
    let c = det.sharp_corners_px;
    let top = (c[1][0] - c[0][0]).hypot(c[1][1] - c[0][1]);
    let bottom = (c[2][0] - c[3][0]).hypot(c[2][1] - c[3][1]);
    0.5 * (top + bottom) * det.meters_per_pixel * 1e3
}

fn assert_long_side(det: &DetectedMetricAnchor, case: &str, rms: f64) {
    let long_mm = recovered_long_side_mm(det);
    let rel = (long_mm / ID1_WIDTH_MM - 1.0).abs();
    eprintln!(
        "case={case} corners_rms_px={rms:.4} long_side_mm={long_mm:.3} \
         long_side_rel_err={rel:.5} m_per_px={:.6e}",
        det.meters_per_pixel
    );
    assert!(
        rel <= 0.03,
        "{case}: recovered ID-1 long side {long_mm:.3} mm is {:.2}% from 85.60 mm",
        rel * 100.0
    );
}

#[test]
fn id1_contract_frontal() {
    let spec = SceneSpec {
        width: 480,
        height: 360,
        f_px: 1200.0,
        dist_mm: 500.0,
        yaw_deg: 0.0,
        pitch_deg: 0.0,
        roll_deg: 0.0,
        bg_luma: 0.08,
        card_luma: 0.85,
        backdrop: None,
        blur_passes: 0,
    };
    let scene = render(&spec);
    let det = detect_payment_card_in_image(
        &scene.luma,
        scene.width,
        scene.height,
        false,
        CardRegion::Russia,
    )
    .expect("frontal ID-1 card must be detected");
    let rms = corner_rms(&det.sharp_corners_px, &scene.corners);
    eprintln!(
        "case=frontal truth={:?} detected={:?}",
        scene.corners, det.sharp_corners_px
    );
    assert!(
        rms <= 2.0,
        "frontal corner RMS {rms:.3} px exceeds 2 px (detected {:?}, truth {:?})",
        det.sharp_corners_px,
        scene.corners
    );
    assert_long_side(&det, "frontal", rms);
}

#[test]
fn id1_contract_mild_tilt() {
    let spec = SceneSpec {
        width: 480,
        height: 360,
        f_px: 1200.0,
        dist_mm: 500.0,
        yaw_deg: 15.0,
        pitch_deg: 4.0,
        roll_deg: 5.0,
        bg_luma: 0.08,
        card_luma: 0.85,
        backdrop: None,
        blur_passes: 0,
    };
    let scene = render(&spec);
    let det = detect_payment_card_in_image(
        &scene.luma,
        scene.width,
        scene.height,
        false,
        CardRegion::Russia,
    )
    .expect("mildly tilted ID-1 card must be detected");
    let rms = corner_rms(&det.sharp_corners_px, &scene.corners);
    eprintln!(
        "case=mild_tilt truth={:?} detected={:?}",
        scene.corners, det.sharp_corners_px
    );
    assert!(
        rms <= 3.0,
        "tilted corner RMS {rms:.3} px exceeds 3 px (detected {:?}, truth {:?})",
        det.sharp_corners_px,
        scene.corners
    );
    assert_long_side(&det, "mild_tilt", rms);
}

/// The card must win over a strictly larger 16:9 backdrop.
///
/// `|(16/9) / 1.5857725 - 1| = 0.121082`: inside the old 0.22 tolerance (which admits the
/// 1.24..1.93 band) and outside the 0.12 one. The backdrop is 480x270 px against a 140x88 px
/// card, so its edge support is ~3.3x the card's and it wins the support ranking whenever the
/// aspect gate admits it — this is exactly the pre-fix failure. Sabotage: on a detector built
/// with `aspect_tol = 0.22` this test returns the backdrop quad and the RMS assertion fails;
/// on the 0.12 build it passes.
#[test]
fn id1_contract_background_16_9_card_must_win() {
    let rect_w = 480.0;
    let rect_h = 270.0;
    let x0 = (512.0 - rect_w) * 0.5;
    let y0 = (384.0 - rect_h) * 0.5;
    let backdrop = Backdrop {
        quad: [
            [x0, y0],
            [x0 + rect_w, y0],
            [x0 + rect_w, y0 + rect_h],
            [x0, y0 + rect_h],
        ],
        luma: 0.90,
    };
    let spec = SceneSpec {
        width: 512,
        height: 384,
        f_px: 1000.0,
        dist_mm: 611.0,
        yaw_deg: 0.0,
        pitch_deg: 0.0,
        roll_deg: 0.0,
        bg_luma: 0.05,
        card_luma: 0.55,
        backdrop: Some(backdrop),
        blur_passes: 0,
    };
    let scene = render(&spec);
    let det = detect_payment_card_in_image(
        &scene.luma,
        scene.width,
        scene.height,
        false,
        CardRegion::Russia,
    )
    .expect("ID-1 card in front of a 16:9 backdrop must be detected");
    let rms = corner_rms(&det.sharp_corners_px, &scene.corners);
    let center = quad_center(&det.sharp_corners_px);
    let truth_center = quad_center(&scene.corners);
    let center_err = (center[0] - truth_center[0]).hypot(center[1] - truth_center[1]);
    eprintln!(
        "case=background_16_9 truth={:?} detected={:?} center_err_px={center_err:.3}",
        scene.corners, det.sharp_corners_px
    );
    assert!(
        rms <= 3.0,
        "the 16:9 backdrop won instead of the card: corner RMS {rms:.3} px \
         (detected {:?}, card truth {:?})",
        det.sharp_corners_px,
        scene.corners
    );
    assert!(
        center_err <= 3.0,
        "detected quad centre is {center_err:.3} px from the card centre"
    );
    assert_long_side(&det, "background_16_9", rms);
}

/// The card must also win over a 16:10 (1.600) backdrop, which the 0.12 aspect gate admits:
/// `|1.600 / 1.5857725 - 1| = 0.008972`. The backdrop is 480x300 px against a 140x88 px
/// card, so its perimeter-length edge support is ~4.9x the card's and it would win a
/// raw-support ranking. Enclosure suppression drops it because the card's boundary lies
/// inside the backdrop's, so the card wins. Sabotage:
/// `ABRAS_SABOTAGE_CARD_RANK_AREA=1` restores the pre-fix ranking and this test returns the
/// backdrop quad, failing the corner RMS assertion.
#[test]
fn id1_contract_background_16_10_card_must_win() {
    let rect_w = 480.0;
    let rect_h = 300.0;
    let x0 = (512.0 - rect_w) * 0.5;
    let y0 = (384.0 - rect_h) * 0.5;
    let backdrop = Backdrop {
        quad: [
            [x0, y0],
            [x0 + rect_w, y0],
            [x0 + rect_w, y0 + rect_h],
            [x0, y0 + rect_h],
        ],
        luma: 0.90,
    };
    let spec = SceneSpec {
        width: 512,
        height: 384,
        f_px: 1000.0,
        dist_mm: 611.0,
        yaw_deg: 0.0,
        pitch_deg: 0.0,
        roll_deg: 0.0,
        bg_luma: 0.05,
        card_luma: 0.55,
        backdrop: Some(backdrop),
        blur_passes: 0,
    };
    let scene = render(&spec);
    let det = detect_payment_card_in_image(
        &scene.luma,
        scene.width,
        scene.height,
        false,
        CardRegion::Russia,
    )
    .expect("ID-1 card in front of a 16:10 backdrop must be detected");
    let rms = corner_rms(&det.sharp_corners_px, &scene.corners);
    let center = quad_center(&det.sharp_corners_px);
    let truth_center = quad_center(&scene.corners);
    let center_err = (center[0] - truth_center[0]).hypot(center[1] - truth_center[1]);
    eprintln!(
        "case=background_16_10 truth={:?} detected={:?} center_err_px={center_err:.3} \
         rms_px={rms:.3}",
        scene.corners, det.sharp_corners_px
    );
    assert!(
        rms <= 3.0,
        "the 16:10 backdrop won instead of the card (corner RMS {rms:.3} px); \
         aspect_err 0.009 is admitted by the 0.12 tolerance"
    );
    assert!(
        center_err <= 3.0,
        "detected quad centre is {center_err:.3} px from the card centre"
    );
    assert_long_side(&det, "background_16_10", rms);
}

#[test]
fn id1_contract_blurred_low_contrast() {
    let spec = SceneSpec {
        width: 480,
        height: 360,
        f_px: 1200.0,
        dist_mm: 500.0,
        yaw_deg: 0.0,
        pitch_deg: 0.0,
        roll_deg: 0.0,
        bg_luma: 0.46,
        card_luma: 0.54,
        backdrop: None,
        blur_passes: 2,
    };
    let scene = render(&spec);
    let det = detect_payment_card_in_image(
        &scene.luma,
        scene.width,
        scene.height,
        false,
        CardRegion::Russia,
    )
    .expect("blurred 8%-contrast ID-1 card must still be detected");
    let rms = corner_rms(&det.sharp_corners_px, &scene.corners);
    eprintln!(
        "case=blurred_low_contrast truth={:?} detected={:?}",
        scene.corners, det.sharp_corners_px
    );
    assert!(
        rms <= 4.0,
        "blurred/low-contrast corner RMS {rms:.3} px exceeds 4 px \
         (detected {:?}, truth {:?})",
        det.sharp_corners_px,
        scene.corners
    );
    assert_long_side(&det, "blurred_low_contrast", rms);
}

/// Sabotage arithmetic for the background case: the old 0.22 tolerance admits the 16:9
/// backdrop's aspect (1.24..1.93 around ID-1), the 0.12 tolerance does not — by 0.0017.
/// It also pins why the aspect gate alone cannot close the gap: 16:10 (0.9%) and A4 (10.8%)
/// remain admitted by BOTH bands; only 16:9 is excluded. The 16:10 scene is the green
/// contract test above, whose winner is decided by enclosure suppression, not the gate.
#[test]
fn old_aspect_tolerance_sabotage() {
    let id1 = ID1_ASPECT;
    let sixteen_nine = 16.0_f64 / 9.0;
    let admits = |aspect: f64, tol: f64| (aspect / id1 - 1.0).abs() <= tol;
    let old_lo = id1 * (1.0 - 0.22);
    let old_hi = id1 * (1.0 + 0.22);
    let new_lo = id1 * (1.0 - 0.12);
    let new_hi = id1 * (1.0 + 0.12);
    let sixteen_nine_err = (sixteen_nine / id1 - 1.0).abs();
    eprintln!(
        "sabotage id1={id1:.6} 16_9={sixteen_nine:.6} old=[{old_lo:.6},{old_hi:.6}] \
         new=[{new_lo:.6},{new_hi:.6}] err={sixteen_nine_err:.6}"
    );
    assert!(
        old_lo > 1.23 && old_lo < 1.24 && old_hi > 1.93 && old_hi < 1.94,
        "the old 0.22 band is not the expected 1.24..1.93: [{old_lo:.6}, {old_hi:.6}]"
    );
    assert!(
        admits(sixteen_nine, 0.22),
        "the old 0.22 tolerance must admit a 16:9 backdrop"
    );
    assert!(
        !admits(sixteen_nine, 0.12),
        "the 0.12 tolerance must reject a 16:9 backdrop"
    );
    assert!(
        sixteen_nine > new_hi && sixteen_nine - new_hi < 0.01,
        "16:9 sits {:.6} outside the 0.12 band (expected a deliberately small margin)",
        sixteen_nine - new_hi
    );

    // The 0.12 gate only excludes 16:9. A 16:10 monitor (0.9%) and A4/book covers (10.8%)
    // are still admitted by both bands; the 16:10 scene above is won by enclosure
    // suppression in the ranking, not by the aspect gate.
    let sixteen_ten = 16.0 / 10.0;
    let a4 = 297.0 / 210.0;
    eprintln!(
        "residual 16_10_err={:.6} a4_err={:.6} 16_10_admitted_0.12={} a4_admitted_0.12={}",
        (sixteen_ten / id1 - 1.0).abs(),
        (a4 / id1 - 1.0).abs(),
        admits(sixteen_ten, 0.12),
        admits(a4, 0.12)
    );
    assert!(
        admits(sixteen_ten, 0.12),
        "residual: 16:10 must remain admitted by the 0.12 gate (0.9% from ID-1)"
    );
    assert!(
        admits(a4, 0.12),
        "residual: A4 must remain admitted by the 0.12 gate (10.8% from ID-1)"
    );
}
