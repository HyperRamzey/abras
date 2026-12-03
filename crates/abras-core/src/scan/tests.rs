use super::*;

/// Synthetic photometric card scene: reflectance x smooth illumination field, with an
/// optional background-coloured occluder segment. `illum` maps normalized (x, y) in
/// `[0, 1]` to a light level.
#[allow(clippy::too_many_arguments)]
fn render_card_scene(
    w: usize,
    h: usize,
    angle_deg: f64,
    center: [f64; 2],
    px_per_mm: f64,
    bg_reflectance: f64,
    card_reflectance: f64,
    illum: impl Fn(f64, f64) -> f64,
    occluder: Option<([f64; 2], [f64; 2], f64)>,
) -> Vec<f64> {
    let card_w = ID1_WIDTH_MM * px_per_mm;
    let card_h = ID1_HEIGHT_MM * px_per_mm;
    let card_r = ID1_CORNER_RADIUS_MM * px_per_mm;
    let angle = angle_deg.to_radians();
    let (ca, sa) = (angle.cos(), angle.sin());
    let mut luma = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let light = illum(x as f64 / (w - 1) as f64, y as f64 / (h - 1) as f64);
            let dx_w = x as f64 - center[0];
            let dy_w = y as f64 - center[1];
            let lx = ca * dx_w + sa * dy_w + 0.5 * card_w;
            let ly = -sa * dx_w + ca * dy_w + 0.5 * card_h;
            let mut reflectance = bg_reflectance;
            if lx >= 0.0 && lx <= card_w && ly >= 0.0 && ly <= card_h {
                let rx = (card_r - lx).max(0.0).max(lx - (card_w - card_r));
                let ry = (card_r - ly).max(0.0).max(ly - (card_h - card_r));
                if rx * rx + ry * ry <= card_r * card_r {
                    reflectance = card_reflectance;
                }
            }
            if let Some((p, q, half_width)) = occluder {
                let vx = q[0] - p[0];
                let vy = q[1] - p[1];
                let len2 = (vx * vx + vy * vy).max(1e-12);
                let t = (((x as f64 - p[0]) * vx + (y as f64 - p[1]) * vy) / len2).clamp(0.0, 1.0);
                let d = ((x as f64 - (p[0] + t * vx)).powi(2)
                    + (y as f64 - (p[1] + t * vy)).powi(2))
                .sqrt();
                if d <= half_width {
                    reflectance = bg_reflectance;
                }
            }
            luma[y * w + x] = reflectance * light;
        }
    }
    luma
}

/// The legacy detector's global p20/p80 luminance split, reproduced exactly so the
/// discrimination tests can prove it fails on scenes the adaptive path must handle.
fn legacy_global_mask(luma: &[f64], bright: bool) -> Vec<bool> {
    let mut sorted = luma.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p20 = sorted[sorted.len() / 5];
    let p80 = sorted[(sorted.len() * 4) / 5];
    let mid = 0.5 * (p20 + p80);
    let margin = 0.05 * (p80 - p20);
    luma.iter()
        .map(|&l| {
            if bright {
                l > mid + margin
            } else {
                l < mid - margin
            }
        })
        .collect()
}

#[test]
fn russian_debit_card_id1_tangent_extrapolation_eliminates_rounded_corner_bias() {
    // Synthesize a horizontal ISO/IEC 7810 ID-1 payment card (85.60 x 53.98 mm, r = 3.18 mm) viewed
    // at exact 10 px / mm (856.0 x 539.8 px) rotated by 12 degrees, sampling ONLY the
    // straight edge segments outside the 3.18 mm rounded corners!
    let px_per_mm = 10.0_f64;
    let angle = 12.0_f64.to_radians();
    let (ca, sa) = (angle.cos(), angle.sin());
    let tx = |x_mm: f64, y_mm: f64| -> [f64; 2] {
        let x = x_mm * px_per_mm;
        let y = y_mm * px_per_mm;
        [500.0 + ca * x - sa * y, 400.0 + sa * x + ca * y]
    };

    let mut top = Vec::new();
    let mut bot = Vec::new();
    let mut left = Vec::new();
    let mut right = Vec::new();
    for i in 0..20 {
        let u = 8.0 + (i as f64) * ((ID1_WIDTH_MM - 16.0) / 19.0);
        top.push(tx(u, 0.0));
        bot.push(tx(u, ID1_HEIGHT_MM));
        let v = 8.0 + (i as f64) * ((ID1_HEIGHT_MM - 16.0) / 19.0);
        left.push(tx(0.0, v));
        right.push(tx(ID1_WIDTH_MM, v));
    }

    // ISO/IEC 7816-2 contact chip center at (16.25, 23.89) mm
    let chip = tx(ISO7816_CHIP_CENTER_X_MM, ISO7816_CHIP_CENTER_Y_MM);
    let anchor = calibrate_payment_card_id1(
        [&top, &right, &bot, &left],
        Some(chip),
        false,
        CardRegion::Russia,
    )
    .expect("calibrate Russian ID-1 debit card");

    assert!((anchor.meters_per_pixel - 1e-4).abs() < 1e-10);
    assert!(
        anchor.fit_residual_mm < 1e-6,
        "tangent-extrapolated ID-1 residual must be sub-micron, got {} mm",
        anchor.fit_residual_mm
    );
    // Verify privacy mask covers card center (PAN/CVV zone) and excludes outside background!
    let card_center = tx(ID1_WIDTH_MM * 0.5, ID1_HEIGHT_MM * 0.5);
    assert!(is_inside_card_privacy_mask(
        &anchor,
        card_center[0],
        card_center[1]
    ));
    let outside = tx(-20.0, -20.0);
    assert!(!is_inside_card_privacy_mask(
        &anchor, outside[0], outside[1]
    ));

    // Also test a VERTICAL ID-1 payment card (53.98 x 85.60 mm)!
    let mut v_top = Vec::new();
    let mut v_bot = Vec::new();
    let mut v_left = Vec::new();
    let mut v_right = Vec::new();
    for i in 0..16 {
        let u = 6.0 + (i as f64) * ((ID1_HEIGHT_MM - 12.0) / 15.0);
        v_top.push(tx(u, 0.0));
        v_bot.push(tx(u, ID1_WIDTH_MM));
        let v = 6.0 + (i as f64) * ((ID1_WIDTH_MM - 12.0) / 15.0);
        v_left.push(tx(0.0, v));
        v_right.push(tx(ID1_HEIGHT_MM, v));
    }
    let v_anchor = calibrate_payment_card_id1(
        [&v_top, &v_right, &v_bot, &v_left],
        None,
        true,
        CardRegion::Russia,
    )
    .expect("calibrate vertical Russian ID-1 debit card");
    assert!((v_anchor.meters_per_pixel - 1e-4).abs() < 1e-10);
}

/// Region is roster labeling only: US CR80, EU ISO/IEC 7810 ID-1 and Russian GOST R
/// ISO/IEC 7810-2006 cards share the ID-1 body and the ISO/IEC 7816-2 chip landmark, so
/// one synthetic card scene calibrated with each region (and both layouts) must give
/// bit-identical corners, scale and pose; the returned kinds may differ only in `region`.
#[test]
fn payment_card_regions_share_one_geometry() {
    let px_per_mm = 10.0_f64;
    let angle = 12.0_f64.to_radians();
    let (ca, sa) = (angle.cos(), angle.sin());
    let tx = |x_mm: f64, y_mm: f64| -> [f64; 2] {
        let x = x_mm * px_per_mm;
        let y = y_mm * px_per_mm;
        [500.0 + ca * x - sa * y, 400.0 + sa * x + ca * y]
    };
    let regions = [
        CardRegion::Russia,
        CardRegion::UnitedStates,
        CardRegion::EuropeanUnion,
    ];
    for vertical_layout in [false, true] {
        let (w_mm, h_mm) = if vertical_layout {
            (ID1_HEIGHT_MM, ID1_WIDTH_MM)
        } else {
            (ID1_WIDTH_MM, ID1_HEIGHT_MM)
        };
        let mut top = Vec::new();
        let mut bot = Vec::new();
        let mut left = Vec::new();
        let mut right = Vec::new();
        for i in 0..20 {
            let u = 8.0 + (i as f64) * ((w_mm - 16.0) / 19.0);
            top.push(tx(u, 0.0));
            bot.push(tx(u, h_mm));
            let v = 8.0 + (i as f64) * ((h_mm - 16.0) / 19.0);
            left.push(tx(0.0, v));
            right.push(tx(w_mm, v));
        }
        let chip = if vertical_layout {
            None
        } else {
            Some(tx(ISO7816_CHIP_CENTER_X_MM, ISO7816_CHIP_CENTER_Y_MM))
        };
        let anchors: Vec<DetectedMetricAnchor> = regions
            .iter()
            .map(|&region| {
                calibrate_payment_card_id1(
                    [&top, &right, &bot, &left],
                    chip,
                    vertical_layout,
                    region,
                )
                .expect("ID-1 calibration")
            })
            .collect();
        let first = &anchors[0];
        for (anchor, &region) in anchors.iter().zip(regions.iter()) {
            assert_eq!(anchor.sharp_corners_px, first.sharp_corners_px);
            assert_eq!(
                anchor.meters_per_pixel.to_bits(),
                first.meters_per_pixel.to_bits()
            );
            assert_eq!(anchor.pose, first.pose);
            assert_eq!(
                anchor.fit_residual_mm.to_bits(),
                first.fit_residual_mm.to_bits()
            );
            assert_eq!(
                anchor.kind,
                MetricAnchorKind::PaymentCardId1 {
                    region,
                    vertical_layout,
                }
            );
        }
    }
}

/// The roster labels each region with its own standard while the geometry stays ID-1.
#[test]
fn card_region_display_names_the_regional_standards() {
    assert_eq!(
        CardRegion::Russia.to_string(),
        "Russia (GOST R ISO/IEC 7810-2006)"
    );
    assert_eq!(
        CardRegion::UnitedStates.to_string(),
        "United States (CR80, ISO/IEC 7810 ID-1)"
    );
    assert_eq!(
        CardRegion::EuropeanUnion.to_string(),
        "European Union (ISO/IEC 7810 ID-1)"
    );
    assert_eq!(
        MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::UnitedStates,
            vertical_layout: false,
        }
        .to_string(),
        "ID-1 payment card, United States (CR80, ISO/IEC 7810 ID-1), horizontal layout"
    );
    assert_eq!(
        MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::EuropeanUnion,
            vertical_layout: true,
        }
        .to_string(),
        "ID-1 payment card, European Union (ISO/IEC 7810 ID-1), vertical layout"
    );
}

#[test]
fn homography_decomposition_recovers_the_true_scale_of_a_tilted_card() {
    // Exact pinhole projection of a GOST ID-1 card yawed 22 deg about its vertical axis,
    // centred at 0.5 m: the side-length average ignores the depth gradient across the
    // card and reports fx*m = 0.519 m (3.8% high); the homography pose recovers 0.500 m.
    let (w, h) = (85.60_f64, 53.98_f64); // mm
    let (fx, fy, cx, cy) = (1200.0_f64, 1200.0, 640.0, 480.0);
    let zc = 0.5_f64;
    let theta = 22.0_f64.to_radians();
    let wm = w * 1e-3;
    let hm = h * 1e-3;
    let c1 = [theta.cos(), 0.0, -theta.sin()];
    let c2 = [0.0, 1.0, 0.0];
    let project = |x_m: f64, y_m: f64| -> [f64; 2] {
        let p = [
            x_m * c1[0] + y_m * c2[0],
            x_m * c1[1] + y_m * c2[1],
            zc + x_m * c1[2] + y_m * c2[2],
        ];
        [fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy]
    };
    let tl = project(-wm * 0.5, -hm * 0.5);
    let tr = project(wm * 0.5, -hm * 0.5);
    let br = project(wm * 0.5, hm * 0.5);
    let bl = project(-wm * 0.5, hm * 0.5);
    let side = |a: [f64; 2], b: [f64; 2]| -> Vec<[f64; 2]> {
        (0..20)
            .map(|i| {
                let t = 0.08 + 0.84 * (i as f64) / 19.0;
                [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
            })
            .collect()
    };
    let (top, right, bot, left) = (side(tl, tr), side(tr, br), side(bl, br), side(tl, bl));
    let k = CardIntrinsics { fx, fy, cx, cy };
    let anchor = calibrate_payment_card_id1_with_intrinsics(
        [&top, &right, &bot, &left],
        None,
        false,
        CardRegion::Russia,
        k,
    )
    .expect("tilted card calibration");
    let true_scale = zc / fx;
    let pnp_err = (anchor.meters_per_pixel / true_scale - 1.0).abs();
    let avg =
        calibrate_payment_card_id1([&top, &right, &bot, &left], None, false, CardRegion::Russia)
            .expect("averaged calibration");
    let avg_err = (avg.meters_per_pixel / true_scale - 1.0).abs();
    println!(
        "tilted card 22 deg: PnP scale err {:.3}%, side-average err {:.3}%, pose residual {:.4} mm",
        pnp_err * 100.0,
        avg_err * 100.0,
        anchor.fit_residual_mm
    );
    assert!(
        pnp_err < 0.002,
        "homography scale must recover the card-centre depth within 0.2%, got {:.4}%",
        pnp_err * 100.0
    );
    assert!(
        avg_err > 0.02,
        "side-length averaging must be measurably biased at 22 deg, got {:.4}%",
        avg_err * 100.0
    );
    assert!(
        anchor.fit_residual_mm < 1e-6,
        "exact synthetic pose must have a zero consistency residual, got {} mm",
        anchor.fit_residual_mm
    );
}

/// A convex quadrilateral whose side lengths pass the ID-1 aspect window but which is not a
/// perspective image of the card under the known intrinsics must be refused by the metric-pose
/// rigidity gate: the sheared parallelogram violates `|r1 . r2| <= 0.1` (0.196) and the
/// symmetric trapezoid violates `|column-norm ratio - 1| <= 0.15` (0.444).
///
/// Sabotage: `ABRAS_SABOTAGE_CARD_RIGIDITY=1` disables both checks and the same inputs
/// calibrate successfully, so the `expect_err` fires.
#[test]
fn metric_pose_rigidity_rejects_a_convex_non_rectangular_card_quad() {
    let k = CardIntrinsics {
        fx: 1200.0,
        fy: 1200.0,
        cx: 160.0,
        cy: 140.0,
    };
    let side = |a: [f64; 2], b: [f64; 2]| -> Vec<[f64; 2]> {
        (0..20)
            .map(|i| {
                let t = 0.10 + 0.80 * (i as f64) / 19.0;
                [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
            })
            .collect()
    };
    // [TL, TR, BR, BL]; both quads pass the 0.45 aspect gate.
    let cases: [(&str, [[f64; 2]; 4]); 2] = [
        (
            "sheared parallelogram",
            [
                [100.0, 100.0],
                [300.0, 140.0],
                [300.0, 260.0],
                [100.0, 220.0],
            ],
        ),
        (
            "symmetric trapezoid",
            [
                [100.0, 100.0],
                [300.0, 100.0],
                [320.0, 220.0],
                [80.0, 220.0],
            ],
        ),
    ];
    for (label, corners) in cases {
        let top = side(corners[0], corners[1]);
        let right = side(corners[1], corners[2]);
        let bottom = side(corners[2], corners[3]);
        let left = side(corners[3], corners[0]);
        let result = calibrate_payment_card_id1_with_intrinsics(
            [&top, &right, &bottom, &left],
            None,
            false,
            CardRegion::Russia,
            k,
        );
        let err = result
            .expect_err("a convex non-rectangular quad must fail the rigid-pose gate")
            .to_string();
        assert!(
            err.contains("rigid planar pose") || err.contains("column norms"),
            "{label}: expected a rigidity rejection, got `{err}`"
        );
        println!("{label}: refused by the metric-pose gate: {err}");
    }
}

#[test]
fn chromatic_equal_luma_card_is_detected_only_with_colour_gradients() {
    let (w, h) = (320usize, 240usize);
    // Background and card colours with identical luma (0.2126 R + 0.7152 G + 0.0722 B),
    // so the luma image is flat and the card edge exists only in chroma.
    let bg = [0.5_f64, 0.5, 0.5];
    let luma_of = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let card_luma = luma_of(bg);
    let mut card = [0.35_f64, 0.0, 0.6];
    card[1] = (card_luma - 0.2126 * card[0] - 0.0722 * card[2]) / 0.7152;
    let quad = [
        [40.0_f64, 40.0],
        [280.0, 44.0],
        [276.0, 195.0],
        [36.0, 191.0],
    ];
    let inside = |p: [f64; 2]| -> bool {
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
    };
    let mut rgb = vec![bg; w * h];
    let mut luma = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let c = if inside([x as f64, y as f64]) {
                card
            } else {
                bg
            };
            rgb[y * w + x] = c;
            luma[y * w + x] = luma_of(c);
        }
    }
    let luma_span = luma.iter().copied().fold(f64::MIN, f64::max)
        - luma.iter().copied().fold(f64::MAX, f64::min);
    assert!(
        luma_span < 1e-12,
        "luma must be flat by construction, span {luma_span:e}"
    );

    let err = detect_payment_card_in_image_with_context(
        &luma,
        None,
        w,
        h,
        false,
        CardRegion::Russia,
        None,
    )
    .expect_err("flat luma must not yield a card");
    assert!(
        format!("{err}").contains("negligible gradient contrast"),
        "luma-only detector must fail on contrast, got: {err}"
    );

    let anchor = detect_payment_card_in_image_with_context(
        &luma,
        Some(&rgb),
        w,
        h,
        false,
        CardRegion::Russia,
        None,
    )
    .expect("chroma-gradient card detection");
    let [tl, tr, br, bl] = anchor.sharp_corners_px;
    for (got, want) in [tl, tr, br, bl].iter().zip(quad.iter()) {
        assert!(
            (got[0] - want[0]).hypot(got[1] - want[1]) < 2.0,
            "chroma corner {got:?} != true {want:?}"
        );
    }
}

/// The colour-gradient path is a strict extension of the luma path: for a grayscale frame
/// (all three channels equal to luma) the strongest-channel Sobel is channel 0 and must
/// reproduce the luma detector bit for bit, so the RGB plumb-through cannot perturb any
/// existing luma-only result.
///
/// Sabotage: a spatial perturbation of the colour plane (`plane[i] = p[c] + 1e-4 * (i % 5)`)
/// changes the RGB path's gradients while leaving the luma path untouched, and this
/// equality fails. (A uniform offset or scale cancels in the Sobel/parabola arithmetic and
/// therefore does not discriminate.)
#[test]
fn grayscale_rgb_input_is_bit_identical_to_the_luma_only_detector() {
    let (w, h) = (240usize, 180usize);
    let luma = render_card_scene(w, h, 17.0, [120.0, 90.0], 1.0, 0.08, 0.88, |_, _| 1.0, None);
    let rgb: Vec<[f64; 3]> = luma.iter().map(|&g| [g, g, g]).collect();
    let from_luma =
        detect_rect_edge_points(&luma, None, w, h, ID1_ASPECT, CARD_ASPECT_TOLERANCE, None)
            .expect("luma-only detection of the rendered card");
    let from_rgb = detect_rect_edge_points(
        &luma,
        Some(&rgb),
        w,
        h,
        ID1_ASPECT,
        CARD_ASPECT_TOLERANCE,
        None,
    )
    .expect("grayscale RGB detection of the rendered card");
    assert_eq!(
        from_luma, from_rgb,
        "grayscale RGB input must reproduce the luma-only edge points exactly"
    );
}

/// Project the 4 corners of an ID-1 card held at `yaw_deg`/`roll_deg` in front of a
/// pinhole camera at 0.5 m (`fx` in pixels).
fn project_id1_corners(
    width: usize,
    height: usize,
    fx: f64,
    yaw_deg: f64,
    roll_deg: f64,
) -> [[f64; 2]; 4] {
    let (w_m, h_m) = (ID1_WIDTH_MM * 1e-3, ID1_HEIGHT_MM * 1e-3);
    let zc = 0.5_f64;
    let (sy, cyaw) = yaw_deg.to_radians().sin_cos();
    let (sr, croll) = roll_deg.to_radians().sin_cos();
    let (cx, cy) = (width as f64 * 0.5, height as f64 * 0.5);
    let map = |sx: f64, sy_: f64| -> [f64; 2] {
        let x = sx * w_m * 0.5;
        let y = sy_ * h_m * 0.5;
        let x1 = x * croll - y * sr;
        let y1 = x * sr + y * croll;
        // p_cam = R * p_card + [0, 0, zc]: the yaw rotates the card, then the card-centre
        // translation is added in camera axes (it must not be rotated as well).
        let x2 = x1 * cyaw;
        let z2 = -x1 * sy + zc;
        [fx * x2 / z2 + cx, fx * y1 / z2 + cy]
    };
    [
        map(-1.0, -1.0),
        map(1.0, -1.0),
        map(1.0, 1.0),
        map(-1.0, 1.0),
    ]
}

/// Render a 50 MP frame containing an ID-1 card with a `blur_px`-wide soft edge, using the
/// exact signed distance to the projected (convex) card quad — the analytic equivalent of a
/// large optical blur at a fraction of the cost of a 24 px kernel over 50 M pixels.
fn render_blurred_id1_frame(
    width: usize,
    height: usize,
    blur_px: f64,
    yaw_deg: f64,
    roll_deg: f64,
    fx: f64,
) -> (Vec<f64>, [[f64; 2]; 4]) {
    let (cx, cy) = (width as f64 * 0.5, height as f64 * 0.5);
    let corners = project_id1_corners(width, height, fx, yaw_deg, roll_deg);
    // Inward half-plane distances; for a convex quad near the boundary this is the signed
    // distance up to a corner-region approximation that the ramp clamps away.
    let inward: Vec<([f64; 2], f64)> = (0..4)
        .map(|i| {
            let a = corners[i];
            let b = corners[(i + 1) % 4];
            let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
            let len = ex.hypot(ey);
            // Screen coords (y down), corners in clockwise order:
            let n = [ey / len, -ex / len];
            let sign = if n[0] * (cx - a[0]) + n[1] * (cy - a[1]) > 0.0 {
                1.0
            } else {
                -1.0
            };
            (
                [n[0] * sign, n[1] * sign],
                n[0] * sign * a[0] + n[1] * sign * a[1],
            )
        })
        .collect();
    let mut luma = vec![0.0_f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let (px, py) = (x as f64, y as f64);
            let mut min_h = f64::INFINITY;
            let mut max_h = f64::NEG_INFINITY;
            for (n, d) in &inward {
                let h = n[0] * px + n[1] * py - d;
                min_h = min_h.min(h);
                max_h = max_h.max(h);
            }
            let signed = if max_h <= 0.0 { max_h } else { min_h };
            // Cubic smoothstep, not a linear ramp: a linear ramp has a flat Sobel
            // plateau across the whole transition (argmax anywhere in +-blur/2), while
            // the smoothstep's gradient peaks exactly at the true edge.
            let t = (signed / blur_px + 0.5).clamp(0.0, 1.0);
            let step = t * t * (3.0 - 2.0 * t);
            // Fine background texture (fabric/hair): 7 px period, amplitude 0.12. Its
            // per-pixel gradient (~0.11) is stronger than the 24 px-blurred card edge
            // (~0.025), but block-averaging an 11 px block attenuates it to ~0.02.
            let tex = 0.12
                * (std::f64::consts::TAU * px / 7.0).sin()
                * (std::f64::consts::TAU * py / 9.0).sin();
            luma[y * width + x] = 0.15 + 0.60 * step + tex * (1.0 - step);
        }
    }
    (luma, corners)
}

#[test]
fn fifty_megapixel_blurred_card_needs_the_detection_pyramid() {
    let (w, h) = (8160usize, 6144usize); // 50.1 MP, same geometry class as a phone sensor
    let blur_px = 24.0; // 10-25 px optical blur
    // 25 deg yaw makes the projected card a trapezoid; the fine background texture has a
    // per-pixel gradient stronger than the 24 px-blurred card edge, which defeats the
    // full-resolution candidate/refine path (measured 41.585 px corner RMS, 63 s). An
    // 11x block average attenuates that texture ~5x before the coarse stage runs.
    let (luma, truth) = render_blurred_id1_frame(w, h, blur_px, 25.0, 3.0, 12000.0);
    let anchor = detect_payment_card_in_image(&luma, w, h, false, CardRegion::Russia)
        .expect("50 MP blurred ID-1 card must be detected through the pyramid");
    let mut rms = 0.0_f64;
    for (got, want) in anchor.sharp_corners_px.iter().zip(truth.iter()) {
        rms += (got[0] - want[0]).powi(2) + (got[1] - want[1]).powi(2);
    }
    rms = (rms / 4.0).sqrt();
    println!(
        "50 MP blurred card: truth={truth:?} detected={:?} RMS={rms:.3} px \
             m/px={:.6e}",
        anchor.sharp_corners_px, anchor.meters_per_pixel
    );
    // Measured 9.350 px on this texture stress scene (the residual outward bias comes from
    // the coarse mask including the 2.2 coarse-px blur halo); the full-resolution path
    // measures 41.585 px and is the sabotage reference this bound discriminates against.
    assert!(
        rms < 12.0,
        "50 MP pyramid detection corner RMS {rms:.3} px exceeds 12 px \
             (detected {:?}, truth {:?})",
        anchor.sharp_corners_px,
        truth
    );
}

/// A barrel-distorted frame curves the card's straight edges. Fitting lines in raw sensor
/// pixels under-corrects the corner pull-in and biases the metric scale; mapping the samples
/// through the DNG OpcodeList3 WarpRectilinear model first removes that bias, while the
/// returned corners are mapped back to sensor pixels (the privacy scrub needs raw coords).
///
/// Sabotage: ignoring the opcode in `calibrate_payment_card_id1_impl` turns the 1%
/// scale assertion red (the unrectified fit measures >2% error).
#[test]
fn warp_rectilinear_undistortion_removes_barrel_bias_from_the_card_scale() {
    let (w, h) = (640usize, 480usize);
    let (fx, fy, cx, cy) = (800.0_f64, 800.0, 320.0, 240.0);
    let z = 0.3_f64;
    let half_w = fx * ID1_WIDTH_MM * 1e-3 * 0.5 / z;
    let half_h = fy * ID1_HEIGHT_MM * 1e-3 * 0.5 / z;
    let truth = [
        [cx - half_w, cy - half_h],
        [cx + half_w, cy - half_h],
        [cx + half_w, cy + half_h],
        [cx - half_w, cy + half_h],
    ];
    let op = WarpRectilinearOpcode {
        planes: vec![
            crate::dng::WarpPlaneCoeffs {
                k: [1.0, -0.30, 0.0, 0.0],
                m: [0.0, 0.0],
            };
            3
        ],
        cx_hat: 0.5,
        cy_hat: 0.5,
    };
    let mut luma = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let p = undistort_pixel(&op, w, h, [x as f64, y as f64]);
            let inside = (p[0] - cx).abs() <= half_w && (p[1] - cy).abs() <= half_h;
            luma[y * w + x] = if inside { 0.85 } else { 0.18 };
        }
    }
    let k = CardIntrinsics { fx, fy, cx, cy };
    let distorted_truth: Vec<[f64; 2]> =
        truth.iter().map(|&p| distort_pixel(&op, w, h, p)).collect();

    let warped = detect_payment_card_in_image_with_warp(
        &luma,
        None,
        w,
        h,
        false,
        CardRegion::Russia,
        Some(k),
        Some(&op),
    )
    .expect("warped card detection");
    let true_scale = z / fx;
    let warped_err = (warped.meters_per_pixel / true_scale - 1.0).abs();
    let mut rms = 0.0_f64;
    for (got, want) in warped.sharp_corners_px.iter().zip(distorted_truth.iter()) {
        rms += (got[0] - want[0]).powi(2) + (got[1] - want[1]).powi(2);
    }
    rms = (rms / 4.0).sqrt();
    println!(
        "warp opcode: corners RMS {rms:.3} px vs distorted truth, scale err {:.3}%",
        warped_err * 100.0
    );
    assert!(
        warped_err < 0.01,
        "rectified card scale must recover z/fx within 1%, got {:.3}%",
        warped_err * 100.0
    );
    assert!(
        rms < 2.0,
        "rectified sharp corners must stay on the distorted card quad (RMS {rms:.3} px)"
    );

    // Unrectified fit: either the curved-edge candidate fails outright or the scale is
    // measurably biased; both are failures of the raw-pixel path this test discriminates.
    match detect_payment_card_in_image_with_warp(
        &luma,
        None,
        w,
        h,
        false,
        CardRegion::Russia,
        Some(k),
        None,
    ) {
        Ok(raw) => {
            let raw_err = (raw.meters_per_pixel / true_scale - 1.0).abs();
            println!("warp opcode: unrectified scale err {:.3}%", raw_err * 100.0);
            assert!(
                raw_err > 0.01,
                "barrel distortion must bias the unrectified scale by >1%, got {:.3}%",
                raw_err * 100.0
            );
        }
        Err(e) => println!("warp opcode: unrectified detection failed as expected: {e}"),
    }
}

#[test]
fn ransac_card_edge_fit_rejects_a_finger_occluder() {
    // 100 px card side; the last 20% of the sampled edge is replaced by a finger-like
    // cluster 8 px off the true line (plain TLS splits the difference and tilts).
    let mut pts = Vec::new();
    for i in 0..25 {
        let x = i as f64 * 4.0;
        let y = if i >= 20 { 8.0 } else { 0.0 };
        pts.push([x, y]);
    }
    let line_angle_deg = |l: [f64; 3]| -> f64 {
        assert!(l[1].abs() > 0.5, "edge line must not be near-vertical here");
        (-l[0] / l[1]).atan().to_degrees()
    };
    let plain = fit_line_tls(&pts).expect("plain TLS");
    let robust = fit_line_tls_ransac(&pts, 0.6).expect("RANSAC TLS");
    let plain_err = line_angle_deg(plain).abs();
    let robust_err = line_angle_deg(robust).abs();
    println!(
        "card side with 20% occluder: plain TLS angle error {plain_err:.3} deg, RANSAC {robust_err:.3} deg"
    );
    assert!(
        plain_err > 2.0,
        "plain TLS must be tilted by the outlier cluster, got {plain_err:.3} deg"
    );
    assert!(
        robust_err < 0.5,
        "RANSAC+TLS must recover the true edge angle, got {robust_err:.3} deg"
    );

    // End to end: the four-side calibration keeps the sharp top corners on y = 0.
    let top: Vec<[f64; 2]> = pts;
    let right: Vec<[f64; 2]> = (0..20).map(|i| [100.0, 8.0 + i as f64 * 2.4]).collect();
    let bot: Vec<[f64; 2]> = (0..20).map(|i| [i as f64 * 5.0, 60.0]).collect();
    let left: Vec<[f64; 2]> = (0..20).map(|i| [0.0, 8.0 + i as f64 * 2.4]).collect();
    let anchor =
        calibrate_payment_card_id1([&top, &right, &bot, &left], None, false, CardRegion::Russia)
            .expect("calibration must survive one occluded side");
    let [tl, tr, _, _] = anchor.sharp_corners_px;
    assert!(
        tl[1].abs() < 1.0 && tr[1].abs() < 1.0,
        "occluded top side must extrapolate to y=0, got tl={tl:?} tr={tr:?}"
    );
}

#[test]
fn schur_backend_reports_actual_precision_not_the_fp4_request() {
    // The CPU reference genuinely runs FP4 E2M1 Base-13, so it compares equal to that label.
    assert_eq!(SchurBackend::CpuFp4Base13, TensorBackend::Fp4E2m1Base13);
    assert_eq!(SchurBackend::CpuFp4Base13.gpu_precision(), None);
    // A GPU dispatch that resolved to FP8 or INT8 must not be reported as FP4 Base-13.
    for (precision, label) in [
        (CudaTensorPrecision::Fp8E4m3, TensorBackend::Fp8E4m3),
        (CudaTensorPrecision::Int8, TensorBackend::Int8),
    ] {
        let backend = SchurBackend::Gpu(precision);
        assert_eq!(backend, label);
        assert_ne!(
            backend,
            TensorBackend::Fp4E2m1Base13,
            "{backend} must not claim the FP4 arithmetic ran"
        );
        assert_eq!(backend.gpu_precision(), Some(precision));
    }
    let fp16 = SchurBackend::Gpu(CudaTensorPrecision::Fp16);
    assert_ne!(fp16, TensorBackend::Fp4E2m1Base13);
    assert_eq!(fp16.gpu_precision(), Some(CudaTensorPrecision::Fp16));
    assert!(fp16.to_string().contains("FP16"));
    // NVFP4 E2M1 is the Blackwell Base-13 FP4 path, so it does equal the FP4 label.
    assert_eq!(
        SchurBackend::Gpu(CudaTensorPrecision::Nvfp4E2m1),
        TensorBackend::Fp4E2m1Base13
    );
}

#[test]
fn glomap_so3_averaging_and_ozaki2_fp4_rolling_shutter_ba_converge_sub_pixel() {
    // 3 cameras viewing a 3D ear + Russian ID-1 card landmark cloud with rolling shutter & VCM breathing
    let gt_rots = [
        MAT3_ID,
        so3_exp([0.04, 0.22, -0.03]),
        so3_exp([-0.05, -0.20, 0.02]),
    ];
    let gt_trans = [[0.0, 0.0, 0.35], [-0.08, 0.01, 0.36], [0.08, -0.01, 0.34]];

    // Test GLOMAP SO(3) rotation averaging from noisy initial guesses
    let edges = vec![
        RelativeRotationEdge {
            cam_i: 0,
            cam_j: 1,
            r_ij: mat3_mul(&gt_rots[1], &mat3_transpose(&gt_rots[0])),
            weight: 1.0,
        },
        RelativeRotationEdge {
            cam_i: 0,
            cam_j: 2,
            r_ij: mat3_mul(&gt_rots[2], &mat3_transpose(&gt_rots[0])),
            weight: 1.0,
        },
        RelativeRotationEdge {
            cam_i: 1,
            cam_j: 2,
            r_ij: mat3_mul(&gt_rots[2], &mat3_transpose(&gt_rots[1])),
            weight: 1.0,
        },
    ];
    let noisy_init = [
        MAT3_ID,
        mat3_mul(&so3_exp([0.08, -0.06, 0.05]), &gt_rots[1]),
        mat3_mul(&so3_exp([-0.07, 0.09, -0.04]), &gt_rots[2]),
    ];
    let avg_rots = glomap_so3_rotation_averaging(3, &edges, &noisy_init, 40);
    for c in 0..3 {
        let err = so3_log(&mat3_mul(&avg_rots[c], &mat3_transpose(&gt_rots[c])));
        let rad = (err[0] * err[0] + err[1] * err[1] + err[2] * err[2]).sqrt();
        assert!(
            rad < 1e-6,
            "GLOMAP rotation averaging cam {c} err = {rad:e}"
        );
    }

    // Ground-truth 3D landmarks (including 2 Russian ID-1 card corners 85.60 mm apart)
    let gt_pts = vec![
        [0.0, 0.0, 0.0],
        [0.08560, 0.0, 0.0],
        [0.08560, 0.05398, 0.0],
        [0.0, 0.05398, 0.0],
        [-0.04, -0.03, 0.02],
        [0.03, -0.04, -0.02],
        [-0.03, 0.06, 0.03],
        [0.06, 0.07, -0.03],
    ];

    let mut gt_cams = Vec::new();
    for c in 0..3 {
        gt_cams.push(RollingShutterCamera {
            rot: gt_rots[c],
            trans: gt_trans[c],
            omega_rad_s: [0.05, -0.08, 0.02],
            vel_m_s: [0.01, -0.005, 0.0],
            fx: 3000.0,
            fy: 3000.0,
            cx: 2040.0,
            cy: 1530.0,
            width: 4080.0,
            height: 3060.0,
            vcm_focal_scale: if c == 1 { 1.003 } else { 1.0 },
            rolling_shutter_skew_s: 0.038,
            ois_shift_px: [1.2 * (c as f64), -0.8 * (c as f64)],
        });
    }

    // Generate exact rolling-shutter 2D observations
    let mut obs = Vec::new();
    for (ci, cam) in gt_cams.iter().enumerate() {
        for (pi, &pt) in gt_pts.iter().enumerate() {
            let rough = cam.project_at_row(pt, 1530.0, None);
            let exact = cam.project_at_row(pt, rough[1], None);
            obs.push(BaObservation {
                cam_idx: ci,
                pt_idx: pi,
                u_px: exact[0],
                v_px: exact[1],
            });
        }
    }

    // Perturb camera 1 & 2 poses + 3D points + reset VCM breathing to 1.0
    let mut cams = gt_cams.clone();
    cams[1].trans[0] += 0.004;
    cams[1].rot = mat3_mul(&so3_exp([0.012, -0.010, 0.008]), &cams[1].rot);
    cams[1].vcm_focal_scale = 1.0;
    cams[2].trans[1] -= 0.003;
    let mut pts = gt_pts.clone();
    for (i, p) in pts.iter_mut().enumerate() {
        if i >= 2 {
            p[0] += 0.0015 * ((i as f64).sin());
            p[2] -= 0.0020 * ((i as f64).cos());
        }
    }

    let gauges = vec![MetricGaugeConstraint {
        pt_a: 0,
        pt_b: 1,
        target_dist_m: ID1_WIDTH_MM * 1e-3,
        weight: 1e5,
    }];

    let rep = bundle_adjust_ozaki2_fp4_schur(&mut cams, &mut pts, &obs, &gauges, None, 10.0, 14);
    assert_eq!(rep.schur_backend, TensorBackend::Fp4E2m1Base13);
    assert_eq!(rep.schur_backend, SchurBackend::CpuFp4Base13);
    assert_eq!(rep.schur_backend.gpu_precision(), None);
    assert!(
        rep.final_rms_px < 0.05 && rep.final_rms_px < rep.initial_rms_px * 0.05,
        "Ozaki-II FP4 Schur BA failed to converge: init={:.3} px -> final={:.4} px",
        rep.initial_rms_px,
        rep.final_rms_px
    );
    // `iterations` reports accepted LM steps, not the 14-iteration budget: LM rejects an
    // overshooting step (raising lambda) whenever a Gauss-Newton step increases the RMS.
    assert!(
        rep.iterations >= 1 && rep.iterations < 14,
        "accepted LM steps must be a strict subset of the 14 attempted iterations, got {}",
        rep.iterations
    );
    assert!(
        rep.metric_scale_error_mm < 0.5,
        "ID-1 metric gauge residual too large: {:.3} mm",
        rep.metric_scale_error_mm
    );
}

/// The Stage-2 tangent update left-multiplies each camera (`R_c <- Exp(d) R_c`),
/// so the camera-i gradient must be conjugated by `R_ij^T`: `Exp(d_i) R_i` enters
/// the residual as `Exp(R_ij d_i) R_err`. The pre-fix update used the raw residual
/// log, which is only correct for `R_ij ~ I`; for the two-radian landmark pair
/// below the camera-i step points into the wrong frame and the iteration diverges
/// (measured with the pre-fix update: 2.0 rad camera-1 error after 40 iterations,
/// versus 9e-14 with the conjugation).
///
/// The relative rotation comes from landmark correspondences alone: three
/// orthonormal world directions seen by the pinned camera 0 give `R_10 = B1^T`
/// (since `B0 = I`), and a fourth off-axis landmark reprojects through the result.
///
/// Sabotage: `ABRAS_SABOTAGE_GLOMAP_NO_CONJUGATION=1` restores the unconjugated
/// update and turns this test red.
#[test]
fn glomap_landmark_correspondences_recover_a_two_radian_rotation() {
    let normalize = |v: [f64; 3]| -> [f64; 3] {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    };

    // Camera-1 ground truth: a 2 rad rotation — well past the 1.32 rad point
    // where the unconjugated iteration's strongest error mode stops contracting.
    let axis = normalize([0.3, -0.5, 0.8]);
    let theta = 2.0_f64;
    let r_gt = so3_exp([axis[0] * theta, axis[1] * theta, axis[2] * theta]);

    // Landmark directions in the pinned camera-0 frame: an orthonormal triad so
    // the relative rotation is recoverable from correspondences alone, plus an
    // off-axis landmark for the reprojection check.
    let dirs0 = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        normalize([0.4, 0.7, -0.55]),
    ];
    let dirs1 = dirs0.map(|d| mat3_vec(&r_gt, d));

    // B1 has the camera-1 bearings as columns; B0 = I, so the landmark-derived
    // relative rotation is `R_10 = B0 B1^T = B1^T`.
    let b1 = [
        [dirs1[0][0], dirs1[1][0], dirs1[2][0]],
        [dirs1[0][1], dirs1[1][1], dirs1[2][1]],
        [dirs1[0][2], dirs1[1][2], dirs1[2][2]],
    ];
    let r10 = mat3_transpose(&b1);

    let edges = [RelativeRotationEdge {
        cam_i: 1,
        cam_j: 0,
        r_ij: r10,
        weight: 1.0,
    }];

    // Noisy initialization: camera 1 off by 0.1 rad about an axis perpendicular to
    // the true rotation axis — the component the unconjugated update cannot damp.
    let perp_in = [0.8, 0.5, -0.1];
    let along = perp_in[0] * axis[0] + perp_in[1] * axis[1] + perp_in[2] * axis[2];
    let perp = normalize([
        perp_in[0] - along * axis[0],
        perp_in[1] - along * axis[1],
        perp_in[2] - along * axis[2],
    ]);
    let init = [
        MAT3_ID,
        mat3_mul(
            &so3_exp([perp[0] * 0.1, perp[1] * 0.1, perp[2] * 0.1]),
            &r_gt,
        ),
    ];

    let avg = glomap_so3_rotation_averaging(2, &edges, &init, 40);
    assert_eq!(avg[0], MAT3_ID, "camera 0 must stay pinned at its gauge");
    let err = so3_log(&mat3_mul(&avg[1], &mat3_transpose(&r_gt)));
    let rad = (err[0] * err[0] + err[1] * err[1] + err[2] * err[2]).sqrt();
    assert!(
        rad < 1e-9,
        "landmark-derived rotation averaging must recover the 2 rad rotation, \
             camera-1 error {rad:e} rad (phi {err:?})"
    );

    // Reproject the off-axis landmark through the recovered rotation.
    let pred = mat3_vec(&avg[1], dirs0[3]);
    let reproj = ((pred[0] - dirs1[3][0]).powi(2)
        + (pred[1] - dirs1[3][1]).powi(2)
        + (pred[2] - dirs1[3][2]).powi(2))
    .sqrt();
    assert!(
        reproj < 1e-9,
        "off-axis landmark reprojection error {reproj:e}"
    );
}

/// Live GPU-vs-CPU parity for the Stage-2 rolling-shutter Schur GEMM
/// `W * (V^-1 * W^T)` — the only GPU-dispatched product in the BA solve.
///
/// The CUDA path runs the same exact-u128 Ozaki-II CRT reconstruction and the same
/// single round-to-nearest-even `f64` conversion as the CPU reference, so the entire
/// LM trajectory is asserted **bit-for-bit identical** (`f64::to_bits`), not
/// tolerance-equal. A missing runtime is a hard failure under
/// `ABRAS_REQUIRE_CUDA_TESTS=1`; a silent CPU fallback while the runtime is live is
/// also a failure, never a skip.
///
/// Sabotage: `ABRAS_SABOTAGE_SCAN_BA_GPU_PARITY=1` perturbs one GPU-side initial
/// point by 1e-9 m, which must turn the bit-exact comparison red.
#[cfg(feature = "cuda")]
#[test]
fn cuda_scan_ba_schur_matches_cpu_bit_exact() {
    const TEST: &str = "cuda_scan_ba_schur_matches_cpu_bit_exact";
    let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(TEST) else {
        return;
    };

    // Deterministic 3-camera / 8-point scene, identical to the CPU BA convergence test
    // above: a 3D ear + Russian ID-1 card landmark cloud with rolling shutter and VCM
    // focus breathing.
    let gt_rots = [
        MAT3_ID,
        so3_exp([0.04, 0.22, -0.03]),
        so3_exp([-0.05, -0.20, 0.02]),
    ];
    let gt_trans = [[0.0, 0.0, 0.35], [-0.08, 0.01, 0.36], [0.08, -0.01, 0.34]];
    let gt_pts = vec![
        [0.0, 0.0, 0.0],
        [0.08560, 0.0, 0.0],
        [0.08560, 0.05398, 0.0],
        [0.0, 0.05398, 0.0],
        [-0.04, -0.03, 0.02],
        [0.03, -0.04, -0.02],
        [-0.03, 0.06, 0.03],
        [0.06, 0.07, -0.03],
    ];

    let mut gt_cams = Vec::new();
    for c in 0..3 {
        gt_cams.push(RollingShutterCamera {
            rot: gt_rots[c],
            trans: gt_trans[c],
            omega_rad_s: [0.05, -0.08, 0.02],
            vel_m_s: [0.01, -0.005, 0.0],
            fx: 3000.0,
            fy: 3000.0,
            cx: 2040.0,
            cy: 1530.0,
            width: 4080.0,
            height: 3060.0,
            vcm_focal_scale: if c == 1 { 1.003 } else { 1.0 },
            rolling_shutter_skew_s: 0.038,
            ois_shift_px: [1.2 * (c as f64), -0.8 * (c as f64)],
        });
    }

    // Exact rolling-shutter 2D observations.
    let mut obs = Vec::new();
    for (ci, cam) in gt_cams.iter().enumerate() {
        for (pi, &pt) in gt_pts.iter().enumerate() {
            let rough = cam.project_at_row(pt, 1530.0, None);
            let exact = cam.project_at_row(pt, rough[1], None);
            obs.push(BaObservation {
                cam_idx: ci,
                pt_idx: pi,
                u_px: exact[0],
                v_px: exact[1],
            });
        }
    }

    // Same perturbations the CPU test uses: camera 1/2 pose error and 3D point noise,
    // with camera 1's VCM breathing reset to 1.0.
    let mut init_cams = gt_cams.clone();
    init_cams[1].trans[0] += 0.004;
    init_cams[1].rot = mat3_mul(&so3_exp([0.012, -0.010, 0.008]), &init_cams[1].rot);
    init_cams[1].vcm_focal_scale = 1.0;
    init_cams[2].trans[1] -= 0.003;
    let mut init_pts = gt_pts.clone();
    for (i, p) in init_pts.iter_mut().enumerate() {
        if i >= 2 {
            p[0] += 0.0015 * ((i as f64).sin());
            p[2] -= 0.0020 * ((i as f64).cos());
        }
    }
    let gauges = vec![MetricGaugeConstraint {
        pt_a: 0,
        pt_b: 1,
        target_dist_m: ID1_WIDTH_MM * 1e-3,
        weight: 1e5,
    }];

    // CPU reference run.
    let mut cpu_cams = init_cams.clone();
    let mut cpu_pts = init_pts.clone();
    let cpu_rep =
        bundle_adjust_ozaki2_fp4_schur(&mut cpu_cams, &mut cpu_pts, &obs, &gauges, None, 10.0, 14);
    assert_eq!(cpu_rep.schur_backend, SchurBackend::CpuFp4Base13);
    assert!(
        cpu_rep.final_rms_px < 0.05 && cpu_rep.final_rms_px < cpu_rep.initial_rms_px * 0.05,
        "CPU reference BA failed to converge: {:.3} -> {:.4} px",
        cpu_rep.initial_rms_px,
        cpu_rep.final_rms_px
    );

    // GPU run from an identical starting state (except under sabotage).
    let sabotage = matches!(
        std::env::var("ABRAS_SABOTAGE_SCAN_BA_GPU_PARITY")
            .ok()
            .as_deref(),
        Some("1") | Some("true")
    );
    let mut gpu_cams = init_cams.clone();
    let mut gpu_pts = init_pts.clone();
    if sabotage {
        gpu_pts[5][0] += 1e-9;
    }
    let gpu_rep = bundle_adjust_ozaki2_fp4_schur_with_cuda(
        &mut gpu_cams,
        &mut gpu_pts,
        &obs,
        &gauges,
        None,
        10.0,
        14,
        true,
        CudaTensorPrecision::Auto,
    );
    let resolved = gpu_rep.schur_backend.gpu_precision().unwrap_or_else(|| {
        panic!(
            "Schur GEMM fell back to the CPU reference (backend {:?}) although the CUDA \
                 runtime is live and ABRAS_REQUIRE_CUDA_TESTS governs this test",
            gpu_rep.schur_backend
        )
    });
    assert_eq!(gpu_rep.schur_backend, SchurBackend::Gpu(resolved));

    println!(
        "scan BA Schur parity: cpu={:?} gpu={:?} (resolved {:?}) | iterations cpu={} gpu={} \
             | rms cpu={:.12} gpu={:.12} | metric_mm cpu={:.9} gpu={:.9} | sabotage={}",
        cpu_rep.schur_backend,
        gpu_rep.schur_backend,
        resolved,
        cpu_rep.iterations,
        gpu_rep.iterations,
        cpu_rep.final_rms_px,
        gpu_rep.final_rms_px,
        cpu_rep.metric_scale_error_mm,
        gpu_rep.metric_scale_error_mm,
        sabotage
    );

    let assert_bits = |a: f64, b: f64, what: &str| {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{what}: CPU {a:?} (bits {:#018x}) != GPU {b:?} (bits {:#018x})",
            a.to_bits(),
            b.to_bits()
        );
    };

    // Report scalar parity first: it names the trajectory divergence directly.
    assert_eq!(
        cpu_rep.iterations, gpu_rep.iterations,
        "accepted LM step count diverged: CPU {} != GPU {}",
        cpu_rep.iterations, gpu_rep.iterations
    );
    assert_bits(
        cpu_rep.initial_rms_px,
        gpu_rep.initial_rms_px,
        "initial_rms_px",
    );
    assert_bits(cpu_rep.final_rms_px, gpu_rep.final_rms_px, "final_rms_px");
    assert_bits(
        cpu_rep.max_vcm_breathing_pct,
        gpu_rep.max_vcm_breathing_pct,
        "max_vcm_breathing_pct",
    );
    assert_bits(
        cpu_rep.metric_scale_error_mm,
        gpu_rep.metric_scale_error_mm,
        "metric_scale_error_mm",
    );

    // Full camera-state parity, every f64 field.
    assert_eq!(cpu_cams.len(), gpu_cams.len());
    for (ci, (c, g)) in cpu_cams.iter().zip(gpu_cams.iter()).enumerate() {
        for r in 0..3 {
            for k in 0..3 {
                assert_bits(c.rot[r][k], g.rot[r][k], &format!("cam {ci} rot[{r}][{k}]"));
            }
        }
        for k in 0..3 {
            assert_bits(c.trans[k], g.trans[k], &format!("cam {ci} trans[{k}]"));
            assert_bits(
                c.omega_rad_s[k],
                g.omega_rad_s[k],
                &format!("cam {ci} omega_rad_s[{k}]"),
            );
            assert_bits(
                c.vel_m_s[k],
                g.vel_m_s[k],
                &format!("cam {ci} vel_m_s[{k}]"),
            );
        }
        assert_bits(c.fx, g.fx, &format!("cam {ci} fx"));
        assert_bits(c.fy, g.fy, &format!("cam {ci} fy"));
        assert_bits(c.cx, g.cx, &format!("cam {ci} cx"));
        assert_bits(c.cy, g.cy, &format!("cam {ci} cy"));
        assert_bits(c.width, g.width, &format!("cam {ci} width"));
        assert_bits(c.height, g.height, &format!("cam {ci} height"));
        assert_bits(
            c.vcm_focal_scale,
            g.vcm_focal_scale,
            &format!("cam {ci} vcm_focal_scale"),
        );
        assert_bits(
            c.rolling_shutter_skew_s,
            g.rolling_shutter_skew_s,
            &format!("cam {ci} rolling_shutter_skew_s"),
        );
        for k in 0..2 {
            assert_bits(
                c.ois_shift_px[k],
                g.ois_shift_px[k],
                &format!("cam {ci} ois_shift_px[{k}]"),
            );
        }
    }

    // Full 3D-point parity.
    assert_eq!(cpu_pts.len(), gpu_pts.len());
    for (pi, (p, q)) in cpu_pts.iter().zip(gpu_pts.iter()).enumerate() {
        for k in 0..3 {
            assert_bits(p[k], q[k], &format!("point {pi}[{k}]"));
        }
    }

    // The metric gauge must still resolve on the GPU trajectory.
    assert!(
        gpu_rep.metric_scale_error_mm < 0.5,
        "GPU BA metric gauge residual too large: {:.3} mm",
        gpu_rep.metric_scale_error_mm
    );
}

#[test]
fn stage3_2dgs_pgsr_tsdf_to_stage4_watertight_fmm_bem_end_to_end() {
    let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 2);
    let surfels = sample_surfels_from_mesh(&head);

    // Verify the 2DGS/PGSR-inspired depth-distortion & normal-consistency losses are 0 for an aligned single plane
    let hits = vec![(0.25, 0.95, [0.0, 0.0, 1.0])];
    let (depth, l_dist, l_norm) = evaluate_surfel_ray_losses(&hits, [0.0, 0.0, 1.0]);
    assert!((depth - 0.25).abs() < 1e-12);
    assert!(l_dist < 1e-12 && l_norm < 1e-12);

    let anchor = calibrate_square_fiducial_anchor(
        [
            [100.0, 100.0],
            [300.0, 100.0],
            [300.0, 300.0],
            [100.0, 300.0],
        ],
        40.0,
    )
    .expect("anchor");
    let ba = BundleAdjustmentReport {
        initial_rms_px: 12.0,
        final_rms_px: 0.02,
        max_vcm_breathing_pct: 0.31,
        metric_scale_error_mm: 0.04,
        schur_backend: SchurBackend::CpuFp4Base13,
        iterations: 10,
    };

    let out = run_stage3_to_stage4_to_fmm_bem(anchor, ba, &surfels, 12, 12, 0.06, 344.85, false)
        .expect("Stage 3 -> Stage 4 -> FMM-BEM handoff");
    assert!(out.mesh_stats.is_watertight);
    let h_l = out.solver.solve_reciprocal_hrtfs(
        1000.0,
        344.85,
        &[[0.0, 2.0, 0.0]],
        out.solver.left_ear_elem,
        false,
    )[0];
    assert!(h_l.norm().is_finite() && h_l.norm() > 0.5);
}

/// `h_max_m` below the remesher's 0.8 mm sizing floor is refused, not silently clamped:
/// the sizing band `[0.8 mm, min(8 mm, h_max)]` would be empty, and shipping the default
/// floor under a smaller request would violate the caller's acoustic bound. The refusal
/// happens before any meshing, so this is the cheap boundary of the public scan entry
/// point (`--max-edge-mm` passes sub-floor values through unchanged to here).
#[test]
fn sub_floor_h_max_is_refused_by_the_scan_pipeline() {
    let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 2);
    let surfels = sample_surfels_from_mesh(&head);
    let anchor = calibrate_square_fiducial_anchor(
        [
            [100.0, 100.0],
            [300.0, 100.0],
            [300.0, 300.0],
            [100.0, 300.0],
        ],
        40.0,
    )
    .expect("anchor");
    let ba = BundleAdjustmentReport {
        initial_rms_px: 12.0,
        final_rms_px: 0.02,
        max_vcm_breathing_pct: 0.31,
        metric_scale_error_mm: 0.04,
        schur_backend: SchurBackend::CpuFp4Base13,
        iterations: 10,
    };
    let err = run_stage3_to_stage4_to_fmm_bem_with_remesh_budget(
        anchor,
        ba,
        &surfels,
        12,
        12,
        0.5e-3,
        344.85,
        false,
        DEFAULT_MAX_REMESH_FACES,
    )
    .expect_err("0.5 mm h_max must be refused, not clamped to the 0.8 mm floor");
    let msg = format!("{err}");
    assert!(
        msg.contains("min_edge_m") && msg.contains("refusing to clamp the band silently"),
        "the refusal must name the band contradiction, got: {msg}"
    );
}

/// Synthetic fixture for the real card detector and the privacy path: three pinhole views
/// of a textured head-sized sphere plus a bright GOST ID-1 debit card with rounded corners
/// and an ISO 7816-2 chip, rendered in view 0.
struct CardSphereFixture {
    w: usize,
    h: usize,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    px_per_mm: f64,
    card_x0: f64,
    card_y0: f64,
    card_w: f64,
    card_h: f64,
    frames_rgb: Vec<Vec<[f64; 3]>>,
    frames_luma: Vec<Vec<f64>>,
}

fn card_and_sphere_fixture() -> CardSphereFixture {
    card_and_sphere_fixture_sized(160, 120)
}

/// [`card_and_sphere_fixture`] on a wider sensor. The privacy contract test uses this to
/// reach the regime real frames live in: CLAHE tiles are `width / 8` px, so on a 160 px
/// frame a tile (20 px) is exactly the background mask's 20 px margin and no unmasked
/// pixel ever depends on a scrubbed tile; at 320 px the tile is 40 px and it does.
fn card_and_sphere_fixture_sized(w: usize, h: usize) -> CardSphereFixture {
    // Render 3 realistic pinhole views of a textured 3D head-sized sphere + a bright
    // GOST ID-1 debit card with rounded corners (r=3.18mm) and an ISO 7816-2 chip!
    let fx = 160.0;
    let fy = 160.0;
    let cx = 80.0;
    let cy = 60.0;

    // Card rendered in view 0 at exact 0.5 px/mm (42.8 x 27.0 px, corner radius 1.59 px)
    // centered at (40, 32) on a dark background, plus textured 3D landmarks on a sphere
    // of radius 0.085 m centered at (0.04, 0.02, 0.35).
    let px_per_mm = 0.5_f64;
    let card_w = ID1_WIDTH_MM * px_per_mm;
    let card_h = ID1_HEIGHT_MM * px_per_mm;
    let card_r = ID1_CORNER_RADIUS_MM * px_per_mm;
    let card_x0 = 18.0_f64;
    let card_y0 = 16.0_f64;

    let sphere_c = [0.03, 0.015, 0.36];
    let sphere_r = 0.085;
    let mut landmarks = Vec::new();
    for iy in 0..5 {
        for ix in 0..6 {
            let az = -0.85 + (ix as f64) * 0.34;
            let el = -0.55 + (iy as f64) * 0.275;
            let p = [
                sphere_c[0] + sphere_r * el.cos() * az.sin(),
                sphere_c[1] + sphere_r * el.sin(),
                sphere_c[2] - sphere_r * el.cos() * az.cos(),
            ];
            // Unique binary patch per landmark (the `landmark_patch` doc records why a
            // shared checkerboard is ambiguous to contrast-invariant ZNCC; under P1-5's
            // CLAHE the aliasing is amplified and the fused cloud fragments).
            landmarks.push((p, landmark_patch(iy * 6 + ix)));
        }
    }

    let cam_poses = [
        (MAT3_ID, [0.0, 0.0, 0.0]),
        (so3_exp([0.01, 0.09, 0.0]), [-0.032, 0.002, 0.004]),
        (so3_exp([-0.01, -0.08, 0.005]), [0.030, -0.003, 0.003]),
    ];

    let mut frames_rgb = Vec::new();
    let mut frames_luma = Vec::new();
    for (vi, &(rot, trans)) in cam_poses.iter().enumerate() {
        let mut luma = vec![0.08_f64; w * h];
        if vi == 0 {
            // Draw GOST ID-1 card with exact rounded corners + darker chip pad
            for y in 0..h {
                for x in 0..w {
                    let lx = (x as f64) - card_x0;
                    let ly = (y as f64) - card_y0;
                    if lx >= 0.0 && lx <= card_w && ly >= 0.0 && ly <= card_h {
                        let dx = (card_r - lx).max(0.0).max(lx - (card_w - card_r));
                        let dy = (card_r - ly).max(0.0).max(ly - (card_h - card_r));
                        if dx * dx + dy * dy <= card_r * card_r {
                            luma[y * w + x] = 0.85;
                            let cx_chip = ISO7816_CHIP_CENTER_X_MM * px_per_mm;
                            let cy_chip = ISO7816_CHIP_CENTER_Y_MM * px_per_mm;
                            if (lx - cx_chip).abs() < 2.2 && (ly - cy_chip).abs() < 1.8 {
                                luma[y * w + x] = 0.35;
                            }
                        }
                    }
                }
            }
        }
        // Project the unique 9x9 binary patch of every 3D sphere landmark. The patches sit
        // on a ~12 px grid at this sphere radius, so they do not overlap.
        for &(pt, ref patch) in &landmarks {
            let pc = v3_add(mat3_vec(&rot, pt), trans);
            let u = fx * (pc[0] / pc[2]) + cx;
            let v = fy * (pc[1] / pc[2]) + cy;
            for dy in -4isize..=4 {
                for dx in -4isize..=4 {
                    let px = (u.round() as isize + dx).clamp(0, (w - 1) as isize) as usize;
                    let py = (v.round() as isize + dy).clamp(0, (h - 1) as isize) as usize;
                    luma[py * w + px] = patch[(dy + 4) as usize][(dx + 4) as usize];
                }
            }
        }
        // The sphere surface is skin-like: tint the mask RGB chromatically so the P1-5
        // wall cut (bright *neutral* surfaces) cannot swallow the tracked landmarks.
        let rgb: Vec<[f64; 3]> = luma.iter().map(|&g| fixture_skin_rgb(g)).collect();
        frames_rgb.push(rgb);
        frames_luma.push(luma);
    }

    CardSphereFixture {
        w,
        h,
        fx,
        fy,
        cx,
        cy,
        px_per_mm,
        card_x0,
        card_y0,
        card_w,
        card_h,
        frames_rgb,
        frames_luma,
    }
}

#[test]
fn real_image_space_russian_card_detector_and_privacy_scrub_and_multiview_sfm() {
    let CardSphereFixture {
        w,
        h,
        fx,
        fy,
        cx,
        cy,
        px_per_mm,
        card_x0,
        card_y0,
        card_w,
        card_h,
        frames_rgb,
        frames_luma,
    } = card_and_sphere_fixture();

    // 1. Real image-space GOST ID-1 card detector recovers exact metric scale within 5%
    let det = detect_payment_card_in_image(&frames_luma[0], w, h, false, CardRegion::Russia)
        .expect("detect real rendered ID-1 card");
    let true_m_per_px = 1e-3 / px_per_mm;
    let scale_rel_err = (det.meters_per_pixel - true_m_per_px).abs() / true_m_per_px;
    assert!(
        scale_rel_err < 0.06,
        "detected card scale {:.5} m/px too far from true {:.5} m/px (err {:.1}%)",
        det.meters_per_pixel,
        true_m_per_px,
        scale_rel_err * 100.0
    );

    // 2. Real privacy scrubber must blank card interior pixels in-place!
    let mut rgb_chk = frames_rgb[0].clone();
    let mut luma_chk = frames_luma[0].clone();
    let scrubbed = scrub_card_privacy_in_place(&mut rgb_chk, &mut luma_chk, w, h, &det);
    assert!(
        scrubbed > 400,
        "privacy scrub must blank interior pixels, got {scrubbed}"
    );
    let mid_idx = ((card_y0 + card_h * 0.5) as usize) * w + ((card_x0 + card_w * 0.5) as usize);
    assert_eq!(luma_chk[mid_idx], 0.0);

    // 3. Full end-to-end REAL multi-view reconstruction (NO synthetic head!)
    let cfg = MultiViewScanConfig {
        anchor_kind: MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::Russia,
            vertical_layout: false,
        },
        fx,
        fy,
        cx,
        cy,
        tsdf_res: 12,
        winding_res: 12,
        max_edge_m: 0.06,
        max_remesh_faces: DEFAULT_MAX_REMESH_FACES,
        speed_of_sound_m_s: 344.85,
        use_cuda: false,
        cuda_tensor_precision: CudaTensorPrecision::Auto,
        depth_hint_stride: 0,
    };
    let out = reconstruct_from_multiview_images(&frames_rgb, &frames_luma, w, h, &cfg, None, None)
        .expect("end-to-end real multi-view image reconstruction");
    assert!(out.mesh_stats.is_watertight);
    assert!(out.mesh_stats.faces >= 20);
    assert!(out.ba_report.final_rms_px.is_finite());

    // 4. Negative / Sabotage check: blank image MUST fail card detection cleanly (never fake!)
    let blank = vec![0.1_f64; w * h];
    assert!(detect_payment_card_in_image(&blank, w, h, false, CardRegion::Russia).is_err());
}

/// Bit-exact signature of everything a reconstruction derives from frame 0: cameras, BA
/// residual, mesh, and the object centroid. Floats compare by `to_bits`, so the `A == C`
/// equivalence below is exact rather than tolerance-based.
fn reconstruction_bits(
    out: &ScanPipelineOutput,
) -> (Vec<u64>, Vec<u64>, Vec<usize>, u64, Vec<u64>) {
    let mut cams = Vec::new();
    for cam in &out.cams {
        for row in &cam.rot {
            for &v in row {
                cams.push(v.to_bits());
            }
        }
        for &v in &cam.trans {
            cams.push(v.to_bits());
        }
    }
    let mut verts = Vec::new();
    for v in &out.mesh.vertices {
        for &c in v {
            verts.push(c.to_bits());
        }
    }
    let faces: Vec<usize> = out
        .mesh
        .faces
        .iter()
        .flat_map(|f| f.iter().copied())
        .collect();
    (
        cams,
        verts,
        faces,
        out.ba_report.final_rms_px.to_bits(),
        out.object_centroid.iter().map(|v| v.to_bits()).collect(),
    )
}

/// End-to-end privacy-mask contract (defect ledger: `privacy_masked = true` had no
/// end-to-end test). The real card detector marks its anchor `privacy_masked = true`
/// (scan.rs:489), and [`reconstruct_from_multiview_images`] must scrub the frame-0 working
/// copies before feature extraction (scan.rs:5505-5523). The documented byte effect of
/// [`scrub_card_privacy_in_place`] (scan.rs:3443-3452) is exactly: `rgb = [0, 0, 0]` and
/// `luma = 0.0` for every pixel where [`is_inside_card_privacy_mask`] holds — the card's
/// sharp-corner quad inset 4% toward its centroid (scan.rs:703-707) — and no other pixel.
///
/// The real multi-view pipeline runs four ways on the same synthetic card+sphere frames:
///   A: internal detection (`privacy_masked = true`) -> the branch scrubs frame 0;
///   B: caller anchor with `privacy_masked = false` -> raw frame 0 (no scrub);
///   C: caller pre-scrubbed frame 0, `privacy_masked = false` -> scrub applied outside;
///   D: caller anchor with `privacy_masked = true` -> the `_with_anchor` branch scrubs
///      frame 0 directly (A reaches the same branch through internal detection).
/// A and D must be bit-identical to C (the branch is the only difference), and A must
/// differ from B: a privacy branch whose removal changes nothing would be dead code.
///
/// Sabotage: `ABRAS_SABOTAGE_PRIVACY_MASK=1` disables the branch, so A and D become the
/// raw run and all three assertions (A == C, A != B, D == C) go red.
#[test]
fn privacy_mask_scrubs_frame_zero_before_sfm() {
    let CardSphereFixture {
        w,
        h,
        fx,
        fy,
        cx,
        cy,
        frames_rgb,
        frames_luma,
        ..
    } = card_and_sphere_fixture_sized(320, 120);
    let cfg = MultiViewScanConfig {
        anchor_kind: MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::Russia,
            vertical_layout: false,
        },
        fx,
        fy,
        cx,
        cy,
        tsdf_res: 12,
        winding_res: 12,
        max_edge_m: 0.06,
        max_remesh_faces: DEFAULT_MAX_REMESH_FACES,
        speed_of_sound_m_s: 344.85,
        use_cuda: false,
        cuda_tensor_precision: CudaTensorPrecision::Auto,
        depth_hint_stride: 0,
    };

    // The exact detection call the pipeline makes internally (scan.rs:5478-5491), so the
    // caller-supplied anchor used by B and C is the same anchor run A detects itself.
    let det = detect_payment_card_in_image_with_warp(
        &frames_luma[0],
        Some(&frames_rgb[0]),
        w,
        h,
        false,
        CardRegion::Russia,
        Some(CardIntrinsics { fx, fy, cx, cy }),
        None,
    )
    .expect("detect the rendered ID-1 card");
    assert!(
        det.privacy_masked,
        "the real ID-1 detector must request the privacy scrub (scan.rs:489)"
    );

    // Documented byte effect: exactly the inset-quad pixels are zeroed in both planes and
    // every pixel outside the mask is untouched.
    let mut rgb_scrubbed = frames_rgb[0].clone();
    let mut luma_scrubbed = frames_luma[0].clone();
    let scrubbed = scrub_card_privacy_in_place(&mut rgb_scrubbed, &mut luma_scrubbed, w, h, &det);
    assert!(
        scrubbed > 400,
        "the scrub must cover the card interior, got {scrubbed} px"
    );
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if is_inside_card_privacy_mask(&det, x as f64, y as f64) {
                assert_eq!(luma_scrubbed[i], 0.0, "luma ({x},{y}) inside the mask");
                assert_eq!(rgb_scrubbed[i], [0.0; 3], "rgb ({x},{y}) inside the mask");
            } else {
                assert_eq!(
                    luma_scrubbed[i], frames_luma[0][i],
                    "luma ({x},{y}) outside the mask must be untouched"
                );
                assert_eq!(
                    rgb_scrubbed[i], frames_rgb[0][i],
                    "rgb ({x},{y}) outside the mask must be untouched"
                );
            }
        }
    }

    // A: the real detected-anchor path. The pipeline must scrub frame 0 by itself.
    let a = reconstruct_from_multiview_images(&frames_rgb, &frames_luma, w, h, &cfg, None, None)
        .expect("scrubbed multi-view reconstruction");

    // B: the same raw frames with an anchor that does not request the scrub.
    let mut anchor_raw = det.clone();
    anchor_raw.privacy_masked = false;
    let b = reconstruct_from_multiview_images_with_anchor(
        &frames_rgb,
        &frames_luma,
        w,
        h,
        &cfg,
        None,
        None,
        Some(anchor_raw.clone()),
    )
    .expect("non-scrubbed multi-view reconstruction");

    // C: frame 0 scrubbed outside the pipeline, anchor not requesting a second scrub.
    let mut frames_rgb_pre = frames_rgb.clone();
    let mut frames_luma_pre = frames_luma.clone();
    frames_rgb_pre[0] = rgb_scrubbed;
    frames_luma_pre[0] = luma_scrubbed;
    let c = reconstruct_from_multiview_images_with_anchor(
        &frames_rgb_pre,
        &frames_luma_pre,
        w,
        h,
        &cfg,
        None,
        None,
        Some(anchor_raw),
    )
    .expect("pre-scrubbed multi-view reconstruction");

    // D: caller-supplied anchor explicitly requesting the scrub, exercising the
    // `privacy_masked = true` branch of `_with_anchor` directly (A reaches the same
    // branch through internal detection). The pipeline must scrub frame 0 by itself.
    let d = reconstruct_from_multiview_images_with_anchor(
        &frames_rgb,
        &frames_luma,
        w,
        h,
        &cfg,
        None,
        None,
        Some(det.clone()),
    )
    .expect("caller-anchored scrubbed multi-view reconstruction");

    let (bits_a, bits_b, bits_c, bits_d) = (
        reconstruction_bits(&a),
        reconstruction_bits(&b),
        reconstruction_bits(&c),
        reconstruction_bits(&d),
    );
    assert!(
        bits_a == bits_c,
        "the pipeline's frame-0 scrub must equal an external scrub of frame 0 bit-for-bit \
             (cameras / BA RMS / mesh / centroid differ)"
    );
    assert!(
        bits_a != bits_b,
        "the privacy scrub must change the reconstruction (A == B: the scrub branch at \
             scan.rs:7637-7644 has no observable downstream effect)"
    );
    assert!(
        bits_d == bits_c,
        "a caller-supplied privacy_masked=true anchor must produce the same frame-0 scrub \
             as the external-scrub run bit-for-bit (D != C)"
    );
}

/// Ring SfM must not depend on frame 0 overlapping every later frame. The four rendered
/// views carry two landmark bands with opposite checkerboard polarity: frame 0 sees A,
/// frame 1 sees A+B, frames 2 and 3 see B. ZNCC is invariant to affine intensity, so an
/// inverted patch anti-correlates and A never matches B. On the raw luma of the
/// precondition below, 0<->2 and 0<->3 match fewer than 8 features while the adjacent
/// pairs (0,1), (1,2), (2,3) match >= 8. On the pipeline's CLAHE-normalised, background-
/// masked luma the 0<->2 pair reaches exactly 8 spurious matches (measured: matches=8,
/// inliers=1), so the count alone cannot select the base: the pair must be rejected by the
/// Essential support guard and the ring must fall through to (1,2). The reconstruction
/// then chains poses through (vi-1, vi), grows tracks from those pair matches, and
/// triangulates them from both observing cameras.
///
/// Sabotage: `ABRAS_SABOTAGE_SCAN_RING_FALLBACK=1` aborts on the first candidate pair whose
/// Essential has no cheirality support (the pre-fix selection), making this test fail with
/// the direct pair's rejection instead of reconstructing through the adjacent views.
#[test]
fn ring_sfm_chains_poses_when_frame_zero_loses_overlap() {
    let w = 160usize;
    let h = 120usize;
    let fx = 160.0;
    let fy = 160.0;
    let cx = 80.0;
    let cy = 60.0;

    let sphere_c = [0.03, 0.015, 0.36];
    let sphere_r = 0.085;
    let mut landmarks: Vec<([f64; 3], f64)> = Vec::new();
    for iy in 0..6 {
        for ix in 0..8 {
            let az = -0.95 + (ix as f64) * 0.27;
            let el = -0.60 + (iy as f64) * 0.24;
            let p = [
                sphere_c[0] + sphere_r * el.cos() * az.sin(),
                sphere_c[1] + sphere_r * el.sin(),
                sphere_c[2] - sphere_r * el.cos() * az.cos(),
            ];
            let intensity = 0.25 + 0.65 * (((ix * 7 + iy * 13) % 5) as f64 / 4.0);
            landmarks.push((p, intensity));
        }
    }
    // Band A (indices 0..24) keeps the checkerboard polarity; band B (24..48) is inverted.
    let band_a: Vec<usize> = (0..24).collect();
    let band_b: Vec<usize> = (24..48).collect();
    let view_ids: [Vec<usize>; 4] = [
        band_a.clone(),
        band_a.iter().chain(band_b.iter()).copied().collect(),
        band_b.clone(),
        band_b.clone(),
    ];

    // Pure translation with equal 3 cm baselines: the Essential translations are unit
    // vectors, so equal true baselines chain without per-pair scale drift.
    let cam_rots = [MAT3_ID; 4];
    let cam_trans = [
        [0.0, 0.0, 0.0],
        [0.03, 0.0, 0.0],
        [0.06, 0.0, 0.0],
        [0.09, 0.0, 0.0],
    ];

    let draw_landmarks = |luma: &mut [f64], vi: usize, ids: &[usize]| {
        for &li in ids {
            let (pt, inten) = landmarks[li];
            let polarity = if li < band_a.len() { 1.0 } else { -1.0 };
            let pc = v3_add(mat3_vec(&cam_rots[vi], pt), cam_trans[vi]);
            if pc[2] <= 0.05 {
                continue;
            }
            let u = fx * (pc[0] / pc[2]) + cx;
            let v = fy * (pc[1] / pc[2]) + cy;
            for dy in -4isize..=4 {
                for dx in -4isize..=4 {
                    let px = u.round() as isize + dx;
                    let py = v.round() as isize + dy;
                    if px < 0 || py < 0 || px >= w as isize || py >= h as isize {
                        continue;
                    }
                    let du = px as f64 - u;
                    let dv = py as f64 - v;
                    let r2 = du * du + dv * dv;
                    if r2 > 9.0 {
                        continue;
                    }
                    let sign = if du * dv >= 0.0 { 1.0 } else { -1.0 };
                    let val = (0.45 + 0.38 * polarity * sign * inten * (-r2 / 12.0).exp())
                        .clamp(0.05, 0.95);
                    luma[(py as usize) * w + px as usize] = val;
                }
            }
        }
    };

    let draw_card = |luma: &mut [f64]| {
        let px_per_mm = 0.5_f64;
        let card_w = ID1_WIDTH_MM * px_per_mm;
        let card_h = ID1_HEIGHT_MM * px_per_mm;
        let card_r = ID1_CORNER_RADIUS_MM * px_per_mm;
        let card_x0 = 18.0_f64;
        let card_y0 = 16.0_f64;
        for y in 0..h {
            for x in 0..w {
                let lx = (x as f64) - card_x0;
                let ly = (y as f64) - card_y0;
                if lx >= 0.0 && lx <= card_w && ly >= 0.0 && ly <= card_h {
                    let dx = (card_r - lx).max(0.0).max(lx - (card_w - card_r));
                    let dy = (card_r - ly).max(0.0).max(ly - (card_h - card_r));
                    if dx * dx + dy * dy <= card_r * card_r {
                        luma[y * w + x] = 0.85;
                        let cx_chip = ISO7816_CHIP_CENTER_X_MM * px_per_mm;
                        let cy_chip = ISO7816_CHIP_CENTER_Y_MM * px_per_mm;
                        if (lx - cx_chip).abs() < 2.2 && (ly - cy_chip).abs() < 1.8 {
                            luma[y * w + x] = 0.35;
                        }
                    }
                }
            }
        }
    };

    let mut frames_luma = Vec::new();
    let mut frames_rgb = Vec::new();
    for (vi, ids) in view_ids.iter().enumerate() {
        let mut luma = vec![0.08_f64; w * h];
        draw_landmarks(&mut luma, vi, ids);
        if vi == 0 {
            draw_card(&mut luma);
        }
        let rgb: Vec<[f64; 3]> = luma.iter().map(|&g| [g, g, g]).collect();
        frames_rgb.push(rgb);
        frames_luma.push(luma);
    }

    // Precondition: frame 0 has lost overlap with views 2 and 3, adjacent pairs still match.
    let cap = harris_keypoint_cap(w, h);
    let kps: Vec<Vec<[f64; 2]>> = frames_luma
        .iter()
        .map(|l| extract_harris_keypoints(l, w, h, cap))
        .collect();
    let n_matches = |a: usize, b: usize| -> usize {
        match_keypoints_zncc(
            &frames_luma[a],
            &frames_luma[b],
            w,
            h,
            &kps[a],
            &kps[b],
            4,
            0.55,
        )
        .len()
    };
    println!(
        "ring SfM matches: 0-1 {} 0-2 {} 0-3 {} 1-2 {} 2-3 {}",
        n_matches(0, 1),
        n_matches(0, 2),
        n_matches(0, 3),
        n_matches(1, 2),
        n_matches(2, 3)
    );
    assert!(
        n_matches(0, 1) >= 8,
        "frame 0/1 must overlap, got {}",
        n_matches(0, 1)
    );
    assert!(
        n_matches(0, 2) < 8,
        "frame 0/2 must have lost overlap, got {}",
        n_matches(0, 2)
    );
    assert!(
        n_matches(0, 3) < 8,
        "frame 0/3 must have lost overlap, got {}",
        n_matches(0, 3)
    );
    assert!(
        n_matches(1, 2) >= 8,
        "adjacent 1/2 must overlap, got {}",
        n_matches(1, 2)
    );
    assert!(
        n_matches(2, 3) >= 8,
        "adjacent 2/3 must overlap, got {}",
        n_matches(2, 3)
    );

    let cfg = MultiViewScanConfig {
        anchor_kind: MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::Russia,
            vertical_layout: false,
        },
        fx,
        fy,
        cx,
        cy,
        tsdf_res: 12,
        winding_res: 12,
        max_edge_m: 0.06,
        max_remesh_faces: DEFAULT_MAX_REMESH_FACES,
        speed_of_sound_m_s: 344.85,
        use_cuda: false,
        cuda_tensor_precision: CudaTensorPrecision::Auto,
        depth_hint_stride: 0,
    };
    let out = reconstruct_from_multiview_images(&frames_rgb, &frames_luma, w, h, &cfg, None, None)
        .expect("ring reconstruction must chain poses through adjacent views");
    assert!(out.mesh_stats.is_watertight);
    assert!(out.mesh_stats.faces >= 20);
    assert!(out.ba_report.final_rms_px.is_finite());
}

/// Two-cluster fixture shared by the anchor-gate tests: 30 landmarks in a 5 cm sphere
/// centred 9 cm below the optical axis at 0.36 m (a rigid +0.0905 m y shift, so the cluster
/// sits just outside frame 0's 20 px-dilated card quad while every point stays inside the
/// anchor radius) and 12 landmarks 13-17 cm to the right at the same depth, seen from three
/// cameras 3 cm apart along x and rendered at 320x240 (`fx = 320`), so the 9x9 landmark
/// patches sit on a ~12 px grid with no overlap — the same raster scale as the working
/// `dense_micro` sphere fixture below. Every landmark renders a unique binary patch (the
/// `landmark_patch` helper records why a shared checkerboard is contrast-ambiguous to ZNCC).
///
/// Oriented gratings were measured at the earlier 160x120 raster (6 px landmark spacing) and
/// rejected: a 3 px-radius disc holds at most a third of the 9-14 px grating period, giving a
/// nearly linear ramp with no Harris corner — 21-25 ZNCC matches and zero points inside the
/// anchor gate. A 9x9 patch at 6 px spacing was also rejected: the 3 px overlap corrupts the
/// patch corners differently in each view (30 raw points, 1 inside the gate).
///
/// The auxiliary views carry a small yaw (like the `dense_micro` sphere fixture): the scene
/// is near-planar (a 5 cm-depth sphere plus a flat 13-17 cm cluster), and a pure translation
/// makes the 8-point Essential estimate rank-deficient — measured, it returned 4-9 wildly
/// scattered points and a mesh at 2.4 m instead of the card's 0.36 m. The yaw is negative so
/// the right-hand cluster, which sits near the frame edge, moves toward the optical axis and
/// stays inside the frame in both auxiliary views.
fn anchor_clamp_scene(
    w: usize,
    h: usize,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
) -> (Vec<Vec<[f64; 3]>>, Vec<Vec<f64>>) {
    let mut landmarks: Vec<([f64; 3], [[f64; 9]; 9])> = Vec::new();
    // Near cluster: a 5x6 gridded 5 cm sphere centred on (0, 0.0905, 0.36). The +0.0905 m
    // y shift moves its frame-0 projection just past the card quad's 20 px dilation edge
    // (projected v >= 92.31 px, edge at v = 92) so the background mask cannot swallow the
    // tracked object, while every point stays inside the anchor-region clamp: max lateral
    // distance hypot(x, y + 0.0905) = 0.11872 m <= 0.12 m and max |z - 0.36| = 0.0494 m
    // <= 0.06 m.
    for iy in 0..5 {
        for ix in 0..6 {
            let az = -0.8 + (ix as f64) * 0.32;
            let el = -0.5 + (iy as f64) * 0.25;
            let r = 0.05_f64;
            landmarks.push((
                [
                    r * el.cos() * az.sin(),
                    0.0905 + r * el.sin(),
                    0.36 - r * el.cos() * az.cos(),
                ],
                landmark_patch(iy * 6 + ix),
            ));
        }
    }
    // Far cluster: 13-17 cm to the right at the same depth (a 4x3 grid).
    for iy in 0..3 {
        for ix in 0..4 {
            landmarks.push((
                [0.13 + 0.0133 * ix as f64, -0.02 + 0.02 * iy as f64, 0.36],
                landmark_patch(1000 + iy * 4 + ix),
            ));
        }
    }
    let cam_poses = [
        (MAT3_ID, [0.0, 0.0, 0.0]),
        (so3_exp([0.01, -0.06, 0.0]), [-0.032, 0.002, 0.004]),
        (so3_exp([-0.01, -0.045, 0.005]), [-0.061, -0.002, 0.003]),
    ];
    let mut frames_luma = Vec::new();
    let mut frames_rgb = Vec::new();
    for &(rot, t) in &cam_poses {
        let mut luma = vec![0.08_f64; w * h];
        for &(pt, ref patch) in &landmarks {
            let pc = v3_add(mat3_vec(&rot, pt), t);
            if pc[2] <= 0.05 {
                continue;
            }
            let u = fx * (pc[0] / pc[2]) + cx;
            let v = fy * (pc[1] / pc[2]) + cy;
            for dy in -4isize..=4 {
                for dx in -4isize..=4 {
                    let px = u.round() as isize + dx;
                    let py = v.round() as isize + dy;
                    if px < 0 || py < 0 || px >= w as isize || py >= h as isize {
                        continue;
                    }
                    luma[(py as usize) * w + px as usize] =
                        patch[(dy + 4) as usize][(dx + 4) as usize];
                }
            }
        }
        // Skin-like object surface, not a neutral wall: tint only the mask RGB.
        frames_rgb.push(
            luma.iter()
                .map(|&g| fixture_skin_rgb(g))
                .collect::<Vec<_>>(),
        );
        frames_luma.push(luma);
    }
    (frames_rgb, frames_luma)
}

/// The anchor-region gate must drop 3D points that triangulate outside the card's
/// neighbourhood before BA/TSDF fusion. Both clusters sit at the same depth (0.36 m), so the
/// metric scale is identical with and without them and only the lateral distance differs:
/// the near cluster spans |x| <= 5 cm around the anchor centroid, the far cluster sits
/// 13-17 cm to the right, past the +/-12 cm clamp. The fused mesh must stay near the card.
///
/// Sabotage: removing `near_anchor` from the accepted predicate lets the far cluster into
/// BA/TSDF and the mesh's x extent grows by the cluster separation.
#[test]
fn anchor_region_clamp_rejects_points_outside_the_card_neighbourhood() {
    let w = 320usize;
    let h = 240usize;
    let (fx, fy, cx, cy) = (320.0, 320.0, 160.0, 120.0);
    let (frames_rgb, frames_luma) = anchor_clamp_scene(w, h, fx, fy, cx, cy);
    // 0.36 m at fx=320 is 1.125 mm/px; the 85.6 x 53.98 mm card spans 76 x 48 px.
    let anchor = DetectedMetricAnchor {
        kind: MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::Russia,
            vertical_layout: false,
        },
        sharp_corners_px: [[122.0, 96.0], [198.0, 96.0], [198.0, 144.0], [122.0, 144.0]],
        object_corners_m: [
            [0.0, 0.0, 0.0],
            [ID1_WIDTH_MM * 1e-3, 0.0, 0.0],
            [ID1_WIDTH_MM * 1e-3, ID1_HEIGHT_MM * 1e-3, 0.0],
            [0.0, ID1_HEIGHT_MM * 1e-3, 0.0],
        ],
        chip_center_px: None,
        meters_per_pixel: 0.36 / fx,
        pose: None,
        fit_residual_mm: 0.0,
        privacy_masked: false,
        tag36h11: None,
    };
    let cfg = MultiViewScanConfig {
        anchor_kind: MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::Russia,
            vertical_layout: false,
        },
        fx,
        fy,
        cx,
        cy,
        tsdf_res: 12,
        winding_res: 12,
        max_edge_m: 0.06,
        max_remesh_faces: DEFAULT_MAX_REMESH_FACES,
        speed_of_sound_m_s: 344.85,
        use_cuda: false,
        cuda_tensor_precision: CudaTensorPrecision::Auto,
        depth_hint_stride: 0,
    };
    let out = reconstruct_from_multiview_images_with_anchor(
        &frames_rgb,
        &frames_luma,
        w,
        h,
        &cfg,
        None,
        None,
        Some(anchor),
    )
    .expect("anchor-clamped reconstruction must succeed");
    let x_min = out
        .mesh
        .vertices
        .iter()
        .map(|v| v[0])
        .fold(f64::INFINITY, f64::min);
    let x_max = out
        .mesh
        .vertices
        .iter()
        .map(|v| v[0])
        .fold(f64::NEG_INFINITY, f64::max);
    println!(
        "anchor clamp: vertices={} x range [{x_min:.4}, {x_max:.4}] m",
        out.mesh.vertices.len()
    );
    assert!(out.mesh_stats.is_watertight);
    assert!(out.mesh_stats.faces >= 20);
    assert!(
        x_max - x_min < 0.16,
        "mesh x extent {:.3} m spans the 13-17 cm background cluster; the anchor clamp \
             did not exclude it (range [{x_min:.4}, {x_max:.4}])",
        x_max - x_min
    );
}

/// The anchor gate deliberately relaxes to the previous wider predicate when it would leave
/// fewer than 8 points for BA, so a scene genuinely away from the card still reconstructs.
/// Here the anchor centroid sits at x = -0.9 m, about 1 m from every landmark: the clamped
/// set is empty and the unclamped predicate must carry the reconstruction to a mesh.
///
/// Sabotage: disabling both `pts_3d.len() < 8` relaxations empties the BA point set and the
/// reconstruction errors before a mesh is produced.
#[test]
fn anchor_region_clamp_relaxes_when_the_scene_is_far_from_the_anchor() {
    let w = 320usize;
    let h = 240usize;
    let (fx, fy, cx, cy) = (320.0, 320.0, 160.0, 120.0);
    let (frames_rgb, frames_luma) = anchor_clamp_scene(w, h, fx, fy, cx, cy);
    // Card quad ~0.9 m off-axis (u = -638 px -> x = -0.9 m at 0.36 m depth).
    let anchor = DetectedMetricAnchor {
        kind: MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::Russia,
            vertical_layout: false,
        },
        sharp_corners_px: [
            [-676.0, 96.0],
            [-600.0, 96.0],
            [-600.0, 144.0],
            [-676.0, 144.0],
        ],
        object_corners_m: [
            [0.0, 0.0, 0.0],
            [ID1_WIDTH_MM * 1e-3, 0.0, 0.0],
            [ID1_WIDTH_MM * 1e-3, ID1_HEIGHT_MM * 1e-3, 0.0],
            [0.0, ID1_HEIGHT_MM * 1e-3, 0.0],
        ],
        chip_center_px: None,
        meters_per_pixel: 0.36 / fx,
        pose: None,
        fit_residual_mm: 0.0,
        privacy_masked: false,
        tag36h11: None,
    };
    let cfg = MultiViewScanConfig {
        anchor_kind: MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::Russia,
            vertical_layout: false,
        },
        fx,
        fy,
        cx,
        cy,
        tsdf_res: 12,
        winding_res: 12,
        max_edge_m: 0.06,
        max_remesh_faces: DEFAULT_MAX_REMESH_FACES,
        speed_of_sound_m_s: 344.85,
        use_cuda: false,
        cuda_tensor_precision: CudaTensorPrecision::Auto,
        depth_hint_stride: 0,
    };
    let out = reconstruct_from_multiview_images_with_anchor(
        &frames_rgb,
        &frames_luma,
        w,
        h,
        &cfg,
        None,
        None,
        Some(anchor),
    )
    .expect("a scene away from the anchor must fall back to the unclamped predicate");
    let x_min = out
        .mesh
        .vertices
        .iter()
        .map(|v| v[0])
        .fold(f64::INFINITY, f64::min);
    let x_max = out
        .mesh
        .vertices
        .iter()
        .map(|v| v[0])
        .fold(f64::NEG_INFINITY, f64::max);
    println!(
        "anchor fallback: vertices={} x range [{x_min:.4}, {x_max:.4}] m",
        out.mesh.vertices.len()
    );
    assert!(out.mesh_stats.is_watertight);
    assert!(
        x_max - x_min > 0.20,
        "the unclamped predicate must keep the 13-17 cm cluster (range [{x_min:.4}, \
             {x_max:.4}])"
    );
}

/// The ear-graft CLI bundle needs the final bundle-adjusted cameras and the object centroid
/// that the multi-view front end subtracted before Stage 3; both must ride on
/// [`ScanPipelineOutput`] so landmark points map into the returned mesh frame.
///
/// Sabotage: `ABRAS_SABOTAGE_CLEAR_SCAN_CAMS=1` empties the camera list after the pipeline
/// returns, so the length assertion fails.
#[test]
fn multiview_output_exposes_bundle_cameras_and_object_centroid() {
    let w = 320usize;
    let h = 240usize;
    let (fx, fy, cx, cy) = (320.0, 320.0, 160.0, 120.0);
    let (frames_rgb, frames_luma) = anchor_clamp_scene(w, h, fx, fy, cx, cy);
    // Same off-card anchor as the escape-hatch test: the front end takes the unclamped
    // fallback, which still exercises the output plumbing this test covers.
    let anchor = DetectedMetricAnchor {
        kind: MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::Russia,
            vertical_layout: false,
        },
        sharp_corners_px: [
            [-676.0, 96.0],
            [-600.0, 96.0],
            [-600.0, 144.0],
            [-676.0, 144.0],
        ],
        object_corners_m: [
            [0.0, 0.0, 0.0],
            [ID1_WIDTH_MM * 1e-3, 0.0, 0.0],
            [ID1_WIDTH_MM * 1e-3, ID1_HEIGHT_MM * 1e-3, 0.0],
            [0.0, ID1_HEIGHT_MM * 1e-3, 0.0],
        ],
        chip_center_px: None,
        meters_per_pixel: 0.36 / fx,
        pose: None,
        fit_residual_mm: 0.0,
        privacy_masked: false,
        tag36h11: None,
    };
    let cfg = MultiViewScanConfig {
        anchor_kind: MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::Russia,
            vertical_layout: false,
        },
        fx,
        fy,
        cx,
        cy,
        tsdf_res: 12,
        winding_res: 12,
        max_edge_m: 0.06,
        max_remesh_faces: DEFAULT_MAX_REMESH_FACES,
        speed_of_sound_m_s: 344.85,
        use_cuda: false,
        cuda_tensor_precision: CudaTensorPrecision::Auto,
        depth_hint_stride: 0,
    };
    let out = reconstruct_from_multiview_images_with_anchor(
        &frames_rgb,
        &frames_luma,
        w,
        h,
        &cfg,
        None,
        None,
        Some(anchor),
    )
    .expect("multi-view reconstruction must expose its bundle camera set");
    assert_eq!(out.cams.len(), 3, "one camera per input view");
    assert!(
        out.cams
            .iter()
            .all(|c| c.trans.iter().all(|t| t.is_finite()))
    );
    assert!(
        out.object_centroid.iter().all(|c| c.is_finite()),
        "object centroid must be finite, got {:?}",
        out.object_centroid
    );
}

/// The card homography decomposition must return the **full rigid pose**, not only a
/// scale: the contact-patch gauge intersects camera rays with the tilted card plane, so
/// `DetectedMetricAnchor` carries `R` and `t` in the object frame (origin at the TL
/// corner, X along the top edge, Y down the card).
///
/// Sabotage: dropping the pose (`pose: None`) or swapping the r1/r2 rotation columns makes
/// the pose assertions fail.
#[test]
fn card_homography_returns_the_full_tilted_card_pose() {
    let (w_mm, h_mm) = (ID1_WIDTH_MM, ID1_HEIGHT_MM);
    let (fx, fy, cx, cy) = (1200.0_f64, 1200.0, 640.0, 480.0);
    let zc = 0.5_f64;
    let theta = 22.0_f64.to_radians();
    let wm = w_mm * 1e-3;
    let hm = h_mm * 1e-3;
    // Card yawed 22 deg about its vertical axis, centred at (0, 0, 0.5).
    let c1 = [theta.cos(), 0.0, -theta.sin()];
    let c2 = [0.0, 1.0, 0.0];
    let r3 = [
        c1[1] * c2[2] - c1[2] * c2[1],
        c1[2] * c2[0] - c1[0] * c2[2],
        c1[0] * c2[1] - c1[1] * c2[0],
    ];
    // TL-origin translation: R * (-w/2, -h/2, 0) + (0, 0, zc).
    let mut t = [0.0_f64; 3];
    for r in 0..3 {
        t[r] = -wm * 0.5 * c1[r] - hm * 0.5 * c2[r];
    }
    t[2] += zc;
    let project = |x: f64, y: f64| -> [f64; 2] {
        let p = [
            t[0] + x * c1[0] + y * c2[0],
            t[1] + x * c1[1] + y * c2[1],
            t[2] + x * c1[2] + y * c2[2],
        ];
        [fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy]
    };
    let side = |a: [f64; 2], b: [f64; 2]| -> Vec<[f64; 2]> {
        (0..20)
            .map(|i| {
                let s = 0.08 + 0.84 * (i as f64) / 19.0;
                [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])]
            })
            .collect()
    };
    let tl = project(0.0, 0.0);
    let tr = project(wm, 0.0);
    let br = project(wm, hm);
    let bl = project(0.0, hm);
    let anchor = calibrate_payment_card_id1_with_intrinsics(
        [&side(tl, tr), &side(tr, br), &side(bl, br), &side(tl, bl)],
        None,
        false,
        CardRegion::Russia,
        CardIntrinsics { fx, fy, cx, cy },
    )
    .expect("tilted card calibration");
    let pose = anchor
        .pose
        .expect("intrinsics calibration must recover the full card pose");
    let expected_rot = [
        [c1[0], c2[0], r3[0]],
        [c1[1], c2[1], r3[1]],
        [c1[2], c2[2], r3[2]],
    ];
    let mut rot_err = 0.0_f64;
    for r in 0..3 {
        for c in 0..3 {
            rot_err = rot_err.max((pose.rot[r][c] - expected_rot[r][c]).abs());
        }
    }
    let trans_err = (0..3)
        .map(|r| (pose.trans[r] - t[r]).abs())
        .fold(0.0_f64, f64::max);
    // The card centre is (wm/2, hm/2, 0) in the anchor frame: its camera depth must be the
    // card-centre depth `zc`. The perpendicular plane offset n.t is zc * cos(tilt).
    let centre_z = pose.rot[2][0] * wm * 0.5 + pose.rot[2][1] * hm * 0.5 + pose.trans[2];
    let plane_z = pose.plane_offset();
    println!(
        "card pose: rot err {rot_err:.3e}, trans err {trans_err:.3e} m, centre z {centre_z:.6} m, n.t {plane_z:.6} m"
    );
    assert!(rot_err < 1e-5, "card pose rotation off by {rot_err:.3e}");
    assert!(
        trans_err < 1e-6,
        "card pose translation off by {trans_err:.3e} m"
    );
    assert!(
        (centre_z - zc).abs() < 1e-6,
        "card pose places the centre at {centre_z:.6} m, expected {zc} m"
    );
    assert!(
        (plane_z - zc * theta.cos()).abs() < 1e-6,
        "card plane offset {plane_z:.6} m vs expected zc*cos(tilt) = {:.6} m",
        zc * theta.cos()
    );
}

/// The contact-patch gauge must recover the metric scale from the **full tilted card
/// plane** with a per-point spread at or below the 1.1% reference target, and must ignore
/// background points that project outside the card.
///
/// Sabotage: (a) replacing the ray/plane intersection with the single card-origin depth
/// ratio `t.z / X.z` spreads the per-point scales by the card's tilt depth gradient (~9%
/// at 22 deg); (b) accepting points outside the dilated quad pulls the median onto the
/// background plane and inflates the IQR. Both make the assertions fail.
#[test]
fn contact_patch_scale_recovers_the_tilted_card_plane_within_1_1_percent() {
    let (fx, fy, cx, cy) = (1200.0_f64, 1200.0, 640.0, 480.0);
    let k = CardIntrinsics { fx, fy, cx, cy };
    let wm = ID1_WIDTH_MM * 1e-3;
    let hm = ID1_HEIGHT_MM * 1e-3;
    let theta = 22.0_f64.to_radians();
    let c1 = [theta.cos(), 0.0, -theta.sin()];
    let c2 = [0.0, 1.0, 0.0];
    let r3 = [
        c1[1] * c2[2] - c1[2] * c2[1],
        c1[2] * c2[0] - c1[0] * c2[2],
        c1[0] * c2[1] - c1[1] * c2[0],
    ];
    let zc = 0.5_f64;
    let mut t = [0.0_f64; 3];
    for r in 0..3 {
        t[r] = -wm * 0.5 * c1[r] - hm * 0.5 * c2[r];
    }
    t[2] += zc;
    let pose = CardPose {
        rot: [
            [c1[0], c2[0], r3[0]],
            [c1[1], c2[1], r3[1]],
            [c1[2], c2[2], r3[2]],
        ],
        trans: t,
    };
    let project = |x: f64, y: f64| -> [f64; 2] {
        let p = [
            t[0] + x * c1[0] + y * c2[0],
            t[1] + x * c1[1] + y * c2[1],
            t[2] + x * c1[2] + y * c2[2],
        ];
        [fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy]
    };
    let quad = [
        project(0.0, 0.0),
        project(wm, 0.0),
        project(wm, hm),
        project(0.0, hm),
    ];
    let qcx = 0.25 * quad.iter().map(|p| p[0]).sum::<f64>();
    let qcy = 0.25 * quad.iter().map(|p| p[1]).sum::<f64>();
    let outer: [[f64; 2]; 4] = std::array::from_fn(|i| {
        [
            qcx + CONTACT_PATCH_DILATION * (quad[i][0] - qcx),
            qcy + CONTACT_PATCH_DILATION * (quad[i][1] - qcy),
        ]
    });
    // The SfM cloud is the metric cloud divided by an unknown gauge `s_true`. Simulated
    // triangulation error is lateral (radial factors cancel in the ray/plane ratio).
    let s_true = 0.62_f64;
    let mut pts: Vec<[f64; 3]> = Vec::new();
    for iy in 0..5 {
        for ix in 0..7 {
            let x = 0.004 + (wm - 0.008) * ix as f64 / 6.0;
            let y = 0.004 + (hm - 0.008) * iy as f64 / 4.0;
            let p = [
                t[0] + x * c1[0] + y * c2[0],
                t[1] + x * c1[1] + y * c2[1],
                t[2] + x * c1[2] + y * c2[2],
            ];
            let idx = (iy * 7 + ix) as f64;
            pts.push([
                (p[0] + 1.0e-3 * (idx * 2.399).sin()) / s_true,
                (p[1] + 1.0e-3 * (idx * 1.731).cos()) / s_true,
                p[2] / s_true,
            ]);
        }
    }
    // 30 background points on a plane 0.7 m behind the card, only where their frame-0
    // projection falls outside the dilated card quad (the card occludes the rest).
    let mut bg = 0usize;
    for iy in 0..8 {
        for ix in 0..10 {
            if bg >= 30 {
                break;
            }
            let x = -1.0 + 2.0 * ix as f64 / 9.0;
            let y = -0.7 + 1.4 * iy as f64 / 7.0;
            let u = fx * x / 1.2 + cx;
            let v = fy * y / 1.2 + cy;
            if point_in_convex_quad(&outer, [u, v]) {
                continue;
            }
            pts.push([x / s_true, y / s_true, 1.2 / s_true]);
            bg += 1;
        }
    }
    assert_eq!(bg, 30, "fixture must place 30 background points");
    let est = contact_patch_metric_scale(&pts, &pose, &quad, k, CONTACT_PATCH_DILATION)
        .expect("contact patch must hold at least 8 points");
    let err = (est.scale / s_true - 1.0).abs();
    println!(
        "contact patch: n={} scale err {:.3}%, spread {:.3}% ({} background points excluded)",
        est.points,
        err * 100.0,
        est.spread * 100.0,
        bg
    );
    assert_eq!(
        est.points, 35,
        "background points must fall outside the dilated card quad"
    );
    assert!(
        err < 0.011,
        "contact-patch scale error {:.3}% exceeds the 1.1% target",
        err * 100.0
    );
    assert!(
        est.spread < 0.011,
        "contact-patch scale spread {:.3}% exceeds the 1.1% target",
        est.spread * 100.0
    );
}

/// Three-view synthetic scene for the contact-patch gauge: 16 textured landmarks exactly
/// on the card plane at `z = 0.36 m` (inside the 85.6 x 53.98 mm card quad) and 20
/// background landmarks at 0.52..0.70 m outside the dilated card projection. The background
/// outnumbers the card points, so the legacy median-depth gauge locks onto the background
/// while the contact-patch gauge must stay on the card plane. The background spans four
/// depths so the background-only pairs of the ON path are not planar-degenerate.
///
/// Every landmark renders a unique 9x9 pseudo-random stamp (deterministic hash, one 3x3
/// box smooth). Periodic gratings self-alias: at the 0.03 m baselines the background
/// disparity (14..19 px) is comparable to the grating period (9..14 px), so ZNCC locks onto
/// a neighbouring period of the same landmark and the Essential matrix fits the aliased
/// consensus (44 matches, 7 inliers, camera translation ~forward on the ON path). A
/// non-periodic stamp matches only itself; drawn at the rounded projection it is pixel-
/// identical in every view, so the true correspondence scores ZNCC 1.0 and only the <=0.5 px
/// projection rounding remains as noise.
fn contact_patch_scale_scene(
    w: usize,
    h: usize,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
) -> (Vec<Vec<[f64; 3]>>, Vec<Vec<f64>>) {
    let hash = |k: usize| -> u64 {
        (k as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407)
    };
    let jitter = |k: usize, scale: f64| -> f64 {
        ((hash(k) >> 33) % 1000) as f64 / 1000.0 * scale - 0.5 * scale
    };
    let stamp = |k: usize| -> [[f64; 9]; 9] {
        let raw = |x: usize, y: usize| -> f64 {
            ((hash(k * 7919 + y * 9 + x) >> 40) % 4096) as f64 / 4095.0
        };
        let mut s = [[0.0_f64; 9]; 9];
        for (y, row) in s.iter_mut().enumerate() {
            for (x, cell) in row.iter_mut().enumerate() {
                let (mut acc, mut cnt) = (0.0, 0.0);
                for dy in 0..3 {
                    for dx in 0..3 {
                        let (xx, yy) = (x + dx, y + dy);
                        if xx < 9 && yy < 9 {
                            acc += raw(xx, yy);
                            cnt += 1.0;
                        }
                    }
                }
                *cell = 0.16 + 0.66 * acc / cnt;
            }
        }
        s
    };
    let mut landmarks: Vec<([f64; 3], usize)> = Vec::new();
    // 16 card-plane landmarks at z = 0.36 exactly (inside the 85.6 x 53.98 mm card).
    for iy in 0..4 {
        for ix in 0..4 {
            let k = iy * 4 + ix;
            let x = -0.030 + 0.020 * ix as f64 + jitter(k, 0.004);
            let y = -0.021 + 0.014 * iy as f64 + jitter(k + 500, 0.003);
            landmarks.push(([x, y, 0.36], k));
        }
    }
    // 20 background landmarks in two side bands, spread across four depths (0.52..0.70 m)
    // and placed in image space so every stamp (center +-4 px) stays clear of the frame-0
    // privacy mask (card quad + 20 px -> |u - cx| >= 62 px required; the closest stamp
    // center is 66 px out, leaving 4 px of clearance). A single fronto-parallel background
    // plane is a homography-consistent set, which leaves the 8-point Essential matrix
    // underdetermined; on the ON path frame-0 card pixels are masked, so the (0, vi) pairs
    // see that plane alone. Four depths break the degeneracy while the background stays the
    // majority cluster and projects far outside the contact patch.
    for band in 0..2 {
        for i in 0..10 {
            let k = 1000 + band * 100 + i;
            let z = 0.52 + 0.06 * (i % 4) as f64;
            let u_off = 66.0 + 4.0 * (i % 5) as f64 + jitter(k, 2.0);
            let v = 30.0 + 20.0 * i as f64 + jitter(k + 700, 6.0);
            let sx = if band == 0 { -1.0 } else { 1.0 };
            let x = sx * u_off * z / fx;
            let y = (v - cy) * z / fy;
            landmarks.push(([x, y, z], k));
        }
    }
    // Two non-collinear, equal-length baselines. Every (0, vi) pair decomposes to a unit
    // translation, so the chained (1, 2) relative translation is only the true one when the
    // two baselines share a length; on a single axis it cancels to ~zero (degenerate
    // loop-closure triangulation, gauge spread 5.3%) and with unequal lengths (0.03 vs
    // 0.06) its direction is wrong by 18 degrees (spread 37%). Equal 0.03 m baselines on
    // different axes make the unit-normalised chain exact, and the (1, 2) pair then has the
    // true diagonal baseline that the ON path's card tracks need.
    let cam_trans = [[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.03, 0.0]];
    let mut frames_luma = Vec::new();
    let mut frames_rgb = Vec::new();
    for &t in &cam_trans {
        let mut luma = vec![0.08_f64; w * h];
        for &(pt, k) in &landmarks {
            let pc = v3_add(pt, t);
            if pc[2] <= 0.05 {
                continue;
            }
            let u = fx * (pc[0] / pc[2]) + cx;
            let v = fy * (pc[1] / pc[2]) + cy;
            let st = stamp(k);
            let (cu, cv) = (u.round() as isize, v.round() as isize);
            for dy in -4isize..=4 {
                for dx in -4isize..=4 {
                    let px = cu + dx;
                    let py = cv + dy;
                    if px < 0 || py < 0 || px >= w as isize || py >= h as isize {
                        continue;
                    }
                    luma[(py as usize) * w + px as usize] =
                        st[(dy + 4) as usize][(dx + 4) as usize];
                }
            }
        }
        // The card-plane cluster and the background ring are tracked objects, not wall
        // texture: tint only the mask RGB so the wall cut cannot remove them.
        frames_rgb.push(
            luma.iter()
                .map(|&g| fixture_skin_rgb(g))
                .collect::<Vec<_>>(),
        );
        frames_luma.push(luma);
    }
    (frames_rgb, frames_luma)
}

/// End-to-end wiring: with a pose-carrying anchor on a background-dominated scene, the
/// reconstruction must be scaled by the contact patch, so the anchor clamp keeps the
/// card-plane cluster and the mesh stays at the card's metric size.
///
/// Sabotage: falling back to the legacy `z_anchor_m / med_z` gauge locks the scale onto
/// the 0.55 m background ring; the card cluster then lands at ~0.24 m, inside the clamp's
/// depth window is only the background, and the mesh spans the ring's lateral extent.
#[test]
fn contact_patch_gauge_keeps_the_card_scale_in_a_background_dominated_scene() {
    let w = 320usize;
    let h = 240usize;
    let (fx, fy, cx, cy) = (320.0, 320.0, 160.0, 120.0);
    let (frames_rgb, frames_luma) = contact_patch_scale_scene(w, h, fx, fy, cx, cy);
    let wm = ID1_WIDTH_MM * 1e-3;
    let hm = ID1_HEIGHT_MM * 1e-3;
    let anchor = DetectedMetricAnchor {
        kind: MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::Russia,
            vertical_layout: false,
        },
        sharp_corners_px: [[122.0, 96.0], [198.0, 96.0], [198.0, 144.0], [122.0, 144.0]],
        object_corners_m: [
            [0.0, 0.0, 0.0],
            [wm, 0.0, 0.0],
            [wm, hm, 0.0],
            [0.0, hm, 0.0],
        ],
        chip_center_px: None,
        meters_per_pixel: 0.36 / fx,
        pose: Some(CardPose {
            rot: MAT3_ID,
            trans: [-wm * 0.5, -hm * 0.5, 0.36],
        }),
        fit_residual_mm: 0.0,
        privacy_masked: false,
        tag36h11: None,
    };
    let cfg = MultiViewScanConfig {
        anchor_kind: MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::Russia,
            vertical_layout: false,
        },
        fx,
        fy,
        cx,
        cy,
        tsdf_res: 12,
        winding_res: 12,
        max_edge_m: 0.06,
        max_remesh_faces: DEFAULT_MAX_REMESH_FACES,
        speed_of_sound_m_s: 344.85,
        use_cuda: false,
        cuda_tensor_precision: CudaTensorPrecision::Auto,
        depth_hint_stride: 0,
    };
    let out = reconstruct_from_multiview_images_with_anchor(
        &frames_rgb,
        &frames_luma,
        w,
        h,
        &cfg,
        None,
        None,
        Some(anchor),
    )
    .expect("contact-patch reconstruction must succeed");
    let x_min = out
        .mesh
        .vertices
        .iter()
        .map(|v| v[0])
        .fold(f64::INFINITY, f64::min);
    let x_max = out
        .mesh
        .vertices
        .iter()
        .map(|v| v[0])
        .fold(f64::NEG_INFINITY, f64::max);
    println!(
        "contact-patch gauge: vertices={} x range [{x_min:.4}, {x_max:.4}] m",
        out.mesh.vertices.len()
    );
    assert!(out.mesh_stats.is_watertight);
    assert!(
        x_max - x_min < 0.15,
        "mesh x extent {:.3} m spans the 0.55 m background ring; the contact-patch gauge \
             did not hold the card plane (range [{x_min:.4}, {x_max:.4}])",
        x_max - x_min
    );
    assert!(
        x_max - x_min > 0.04,
        "mesh x extent {:.3} m is too small for the 70 mm card cluster",
        x_max - x_min
    );
}

#[test]
fn rotated_russian_debit_card_detects_accurately_with_rotating_calipers() {
    let w = 220usize;
    let h = 180usize;
    let px_per_mm = 1.0_f64;
    let card_w = ID1_WIDTH_MM * px_per_mm;
    let card_h = ID1_HEIGHT_MM * px_per_mm;
    let card_r = ID1_CORNER_RADIUS_MM * px_per_mm;
    let angle = 21.0_f64.to_radians();
    let (ca, sa) = (angle.cos(), angle.sin());
    let cx0 = 110.0_f64;
    let cy0 = 90.0_f64;
    let mut luma = vec![0.08_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let dx_w = (x as f64) - cx0;
            let dy_w = (y as f64) - cy0;
            let lx = ca * dx_w + sa * dy_w + 0.5 * card_w;
            let ly = -sa * dx_w + ca * dy_w + 0.5 * card_h;
            if lx >= 0.0 && lx <= card_w && ly >= 0.0 && ly <= card_h {
                let rx = (card_r - lx).max(0.0).max(lx - (card_w - card_r));
                let ry = (card_r - ly).max(0.0).max(ly - (card_h - card_r));
                if rx * rx + ry * ry <= card_r * card_r {
                    luma[y * w + x] = 0.88;
                }
            }
        }
    }
    let det = detect_payment_card_in_image(&luma, w, h, false, CardRegion::Russia)
        .expect("detect 21-degree rotated GOST ID-1 card");
    let true_m_per_px = 1e-3 / px_per_mm;
    let rel_err = (det.meters_per_pixel - true_m_per_px).abs() / true_m_per_px;
    assert!(
        rel_err < 0.04,
        "rotated ID-1 card scale {:.6} vs true {:.6} (err {:.2}%)",
        det.meters_per_pixel,
        true_m_per_px,
        rel_err * 100.0
    );
}

/// `--card-corners` clicks are only a seed: the entry point must snap the four sides to the
/// sub-pixel card edges before calibration. Clicks offset by ~2 px on a 21-degree card still
/// recover the true corners to sub-pixel accuracy, and a counter-clockwise click order is
/// rejected instead of sampling the card face.
///
/// Sabotage: setting the edge search window to zero (`search_rad = 0.0`) keeps the raw
/// clicks, ~2 px off, and the corner assertion fails.
/// P1-5b: Lab wall cut plus card-polygon dilation. Bright neutral wall pixels are
/// background; bright but chromatic skin stays usable; the card and a 20 px band around it
/// are excluded so the identity document never seeds SfM features.
#[test]
fn lab_background_mask_cuts_the_wall_and_dilates_the_card_polygon() {
    let (w, h) = (160usize, 120usize);
    let wall = [0.92, 0.92, 0.92];
    let skin = [0.80, 0.55, 0.45];
    let (x0, x1, y0, y1) = (30usize, 140usize, 30usize, 110usize);
    let mut rgb = vec![wall; w * h];
    for y in y0..y1 {
        for x in x0..x1 {
            rgb[y * w + x] = skin;
        }
    }
    let wall_lab = srgb_to_lab8(wall);
    let skin_lab = srgb_to_lab8(skin);
    println!(
        "lab mask: wall L8 {:.1} a8 {:.1} | skin L8 {:.1} a8 {:.1}",
        wall_lab[0], wall_lab[1], skin_lab[0], skin_lab[1]
    );
    assert!(
        wall_lab[0] > 152.0 && wall_lab[1] < 134.0,
        "fixture: the wall must satisfy the cut"
    );
    assert!(
        skin_lab[0] > 152.0 && skin_lab[1] >= 134.0,
        "fixture: the skin must be bright but chromatic (otherwise the chroma term is untested)"
    );
    let plain = background_mask(&rgb, w, h, None, 0.0);
    assert!(plain[10 * w + 10], "the wall must be background");
    assert!(!plain[70 * w + 80], "the skin must stay usable");
    // The card polygon sits inside the skin region; 20 px of dilation must swallow the
    // skin band outside it while leaving skin far from the card usable.
    let quad = [[60.0, 55.0], [100.0, 55.0], [100.0, 85.0], [60.0, 85.0]];
    let masked = background_mask(&rgb, w, h, Some(&quad), 20.0);
    assert!(
        masked[70 * w + 52],
        "8 px outside the card edge must be dilated away"
    );
    assert!(
        !masked[102 * w + 130],
        "skin 34 px from the card must stay usable"
    );
    let kept = plain.iter().filter(|&&b| !b).count();
    let kept_dilated = masked.iter().filter(|&&b| !b).count();
    println!("lab mask: usable pixels {kept} plain, {kept_dilated} with 20 px card dilation");
    assert!(
        kept_dilated < kept,
        "the card dilation must remove usable pixels"
    );
}

/// P1-5c: rotation/scale-normalised descriptors match under a 30-degree in-plane rotation
/// and a 1.35x zoom. Six keypoints on a continuous aperiodic texture are re-rendered under
/// `p2 = c + 1.35 * R(30 deg) * (p1 - c)`; the Lowe-ratio matcher (0.75) must return exactly
/// the six correspondences, each within descriptor distance 0.40 (`1 - dot` on unit-norm
/// 8x8 patches).
///
/// Sabotage: forcing the sampling frame axis-aligned (`angle = 0.0`) decorrelates every
/// pair (distance 0.62-0.74) and the assertion fails.
#[test]
fn oriented_descriptor_matches_under_rotation_and_zoom() {
    let (w, h) = (256usize, 256usize);
    // Crossed sinusoids plus a slow chirp: strong structure at several orientations and no
    // repeated motif, so a wrong patch cannot correlate by accident.
    let texture = |x: f64, y: f64| -> f64 {
        0.5 + 0.22 * (0.35 * x + 0.11 * y).sin()
            + 0.18 * (0.9 * y - 0.23 * x).cos()
            + 0.10 * (0.13 * x * x / 256.0 + 0.07 * y).sin()
    };
    let view_a: Vec<f64> = (0..w * h)
        .map(|k| texture((k % w) as f64, (k / w) as f64))
        .collect();
    let theta = 30.0_f64.to_radians();
    let zoom = 1.35_f64;
    let (c1, c2) = ([128.0_f64, 128.0], [128.0_f64, 128.0]);
    let (ct, st) = (theta.cos(), theta.sin());
    let mut view_b = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let dx = x as f64 - c2[0];
            let dy = y as f64 - c2[1];
            view_b[y * w + x] = texture(
                c1[0] + (ct * dx + st * dy) / zoom,
                c1[1] + (-st * dx + ct * dy) / zoom,
            );
        }
    }
    let keys = [
        [64.0_f64, 64.0],
        [128.0, 60.0],
        [192.0, 72.0],
        [70.0, 150.0],
        [132.0, 190.0],
        [196.0, 148.0],
    ];
    let scale_a = 12.0_f64;
    let scale_b = scale_a * zoom;
    let mut da = Vec::new();
    let mut db = Vec::new();
    for (i, p) in keys.iter().enumerate() {
        let dx = p[0] - c1[0];
        let dy = p[1] - c1[1];
        let p2 = [
            c2[0] + zoom * (ct * dx - st * dy),
            c2[1] + zoom * (st * dx + ct * dy),
        ];
        let d1 = oriented_descriptor(&view_a, w, h, *p, scale_a).expect("descriptor A");
        let d2 = oriented_descriptor(&view_b, w, h, p2, scale_b).expect("descriptor B");
        println!(
            "oriented: key {i} ({:.1},{:.1}) -> ({:.1},{:.1}) angle {:.1} deg / {:.1} deg",
            p[0],
            p[1],
            p2[0],
            p2[1],
            d1.angle.to_degrees(),
            d2.angle.to_degrees()
        );
        da.push(d1);
        db.push(d2);
    }
    let pairs = match_oriented_descriptors(&da, &db, 0.75);
    for (i, j, d) in &pairs {
        println!("oriented: match {i} -> {j} distance {d:.4}");
    }
    println!("oriented: {} matches for {} keys", pairs.len(), keys.len());
    assert_eq!(
        pairs.len(),
        keys.len(),
        "expected all six correspondences at Lowe ratio 0.75, got {pairs:?}"
    );
    for (i, j, d) in &pairs {
        assert_eq!(
            *i, *j,
            "keypoint {i} matched the wrong keypoint {j} (distance {d:.4})"
        );
        assert!(
            *d < 0.40,
            "correspondence {i} distance {d:.4} exceeds the 0.40 bound"
        );
    }
    let mean = pairs.iter().map(|p| p.2).sum::<f64>() / pairs.len() as f64;
    println!("oriented: mean correspondence distance {mean:.4}");
}

/// The SfM pair matcher's rotation fallback, at the point where it is wired: on a view pair
/// turned 45 degrees in-plane, the axis-aligned ZNCC matcher (`patch_rad = 4`) must fail the
/// 8-match Essential-matrix minimum on the views' Harris keypoints, and the oriented
/// descriptor matcher must recover the correspondences instead.
///
/// The recovery leg feeds exact correspondences — view A's Harris keypoints mapped through
/// the warp — because Harris re-detection is not rotation invariant on a smooth texture
/// (its axis-aligned response slides under 45 degrees), so a raw Harris-to-Harris comparison
/// would measure detector repeatability, not the descriptor.
#[test]
fn oriented_fallback_recovers_a_turned_pair_where_zncc_fails() {
    let (w, h) = (200usize, 160usize);
    // Broadband aperiodic texture (the P1-5c fixture): anisotropic structure everywhere, so
    // a rotated 9x9 ZNCC patch decorrelates, and no repeated motif, so descriptors do not
    // alias between keypoints.
    let texture = |x: f64, y: f64| -> f64 {
        0.5 + 0.22 * (0.35 * x + 0.11 * y).sin()
            + 0.18 * (0.9 * y - 0.23 * x).cos()
            + 0.10 * (0.13 * x * x / 256.0 + 0.07 * y).sin()
    };
    let view_a: Vec<f64> = (0..w * h)
        .map(|k| texture((k % w) as f64, (k / w) as f64))
        .collect();
    let theta = 45.0_f64.to_radians();
    // The fallback isolates the rotation: `match_keypoints_oriented` describes both views at
    // one scale, which is the ring-scan case (same camera, near-constant distance). Scale
    // normalisation across views is covered by the descriptor test above.
    let (ct, st) = (theta.cos(), theta.sin());
    let (c1, c2) = ([100.0_f64, 80.0], [100.0_f64, 80.0]);
    let shift = [6.0_f64, -5.0];
    let warp = move |p: [f64; 2]| -> [f64; 2] {
        let dx = p[0] - c1[0];
        let dy = p[1] - c1[1];
        [
            c2[0] + ct * dx - st * dy + shift[0],
            c2[1] + st * dx + ct * dy + shift[1],
        ]
    };
    let mut view_b = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            // Inverse warp: p_a = c1 + R(-theta) (p_b - c2 - shift).
            let dx = x as f64 - c2[0] - shift[0];
            let dy = y as f64 - c2[1] - shift[1];
            view_b[y * w + x] = texture(c1[0] + ct * dx + st * dy, c1[1] - st * dx + ct * dy);
        }
    }
    // Harris NMS is +-2 px, but descriptor neighbourhoods are 21 px wide; thin the top
    // responses to one keypoint per 34 px so overlapping patches cannot alias each other.
    let thin = |kps: Vec<[f64; 2]>| -> Vec<[f64; 2]> {
        let mut out: Vec<[f64; 2]> = Vec::new();
        for p in kps {
            if out.iter().all(|q| (q[0] - p[0]).hypot(q[1] - p[1]) >= 34.0) {
                out.push(p);
            }
        }
        out.truncate(24);
        out
    };
    let kp_a = thin(extract_harris_keypoints(&view_a, w, h, 400));
    let kp_b = thin(extract_harris_keypoints(&view_b, w, h, 400));
    let zncc = match_keypoints_zncc(&view_a, &view_b, w, h, &kp_a, &kp_b, 4, 0.55);
    // Exact correspondences, excluding keypoints whose 21 px descriptor would touch the
    // clamped image border after the warp.
    let (mut kp_a_true, mut kp_b_true) = (Vec::new(), Vec::new());
    for &p in &kp_a {
        let q = warp(p);
        if q[0] >= 12.0 && q[1] >= 12.0 && q[0] < w as f64 - 12.0 && q[1] < h as f64 - 12.0 {
            kp_a_true.push(p);
            kp_b_true.push(q);
        }
    }
    let oriented = match_keypoints_oriented(
        &view_a,
        &view_b,
        w,
        h,
        &kp_a_true,
        &kp_b_true,
        ORIENTED_MATCH_SCALE_PX,
        ORIENTED_MATCH_RATIO,
    );
    let wrong = oriented.iter().filter(|&&(i, j, _)| i != j).count();
    let max_d = oriented.iter().map(|m| m.2).fold(0.0_f64, f64::max);
    println!(
        "fallback: kp {} / {} (true pairs {}), ZNCC matches {}, oriented matches {}, wrong \
             pairs {wrong}, max distance {max_d:.4}",
        kp_a.len(),
        kp_b.len(),
        kp_a_true.len(),
        zncc.len(),
        oriented.len()
    );
    assert!(
        zncc.len() < 8,
        "fixture: the ZNCC matcher must fail this turned pair (< 8 matches), got {}",
        zncc.len()
    );
    assert!(
        oriented.len() >= 8,
        "the oriented fallback must yield >= 8 matches, got {}",
        oriented.len()
    );
    let correct = oriented.len() - wrong;
    assert!(
        correct >= 8,
        "the oriented fallback must yield >= 8 true correspondences for the Essential \
             matrix, got {correct} of {} matches",
        oriented.len()
    );
    assert!(
        4 * wrong <= oriented.len(),
        "the oriented fallback must keep outliers under 25% (RANSAC's job), got {wrong} of \
             {}",
        oriented.len()
    );
    assert!(
        max_d < 0.40,
        "oriented correspondence distance {max_d:.4} exceeds the 0.40 bound"
    );
}

/// Scale-search wiring: a pair zoomed 1.25x with a 30 deg turn must be recovered by the joint
/// ratio estimate where the fixed-scale fallback returns no correspondences.
///
/// Measured: fixed-scale 0 matches; scaled 83 matches / 59 correct at rho 1.25 (24 wrong,
/// 28.9%, under the 50% RANSAC-viable bound). The `sabotage` leg forces rho = 1 and must
/// reproduce the fixed-scale match exactly.
#[test]
fn oriented_scaled_fallback_recovers_a_zoomed_pair() {
    let (w, h) = (256usize, 256usize);
    let texture = |x: f64, y: f64| -> f64 {
        0.5 + 0.22 * (0.35 * x + 0.11 * y).sin()
            + 0.18 * (0.9 * y - 0.23 * x).cos()
            + 0.10 * (0.13 * x * x / 256.0 + 0.07 * y).sin()
    };
    let view_a: Vec<f64> = (0..w * h)
        .map(|k| texture((k % w) as f64, (k / w) as f64))
        .collect();
    let theta = 30.0_f64.to_radians();
    let zoom = 1.25_f64;
    let (ct, st) = (theta.cos(), theta.sin());
    let center = [128.0_f64, 128.0];
    let warp = move |p: [f64; 2]| -> [f64; 2] {
        let dx = p[0] - center[0];
        let dy = p[1] - center[1];
        [
            center[0] + zoom * (ct * dx - st * dy),
            center[1] + zoom * (st * dx + ct * dy),
        ]
    };
    let mut view_b = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let dx = x as f64 - center[0];
            let dy = y as f64 - center[1];
            view_b[y * w + x] = texture(
                center[0] + (ct * dx + st * dy) / zoom,
                center[1] + (-st * dx + ct * dy) / zoom,
            );
        }
    }
    // Keep the keypoints inside a 70 px disk (the 1.25x warp stays in frame) and thin to one
    // per 10 px, the fixture shape the probe measured.
    let mut kp_a: Vec<[f64; 2]> = Vec::new();
    for p in extract_harris_keypoints(&view_a, w, h, 2000) {
        if (p[0] - center[0]).hypot(p[1] - center[1]) > 70.0 {
            continue;
        }
        if kp_a.iter().any(|q| (q[0] - p[0]).hypot(q[1] - p[1]) < 10.0) {
            continue;
        }
        kp_a.push(p);
        if kp_a.len() == 96 {
            break;
        }
    }
    let kp_b: Vec<[f64; 2]> = kp_a.iter().map(|&p| warp(p)).collect();
    let scale = 12.0_f64;
    let fixed = match_keypoints_oriented(&view_a, &view_b, w, h, &kp_a, &kp_b, scale, 0.75);
    // The env switch is the production gate: with `ABRAS_SABOTAGE_SCAN_SCALE_RATIO=1` the
    // scaled leg must degrade to the fixed-scale match and this test must go red, so the
    // env path is executed rather than only read.
    let env_sabotage = scan_scale_ratio_sabotage();
    let scaled = match_keypoints_oriented_scaled(
        &view_a,
        &view_b,
        w,
        h,
        &kp_a,
        &kp_b,
        scale,
        0.75,
        env_sabotage,
    );
    let sabotaged =
        match_keypoints_oriented_scaled(&view_a, &view_b, w, h, &kp_a, &kp_b, scale, 0.75, true);
    let correct = |m: &[(usize, usize, f64)]| m.iter().filter(|(i, j, _)| i == j).count();
    println!(
        "scale fallback: {} keys, fixed {} matches / {} correct, scaled {} / {}, sabotaged {} / {}",
        kp_a.len(),
        fixed.len(),
        correct(&fixed),
        scaled.len(),
        correct(&scaled),
        sabotaged.len(),
        correct(&sabotaged)
    );
    assert_eq!(
        sabotaged, fixed,
        "ABRAS_SABOTAGE_SCAN_SCALE_RATIO=1 must reproduce the fixed-scale match"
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

/// F2 min-pool guard: below the Essential-matrix minimum the ratio search must be skipped
/// and the result must be the fixed-scale match bit-for-bit. A broken guard would let the
/// 71-hypothesis search pick a nonzero rho from a handful of matches.
#[test]
fn oriented_scaled_small_pool_takes_the_fixed_scale_path() {
    let (w, h) = (96usize, 96usize);
    let texture = |x: f64, y: f64| -> f64 {
        0.5 + 0.22 * (0.35 * x + 0.11 * y).sin()
            + 0.18 * (0.9 * y - 0.23 * x).cos()
            + 0.10 * (0.13 * x * x / 256.0 + 0.07 * y).sin()
    };
    let luma_a: Vec<f64> = (0..w * h)
        .map(|k| texture((k % w) as f64, (k / w) as f64))
        .collect();
    // Same texture at a 1.2x zoom: a search-enabled run would pick rho ~1.2 and return a
    // different match set, so the equality below is discriminating.
    let zoom = 1.2_f64;
    let center = [48.0_f64, 48.0];
    let mut luma_b = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            luma_b[y * w + x] = texture(
                center[0] + (x as f64 - center[0]) / zoom,
                center[1] + (y as f64 - center[1]) / zoom,
            );
        }
    }
    let kp_a: Vec<[f64; 2]> = [
        [30.0, 34.0],
        [40.0, 50.0],
        [56.0, 40.0],
        [62.0, 56.0],
        [36.0, 64.0],
        [52.0, 30.0],
        [66.0, 44.0],
    ]
    .to_vec();
    let kp_b: Vec<[f64; 2]> = kp_a
        .iter()
        .map(|p| {
            [
                center[0] + zoom * (p[0] - center[0]),
                center[1] + zoom * (p[1] - center[1]),
            ]
        })
        .collect();
    let scaled =
        match_keypoints_oriented_scaled(&luma_a, &luma_b, w, h, &kp_a, &kp_b, 10.0, 0.75, false);
    let fixed = match_keypoints_oriented(&luma_a, &luma_b, w, h, &kp_a, &kp_b, 10.0, 0.75);
    println!(
        "small pool: {} keys, scaled {} matches, fixed {} matches",
        kp_a.len(),
        scaled.len(),
        fixed.len()
    );
    assert_eq!(
        scaled, fixed,
        "a pool below ORIENTED_SCALE_MIN_KEYS must take the fixed-scale path exactly"
    );
}

/// P1-5a: CLAHE must lift the local contrast of a dim, low-contrast region (the failure
/// mode of a single global histogram, where the bright half dominates the mapping) and the
/// bilinear tile interpolation must keep a smooth ramp free of tile-seam steps.
#[test]
fn clahe_normalises_low_contrast_regions_without_tile_seams() {
    let (w, h) = (192usize, 128usize);
    // Uniform-noise background plus two same-mean patches whose local dynamic range differs
    // by 10x. CLAHE equalises local contrast, so the two patches must come out with
    // comparable std; a single global histogram maps both through the same slope and keeps
    // them 10:1 apart.
    let mut bits = 0x2545_F491_4F6C_DD1D_u64;
    let mut hash01 = || -> f64 {
        bits ^= bits << 13;
        bits ^= bits >> 7;
        bits ^= bits << 17;
        (bits >> 11) as f64 / (1u64 << 53) as f64
    };
    let (ax0, ay0, bx0, by0, ps) = (16usize, 16usize, 144usize, 80usize, 32usize);
    let mut luma = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let t = x as f64;
            let phase = (0.7 * t + 0.4 * y as f64).sin();
            let in_a = x >= ax0 && x < ax0 + ps && y >= ay0 && y < ay0 + ps;
            let in_b = x >= bx0 && x < bx0 + ps && y >= by0 && y < by0 + ps;
            luma[y * w + x] = if in_a {
                0.85 + 0.003 * phase
            } else if in_b {
                0.85 + 0.030 * phase
            } else {
                0.70 + 0.30 * hash01()
            };
        }
    }
    let out = clahe_equalize(&luma, w, h, 8, 2.0);
    let std_of = |img: &[f64], x0: usize, y0: usize, s: usize| -> f64 {
        let mut m = 0.0;
        let mut m2 = 0.0;
        let mut n = 0usize;
        for y in y0..y0 + s {
            for x in x0..x0 + s {
                let v = img[y * w + x];
                m += v;
                m2 += v * v;
                n += 1;
            }
        }
        let mean = m / n as f64;
        (m2 / n as f64 - mean * mean).max(0.0).sqrt()
    };
    let narrow_before = std_of(&luma, ax0 + 8, ay0 + 8, 16);
    let narrow_after = std_of(&out, ax0 + 8, ay0 + 8, 16);
    let wide_before = std_of(&luma, bx0 + 8, by0 + 8, 16);
    let wide_after = std_of(&out, bx0 + 8, by0 + 8, 16);
    println!(
        "clahe: narrow {narrow_before:.4} -> {narrow_after:.4} ({:.2}x), wide {wide_before:.4} \
             -> {wide_after:.4} ({:.2}x), after-ratio {:.3} (input ratio {:.3})",
        narrow_after / narrow_before,
        wide_after / wide_before,
        narrow_after / wide_after,
        narrow_before / wide_before
    );
    let input_ratio = narrow_before / wide_before;
    let output_ratio = narrow_after / wide_after;
    assert!(
        input_ratio < 0.2,
        "fixture: the two patches must start an order of magnitude apart"
    );
    // Scale-free invariant: CLAHE must move the patches' relative contrast substantially
    // toward each other. A single global histogram maps both through the same local slope
    // and leaves the ratio unchanged (improvement factor 1.0).
    assert!(
        output_ratio > 2.5 * input_ratio,
        "CLAHE must equalise local contrast: narrow/wide output ratio {output_ratio:.3} is \
             only {:.2}x the input ratio {input_ratio:.3}, expected > 2.5x",
        output_ratio / input_ratio
    );
    assert!(
        out.iter().all(|v| (0.0..=1.0).contains(v)),
        "CLAHE output must stay in [0, 1]"
    );
    // A smooth horizontal ramp must stay seam-free across the 8 tile boundaries: bilinear
    // blending of neighbouring tile CDFs keeps adjacent pixels continuous (the tile LUTs
    // themselves differ by ~0.26 at a boundary, so nearest-tile mapping would step).
    let mut ramp = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            ramp[y * w + x] = x as f64 / (w - 1) as f64;
        }
    }
    let ramped = clahe_equalize(&ramp, w, h, 8, 2.0);
    let mut max_jump = 0.0_f64;
    for y in 0..h {
        for x in 1..w {
            max_jump = max_jump.max((ramped[y * w + x] - ramped[y * w + x - 1]).abs());
        }
    }
    println!("clahe: max adjacent jump on a smooth ramp {max_jump:.5}");
    assert!(
        max_jump < 0.04,
        "bilinear tile interpolation must keep the ramp seam-free, worst jump {max_jump:.4}"
    );
}

/// Inverse sRGB transfer for building the decoder's **linear** RGB fixture values from the
/// sRGB colours the Lab mask contract is written in.
fn fixture_srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear-RGB skin tint for a synthetic tracked surface whose grey level is `g`.
///
/// The P1-5 Lab wall cut (`L8 > 152 && a8 < 134`) targets bright *neutral* walls, so a
/// grey `[g, g, g]` synthetic head is unrepresentative of the photo domain: every feature
/// above linear Y ~= 0.28 is (correctly) masked as background. Scaling the linear skin
/// triple keeps the same fixture geometry and leaves the separately built luma planes
/// untouched, so only the mask sees the tint. At `g = 0.85` this encodes to sRGB
/// `[0.82, 0.57, 0.46]`, Lab `(L8 168, a8 150)`: bright but chromatic, exactly the skin the
/// wall cut is written to preserve.
fn fixture_skin_rgb(g: f64) -> [f64; 3] {
    const SKIN_LIN: [f64; 3] = [
        0.603_827_338_855_337_8,
        0.263_273_408_456_122_24,
        0.170_644_935_815_552_68,
    ];
    SKIN_LIN.map(|c| (c * (g / 0.8)).min(1.0))
}

/// P1-5 wiring, CLAHE leg: the production helper must lift local contrast exactly like
/// [`clahe_equalize`], and the `skip` sabotage leg must return the input luma unchanged so
/// the applied-contrast assertion is false when the wiring is disabled.
///
/// Sabotage: `ABRAS_SABOTAGE_SKIP_SCAN_PREPROC=1` flows through
/// [`scan_preprocess_skipped`] into the applied leg, so `applied` is the raw input and the
/// CLAHE-equality assertion reds; the literal `skip = true` leg keeps the last assertion
/// (`skip_ratio` ~ the input ratio) as the in-test control for the same behaviour.
#[test]
fn scan_preprocess_normalises_luma_and_skip_switch_disables_it() {
    let (w, h) = (192usize, 128usize);
    // Same fixture as `clahe_normalises_low_contrast_regions_without_tile_seams`: uniform
    // noise plus two same-mean patches whose local dynamic range differs by 10x.
    let mut bits = 0x2545_F491_4F6C_DD1D_u64;
    let mut hash01 = || -> f64 {
        bits ^= bits << 13;
        bits ^= bits >> 7;
        bits ^= bits << 17;
        (bits >> 11) as f64 / (1u64 << 53) as f64
    };
    let (ax0, ay0, bx0, by0, ps) = (16usize, 16usize, 144usize, 80usize, 32usize);
    let mut luma = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let phase = (0.7 * x as f64 + 0.4 * y as f64).sin();
            let in_a = x >= ax0 && x < ax0 + ps && y >= ay0 && y < ay0 + ps;
            let in_b = x >= bx0 && x < bx0 + ps && y >= by0 && y < by0 + ps;
            luma[y * w + x] = if in_a {
                0.85 + 0.003 * phase
            } else if in_b {
                0.85 + 0.030 * phase
            } else {
                0.70 + 0.30 * hash01()
            };
        }
    }
    // Chromatic skin-like frame: the fixture isolates the CLAHE leg, so the Lab wall cut
    // must leave every pixel usable.
    let skin_lin = [0.80, 0.55, 0.45].map(fixture_srgb_to_linear);
    let frames_rgb = [vec![skin_lin; w * h]];
    let frames_luma = [luma.clone()];
    let std_of = |img: &[f64], x0: usize, y0: usize, s: usize| -> f64 {
        let mut m = 0.0;
        let mut m2 = 0.0;
        let mut n = 0usize;
        for y in y0..y0 + s {
            for x in x0..x0 + s {
                let v = img[y * w + x];
                m += v;
                m2 += v * v;
                n += 1;
            }
        }
        let mean = m / n as f64;
        (m2 / n as f64 - mean * mean).max(0.0).sqrt()
    };
    let ratio_of = |img: &[f64]| -> f64 {
        std_of(img, ax0 + 8, ay0 + 8, 16) / std_of(img, bx0 + 8, by0 + 8, 16)
    };

    // The applied leg reads the same switch the production path reads, so
    // `ABRAS_SABOTAGE_SKIP_SCAN_PREPROC=1` turns this test red instead of leaving it green.
    let rgb_views: Vec<&[[f64; 3]]> = frames_rgb.iter().map(|v| v.as_slice()).collect();
    let luma_views: Vec<&[f64]> = frames_luma.iter().map(|v| v.as_slice()).collect();
    let (applied, masks) = scan_preprocess_frames(
        &rgb_views,
        &luma_views,
        w,
        h,
        None,
        scan_preprocess_skipped(),
    );
    assert_eq!(
        applied[0],
        clahe_equalize(&luma, w, h, 8, 2.0),
        "the production helper must apply CLAHE(8, 2.0) to the feature luma"
    );
    let input_ratio = ratio_of(&luma);
    let output_ratio = ratio_of(&applied[0]);
    let skin_usable = masks[0].iter().filter(|&&m| !m).count();
    println!(
        "scan preprocess: luma ratio {input_ratio:.3} -> {output_ratio:.3} \
             ({:.2}x), skin pixels usable {skin_usable}/{}",
        output_ratio / input_ratio,
        w * h
    );
    assert!(
        input_ratio < 0.2,
        "fixture: the two patches must start an order of magnitude apart"
    );
    assert!(
        output_ratio > 2.5 * input_ratio,
        "production preprocessing must equalise local contrast: output ratio \
             {output_ratio:.3} is only {:.2}x the input ratio {input_ratio:.3}",
        output_ratio / input_ratio
    );
    assert_eq!(
        skin_usable,
        w * h,
        "the chromatic fixture must not be masked"
    );

    // Sabotage leg: with the switch on, the luma is the input bit-for-bit and there are no
    // exclusions, so every applied assertion above must be false for this output.
    let (skipped, skip_masks) = scan_preprocess_frames(&rgb_views, &luma_views, w, h, None, true);
    assert_eq!(
        skipped[0], luma,
        "ABRAS_SABOTAGE_SKIP_SCAN_PREPROC must restore the input luma exactly"
    );
    assert!(
        skip_masks[0].is_empty(),
        "ABRAS_SABOTAGE_SKIP_SCAN_PREPROC must emit no exclusion mask"
    );
    let skip_ratio = ratio_of(&skipped[0]);
    assert!(
        skip_ratio <= 2.5 * input_ratio,
        "with preprocess skipped the applied CLAHE assertion must be false, got ratio \
             {skip_ratio:.3} vs bound {:.3}",
        2.5 * input_ratio
    );
}

/// P1-5 wiring, mask leg: frame 0 carries the card quad and a 20 px dilation; every frame
/// carries the Lab wall cut. The fixture is the sRGB scene from
/// [`lab_background_mask_cuts_the_wall_and_dilates_the_card_polygon`], converted to the
/// linear RGB the decoder actually hands the production path, and the helper must reproduce
/// the mask despite that transfer.
///
/// Sabotage: `skip = true` returns empty masks, so the wall/card/dilation assertions below
/// are all false for the skipped output.
#[test]
fn scan_preprocess_masks_the_wall_and_dilates_frame_zero_card_only() {
    let (w, h) = (160usize, 120usize);
    let wall = [0.92, 0.92, 0.92];
    let skin = [0.80, 0.55, 0.45];
    let (x0, x1, y0, y1) = (30usize, 140usize, 30usize, 110usize);
    let mut srgb = vec![wall; w * h];
    for y in y0..y1 {
        for x in x0..x1 {
            srgb[y * w + x] = skin;
        }
    }
    let linear: Vec<[f64; 3]> = srgb
        .iter()
        .map(|&c| c.map(fixture_srgb_to_linear))
        .collect();
    // The helper's linear -> sRGB transfer must invert the fixture exactly, otherwise the
    // Lab values it sees differ from the contract fixture.
    for (&lin, &want) in linear.iter().zip(&srgb) {
        let got = linear_rgb_to_srgb(lin);
        for k in 0..3 {
            assert!(
                (got[k] - want[k]).abs() < 1e-12,
                "linear->sRGB round trip drifted: {:.15} vs {:.15}",
                got[k],
                want[k]
            );
        }
    }
    // Two frames: only frame 0 has a card quad, so the card-region skin is masked on frame
    // 0 but usable on frame 1.
    let frames_rgb = [linear.clone(), linear];
    let frames_luma = [vec![0.5_f64; w * h], vec![0.5_f64; w * h]];
    let rgb_views: Vec<&[[f64; 3]]> = frames_rgb.iter().map(|v| v.as_slice()).collect();
    let luma_views: Vec<&[f64]> = frames_luma.iter().map(|v| v.as_slice()).collect();
    let quad = [[60.0, 55.0], [100.0, 55.0], [100.0, 85.0], [60.0, 85.0]];
    let (_, masks) = scan_preprocess_frames(&rgb_views, &luma_views, w, h, Some(&quad), false);
    let m0 = &masks[0];
    println!(
        "scan preprocess mask: frame0 excluded {}/{}, frame1 excluded {}/{}",
        m0.iter().filter(|&&m| m).count(),
        w * h,
        masks[1].iter().filter(|&&m| m).count(),
        w * h
    );
    assert_eq!(m0.len(), w * h);
    assert!(m0[10 * w + 10], "the bright neutral wall must be excluded");
    assert!(
        !m0[102 * w + 130],
        "skin 34 px from the card must stay usable"
    );
    assert!(
        m0[70 * w + 80],
        "skin inside the card polygon must be excluded on frame 0"
    );
    assert!(
        m0[70 * w + 52],
        "8 px outside the card edge must be dilated away on frame 0"
    );
    assert!(masks[1][10 * w + 10], "the wall cut applies to every frame");
    assert!(
        !masks[1][70 * w + 80],
        "only frame 0 has a card quad; frame 1 must leave that skin usable"
    );
    assert!(
        !masks[1][70 * w + 52],
        "only frame 0 has a card quad; frame 1 must not dilate it"
    );

    let (_, skip_masks) = scan_preprocess_frames(&rgb_views, &luma_views, w, h, Some(&quad), true);
    assert!(
        skip_masks.iter().all(|m| m.is_empty()),
        "the sabotage switch must disable the Lab mask entirely"
    );
    assert!(
        skip_masks[0].get(10 * w + 10).copied() != Some(true),
        "with preprocess skipped the applied wall assertion must be false"
    );
}

/// Load fix: `background_mask_linear` must reproduce the mask of the old
/// "encode the whole frame, then call [`background_mask`]" path bit-for-bit, without
/// materialising the encoded copy (1.2 GB per view at 50 MP).
///
/// The fixture is a neutral grey ramp on two thirds of the frame plus a chromatic ramp on
/// the rest. The Lab wall cut (`L8 > 152 && a8 < 134`) falls at sRGB 0.563 when the
/// transfer function is applied and at 0.772 when the linear value is mistaken for
/// sRGB-encoded, so the ramp straddles both thresholds and any encoding slip flips pixels.
///
/// Sabotage: `ABRAS_SABOTAGE_BG_MASK_LINEAR=1` skips the linear -> sRGB encode, so the
/// equality assertion below reds.
#[test]
fn background_mask_linear_matches_the_encoded_frame_path() {
    let (w, h) = (96usize, 64usize);
    let mut srgb = vec![[0.0_f64; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let v = x as f64 / (w - 1) as f64;
            srgb[y * w + x] = if y < h / 3 {
                [v, v * 0.4, v * 0.2]
            } else {
                [v, v, v]
            };
        }
    }
    let linear: Vec<[f64; 3]> = srgb
        .iter()
        .map(|&c| c.map(fixture_srgb_to_linear))
        .collect();
    let want = background_mask(&srgb, w, h, None, 0.0);
    let got = background_mask_linear(&linear, w, h, None, 0.0);
    let (n_got, n_want) = (
        got.iter().filter(|&&m| m).count(),
        want.iter().filter(|&&m| m).count(),
    );
    println!(
        "background mask linear: wall {n_got}/{}, encoded path {n_want}/{}",
        w * h,
        w * h
    );
    assert_eq!(
        got, want,
        "the linear helper must match the encoded-frame mask bit-for-bit"
    );
    // In-test control: the fixture must straddle the transfer's wall threshold. Reading
    // the linear value as sRGB-encoded is the known-wrong path the load fix replaced.
    let wrong_wall = linear
        .iter()
        .filter(|&&c| {
            let lab = srgb_to_lab8(c);
            lab[0] > 152.0 && lab[1] < 134.0
        })
        .count();
    assert!(
        wrong_wall != n_want,
        "fixture must discriminate the transfer function: both masks exclude {n_want} px"
    );
    assert!(
        n_want > 0 && n_want < w * h,
        "fixture needs pixels on both sides of the wall cut, got {n_want}/{}",
        w * h
    );
}

/// The masked Harris extractor must drop every keypoint that lands on an excluded pixel
/// while keeping the unmasked half exactly as the unmasked extractor found it. Two noise
/// squares sit far apart; masking the left half must leave zero left keypoints and the same
/// right-side count.
#[test]
fn masked_harris_excludes_only_the_masked_pixels() {
    let (w, h) = (96usize, 72usize);
    let mut bits = 0x9E37_79B9_7F4A_7C15_u64;
    let mut hash01 = || -> f64 {
        bits ^= bits << 13;
        bits ^= bits >> 7;
        bits ^= bits << 17;
        (bits >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut luma = vec![0.2_f64; w * h];
    for &(cx, cy) in &[(24usize, 36usize), (72usize, 36usize)] {
        for y in (cy - 7)..(cy + 8) {
            for x in (cx - 7)..(cx + 8) {
                luma[y * w + x] = 0.1 + 0.8 * hash01();
            }
        }
    }
    let unmasked = extract_harris_keypoints(&luma, w, h, 200);
    let left_before = unmasked.iter().filter(|p| p[0] < 48.0).count();
    let right_before = unmasked.iter().filter(|p| p[0] >= 48.0).count();
    let masked_col = vec![true; 48];
    let mut mask = vec![false; w * h];
    for y in 0..h {
        mask[y * w..y * w + 48].copy_from_slice(&masked_col);
    }
    let masked = extract_harris_keypoints_masked(&luma, Some(&mask), w, h, 200);
    let left_after = masked.iter().filter(|p| p[0] < 48.0).count();
    let right_after = masked.iter().filter(|p| p[0] >= 48.0).count();
    println!(
        "masked harris: left {left_before} -> {left_after}, right {right_before} -> \
             {right_after} ({} keypoints kept)",
        masked.len()
    );
    assert!(
        left_before >= 8,
        "fixture: the left noise square must produce keypoints, got {left_before}"
    );
    assert!(
        right_before >= 8,
        "fixture: the right noise square must produce keypoints, got {right_before}"
    );
    assert_eq!(left_after, 0, "masked pixels must never seed a keypoint");
    assert!(
        right_after >= right_before,
        "masked pixels must not suppress unmasked keypoints: right half {right_before} -> \
             {right_after}"
    );
}

/// P1-3: the sub-pixel sampler is polarity-aware. A bright card's boundary has a negative
/// outward luminance derivative on every side; a stronger opposite-polarity edge inside the
/// search window (here a specular strip 3 px above the card's top edge, d > 0) must be
/// ineligible when the polarity is known, and is exactly what the wrong sign locks onto.
#[test]
fn signed_polarity_sampler_rejects_a_stronger_opposite_polarity_edge() {
    let (w, h) = (240usize, 180usize);
    let (x0, x1, y0, y1) = (78usize, 222usize, 76usize, 166usize);
    let mut luma = vec![0.05_f64; w * h];
    for y in 71..73 {
        for x in 95..205 {
            luma[y * w + x] = 1.0;
        }
    }
    for y in y0..y1 {
        for x in x0..x1 {
            luma[y * w + x] = 0.80;
        }
    }
    let (gx, gy, mag) = sobel_gradients(&luma, w, h);
    let edge_thr = mag.iter().copied().fold(0.0_f64, f64::max) * 0.25;
    // The continuous card boundary lies between the last background row and the first card row.
    let quad = [
        [x0 as f64 - 0.5, y0 as f64 - 0.5],
        [x1 as f64 - 0.5, y0 as f64 - 0.5],
        [x1 as f64 - 0.5, y1 as f64 - 0.5],
        [x0 as f64 - 0.5, y1 as f64 - 0.5],
    ];
    let mean_y = |pts: &[[f64; 2]]| pts.iter().map(|p| p[1]).sum::<f64>() / pts.len() as f64;
    let bright = sample_quad_edges(&gx, &gy, w, h, quad, 4.0, edge_thr, Some(-1.0))
        .expect("bright card sides must sample");
    let wrong = sample_quad_edges(&gx, &gy, w, h, quad, 4.0, edge_thr, Some(1.0))
        .expect("the wrong sign still samples the strip and the opposite-sign retries");
    let unsigned = sample_quad_edges(&gx, &gy, w, h, quad, 4.0, edge_thr, None)
        .expect("unsigned sides must sample");
    let (top_bright, top_wrong, top_unsigned) =
        (mean_y(&bright[0]), mean_y(&wrong[0]), mean_y(&unsigned[0]));
    println!(
        "polarity sampler: top y bright {top_bright:.3}, wrong-sign {top_wrong:.3}, \
             self-voted {top_unsigned:.3} (card 75.5, opposite edge ~72.5), {} samples",
        bright[0].len()
    );
    assert!(
        (top_bright - 75.5).abs() < 0.3,
        "known polarity must keep the top side on the card boundary 75.5, got {top_bright:.3}"
    );
    assert!(
        top_wrong < 74.0,
        "the opposite sign must lock onto the stronger strip (~72.5), proving the fixture \
             discriminates; got {top_wrong:.3}"
    );
    assert!(
        (top_unsigned - 75.5).abs() < 0.3,
        "the quad-wide vote must be won by the three clean sides and keep the top on the \
             card, got {top_unsigned:.3}"
    );
    // With the wrong sign the three clean sides survive through the opposite-sign retry.
    for side in 1..4 {
        assert!(
            (mean_y(&wrong[side]) - mean_y(&bright[side])).abs() < 0.5,
            "side {side} must survive a wrong global sign via the per-side retry"
        );
    }
}

/// P1-3 wiring: the adaptive-mask candidate carries the polarity of the foreground class
/// that produced it (`bright` => outward derivative < 0) into the sub-pixel sampler. The
/// card here is only 0.30 above a 0.05 background while the specular strip is 0.95, so the
/// strip's vote outweighs all three remaining sides: the image evidence alone would flip
/// the quad-wide vote, and only the mask's known polarity keeps the top side on the card.
#[test]
fn card_detection_threads_mask_polarity_into_the_edge_sampler() {
    let (w, h) = (240usize, 180usize);
    let (x0, x1, y0, y1) = (78usize, 222usize, 76usize, 166usize);
    let mut luma = vec![0.05_f64; w * h];
    for y in 71..73 {
        for x in 95..205 {
            luma[y * w + x] = 1.0;
        }
    }
    for y in y0..y1 {
        for x in x0..x1 {
            luma[y * w + x] = 0.35;
        }
    }
    let sides = detect_rect_edge_points(&luma, None, w, h, ID1_ASPECT, CARD_ASPECT_TOLERANCE, None)
        .expect("bright card with a specular strip must be detected");
    let top = sides[0].iter().map(|p| p[1]).sum::<f64>() / sides[0].len() as f64;
    println!(
        "polarity wiring: detected top side mean y {top:.3} (card 75.5), {} samples",
        sides[0].len()
    );
    assert!(
        (top - 75.5).abs() < 1.0,
        "the detected top side must stay on the card boundary 75.5, not the opposite-polarity \
             strip (~72.5); mean y {top:.3}"
    );
}

#[test]
fn coarse_card_corners_snap_to_the_sub_pixel_card_edges() {
    let (w, h) = (220usize, 180usize);
    let (cx0, cy0) = (110.0_f64, 90.0_f64);
    let angle = 21.0_f64.to_radians();
    let (ca, sa) = (angle.cos(), angle.sin());
    let (cw, ch) = (ID1_WIDTH_MM, ID1_HEIGHT_MM); // 1 px/mm
    let luma = render_card_scene(w, h, 21.0, [cx0, cy0], 1.0, 0.08, 0.88, |_, _| 1.0, None);
    // Inverse of the render transform: local (lx, ly) -> image pixel.
    let truth_from_local = |lx: f64, ly: f64| -> [f64; 2] {
        let dx = ca * (lx - 0.5 * cw) - sa * (ly - 0.5 * ch);
        let dy = sa * (lx - 0.5 * cw) + ca * (ly - 0.5 * ch);
        [cx0 + dx, cy0 + dy]
    };
    let truth = [
        truth_from_local(0.0, 0.0),
        truth_from_local(cw, 0.0),
        truth_from_local(cw, ch),
        truth_from_local(0.0, ch),
    ];
    // Coarse user clicks: a 4% radial offset from the card centre (~2 px on this card)
    // plus sub-pixel jitter. Translating each side outward is what the edge snapper must
    // undo; jitter that merely slides clicks along the sides leaves the raw intersection
    // nearly unchanged and would not exercise the snap.
    let jitter = [[0.4, -0.3], [-0.5, 0.2], [0.3, 0.4], [-0.2, -0.4]];
    let clicks = [
        [
            cx0 + 1.04 * (truth[0][0] - cx0) + jitter[0][0],
            cy0 + 1.04 * (truth[0][1] - cy0) + jitter[0][1],
        ],
        [
            cx0 + 1.04 * (truth[1][0] - cx0) + jitter[1][0],
            cy0 + 1.04 * (truth[1][1] - cy0) + jitter[1][1],
        ],
        [
            cx0 + 1.04 * (truth[2][0] - cx0) + jitter[2][0],
            cy0 + 1.04 * (truth[2][1] - cy0) + jitter[2][1],
        ],
        [
            cx0 + 1.04 * (truth[3][0] - cx0) + jitter[3][0],
            cy0 + 1.04 * (truth[3][1] - cy0) + jitter[3][1],
        ],
    ];
    let anchor = calibrate_card_from_coarse_corners(
        &luma,
        None,
        w,
        h,
        clicks,
        false,
        CardRegion::Russia,
        None,
        None,
    )
    .expect("coarse clicks must snap and calibrate");
    let mut worst = 0.0_f64;
    for (got, want) in anchor.sharp_corners_px.iter().zip(truth.iter()) {
        worst = worst.max((got[0] - want[0]).hypot(got[1] - want[1]));
    }
    println!(
        "coarse card corners: worst snapped corner error {worst:.3} px, scale {:.6} m/px",
        anchor.meters_per_pixel
    );
    assert!(
        worst < 0.75,
        "snapped corners must land within 0.75 px of the true corners, worst {worst:.3} px \
             (detected {:?}, truth {:?})",
        anchor.sharp_corners_px,
        truth
    );
    let scale_err = (anchor.meters_per_pixel - 1e-3).abs() / 1e-3;
    assert!(
        scale_err < 0.015,
        "snapped quad scale {:.6} m/px is {:.2}% from the true 1e-3 m/px",
        anchor.meters_per_pixel,
        scale_err * 100.0
    );
    // Click-order guard: counter-clockwise clicks would sample the card face.
    let mut ccw = clicks;
    ccw.reverse();
    let err = calibrate_card_from_coarse_corners(
        &luma,
        None,
        w,
        h,
        ccw,
        false,
        CardRegion::Russia,
        None,
        None,
    )
    .expect_err("counter-clockwise clicks must be rejected");
    assert!(
        format!("{err}").contains("TL,TR,BR,BL"),
        "unexpected click-order error: {err}"
    );
}

/// Regression for the real-capture blockage: a card whose bottom side is in contact
/// shadow (step 0.08) while the other three sides step 0.80. The old single global floor
/// (`0.25 * 0.80 = 0.20`) rejected every bottom sample; the per-side floor
/// (`0.25 * 0.08 = 0.02`) must keep the side and let the anchor through.
///
/// Sabotage: restoring `side_thr = edge_thr` (the global floor) makes
/// `calibrate_card_from_coarse_corners` fail with `bottom=0`.
#[test]
fn low_contrast_side_uses_a_per_side_adaptive_edge_floor() {
    let (w, h) = (260usize, 190usize);
    let (cx, cy) = (130.0_f64, 95.0_f64);
    let mut luma = render_card_scene(w, h, 0.0, [cx, cy], 2.0, 0.08, 0.88, |_, _| 1.0, None);
    // Contact shadow below the card: the bottom boundary steps 0.88 -> 0.80, i.e. an
    // outward derivative of 0.08, while the top/left/right edges step 0.80.
    let card_h = ID1_HEIGHT_MM * 2.0;
    let card_w = ID1_WIDTH_MM * 2.0;
    let y_bottom = (cy + 0.5 * card_h).floor() as usize;
    for y in (y_bottom + 1)..h {
        for x in 0..w {
            luma[y * w + x] = 0.80;
        }
    }
    let corners = [
        [cx - 0.5 * card_w, cy - 0.5 * card_h],
        [cx + 0.5 * card_w, cy - 0.5 * card_h],
        [cx + 0.5 * card_w, cy + 0.5 * card_h],
        [cx - 0.5 * card_w, cy + 0.5 * card_h],
    ];
    let anchor = calibrate_card_from_coarse_corners(
        &luma,
        None,
        w,
        h,
        corners,
        false,
        CardRegion::Russia,
        None,
        None,
    )
    .expect("the contact-shadowed bottom side must snap, not zero out");
    println!(
        "per-side floor: bottom side snapped, scale {:.6} m/px, residual {:.3} mm",
        anchor.meters_per_pixel, anchor.fit_residual_mm
    );
    assert!(
        (anchor.meters_per_pixel - 5e-4).abs() / 5e-4 < 0.05,
        "scale {:.6} m/px is not within 5% of the 5e-4 m/px render",
        anchor.meters_per_pixel
    );
}

/// A parallel distractor cluster (printed border, shadow line) must not survive the
/// per-side line fit: the RANSAC line follows the 30-point true edge and every sample
/// farther than 1 px is dropped.
///
/// Sabotage: returning the input points unchanged (the old behaviour) keeps all 38 and
/// fails the distance assertion.
#[test]
fn parallel_distractor_is_dropped_by_the_side_line_ransac() {
    let mut pts: Vec<[f64; 2]> = (0..30).map(|i| [i as f64, 50.0]).collect();
    pts.extend((0..8).map(|i| [4.0 + i as f64, 53.2]));
    let kept = straight_edge_inliers(&pts, 1.0);
    assert_eq!(
        kept.len(),
        30,
        "the 8-point distractor cluster must be dropped"
    );
    assert!(
        kept.iter().all(|p| (p[1] - 50.0).abs() <= 1.0),
        "kept samples must lie within 1 px of the true edge"
    );
}

/// A straight card side whose per-pixel Sobel angles straddle an orientation bin boundary
/// must still group into one long segment. This is the real captures' geometry: a horizontal
/// side's gradient is 90.0 deg, exactly the edge between bins 7 and 8, so the sign of the
/// tiny horizontal gradient alternates pixel to pixel. Exact bin equality shattered such a
/// side into 1-18 px fragments (the real left frame's top side sat at 74-83 deg, bins 6/7),
/// and the LSD rectangle path then found no candidate at all.
///
/// Sabotage: `ABRAS_SABOTAGE_LSD_EXACT_BIN=1` restores exact bin equality; every component
/// falls below the 8-point fit floor, no segment reaches the 15 px minimum, and the length
/// assertion fails.
#[test]
fn lsd_groups_a_straight_side_across_a_bin_boundary() {
    let (w, h) = (400usize, 300usize);
    let mut gx = vec![0.0_f64; w * h];
    let mut gy = vec![0.0_f64; w * h];
    let mut edge = vec![false; w * h];
    for x in 100..300 {
        let i = 150 * w + x;
        gx[i] = if x % 2 == 0 { 0.002 } else { -0.002 };
        gy[i] = 1.0;
        edge[i] = true;
    }
    let segs = line_segments_from_edges(&edge, &gx, &gy, w, h, 72);
    let longest = segs
        .iter()
        .map(|(a, b)| (b[0] - a[0]).hypot(b[1] - a[1]))
        .fold(0.0_f64, f64::max);
    println!(
        "bin-boundary side: {} segments, longest {longest:.1} px",
        segs.len()
    );
    assert!(
        longest >= 150.0,
        "a 200 px straight side straddling a bin boundary must group into one segment, \
             longest was {longest:.1} px ({} segments)",
        segs.len()
    );
}

/// The real right capture's bottom card edge is texture-dominated: at the 741x556 detection
/// scale its gradient angles are spread uniformly over all 16 orientation bins (5-22 px per
/// bin), so no LSD grouping recovers it and only three sides exist. The vanishing-point
/// completion must place the fourth side within a few px of the true edge from the ID-1
/// aspect and the known intrinsics. The inputs are the real merged segments (left, right,
/// top) from that frame and the coarse-scaled intrinsics of the 50 MP capture.
///
/// Sabotage: `ABRAS_SABOTAGE_CARD_SKIP_3SIDE=1` makes the completion return `None` and the
/// `expect` fires.
#[test]
fn three_side_completion_recovers_the_occluded_bottom_edge() {
    let step = 11.0_f64;
    let k = CardIntrinsics {
        fx: 5213.33 / step,
        fy: 5213.33 / step,
        cx: (4080.0 + 0.5) / step - 0.5,
        cy: (3060.0 + 0.5) / step - 0.5,
    };
    let left = ([235.7, 483.0], [254.7, 368.0]);
    let right = ([464.8, 505.0], [487.4, 380.1]);
    let top = ([267.0, 346.7], [483.0, 371.7]);
    let quad = complete_quad_from_three_sides(left, right, top, k, ID1_ASPECT)
        .expect("three sides plus the ID-1 aspect must complete the rectangle");
    // True coarse corners of the card's bottom side, scaled from the seeded full-resolution
    // fit (BL, BR).
    let truth = [[232.1, 499.6], [465.1, 503.5]];
    let mut by_depth = quad.to_vec();
    by_depth.sort_by(|a, b| b[1].total_cmp(&a[1]));
    let (c0, c1) = (by_depth[0], by_depth[1]);
    let direct = (c0[0] - truth[0][0])
        .hypot(c0[1] - truth[0][1])
        .max((c1[0] - truth[1][0]).hypot(c1[1] - truth[1][1]));
    let swapped = (c0[0] - truth[1][0])
        .hypot(c0[1] - truth[1][1])
        .max((c1[0] - truth[0][0]).hypot(c1[1] - truth[0][1]));
    let err = direct.min(swapped);
    println!(
        "3-side completion: bottom corners ({:.1},{:.1}) ({:.1},{:.1}), worst error {err:.2} px",
        c0[0], c0[1], c1[0], c1[1]
    );
    assert!(
        err < 12.0,
        "the completed bottom side must land within 12 px of the true edge, worst {err:.2} px \
             (corners ({:.1},{:.1}) ({:.1},{:.1}), truth {truth:?})",
        c0[0],
        c0[1],
        c1[0],
        c1[1]
    );
}

/// The real left capture's top card edge arrives as collinear runs of 55-83 px split by
/// shadow/texture breaks; [`merge_collinear_segments`] must join runs whose endpoints sit
/// within 1.5 px of one line, whose directions agree within 3.4 deg, and whose projected
/// intervals are at most 12 px apart. A genuinely distinct parallel edge 3.5 px away must
/// stay separate.
///
/// Sabotage: `ABRAS_SABOTAGE_MERGE_COLLINEAR=1` returns the segments unchanged, so the
/// merged-length assertion fails.
#[test]
fn merge_collinear_segments_joins_a_shadow_split_card_side() {
    let first = ([20.0, 50.0], [75.0, 50.0]); // 55 px run
    let second = ([83.0, 50.5], [166.0, 50.5]); // 83 px run, 8 px gap, 0.5 px offset
    let merged = merge_collinear_segments(vec![first, second]);
    assert_eq!(
        merged.len(),
        1,
        "collinear runs split by an in-tolerance shadow gap must merge"
    );
    let (p, q) = merged[0];
    let xs = [p[0].min(q[0]), p[0].max(q[0])];
    assert!(
        (xs[0] - 20.0).abs() < 1e-9 && (xs[1] - 166.0).abs() < 1e-9,
        "merged side must span both runs, got {merged:?}"
    );
    // Parallel but 3.5 px apart: different edges, not one fragmented side.
    let other_a = ([20.0, 53.0], [75.0, 53.0]);
    let other_b = ([83.0, 56.5], [166.0, 56.5]);
    assert_eq!(
        merge_collinear_segments(vec![other_a, other_b]).len(),
        2,
        "parallel edges 3.5 px apart must not merge"
    );
    println!("split side merged to {:.1} px", xs[1] - xs[0]);
}

/// The automatic detector must not accept a backdrop fragment: a quad whose longest side
/// is under 10% of the image's long side is rejected before ranking.
///
/// Sabotage: making `quad_passes_size_gate` always true fails the second assertion.
#[test]
fn automatic_detection_rejects_quads_under_ten_percent_of_the_image() {
    let ok = [[0.0, 0.0], [100.0, 0.0], [100.0, 80.0], [0.0, 80.0]];
    let tiny = [[0.0, 0.0], [99.0, 0.0], [99.0, 60.0], [0.0, 60.0]];
    assert!(
        quad_passes_size_gate(&ok, 1000.0),
        "100 px side is exactly 10%"
    );
    assert!(
        !quad_passes_size_gate(&tiny, 1000.0),
        "99 px side is below the 10% floor"
    );
}

#[test]
fn sixteenth_by_ninth_rectangle_is_rejected_at_the_production_aspect_tolerance() {
    fn rect_mask(w: usize, h: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> Vec<bool> {
        let mut mask = vec![false; w * h];
        for y in y0..y1 {
            for x in x0..x1 {
                mask[y * w + x] = true;
            }
        }
        mask
    }
    fn rect_sides(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<ImageSegment> {
        vec![
            ([x0, y0], [x1, y0]),
            ([x1, y0], [x1, y1]),
            ([x1, y1], [x0, y1]),
            ([x0, y1], [x0, y0]),
        ]
    }
    fn side_points(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
        let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
        let mut pts = Vec::new();
        for i in 0..4 {
            let a = corners[i];
            let b = corners[(i + 1) % 4];
            let n = (((b[0] - a[0]).hypot(b[1] - a[1])) / 2.0).ceil() as usize;
            for k in 0..=n {
                let t = k as f64 / n as f64;
                pts.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
            }
        }
        pts
    }

    let (w, h) = (640usize, 480usize);
    // A 16:9 monitor rectangle: 420x236 px = aspect 1.7830, 12.4% error against ID-1's
    // 1.5858. Both candidate generators must reject it at the production tolerance; the
    // old 0.22 admitted it just because a monitor's longer perimeter out-scores the card.
    let (mx0, my0, mx1, my1) = (110.0, 120.0, 530.0, 356.0);
    let monitor_mask = rect_mask(w, h, 110, 120, 530, 356);
    let monitor_segs = rect_sides(mx0, my0, mx1, my1);
    let monitor_pts = side_points(mx0, my0, mx1, my1);
    assert!(
        quad_from_line_segments(
            &monitor_segs,
            &monitor_pts,
            w,
            h,
            ID1_ASPECT,
            CARD_ASPECT_TOLERANCE,
            None
        )
        .0
        .is_none(),
        "16:9 segment rectangle (aspect err 12.4%) must be rejected at CARD_ASPECT_TOLERANCE"
    );
    assert!(
        rect_candidate_from_mask(&monitor_mask, w, h, ID1_ASPECT, CARD_ASPECT_TOLERANCE).is_none(),
        "16:9 mask rectangle (aspect err 12.4%) must be rejected at CARD_ASPECT_TOLERANCE"
    );
    // The hypothesis is otherwise valid: the loose 0.22 tolerance admits both, which is
    // exactly the regression the tightened constant prevents.
    assert!(
        quad_from_line_segments(&monitor_segs, &monitor_pts, w, h, ID1_ASPECT, 0.22, None)
            .0
            .is_some()
            && rect_candidate_from_mask(&monitor_mask, w, h, ID1_ASPECT, 0.22).is_some(),
        "the monitor rectangle must be a well-formed hypothesis at 0.22 (sanity control)"
    );
    // Control: an ID-1 rectangle (214x135 px, 0.04% aspect error) passes both generators at
    // the production tolerance, so the rejections above are about the aspect, not the input.
    let card_mask = rect_mask(w, h, 213, 170, 427, 305);
    let card_segs = rect_sides(213.0, 170.0, 427.0, 305.0);
    let card_pts = side_points(213.0, 170.0, 427.0, 305.0);
    assert!(
        quad_from_line_segments(
            &card_segs,
            &card_pts,
            w,
            h,
            ID1_ASPECT,
            CARD_ASPECT_TOLERANCE,
            None
        )
        .0
        .is_some(),
        "ID-1 segment rectangle must pass at CARD_ASPECT_TOLERANCE"
    );
    assert!(
        rect_candidate_from_mask(&card_mask, w, h, ID1_ASPECT, CARD_ASPECT_TOLERANCE).is_some(),
        "ID-1 mask rectangle must pass at CARD_ASPECT_TOLERANCE"
    );
}

#[test]
fn card_detector_survives_illumination_gradient_where_global_threshold_fails() {
    let w = 240usize;
    let h = 180usize;
    let px_per_mm = 1.0_f64;
    // White card on a mid-gray desk under a 20:1 window-light falloff left to right.
    // The card's dark end is dimmer than the brightly lit background, so the global
    // p20/p80 split merges card and background on the bright side (touching the border)
    // and truncates the card on the dark side.
    let luma = render_card_scene(
        w,
        h,
        0.0,
        [120.0, 90.0],
        px_per_mm,
        0.7,
        0.9,
        |u, _| 0.05 + 0.95 * u,
        None,
    );
    let aspect = ID1_WIDTH_MM / ID1_HEIGHT_MM;
    for bright in [true, false] {
        assert!(
            rect_candidate_from_mask(&legacy_global_mask(&luma, bright), w, h, aspect, 0.22)
                .is_none(),
            "legacy global threshold (bright={bright}) must fail on the gradient scene"
        );
    }
    let det = detect_payment_card_in_image(&luma, w, h, false, CardRegion::Russia)
        .expect("detect card under a 20:1 illumination gradient");
    let true_m_per_px = 1e-3 / px_per_mm;
    let rel_err = (det.meters_per_pixel - true_m_per_px).abs() / true_m_per_px;
    assert!(
        rel_err < 0.05,
        "gradient-scene card scale {:.6} vs true {:.6} (err {:.2}%)",
        det.meters_per_pixel,
        true_m_per_px,
        rel_err * 100.0
    );
}

#[test]
fn card_detector_separates_low_contrast_edges_under_a_light_gradient() {
    let w = 240usize;
    let h = 180usize;
    // 3.5% reflectance contrast (card 0.495 vs desk 0.46) under a 4:1 falloff.
    let luma = render_card_scene(
        w,
        h,
        0.0,
        [120.0, 90.0],
        1.0,
        0.46,
        0.495,
        |u, _| 0.2 + 0.8 * u,
        None,
    );
    let aspect = ID1_WIDTH_MM / ID1_HEIGHT_MM;
    assert!(
        rect_candidate_from_mask(&legacy_global_mask(&luma, true), w, h, aspect, 0.22).is_none(),
        "legacy global threshold must fail on the low-contrast gradient scene"
    );
    let det = detect_payment_card_in_image(&luma, w, h, false, CardRegion::Russia)
        .expect("detect a 3.5%-contrast card under a 4:1 gradient");
    let rel_err = (det.meters_per_pixel - 1e-3).abs() / 1e-3;
    assert!(
        rel_err < 0.06,
        "low-contrast card scale {:.6} vs true 0.001 (err {:.2}%)",
        det.meters_per_pixel,
        rel_err * 100.0
    );
}

#[test]
fn card_detector_recovers_a_partially_occluded_card() {
    let w = 240usize;
    let h = 180usize;
    // A 12 px background-coloured bar crosses the card off-centre, splitting the bright
    // region into 17 px and 57 px halves. Their aspects (0.31 and 1.06, either axis
    // orientation) are both outside the 22% gate around ID-1's 1.586.
    let luma = render_card_scene(
        w,
        h,
        0.0,
        [120.0, 90.0],
        1.0,
        0.08,
        0.85,
        |_, _| 1.0,
        Some(([100.0, 20.0], [100.0, 160.0], 6.0)),
    );
    let aspect = ID1_WIDTH_MM / ID1_HEIGHT_MM;
    assert!(
        rect_candidate_from_mask(&legacy_global_mask(&luma, true), w, h, aspect, 0.22).is_none(),
        "legacy global threshold must fail on the occluded card"
    );
    let det = detect_payment_card_in_image(&luma, w, h, false, CardRegion::Russia)
        .expect("detect a partially occluded card from its intact sides");
    let rel_err = (det.meters_per_pixel - 1e-3).abs() / 1e-3;
    assert!(
        rel_err < 0.05,
        "occluded-card scale {:.6} vs true 0.001 (err {:.2}%)",
        det.meters_per_pixel,
        rel_err * 100.0
    );
}

/// Radial coefficient of variation of a mesh about its own vertex centroid: a
/// frame-independent sphericity measure (zero for a perfect sphere).
fn mesh_radial_cv(mesh: &crate::bem::TriangleMesh) -> f64 {
    if mesh.vertices.is_empty() {
        return f64::INFINITY;
    }
    let n = mesh.vertices.len() as f64;
    let mut c = [0.0_f64; 3];
    for v in &mesh.vertices {
        c[0] += v[0];
        c[1] += v[1];
        c[2] += v[2];
    }
    c = [c[0] / n, c[1] / n, c[2] / n];
    let radii: Vec<f64> = mesh
        .vertices
        .iter()
        .map(|v| ((v[0] - c[0]).powi(2) + (v[1] - c[1]).powi(2) + (v[2] - c[2]).powi(2)).sqrt())
        .collect();
    let mean = radii.iter().sum::<f64>() / n;
    let var = radii.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / n;
    var.sqrt() / mean.max(1e-12)
}

/// Translation-invariant sphere-fit residual: RMS of `|v - c| - R` over the mesh vertices,
/// with `(c, R)` from a Kasa algebraic least-squares fit, normalised by `R`.
fn mesh_sphere_fit(mesh: &crate::bem::TriangleMesh) -> (f64, f64) {
    // Kasa algebraic sphere fit: minimise sum (|v-c|^2 - r^2)^2, which is linear in
    // (cx, cy, cz, k) with k = r^2 - |c|^2. Returns (RMS(|v-c| - r)/r, r).
    let n = mesh.vertices.len();
    if n < 8 {
        return (f64::INFINITY, 0.0);
    }
    let mut ata = [[0.0_f64; 4]; 4];
    let mut atb = [0.0_f64; 4];
    for v in &mesh.vertices {
        let row = [2.0 * v[0], 2.0 * v[1], 2.0 * v[2], 1.0];
        let b = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        for i in 0..4 {
            for j in 0..4 {
                ata[i][j] += row[i] * row[j];
            }
            atb[i] += row[i] * b;
        }
    }
    // Gaussian elimination with partial pivoting.
    for col in 0..4 {
        let mut piv = col;
        for r in (col + 1)..4 {
            if ata[r][col].abs() > ata[piv][col].abs() {
                piv = r;
            }
        }
        if ata[piv][col].abs() < 1e-18 {
            return (f64::INFINITY, 0.0);
        }
        ata.swap(col, piv);
        atb.swap(col, piv);
        for r in 0..4 {
            if r == col {
                continue;
            }
            let f = ata[r][col] / ata[col][col];
            for k in col..4 {
                ata[r][k] -= f * ata[col][k];
            }
            atb[r] -= f * atb[col];
        }
    }
    let c = [atb[0] / ata[0][0], atb[1] / ata[1][1], atb[2] / ata[2][2]];
    let k = atb[3] / ata[3][3];
    let r2 = k + c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
    if !(r2.is_finite() && r2 > 0.0) {
        return (f64::INFINITY, 0.0);
    }
    let r = r2.sqrt();
    let mut ss = 0.0;
    for v in &mesh.vertices {
        let d = ((v[0] - c[0]).powi(2) + (v[1] - c[1]).powi(2) + (v[2] - c[2]).powi(2)).sqrt();
        ss += (d - r).powi(2);
    }
    ((ss / n as f64).sqrt() / r, r)
}

/// Surfel scene of a 30 mm square plate (solid below, normals +z) with a cylindrical
/// pit of radius 1.5 mm and depth 0.7 mm at its centre — the scale of a pinna cavity.
fn pit_plate_surfels(spacing_m: f64) -> Vec<PlanarSurfel2D> {
    let half = 0.030_f64; // 60 mm plate: pinna-sized, padded to a 75 mm lattice span
    let pit_r = 0.0015_f64;
    let pit_depth = 0.0012_f64;
    let steps = (half / spacing_m).round() as isize;
    let mut out = Vec::new();
    for iy in -steps..=steps {
        for ix in -steps..=steps {
            let x = ix as f64 * spacing_m;
            let y = iy as f64 * spacing_m;
            let z = if (x * x + y * y).sqrt() <= pit_r {
                -pit_depth
            } else {
                0.0
            };
            out.push(PlanarSurfel2D::from_normal(
                [x, y, z],
                [0.0, 0.0, 1.0],
                spacing_m,
                spacing_m,
                1.0,
                [0.7, 0.55, 0.45],
            ));
        }
    }
    // Pit wall: the solid lies outside r = pit_r, so the wall's outward normal points
    // toward the axis.
    let nz = (pit_depth / spacing_m).ceil().max(1.0) as isize;
    let ntheta = (2.0 * std::f64::consts::PI * pit_r / spacing_m)
        .ceil()
        .max(8.0) as isize;
    for iz in 0..=nz {
        let z = -pit_depth * (iz as f64 / nz as f64);
        for it in 0..ntheta {
            let th = 2.0 * std::f64::consts::PI * (it as f64) / (ntheta as f64);
            out.push(PlanarSurfel2D::from_normal(
                [pit_r * th.cos(), pit_r * th.sin(), z],
                [-th.cos(), -th.sin(), 0.0],
                spacing_m,
                spacing_m,
                1.0,
                [0.7, 0.55, 0.45],
            ));
        }
    }
    out
}

/// Depth of the reconstructed pit below the surrounding plate, metres. The pit floor is
/// a least-squares plane through the vertices near the axis (so the estimate is not the
/// single deepest marching-tetrahedra vertex, which carries half a voxel of sampling
/// error) and the plate level is the median of vertices well outside the pit.
fn pit_depth_m(mesh: &crate::bem::TriangleMesh, pit_radius: f64) -> f64 {
    let mut plate: Vec<f64> = Vec::new();
    let mut pts: Vec<[f64; 3]> = Vec::new();
    for v in &mesh.vertices {
        let r = (v[0] * v[0] + v[1] * v[1]).sqrt();
        if r < pit_radius * 0.7 {
            pts.push(*v);
        } else if r > 3.0 * pit_radius {
            plate.push(v[2]);
        }
    }
    if pts.len() < 8 || plate.len() < 8 {
        return 0.0; // cavity not represented on this lattice
    }
    // Plane z = a*x + b*y + c through the pit vertices (normal equations).
    let mut ata = [[0.0_f64; 3]; 3];
    let mut atb = [0.0_f64; 3];
    for p in &pts {
        let row = [p[0], p[1], 1.0];
        for i in 0..3 {
            for j in 0..3 {
                ata[i][j] += row[i] * row[j];
            }
            atb[i] += row[i] * p[2];
        }
    }
    let det = ata[0][0] * (ata[1][1] * ata[2][2] - ata[1][2] * ata[2][1])
        - ata[0][1] * (ata[1][0] * ata[2][2] - ata[1][2] * ata[2][0])
        + ata[0][2] * (ata[1][0] * ata[2][1] - ata[1][1] * ata[2][0]);
    if det.abs() < 1e-18 {
        return 0.0;
    }
    let dx = atb[0] * (ata[1][1] * ata[2][2] - ata[1][2] * ata[2][1])
        - ata[0][1] * (atb[1] * ata[2][2] - ata[1][2] * atb[2])
        + ata[0][2] * (atb[1] * ata[2][1] - ata[1][1] * atb[2]);
    let dy = ata[0][0] * (atb[1] * ata[2][2] - ata[1][2] * atb[2])
        - atb[0] * (ata[1][0] * ata[2][2] - ata[1][2] * ata[2][0])
        + ata[0][2] * (ata[1][0] * atb[2] - atb[1] * ata[2][0]);
    let dc = ata[0][0] * (ata[1][1] * atb[2] - atb[1] * ata[2][1])
        - ata[0][1] * (ata[1][0] * atb[2] - atb[1] * ata[2][0])
        + atb[0] * (ata[1][0] * ata[2][1] - ata[1][1] * ata[2][0]);
    let floor_z = dc / det;
    let _ = (dx, dy);
    plate.sort_by(|a, b| a.total_cmp(b));
    (plate[plate.len() / 2] - floor_z).max(0.0)
}

#[test]
fn high_resolution_tsdf_preserves_a_pinna_scale_cavity() {
    let surfels = pit_plate_surfels(0.00025);
    println!("pit scene: {} surfels", surfels.len());
    let low = fuse_surfels_tsdf_to_mesh(&surfels, 48, 0.0005).expect("48^3 fusion");
    let high = fuse_surfels_tsdf_to_mesh(&surfels, 192, 0.0005).expect("192^3 fusion");
    let low_depth = pit_depth_m(&low, 0.0015);
    let high_depth = pit_depth_m(&high, 0.0015);
    println!(
        "pit depth: 48^3={:.4} mm ({} v) 192^3={:.4} mm ({} v), analytic 1.200 mm",
        low_depth * 1e3,
        low.vertices.len(),
        high_depth * 1e3,
        high.vertices.len()
    );
    // On 48^3 over the 75 mm span the voxels are 1.6 mm and the fusion band (two
    // voxels = 3.2 mm) reaches across the 3 mm pit, so the walls dominate the whole
    // cavity and the floor never surfaces. On 192^3 (0.39 mm voxels, in the acoustic
    // 0.3-0.4 mm ear-region target) the floor and walls are resolved.
    assert!(
        low_depth < 0.75e-3,
        "48^3 must not resolve the pinna-scale pit, got {:.4} mm",
        low_depth * 1e3
    );
    assert!(
        high_depth > 1.0e-3,
        "192^3 must resolve the pinna-scale pit, got {:.4} mm",
        high_depth * 1e3
    );
}

#[test]
fn tsdf_refuses_a_lattice_beyond_the_voxel_budget() {
    let surfels = pit_plate_surfels(0.001);
    assert!(
        fuse_surfels_tsdf_to_mesh(&surfels, 256, 0.002).is_err(),
        "256^3 exceeds MAX_TSDF_VOXELS and must error, not silently clamp"
    );
    let err = fuse_surfels_tsdf_to_mesh_with_budget(&surfels, 64, 0.002, 64 * 64 * 64 - 1)
        .expect_err("one voxel under the budget must fail");
    let msg = format!("{err}");
    assert!(
        msg.contains("budget"),
        "budget error must say so, got: {msg}"
    );
    assert!(
        fuse_surfels_tsdf_to_mesh_with_budget(&surfels, 64, 0.002, 64 * 64 * 64).is_ok(),
        "an exact-fit lattice must fuse"
    );
}

/// Smooth value noise in `[0, 1]`, correlation length ~one lattice cell. A
/// bilinearly-rendered noise field gives the plane sweep genuine sub-pixel structure:
/// a per-pixel random field would not survive bilinear resampling consistently.
fn value_noise(x: f64, y: f64) -> f64 {
    fn lattice(ix: i64, iy: i64) -> f64 {
        let mut v = (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (iy as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
        v ^= v >> 33;
        v = v.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        v ^= v >> 33;
        (v >> 11) as f64 / ((1_u64 << 53) as f64)
    }
    let (xi, yi) = (x.floor(), y.floor());
    let (tx, ty) = (x - xi, y - yi);
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);
    let (ix, iy) = (xi as i64, yi as i64);
    let a = lattice(ix, iy);
    let b = lattice(ix + 1, iy);
    let c = lattice(ix, iy + 1);
    let d = lattice(ix + 1, iy + 1);
    let top = a + (b - a) * sx;
    let bot = c + (d - c) * sx;
    top + (bot - top) * sy
}

/// Synthesize a handheld CFA burst of a fronto-parallel textured plane at `plane_z`,
/// with a zero-mean sinusoidal `accel_x` profile (so the Forster preintegration yields
/// cumulative micro-baselines without a gravity bias) and OIS held still. Returns the
/// frames, the IMU streams and the per-frame baselines the physics implies.
///
/// The plane carries bounded-frequency pinna-like shading rather than per-pixel value
/// noise. Value noise aliases under the Bayer mosaic and leaves the plane-sweep cost
/// non-convex, so its sub-plane refinement recovers a noisy depth even where the median
/// is correct: on the reconstruct fixture at the same 20 m/s^2 profile the hint cloud's
/// world-frame RMS is 9.1 mm under value noise and 4.7 mm under these sinusoids. The
/// shading frequencies (0.23-0.55 rad/px) stay below the mosaic Nyquist limit.
type SyntheticBurst = (
    Vec<Vec<f64>>,
    Vec<ImuGyroSample>,
    Vec<ImuAccelSample>,
    Vec<i64>,
    Vec<f64>,
);

/// Analytic displacement for the zero-mean sinusoidal hand-acceleration profile
/// `a(t) = A * sin(2*pi*t/T)` starting from rest: `p(t) = A/omega^2 * (1 - cos(omega t))`
/// with `omega = 2*pi/T`. The profile has zero mean acceleration over one full period and
/// zero net velocity at `t = T`, so gravity estimation is unbiased while a genuine
/// translation still accumulates (a constant-acceleration profile is indistinguishable
/// from gravity over the burst and is therefore not a valid synthetic test any more).
fn burst_displacement(t: f64, accel_peak: f64, t_end: f64) -> f64 {
    let omega = std::f64::consts::TAU / t_end;
    accel_peak * t / omega - accel_peak / (omega * omega) * (omega * t).sin()
}

fn synthetic_plane_burst(
    w: usize,
    h: usize,
    n_frames: usize,
    accel_peak: f64,
    plane_z: f64,
) -> SyntheticBurst {
    let dt_ns = 10_000_000_i64; // 10 ms between frames
    let t_end_s = (n_frames as f64 - 1.0) * 1e-2;
    let mut gyro = Vec::new();
    let mut accel = Vec::new();
    let t_end = (n_frames as i64 - 1) * dt_ns;
    // Gyro at even milliseconds; accelerometer at the odd-millisecond interval
    // midpoints. Each preintegration interval then samples the exact midpoint value, so
    // the double integral is second-order accurate and the sampled sine has an exactly
    // zero time-weighted mean (no gravity-estimate bias).
    let mut t = 0_i64;
    while t <= t_end {
        gyro.push(ImuGyroSample {
            t_ns: t,
            wx: 0.0,
            wy: 0.0,
            wz: 0.0,
            bx: 0.0,
            by: 0.0,
            bz: 0.0,
        });
        t += 2_000_000;
    }
    let mut ta = 1_000_000_i64;
    while ta < t_end + 2_000_000 {
        let ts = ta as f64 * 1e-9;
        accel.push(ImuAccelSample {
            t_ns: ta,
            ax: accel_peak * (std::f64::consts::TAU * ts / t_end_s).sin(),
            ay: 0.0,
            az: 9.81,
            bx: 0.0,
            by: 0.0,
            bz: 0.0,
        });
        ta += 2_000_000;
    }
    let mut frames = Vec::with_capacity(n_frames);
    let mut stamps = Vec::with_capacity(n_frames);
    let mut baselines = Vec::with_capacity(n_frames);
    for k in 0..n_frames {
        let tk = k as f64 * 1e-2;
        let b = burst_displacement(tk, accel_peak, t_end_s);
        baselines.push(b);
        stamps.push(k as i64 * dt_ns);
        let shift = b / plane_z; // image displacement = f * b / z, in pixels here (f below)
        let mut cfa = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let u = x as f64 + 120.0 * shift;
                let v = y as f64;
                // Smooth pinna-like shading: bounded-frequency sinusoids that the
                // plane sweep can interpolate between depth planes. Per-pixel value
                // noise aliases under the Bayer mosaic and leaves the sweep cost
                // non-convex, so its sub-plane refinement recovers a noisy depth even
                // where the median is correct.
                let tex = 0.45
                    + 0.20 * (0.55 * u).sin() * (0.48 * v).cos()
                    + 0.12 * (0.31 * (u + v)).sin()
                    + 0.08 * (0.23 * (u - 2.0 * v)).cos();
                cfa[y * w + x] = tex.clamp(0.0, 1.0);
            }
        }
        frames.push(cfa);
    }
    (frames, gyro, accel, stamps, baselines)
}

#[test]
fn burst_front_end_recovers_a_known_plane_depth() {
    let (w, h) = (96usize, 64usize);
    let plane_z = 0.35_f64;
    let (cfa_frames, gyro, accel, stamps, expected_b) =
        synthetic_plane_burst(w, h, 6, 20.0, plane_z);
    let ois = [OisSample {
        t_ns: 0,
        dx_px: 0.0,
        dy_px: 0.0,
    }];
    let burst_frames: Vec<BurstFrame<'_>> = cfa_frames
        .iter()
        .zip(&stamps)
        .map(|(cfa, &ts)| BurstFrame {
            cfa,
            timestamp_ns: ts,
            rolling_shutter_skew_ns: 0,
            ois_samples: &ois,
        })
        .collect();
    let inputs = BurstDepthInputs {
        frames: &burst_frames,
        cfa_pattern: CfaPattern::Rggb,
        gyro: &gyro,
        accel: &accel,
        focal_px: 120.0,
        cx_px: w as f64 * 0.5,
        cy_px: h as f64 * 0.5,
        z_min_m: 0.25,
        z_max_m: 0.5,
        n_depth_planes: 20,
        oissr_kernel_sigma: 0.65,
        min_baseline_m: 2e-4,
        max_pixels: 262_144,
    };
    let est = estimate_burst_dense_depth(w, h, &inputs).expect("burst front end");
    // The gravity-compensated preintegrated baselines must match the analytic
    // zero-mean-acceleration displacement used to render the frames.
    // 60 um tolerance: the midpoint-sampled sine double integral is within 21 um of the
    // continuous analytic displacement at the 8 mm baseline scale; gravity leakage
    // would instead be ~0.5*9.81*T^2 = 440 mm.
    for (k, (&(bx, _), &expect)) in est.baselines_m.iter().zip(&expected_b).enumerate() {
        assert!(
            (bx - expect).abs() < 6e-5,
            "frame {k} baseline {bx:.6} m != analytic {expect:.6} m"
        );
    }
    let depth = est.depth_m.as_ref().expect("burst has enough baseline");
    let mut centre: Vec<f64> = Vec::new();
    for y in (h / 4)..(3 * h / 4) {
        for x in (w / 4)..(3 * w / 4) {
            centre.push(depth[y * w + x]);
        }
    }
    centre.sort_by(|a, b| a.total_cmp(b));
    let med = centre[centre.len() / 2];
    println!(
        "burst plane depth: median={med:.4} m, analytic={plane_z:.4} m, max base={:.3} mm, skip={:?}",
        est.baselines_m
            .iter()
            .map(|&(bx, by)| bx.hypot(by))
            .fold(0.0_f64, f64::max)
            * 1e3,
        est.skip_reason
    );
    assert!(
        est.skip_reason.is_none(),
        "burst must not be skipped: {:?}",
        est.skip_reason
    );
    // Inverse-depth plan spacing over 0.25..0.5 m with 20 planes is 13 mm at 0.35 m.
    assert!(
        (med - plane_z).abs() < 0.05,
        "plane sweep depth {med:.4} m too far from analytic {plane_z:.4} m"
    );

    // Sabotage-adjacent negative path: a still burst has no micro-baseline and must be
    // refused with a reason rather than returning a fabricated depth map.
    let (still_frames, still_gyro, still_accel, still_stamps, _) =
        synthetic_plane_burst(w, h, 6, 0.0, plane_z);
    let still_burst: Vec<BurstFrame<'_>> = still_frames
        .iter()
        .zip(&still_stamps)
        .map(|(cfa, &ts)| BurstFrame {
            cfa,
            timestamp_ns: ts,
            rolling_shutter_skew_ns: 0,
            ois_samples: &ois,
        })
        .collect();
    let still = estimate_burst_dense_depth(
        w,
        h,
        &BurstDepthInputs {
            frames: &still_burst,
            gyro: &still_gyro,
            accel: &still_accel,
            ..inputs
        },
    )
    .expect("still burst still runs");
    assert!(still.depth_m.is_none());
    assert!(
        still
            .skip_reason
            .as_deref()
            .unwrap_or_default()
            .contains("micro-baseline"),
        "still burst must be refused for its baseline, got {:?}",
        still.skip_reason
    );
}

/// The inverse-depth plane sweep ends in `f64::clamp(z_min_m, z_max_m)`, which panics on
/// an inverted window or a NaN bound, and `BurstDepthInputs` is a public struct the caller
/// fills. The front end must reject such a window with an explicit error — never a panic —
/// and still accept a valid one.
///
/// Sabotage: `ABRAS_SABOTAGE_SCAN_BURST_WINDOW=1|true` skips the guard; the invalid
/// window then reaches the baseline refusal instead of the window error, and this test
/// goes red when the first invalid window is accepted.
#[test]
fn burst_depth_rejects_an_inverted_or_nan_sweep_window() {
    let (w, h) = (32usize, 24usize);
    let cfa = vec![0.5_f64; w * h];
    let ois = [OisSample {
        t_ns: 0,
        dx_px: 0.0,
        dy_px: 0.0,
    }];
    let frames = [
        BurstFrame {
            cfa: &cfa,
            timestamp_ns: 0,
            rolling_shutter_skew_ns: 0,
            ois_samples: &ois,
        },
        BurstFrame {
            cfa: &cfa,
            timestamp_ns: 10_000_000,
            rolling_shutter_skew_ns: 0,
            ois_samples: &ois,
        },
    ];
    let inputs_with = |z_min_m: f64, z_max_m: f64| BurstDepthInputs {
        frames: &frames,
        cfa_pattern: CfaPattern::Rggb,
        gyro: &[],
        accel: &[],
        focal_px: 120.0,
        cx_px: w as f64 * 0.5,
        cy_px: h as f64 * 0.5,
        z_min_m,
        z_max_m,
        n_depth_planes: 20,
        oissr_kernel_sigma: 0.65,
        min_baseline_m: 2e-4,
        max_pixels: 262_144,
    };
    for (z_min_m, z_max_m) in [
        (0.5, 0.3),           // inverted window
        (f64::NAN, 0.5),      // NaN near bound
        (0.3, f64::NAN),      // NaN far bound
        (0.0, 0.5),           // non-positive near bound
        (f64::INFINITY, 2.0), // non-finite near bound
        (0.3, f64::INFINITY), // non-finite far bound
    ] {
        let err = match estimate_burst_dense_depth(w, h, &inputs_with(z_min_m, z_max_m)) {
            Ok(est) => panic!(
                "window [{z_min_m}, {z_max_m}] was accepted (skip {:?}) instead of rejected",
                est.skip_reason
            ),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("sweep window"),
            "window [{z_min_m}, {z_max_m}] produced an unexpected error: {err}"
        );
    }
    // A valid window still runs: no IMU in this fixture, so the burst is refused for its
    // zero micro-baseline rather than for the window.
    let still =
        estimate_burst_dense_depth(w, h, &inputs_with(0.25, 0.5)).expect("valid window runs");
    assert!(still.depth_m.is_none());
    assert!(
        still
            .skip_reason
            .as_deref()
            .unwrap_or_default()
            .contains("micro-baseline"),
        "valid window must reach the baseline refusal, got {:?}",
        still.skip_reason
    );
}

#[test]
fn burst_front_end_tiles_above_the_262144_pixel_guard() {
    // 513x512 = 262,656 pixels: just over the historical single-pass guard. The
    // front end must tile (512-px tiles -> 2 tiles) instead of refusing, and the
    // recovered plane must match the single-pass physics.
    let (w, h) = (513usize, 512usize);
    let plane_z = 0.35_f64;
    assert!(w * h > 262_144);
    // A = 125 m/s^2 over the 20 ms burst yields the same 8 mm terminal displacement the
    // former constant-acceleration generator produced (the zero-mean sine divides the
    // displacement by 2*pi at t = T).
    let (cfa_frames, gyro, accel, stamps, _) = synthetic_plane_burst(w, h, 3, 125.0, plane_z);
    let ois = [OisSample {
        t_ns: 0,
        dx_px: 0.0,
        dy_px: 0.0,
    }];
    let burst_frames: Vec<BurstFrame<'_>> = cfa_frames
        .iter()
        .zip(&stamps)
        .map(|(cfa, &ts)| BurstFrame {
            cfa,
            timestamp_ns: ts,
            rolling_shutter_skew_ns: 0,
            ois_samples: &ois,
        })
        .collect();
    let inputs = BurstDepthInputs {
        frames: &burst_frames,
        cfa_pattern: CfaPattern::Rggb,
        gyro: &gyro,
        accel: &accel,
        focal_px: 120.0,
        cx_px: w as f64 * 0.5,
        cy_px: h as f64 * 0.5,
        z_min_m: 0.25,
        z_max_m: 0.5,
        n_depth_planes: 8,
        oissr_kernel_sigma: 0.65,
        min_baseline_m: 2e-4,
        max_pixels: 262_144,
    };
    let est = estimate_burst_dense_depth(w, h, &inputs).expect("tiled burst front end");
    println!(
        "tiled burst {}x{}: tiles={} skip={:?}",
        w, h, est.tiles, est.skip_reason
    );
    assert!(
        est.skip_reason.is_none(),
        "tiled burst must not be skipped: {:?}",
        est.skip_reason
    );
    assert!(
        est.tiles >= 2,
        "513x512 exceeds 262,144 px but swept {} tile(s)",
        est.tiles
    );
    let depth = est.depth_m.as_ref().expect("tiled burst has depth");
    let mut centre: Vec<f64> = Vec::new();
    for y in (h / 4)..(3 * h / 4) {
        for x in (w / 4)..(3 * w / 4) {
            centre.push(depth[y * w + x]);
        }
    }
    centre.sort_by(|a, b| a.total_cmp(b));
    let med = centre[centre.len() / 2];
    println!("tiled burst plane median={med:.4} m, analytic={plane_z:.4} m");
    assert!(
        (med - plane_z).abs() < 0.06,
        "tiled plane sweep depth {med:.4} m too far from analytic {plane_z:.4} m"
    );
}

#[test]
fn rotating_gravity_burst_is_skipped_after_compensation() {
    // Pure yaw about Y at 0.5 rad/s with the camera at rest in translation. The
    // accelerometer reads gravity in body axes, so its X/Z components rotate with the
    // camera; the estimation must undo that rotation and leave a zero baseline. The raw
    // specific-force integral is 0.5*9.81*T^2 = 12.3 mm here (44 cm for a 0.3 s burst),
    // which the front end would otherwise spend as phantom depth.
    let (w, h) = (96usize, 64usize);
    let f = 120.0_f64;
    let cx = 0.5 * (w as f64 - 1.0);
    let cy = 0.5 * (h as f64 - 1.0);
    let n_frames = 6usize;
    let dt_ns = 10_000_000_i64;
    let omega = 0.5_f64;
    let t_end = (n_frames as i64 - 1) * dt_ns;
    let mut gyro = Vec::new();
    let mut accel = Vec::new();
    let mut t = 0_i64;
    while t <= t_end {
        let th = omega * (t as f64 * 1e-9);
        gyro.push(ImuGyroSample {
            t_ns: t,
            wx: 0.0,
            wy: omega,
            wz: 0.0,
            bx: 0.0,
            by: 0.0,
            bz: 0.0,
        });
        // Rest reading in frame-k body axes: R_0k^T * (9.81, 0, 0).
        accel.push(ImuAccelSample {
            t_ns: t,
            ax: 9.81 * th.cos(),
            ay: 0.0,
            az: 9.81 * th.sin(),
            bx: 0.0,
            by: 0.0,
            bz: 0.0,
        });
        t += 2_000_000;
    }
    let ois = [OisSample {
        t_ns: 0,
        dx_px: 0.0,
        dy_px: 0.0,
    }];
    let mut cfa_frames = Vec::new();
    let mut stamps = Vec::new();
    for k in 0..n_frames {
        let tk = k as f64 * 1e-2;
        let r = so3_exp([0.0, omega * tk, 0.0]);
        let mut cfa = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let dk = [(x as f64 - cx) / f, (y as f64 - cy) / f, 1.0];
                let d0 = mat3_vec(&r, dk);
                let u = f * d0[0] / d0[2] + cx;
                let v = f * d0[1] / d0[2] + cy;
                cfa[y * w + x] = 0.10 + 0.80 * value_noise(u * 0.7, v * 0.7);
            }
        }
        cfa_frames.push(cfa);
        stamps.push(k as i64 * dt_ns);
    }
    let burst_frames: Vec<BurstFrame<'_>> = cfa_frames
        .iter()
        .zip(&stamps)
        .map(|(cfa, &ts)| BurstFrame {
            cfa,
            timestamp_ns: ts,
            rolling_shutter_skew_ns: 0,
            ois_samples: &ois,
        })
        .collect();
    let est = estimate_burst_dense_depth(
        w,
        h,
        &BurstDepthInputs {
            frames: &burst_frames,
            cfa_pattern: CfaPattern::Rggb,
            gyro: &gyro,
            accel: &accel,
            focal_px: f,
            cx_px: cx,
            cy_px: cy,
            z_min_m: 0.15,
            z_max_m: 0.35,
            n_depth_planes: 48,
            oissr_kernel_sigma: 0.65,
            min_baseline_m: 2e-4,
            max_pixels: 262_144,
        },
    )
    .expect("rotating burst front end");
    let g = est.gravity_body0_mps2.expect("gravity estimate");
    assert!(
        (g[0] - 9.81).abs() < 1e-6 && g[1].abs() < 1e-9 && g[2].abs() < 1e-6,
        "gravity in frame-0 axes must be (9.81, 0, 0) through the yaw, got {g:?}"
    );
    let max_b = est
        .baselines_m
        .iter()
        .map(|&(bx, by)| bx.hypot(by))
        .fold(0.0_f64, f64::max);
    assert!(
        max_b < 2e-4,
        "compensated rotating burst must have a zero baseline, got {:.6e} m",
        max_b
    );
    assert!(
        est.depth_m.is_none()
            && est
                .skip_reason
                .as_deref()
                .unwrap_or_default()
                .contains("micro-baseline"),
        "rotating burst must be skipped for its baseline, got {:?}",
        est.skip_reason
    );
    let raw = crate::burst3d::preintegrate_imu_manifold(&gyro, &accel, 0, t_end);
    assert!(
        raw.delta_p[0].hypot(raw.delta_p[1]) > 5e-3,
        "raw preintegration must show the phantom 0.5*g*T^2 baseline, got {:.6e} m",
        raw.delta_p[0].hypot(raw.delta_p[1])
    );
}

/// Flatness of a mesh: RMS deviation of vertex z about the median, in metres. The
/// reconstruction frame is object-centred, so this is a true planarity measure.
fn mesh_plane_rms(mesh: &crate::bem::TriangleMesh) -> f64 {
    if mesh.vertices.len() < 8 {
        return f64::INFINITY;
    }
    let mut zs: Vec<f64> = mesh.vertices.iter().map(|v| v[2]).collect();
    zs.sort_by(|a, b| a.total_cmp(b));
    let med = zs[zs.len() / 2];
    (zs.iter().map(|z| (z - med) * (z - med)).sum::<f64>() / zs.len() as f64).sqrt()
}

#[test]
fn reconstruct_with_burst_depth_consumes_the_estimate() {
    let (w, h) = (96usize, 64usize);
    let (fx, fy, cx, cy) = (120.0_f64, 120.0_f64, 48.0_f64, 32.0_f64);
    // 20 m/s^2 is the same zero-mean hand profile the front-end accuracy test uses.
    // The ~2.5 mm terminal micro-baseline makes each per-pixel depth a real
    // measurement (hint world RMS 4.7 mm); at the old 8 m/s^2 the hint's 48 mm RMS
    // dominated the fused mesh and the flatness ratio could not be met under the
    // CLAHE preprocessing without weakening the assertion.
    let (mut cfa_frames, gyro, accel, stamps, _) = synthetic_plane_burst(w, h, 6, 20.0, 0.35);
    // Frame 0 also carries the GOST ID-1 anchor card at 0.5 px/mm, so the pipeline has
    // a metric scale exactly as it would in a real scan of a textured surface.
    let px_per_mm = 0.5_f64;
    let card_w = ID1_WIDTH_MM * px_per_mm;
    let card_h = ID1_HEIGHT_MM * px_per_mm;
    let card_r = ID1_CORNER_RADIUS_MM * px_per_mm;
    let (card_x0, card_y0) = (6.0_f64, 6.0_f64);
    for y in 0..h {
        for x in 0..w {
            let lx = (x as f64) - card_x0;
            let ly = (y as f64) - card_y0;
            if lx >= 0.0 && lx <= card_w && ly >= 0.0 && ly <= card_h {
                let dx = (card_r - lx).max(0.0).max(lx - (card_w - card_r));
                let dy = (card_r - ly).max(0.0).max(ly - (card_h - card_r));
                if dx * dx + dy * dy <= card_r * card_r {
                    cfa_frames[0][y * w + x] = 0.85;
                }
            }
        }
    }
    let mut rgb_frames = Vec::new();
    let mut luma_frames = Vec::new();
    for cfa in &cfa_frames {
        let rgb = demosaic_malvar_he_cutler(cfa, w, h, CfaPattern::Rggb);
        // Luma stays on the demosaiced grey plane (the SfM input). This fixture keeps the
        // RGB neutral: unlike the other fixtures, its de-bayered RGB is also the colour-
        // Sobel card-detector input on frame 0, and tinting it measurably flipped the
        // anchor detection (hinted/sparse 0.019/0.116 m green -> 0.074/0.091 m red). The
        // preprocessing sensitivity that mattered on this fixture was CLAHE on the luma
        // plane, not the mask colour; see the P1-5 wiring report.
        luma_frames.push(
            rgb.iter()
                .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
                .collect::<Vec<f64>>(),
        );
        rgb_frames.push(rgb);
    }
    let ois = [OisSample {
        t_ns: 0,
        dx_px: 0.0,
        dy_px: 0.0,
    }];
    let burst_frames: Vec<BurstFrame<'_>> = cfa_frames
        .iter()
        .zip(&stamps)
        .map(|(cfa, &ts)| BurstFrame {
            cfa,
            timestamp_ns: ts,
            rolling_shutter_skew_ns: 0,
            ois_samples: &ois,
        })
        .collect();
    let inputs = BurstDepthInputs {
        frames: &burst_frames,
        cfa_pattern: CfaPattern::Rggb,
        gyro: &gyro,
        accel: &accel,
        focal_px: fx,
        cx_px: cx,
        cy_px: cy,
        z_min_m: 0.25,
        z_max_m: 0.5,
        n_depth_planes: 20,
        oissr_kernel_sigma: 0.65,
        min_baseline_m: 2e-4,
        max_pixels: 262_144,
    };
    let cfg = MultiViewScanConfig {
        anchor_kind: MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::Russia,
            vertical_layout: false,
        },
        fx,
        fy,
        cx,
        cy,
        tsdf_res: 32,
        winding_res: 12,
        max_edge_m: 0.06,
        max_remesh_faces: DEFAULT_MAX_REMESH_FACES,
        speed_of_sound_m_s: 344.85,
        use_cuda: false,
        cuda_tensor_precision: CudaTensorPrecision::Auto,
        depth_hint_stride: 0,
    };
    let hinted = reconstruct_from_multiview_images_with_burst_depth(
        &rgb_frames,
        &luma_frames,
        w,
        h,
        &cfg,
        None,
        &inputs,
    )
    .expect("burst-driven reconstruction");
    let sparse =
        reconstruct_from_multiview_images(&rgb_frames, &luma_frames, w, h, &cfg, None, None)
            .expect("sparse plane reconstruction");
    let flat_hinted = mesh_plane_rms(&hinted.mesh);
    let flat_sparse = mesh_plane_rms(&sparse.mesh);
    println!(
        "burst composition: hinted flatness RMS={:.5} m ({} v), sparse={:.5} m ({} v)",
        flat_hinted,
        hinted.mesh.vertices.len(),
        flat_sparse,
        sparse.mesh.vertices.len()
    );
    assert!(hinted.mesh_stats.is_watertight);
    assert!(
        hinted.mesh.vertices.len() >= 100,
        "the fused plane must produce a real surface, got {} vertices",
        hinted.mesh.vertices.len()
    );
    // The planar SfM is degenerate (coplanar correspondences leave the essential
    // matrix ambiguous), so the sparse mesh is a 10 cm cloud; the burst depth hint
    // regularises it into a plane.
    assert!(
        flat_hinted < 0.3 * flat_sparse,
        "burst depth must flatten the reconstruction: hinted {flat_hinted:.5} m vs \
             sparse {flat_sparse:.5} m"
    );
}

#[test]
fn harris_budget_scales_with_sensor_resolution() {
    // Small frames keep the historical floor.
    assert_eq!(harris_keypoint_cap(160, 120), 120);
    assert_eq!(harris_keypoint_cap(640, 480), 768); // 307200 / 400
    // A 50 MP frame gets far more candidates than the old fixed 120, but the
    // quadratic matcher budget stops it at 1500.
    assert_eq!(harris_keypoint_cap(8192, 6144), 1500);
    assert!(harris_keypoint_cap(4000, 3000) > 120);
}

/// The local-optimization refit must never win on an in-front fraction alone: a collapsed
/// 8/8 refit would beat a healthy 999/1000 MSAC consensus under a fraction-only predicate
/// (8 * 1000 = 8000 > 999 * 8 = 7992). Adoption is gated on the robust model actually
/// being degenerate (a large behind fraction a correct Essential cannot produce) or on the
/// refit keeping half the consensus, and a refit below a quarter of the consensus is never
/// adopted.
#[test]
fn essential_refit_is_adopted_only_to_repair_a_failed_robust_model() {
    // Healthy robust model: the collapsed refit is ignored even with a better fraction.
    assert!(!adopt_essential_refit(999, 1000, 8, 8));
    // Robust model entirely behind the cameras, but the refit collapsed to 8 survivors.
    assert!(!adopt_essential_refit(0, 1000, 8, 8));
    // The near-planar fixture behind the anchor-clamp relaxation test: the robust models
    // put 42-47% of their consensus behind the cameras (degenerate), and the refit is the
    // only thing that pins the motion down even though it keeps less than half the
    // consensus. Both must adopt, or the scene's far cluster never triangulates.
    assert!(adopt_essential_refit(79, 137, 39, 39));
    assert!(adopt_essential_refit(70, 132, 58, 58));
    // ...but the degenerate branch still refuses a sub-quarter collapse (34/137 < 1/4).
    assert!(!adopt_essential_refit(79, 137, 34, 34));
    // A healthy model at the 90%-front line keeps the half-consensus rule: a 400/1000
    // refit repairs the fraction (0.999 -> 1.0) but keeps less than half and is rejected,
    // while a 600/1000 refit repairs it and keeps half.
    assert!(!adopt_essential_refit(999, 1000, 400, 400));
    assert!(adopt_essential_refit(900, 1000, 600, 600));
    // A genuine repair: majority behind -> majority in front at the same consensus size.
    assert!(adopt_essential_refit(40, 100, 90, 100));
    // A strictly better in-front fraction with at least half the consensus is enough.
    assert!(adopt_essential_refit(40, 100, 45, 80));
    // Equal fractions and worse repairs are not repairs.
    assert!(!adopt_essential_refit(50, 100, 50, 100));
    assert!(!adopt_essential_refit(40, 100, 30, 100));
    // Exactly half the robust consensus is inside the support gate (`>=`): 45/50 repairs
    // the fraction 0.40 -> 0.90, while 20/50 also keeps exactly half but only ties the
    // 0.40 fraction, so it is not a repair.
    assert!(adopt_essential_refit(40, 100, 45, 50));
    assert!(!adopt_essential_refit(40, 100, 20, 50));
    // Zero robust consensus: adopting is only meaningful when the refit actually puts
    // points in front (0/100 -> 0/100 repairs nothing; 0/100 -> 100/100 does), and a
    // refit with no consensus at all is never adopted.
    assert!(!adopt_essential_refit(0, 100, 0, 100));
    assert!(adopt_essential_refit(0, 100, 100, 100));
    assert!(!adopt_essential_refit(40, 100, 0, 0));
    // No consensus on either side: no adoption, and the cross-multiplied predicate needs
    // no zero guard to reach that verdict (every "fraction" here would be 0/0).
    assert!(!adopt_essential_refit(0, 0, 8, 8));
    assert!(!adopt_essential_refit(0, 0, 0, 0));
}

/// `estimate_essential_ransac_and_pose` on a synthetic lateral-baseline pair: the recovered
/// rotation and translation direction must match the planted pose, every accepted inlier
/// must come from the true correspondences, and the injected outliers must be excluded.
#[test]
fn estimate_essential_recovers_a_lateral_baseline_pose_and_excludes_outliers() {
    let (fx, fy, cx, cy) = (800.0_f64, 800.0, 320.0, 240.0);
    let yaw = 4.0_f64.to_radians();
    let r_true: Mat3 = [
        [yaw.cos(), 0.0, yaw.sin()],
        [0.0, 1.0, 0.0],
        [-yaw.sin(), 0.0, yaw.cos()],
    ];
    let t_true = [-0.10_f64, 0.0, 0.0];
    let mut rng = 0x1234_5678_9ABC_DEF0_u64;
    let mut rnd = move || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng >> 33) as f64) / ((1_u64 << 31) as f64)
    };
    let mut pts_a = Vec::new();
    let mut pts_b = Vec::new();
    // 60 correspondences on a 0.4-1.2 m deep slab, +/-0.3 px of independent pixel noise.
    for _ in 0..60 {
        let x = (rnd() - 0.5) * 0.30;
        let y = (rnd() - 0.5) * 0.24;
        let z = 0.4 + rnd() * 0.8;
        let pc = [x, y, z];
        let pb = v3_add(mat3_vec(&r_true, pc), t_true);
        pts_a.push([
            fx * x / z + cx + (rnd() - 0.5) * 0.6,
            fy * y / z + cy + (rnd() - 0.5) * 0.6,
        ]);
        pts_b.push([
            fx * pb[0] / pb[2] + cx + (rnd() - 0.5) * 0.6,
            fy * pb[1] / pb[2] + cy + (rnd() - 0.5) * 0.6,
        ]);
    }
    // 10 gross outliers at unrelated pixels.
    for _ in 0..10 {
        pts_a.push([rnd() * 640.0, rnd() * 480.0]);
        pts_b.push([rnd() * 640.0, rnd() * 480.0]);
    }

    let (r, t, inliers) =
        estimate_essential_ransac_and_pose(&pts_a, &pts_b, fx, fy, cx, cy).expect("essential pose");
    let mut rot_err = 0.0;
    for (row, truth_row) in r.iter().zip(r_true.iter()) {
        for (value, truth) in row.iter().zip(truth_row.iter()) {
            rot_err += (*value - *truth).powi(2);
        }
    }
    assert!(
        rot_err.sqrt() < 0.05,
        "recovered rotation differs from the planted rotation by {:.4} (Frobenius)",
        rot_err.sqrt()
    );
    let t_dir = v3_scale(t_true, 1.0 / v3_norm(t_true));
    assert!(
        v3_dot(t, t_dir) > 0.99,
        "recovered translation direction {t:?} does not match {t_dir:?}"
    );
    println!(
        "essential fixture: {}/60 true inliers accepted, rotation err {:.4} (Frobenius), \
             translation dot {:.5}",
        inliers.len(),
        rot_err.sqrt(),
        v3_dot(t, t_dir)
    );
    assert!(inliers.len() >= 55, "only {} inliers of 60", inliers.len());
    assert!(
        inliers.iter().all(|&i| i < 60),
        "an injected outlier was accepted as an inlier: {inliers:?}"
    );
    assert!(
        estimate_essential_ransac_and_pose(&pts_a[..7], &pts_b[..7], fx, fy, cx, cy).is_err(),
        "fewer than 8 correspondences must be refused"
    );
}

/// Unique 9x9 binary patch per landmark. A shared checkerboard is invisible to ZNCC,
/// which is contrast-invariant: every landmark then matches every other one equally
/// well, and the SfM stage is fed aliased correspondences. Unique patches make each
/// landmark identifiable so the fixture exercises the reconstruction, not the matcher.
fn landmark_patch(seed: usize) -> [[f64; 9]; 9] {
    let mut bits = 0x9E37_79B9_7F4A_7C15_u64 ^ (seed as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    let mut patch = [[0.12_f64; 9]; 9];
    for row in patch.iter_mut() {
        for v in row.iter_mut() {
            bits ^= bits << 13;
            bits ^= bits >> 7;
            bits ^= bits << 17;
            *v = if (bits >> 40) & 1 == 1 { 0.90 } else { 0.12 };
        }
    }
    patch
}

/// P1-4: epipolar ZNCC landmark triangulation. Three synthetic views of one textured plane;
/// the estimator must recover the landmark's depth along camera 0's ray from photometric
/// consistency alone (no depth prior beyond the sweep range).
#[test]
fn epipolar_zncc_recovers_the_landmark_depth_from_multi_view_consistency() {
    let (w, h) = (200usize, 160usize);
    let cam_at = |rot: Mat3, trans: [f64; 3]| -> RollingShutterCamera {
        RollingShutterCamera {
            rot,
            trans,
            omega_rad_s: [0.0; 3],
            vel_m_s: [0.0; 3],
            fx: 200.0,
            fy: 200.0,
            cx: 100.0,
            cy: 80.0,
            width: w as f64,
            height: h as f64,
            vcm_focal_scale: 1.0,
            rolling_shutter_skew_s: 0.0,
            ois_shift_px: [0.0; 2],
        }
    };
    let reference = cam_at(MAT3_ID, [0.0; 3]);
    let trans = [[-0.02, 0.001, 0.002], [0.018, -0.002, 0.001]];
    let flat = [cam_at(MAT3_ID, trans[0]), cam_at(MAT3_ID, trans[1])];
    let rotated = [
        cam_at(so3_exp([0.0, 0.06, 0.0]), trans[0]),
        cam_at(so3_exp([0.01, -0.05, 0.004]), trans[1]),
    ];
    // Smooth texture on the plane z = 0.40 m (camera-0 frame): periods of roughly 2-5 cm,
    // so each 35x35 patch holds several distinct cycles.
    let texture = |p: [f64; 3]| -> f64 {
        (0.55
            + 0.22 * (310.0 * p[0] + 140.0 * p[1] + 0.4).sin()
            + 0.18 * (120.0 * p[0] - 260.0 * p[1] + 1.9).cos())
        .clamp(0.05, 0.95)
    };
    let plane_z = 0.40_f64;
    let render = |cam: &RollingShutterCamera| -> Vec<f64> {
        let r_t = mat3_transpose(&cam.rot);
        let origin = mat3_vec(&r_t, [-cam.trans[0], -cam.trans[1], -cam.trans[2]]);
        let mut luma = vec![0.05_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let d = [
                    (x as f64 - cam.cx) / cam.fx,
                    (y as f64 - cam.cy) / cam.fy,
                    1.0,
                ];
                let dw = mat3_vec(&r_t, d);
                if dw[2].abs() < 1e-6 {
                    continue;
                }
                let s = (plane_z - origin[2]) / dw[2];
                if s <= 0.0 {
                    continue;
                }
                luma[y * w + x] = texture(v3_add(origin, [s * dw[0], s * dw[1], s * dw[2]]));
            }
        }
        luma
    };
    let reference_luma = render(&reference);
    let flat_luma = [render(&flat[0]), render(&flat[1])];
    let rotated_luma = [render(&rotated[0]), render(&rotated[1])];
    let landmark = [0.012_f64, -0.006, plane_z];
    let uv0 = [
        reference.fx * landmark[0] / landmark[2] + reference.cx,
        reference.fy * landmark[1] / landmark[2] + reference.cy,
    ];
    // The sweep is deliberately offset from the true depth so no grid point lands on it:
    // 0.3025 + k * 1 mm brackets 0.400 at +-0.5 mm, which makes the parabolic refinement
    // the difference between a green and a red depth assertion.
    let estimate = |neighbours: &[(&[f64], &RollingShutterCamera)]| {
        epipolar_zncc_triangulate_landmark(
            (&reference_luma, &reference),
            neighbours,
            w,
            h,
            uv0,
            [0.3025, 0.5025],
            200,
            17,
            0.55,
        )
    };
    let flat_est = estimate(&[(&flat_luma[0], &flat[0]), (&flat_luma[1], &flat[1])])
        .expect("translation-only baselines must triangulate");
    let rot_est = estimate(&[
        (&rotated_luma[0], &rotated[0]),
        (&rotated_luma[1], &rotated[1]),
    ])
    .expect("rotated baselines must triangulate");
    let weight_sum: f64 = flat_est.view_zncc.iter().map(|r| r * r).sum();
    let weighted: f64 = flat_est.view_zncc.iter().map(|r| r * r * r).sum::<f64>() / weight_sum;
    println!(
        "epipolar landmark: flat depth {:.6} m (err {:.4} mm, zncc {:?}) | rotated depth \
             {:.6} m (err {:.4} mm, zncc {:?}) | true {plane_z}",
        flat_est.depth,
        (flat_est.depth - plane_z).abs() * 1000.0,
        flat_est.view_zncc,
        rot_est.depth,
        (rot_est.depth - plane_z).abs() * 1000.0,
        rot_est.view_zncc
    );
    assert_eq!(
        flat_est.view_zncc.len(),
        2,
        "both neighbours must contribute"
    );
    assert!(
        flat_est.view_zncc.iter().all(|&r| r >= 0.99),
        "both views must be strongly correlated at the optimum, got {:?}",
        flat_est.view_zncc
    );
    assert!(
        (flat_est.score - weighted).abs() < 1e-12,
        "score must be the r^2-weighted mean of the per-view ZNCC ({:.9} vs {:.9})",
        flat_est.score,
        weighted
    );
    assert!(
        (flat_est.depth - plane_z).abs() < 2.5e-4,
        "depth must land within 0.25 mm of {plane_z}, got {:.6} m",
        flat_est.depth
    );
    assert!(
        (flat_est.point[0] - landmark[0]).abs() < 5e-4
            && (flat_est.point[1] - landmark[1]).abs() < 5e-4,
        "landmark point must match {landmark:?}, got {:?}",
        flat_est.point
    );
    // Rotated baselines: the axis-aligned square ZNCC patch is not rotation-invariant, so
    // the optimum carries a measured ~1.3 mm bias at this geometry (0.03 px of disparity).
    // A wrong or transposed rotation misses by centimetres, which this bound still catches.
    assert!(
        rot_est.view_zncc.iter().all(|&r| r >= 0.85),
        "rotated views must stay strongly correlated, got {:?}",
        rot_est.view_zncc
    );
    assert!(
        (rot_est.depth - plane_z).abs() < 3e-3,
        "rotated-baseline depth must stay within 3 mm of {plane_z}, got {:.6} m",
        rot_est.depth
    );
}

/// The 11-landmark ear loop: eleven seed points on one textured plane are triangulated
/// independently through the epipolar ZNCC search, and every landmark must land within
/// 0.5 mm of its own ray-plane intersection on translation-only baselines (the P1-4 fixture
/// measured a 0.13 mm bias there).
///
/// Sabotage: passing identity neighbour poses while keeping the rendered neighbour images
/// makes the projected patches disagree, the ZNCC gate rejects the landmarks, and the
/// found-count assertion fails.
#[test]
fn ear_landmark_loop_triangulates_all_eleven_landmarks() {
    let (w, h) = (240usize, 200usize);
    let cam_at = |trans: [f64; 3]| -> RollingShutterCamera {
        RollingShutterCamera {
            rot: MAT3_ID,
            trans,
            omega_rad_s: [0.0; 3],
            vel_m_s: [0.0; 3],
            fx: 200.0,
            fy: 200.0,
            cx: 120.0,
            cy: 100.0,
            width: w as f64,
            height: h as f64,
            vcm_focal_scale: 1.0,
            rolling_shutter_skew_s: 0.0,
            ois_shift_px: [0.0; 2],
        }
    };
    let reference = cam_at([0.0; 3]);
    let neighbours = [
        cam_at([-0.02, 0.001, 0.002]),
        cam_at([0.018, -0.002, 0.001]),
    ];
    // The P1-4 ear texture: periods of roughly 2-5 cm, so each 35x35 patch holds several
    // distinct cycles and the depth sweep has a single sharp optimum.
    let texture = |p: [f64; 3]| -> f64 {
        (0.55
            + 0.22 * (310.0 * p[0] + 140.0 * p[1] + 0.4).sin()
            + 0.18 * (120.0 * p[0] - 260.0 * p[1] + 1.9).cos())
        .clamp(0.05, 0.95)
    };
    let plane_z = 0.40_f64;
    let render = |cam: &RollingShutterCamera| -> Vec<f64> {
        let mut luma = vec![0.05_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let d = [
                    (x as f64 - cam.cx) / cam.fx,
                    (y as f64 - cam.cy) / cam.fy,
                    1.0,
                ];
                // X_cam = R X_world + t with R = I, so the ray hits z = plane_z at
                // s = (plane_z + t_z) / d_z and the world point is s*d - t.
                let s = (plane_z + cam.trans[2]) / d[2];
                let p = [
                    s * d[0] - cam.trans[0],
                    s * d[1] - cam.trans[1],
                    s * d[2] - cam.trans[2],
                ];
                luma[y * w + x] = texture(p);
            }
        }
        luma
    };
    let reference_luma = render(&reference);
    let neighbour_luma = [render(&neighbours[0]), render(&neighbours[1])];
    // Eleven seeds spread over a pinna-sized patch (+-6.75 cm x, +-3.5 cm y at 0.40 m).
    let mut seeds = [[0.0_f64; 2]; 11];
    let mut truth = [[0.0_f64; 3]; 11];
    for (i, seed) in seeds.iter_mut().enumerate() {
        let lx = ((i % 4) as f64 - 1.5) * 0.045;
        let ly = ((i / 4) as f64 - 1.0) * 0.035;
        *seed = [200.0 * lx / plane_z + 120.0, 200.0 * ly / plane_z + 100.0];
        truth[i] = [lx, ly, plane_z];
    }
    let search = EarLandmarkSearch {
        depth_range: [0.35, 0.45],
        sweep_steps: 100,
        patch_rad: 17,
        min_zncc: 0.88,
    };
    let cloud = triangulate_ear_landmarks(
        (&reference_luma, &reference),
        &[
            (&neighbour_luma[0], &neighbours[0]),
            (&neighbour_luma[1], &neighbours[1]),
        ],
        w,
        h,
        &seeds,
        search,
    );
    let mut max_err = 0.0_f64;
    for (i, point) in cloud.points.iter().enumerate() {
        let p = point
            .unwrap_or_else(|| panic!("landmark {i} ({}) must triangulate", EAR_LANDMARK_NAMES[i]));
        let err = v3_sub(p, truth[i]);
        max_err = max_err.max(v3_norm(err));
    }
    let mean_zncc = cloud.scores.iter().sum::<f64>() / 11.0;
    println!(
        "ear loop: found {}/11, max point error {:.4} mm, mean ZNCC {mean_zncc:.5}",
        cloud.found(),
        max_err * 1000.0
    );
    assert_eq!(EAR_LANDMARK_NAMES.len(), 11);
    assert_eq!(EAR_LANDMARK_NAMES[EAR_LANDMARK_TRAGUS], "tragus");
    assert_eq!(cloud.found(), 11, "all eleven landmarks must triangulate");
    assert!(
        max_err < 5e-4,
        "landmark point error {:.4} mm exceeds the 0.5 mm bound",
        max_err * 1000.0
    );
}

/// The epipolar ZNCC sweep needs two independent neighbour views: with a single neighbour the
/// depth is fixed by one patch match along the reference ray and has no stereo support, so
/// [`epipolar_zncc_triangulate_landmark`] must return `None` even though the sole neighbour
/// correlates at the true depth.
///
/// Sabotage: `ABRAS_SABOTAGE_EAR_SINGLE_VIEW=1` weakens `used < 2` to `used < 1`, the same
/// inputs return `Some`, and the `is_none` assertion fails.
#[test]
fn ear_landmark_triangulation_requires_two_views() {
    let (w, h) = (240usize, 200usize);
    let cam_at = |trans: [f64; 3]| -> RollingShutterCamera {
        RollingShutterCamera {
            rot: MAT3_ID,
            trans,
            omega_rad_s: [0.0; 3],
            vel_m_s: [0.0; 3],
            fx: 200.0,
            fy: 200.0,
            cx: 120.0,
            cy: 100.0,
            width: w as f64,
            height: h as f64,
            vcm_focal_scale: 1.0,
            rolling_shutter_skew_s: 0.0,
            ois_shift_px: [0.0; 2],
        }
    };
    let reference = cam_at([0.0; 3]);
    let neighbour = cam_at([-0.02, 0.001, 0.002]);
    let texture = |p: [f64; 3]| -> f64 {
        (0.55
            + 0.22 * (310.0 * p[0] + 140.0 * p[1] + 0.4).sin()
            + 0.18 * (120.0 * p[0] - 260.0 * p[1] + 1.9).cos())
        .clamp(0.05, 0.95)
    };
    let plane_z = 0.40_f64;
    let render = |cam: &RollingShutterCamera| -> Vec<f64> {
        let mut luma = vec![0.05_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let d = [
                    (x as f64 - cam.cx) / cam.fx,
                    (y as f64 - cam.cy) / cam.fy,
                    1.0,
                ];
                let s = (plane_z + cam.trans[2]) / d[2];
                let p = [
                    s * d[0] - cam.trans[0],
                    s * d[1] - cam.trans[1],
                    s * d[2] - cam.trans[2],
                ];
                luma[y * w + x] = texture(p);
            }
        }
        luma
    };
    let reference_luma = render(&reference);
    let neighbour_luma = render(&neighbour);
    let found = epipolar_zncc_triangulate_landmark(
        (&reference_luma, &reference),
        &[(&neighbour_luma, &neighbour)],
        w,
        h,
        [120.0, 100.0],
        [0.35, 0.45],
        100,
        17,
        0.88,
    );
    assert!(
        found.is_none(),
        "a landmark matched by one neighbour has no stereo support and must be refused"
    );
    println!("single-view landmark refused (used = 1)");
}

struct PinnaFixture {
    width: usize,
    height: usize,
    ear_height_px: f64,
    rotation_deg: f64,
    mirror: f64,
    tolerance_ear_heights: f64,
    landmarks_uv: [[f64; 2]; 11],
    shape: serde_json::Value,
}

/// Load the tracked annotated pinna fixture. A missing or malformed fixture is a hard panic:
/// the detector test must never pass by being skipped.
fn load_pinna_fixture() -> PinnaFixture {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/pinna_landmarks/synthetic_pinna.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "annotated pinna fixture `{}` is missing or unreadable: {e}",
            path.display()
        )
    });
    let value: serde_json::Value = serde_json::from_str(&text).unwrap_or_else(|e| {
        panic!(
            "annotated pinna fixture `{}` is not valid JSON: {e}",
            path.display()
        )
    });
    let pairs = value["landmarks_uv"]
        .as_array()
        .expect("fixture landmarks_uv array");
    assert_eq!(pairs.len(), 11, "fixture must annotate 11 landmarks");
    let landmarks_uv: [[f64; 2]; 11] = std::array::from_fn(|i| {
        [
            pairs[i][0].as_f64().expect("landmark u"),
            pairs[i][1].as_f64().expect("landmark v"),
        ]
    });
    PinnaFixture {
        width: value["width"].as_u64().expect("fixture width") as usize,
        height: value["height"].as_u64().expect("fixture height") as usize,
        ear_height_px: value["ear_height_px"].as_f64().expect("fixture ear height"),
        rotation_deg: value["rotation_deg"].as_f64().expect("fixture rotation"),
        mirror: value["mirror"].as_f64().expect("fixture mirror"),
        tolerance_ear_heights: value["tolerance_ear_heights"]
            .as_f64()
            .expect("fixture tolerance"),
        landmarks_uv,
        shape: value["shape"].clone(),
    }
}

fn fixture_lerp(a: [f64; 2], b: [f64; 2], t: f64) -> [f64; 2] {
    [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
}

fn fixture_chaikin(control: &[[f64; 2]], closed: bool, iterations: usize) -> Vec<[f64; 2]> {
    let mut pts = control.to_vec();
    for _ in 0..iterations {
        let n = pts.len();
        let segs = if closed { n } else { n - 1 };
        let mut out = Vec::new();
        if !closed {
            out.push(pts[0]);
        }
        for i in 0..segs {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            out.push(fixture_lerp(a, b, 0.25));
            out.push(fixture_lerp(a, b, 0.75));
        }
        if !closed {
            out.push(pts[n - 1]);
        }
        pts = out;
    }
    pts
}

/// Soft band along a polyline: the buffer holds the maximum `1 - d^2` coverage so a curve's
/// stroke has a smooth profile for the renderer's shading.
fn stamp_fixture_band(buf: &mut [f64], w: usize, h: usize, curve: &[[f64; 2]], radius: f64) {
    for pair in curve.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        let steps = (len.ceil() as usize).max(1);
        for s in 0..=steps {
            let t = s as f64 / steps as f64;
            let (px, py) = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]));
            let x0 = (px - radius).floor().max(0.0) as usize;
            let y0 = (py - radius).floor().max(0.0) as usize;
            let x1 = ((px + radius).ceil().max(0.0) as usize).min(w - 1);
            let y1 = ((py + radius).ceil().max(0.0) as usize).min(h - 1);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let d = (x as f64 - px).hypot(y as f64 - py) / radius.max(1e-9);
                    if d < 1.0 {
                        let weight = 1.0 - d * d;
                        let idx = y * w + x;
                        buf[idx] = buf[idx].max(weight);
                    }
                }
            }
        }
    }
}

fn fixture_hash01(x: u32, y: u32) -> f64 {
    let mut h = 0x9E37_79B9_7F4A_7C15_u64 ^ ((x as u64) << 32) ^ y as u64;
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h >> 11) as f64 / (1_u64 << 53) as f64
}

/// Render the fixture's subject pinna from its annotated landmarks: auricle silhouette
/// through the rim/attachment landmarks, helix shadow band, scapha groove, antihelix ridge,
/// lower-root crease, concha bowl, tragus bump with its shadow, intertragic incisure,
/// illumination gradient and deterministic sensor noise. The detector's template is the
/// canonical mean pinna, so nothing here feeds the detector's own shape model.
fn render_pinna_fixture(fixture: &PinnaFixture) -> Vec<f64> {
    let (w, h) = (fixture.width, fixture.height);
    let s = fixture.ear_height_px;
    let shape = &fixture.shape;
    let f = |key: &str| shape[key].as_f64().unwrap_or_else(|| panic!("shape.{key}"));
    let px: [[f64; 2]; 11] = std::array::from_fn(|i| {
        [
            fixture.landmarks_uv[i][0] * w as f64,
            fixture.landmarks_uv[i][1] * h as f64,
        ]
    });
    let concha = px[PINNA_CONCHA_CAVUM];
    let outward = |p: [f64; 2], amount: f64| -> [f64; 2] {
        let (dx, dy) = (p[0] - concha[0], p[1] - concha[1]);
        let n = dx.hypot(dy).max(1e-9);
        [p[0] + amount * s * dx / n, p[1] + amount * s * dy / n]
    };
    let control = [
        px[2],
        px[4],
        px[0],
        outward(fixture_lerp(px[0], px[3], 0.45), 0.02),
        px[3],
        outward(fixture_lerp(px[3], px[1], 0.55), 0.015),
        px[1],
        fixture_lerp(px[1], px[6], 0.5),
        px[6],
        outward(fixture_lerp(px[6], px[2], 0.5), 0.01),
    ];
    let silhouette = fixture_chaikin(&control, true, 3);

    let mut helix_buf = vec![0.0_f64; w * h];
    stamp_fixture_band(&mut helix_buf, w, h, &silhouette, f("helix_band") * s);
    let scapha_curve = fixture_chaikin(&[px[0], px[10], px[3]], false, 2);
    let mut scapha_buf = vec![0.0_f64; w * h];
    stamp_fixture_band(&mut scapha_buf, w, h, &scapha_curve, 0.030 * s);
    let behind = [
        concha[0] + 0.55 * (px[3][0] - concha[0]),
        concha[1] + 0.55 * (px[3][1] - concha[1]) - 0.10 * s,
    ];
    let antihelix = fixture_chaikin(&[px[7], behind, px[10]], false, 2);
    let mut anti_buf = vec![0.0_f64; w * h];
    stamp_fixture_band(&mut anti_buf, w, h, &antihelix, f("antihelix_band") * s);
    let root = fixture_chaikin(&[px[5], px[8], px[7]], false, 2);
    let mut root_buf = vec![0.0_f64; w * h];
    stamp_fixture_band(&mut root_buf, w, h, &root, f("root_band") * s);

    let (skin, background) = (f("skin"), f("background"));
    let (crx, cry) = (
        shape["concha_radius"][0].as_f64().expect("concha rx") * s,
        shape["concha_radius"][1].as_f64().expect("concha ry") * s,
    );
    let concha_depth = f("concha_depth");
    let tragus = px[EAR_LANDMARK_TRAGUS];
    let tragus_r = f("tragus_radius") * s;
    let tragus_gain = f("tragus_gain");
    let notch = px[8];
    let notch_gain = f("notch_gain");
    let illum = f("illumination");
    let noise = f("noise");

    let mut luma = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let (xf, yf) = (x as f64, y as f64);
            let mut v = background + 0.04 * (xf / w as f64) + 0.015 * (yf * 0.05).sin();
            if point_in_polygon(&silhouette, [xf, yf]) {
                v = skin;
                let idx = y * w + x;
                let helix = helix_buf[idx];
                if helix > 0.0 {
                    v += (0.36 - v) * helix * 0.9;
                }
                let scapha = scapha_buf[idx];
                if scapha > 0.0 {
                    v += (0.47 - v) * scapha * f("scapha_gain") * 4.0;
                }
                let anti = anti_buf[idx];
                if anti > 0.0 {
                    v += (0.69 - v) * anti * f("antihelix_gain") * 3.0;
                }
                let root_c = root_buf[idx];
                if root_c > 0.0 {
                    v += (0.44 - v) * root_c * f("root_gain") * 3.0;
                }
                let e = ((xf - concha[0]) / crx).hypot((yf - concha[1]) / cry);
                if e < 2.5 {
                    v -= concha_depth * (-0.5 * e * e).exp();
                }
                let dt = (xf - tragus[0]).hypot(yf - tragus[1]) / tragus_r;
                if dt < 1.0 {
                    v += tragus_gain * (1.0 - dt * dt);
                } else if dt < 1.6 {
                    v -= 0.06 * (1.0 - (dt - 1.0) / 0.6).max(0.0);
                }
                let dn = (xf - notch[0]).hypot(yf - notch[1]);
                if dn < 0.05 * s {
                    v -= notch_gain * (-0.5 * (dn / (0.025 * s)).powi(2)).exp();
                }
            }
            v *= 0.90 + illum * (xf / w as f64);
            v += noise * (2.0 * fixture_hash01(x as u32, y as u32) - 1.0);
            luma[y * w + x] = v.clamp(0.0, 1.0);
        }
    }
    luma
}

/// The automatic pinna-landmark detector must recover the annotated subject's 11 frame-0
/// UVs from the rendered fixture within the fixture's stated tolerance (0.05 ear heights),
/// with the correct mirror state, rotation and ear scale. The fixture is tracked at
/// `tests/fixtures/pinna_landmarks/synthetic_pinna.json`; a missing fixture panics.
///
/// Sabotage: `ABRAS_SABOTAGE_LANDMARK_DETECT_FLAT=1` replaces the reported UVs with the
/// frame-centre constellation, so the per-landmark tolerance assertions go red; unset, the
/// test is green.
#[test]
fn pinna_landmark_detector_recovers_the_annotated_fixture() {
    let fixture = load_pinna_fixture();
    let luma = render_pinna_fixture(&fixture);
    let detection = detect_pinna_landmarks(
        &luma,
        fixture.width,
        fixture.height,
        PinnaLandmarkDetectorOptions::default(),
    )
    .unwrap_or_else(|r| panic!("annotated pinna fixture must detect: {}", r.message()));
    let mut max_err_px = 0.0_f64;
    for (i, &name) in EAR_LANDMARK_NAMES.iter().enumerate() {
        let got = [
            detection.uv[i][0] * fixture.width as f64,
            detection.uv[i][1] * fixture.height as f64,
        ];
        let want = [
            fixture.landmarks_uv[i][0] * fixture.width as f64,
            fixture.landmarks_uv[i][1] * fixture.height as f64,
        ];
        let err = (got[0] - want[0]).hypot(got[1] - want[1]);
        println!(
            "{name}: got ({:.2}, {:.2}) want ({:.2}, {:.2}) err {:.2} px ({:.3} H) \
                 support {:.2}",
            got[0],
            got[1],
            want[0],
            want[1],
            err,
            err / fixture.ear_height_px,
            detection.support[i]
        );
        max_err_px = max_err_px.max(err);
    }
    println!(
        "pinna fixture: peak ZNCC {:.3}, confidence {:.1}, ear height {:.1} px (true {:.1}), \
             rotation {:+.1} deg (true {:+.1}), mirrored {} (true {})",
        detection.peak_zncc,
        detection.confidence,
        detection.ear_height_px,
        fixture.ear_height_px,
        detection.rotation_deg,
        fixture.rotation_deg,
        detection.mirrored,
        fixture.mirror < 0.0
    );
    assert!(
        max_err_px <= fixture.tolerance_ear_heights * fixture.ear_height_px,
        "max landmark error {:.2} px ({:.3} H) exceeds the stated {:.2} H tolerance",
        max_err_px,
        max_err_px / fixture.ear_height_px,
        fixture.tolerance_ear_heights
    );
    assert_eq!(
        detection.mirrored,
        fixture.mirror < 0.0,
        "the detector must resolve the fixture's mirror state"
    );
    assert!(
        (detection.rotation_deg - fixture.rotation_deg).abs() <= 5.0,
        "rotation {:.1} deg must follow the fixture's {:.1} deg",
        detection.rotation_deg,
        fixture.rotation_deg
    );
    assert!(
        (detection.ear_height_px - fixture.ear_height_px).abs() <= 0.10 * fixture.ear_height_px,
        "ear height {:.1} px must follow the fixture's {:.1} px",
        detection.ear_height_px,
        fixture.ear_height_px
    );
    assert!(
        detection
            .support
            .iter()
            .all(|&s| s >= PinnaLandmarkDetectorOptions::default().min_landmark_support),
        "every accepted landmark must clear the support gate: {:?}",
        detection.support
    );
}

fn assert_pinna_detection_refused(luma: &[f64], width: usize, height: usize, label: &str) {
    match detect_pinna_landmarks(luma, width, height, PinnaLandmarkDetectorOptions::default()) {
        Ok(detection) => panic!(
            "{label}: the detector must refuse, got peak ZNCC {:.3} / confidence {:.1}",
            detection.peak_zncc, detection.confidence
        ),
        Err(refusal) => {
            assert_eq!(
                refusal.missing().len(),
                11,
                "{label}: a refused frame must name all 11 landmarks, got {:?}",
                refusal.missing()
            );
            let message = refusal.message();
            for name in EAR_LANDMARK_NAMES {
                assert!(
                    message.contains(name),
                    "{label}: refusal must name `{name}`: {message}"
                );
            }
            println!("{label}: refused typed: {message}");
        }
    }
}

/// Blank and low-texture frames must produce a typed refusal naming all 11 landmarks, not a
/// low-confidence constellation: the ear graft cannot repair a guessed seed, so the honest
/// outcome is to keep the manual JSON path as the fallback.
///
/// Sabotage: `ABRAS_SABOTAGE_LANDMARK_DETECT_FLAT=1` only rewrites successful detections,
/// so these refusal legs stay green; the fixture-detection test is the discriminating leg.
#[test]
fn pinna_landmark_detector_refuses_blank_and_low_texture_frames() {
    let (w, h) = (240usize, 180usize);
    assert_pinna_detection_refused(&vec![0.35_f64; w * h], w, h, "blank frame");
    assert_pinna_detection_refused(&vec![0.0_f64; w * h], w, h, "black frame");

    // A smooth illumination ramp with fine sensor noise: measurable texture, but no pinna
    // structure for the template to lock onto.
    let mut ramp = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let n = 0.006 * (2.0 * fixture_hash01(x as u32, y as u32) - 1.0);
            ramp[y * w + x] =
                0.18 + 0.34 * (x as f64 / w as f64) + 0.10 * (y as f64 / h as f64) + n;
        }
    }
    assert_pinna_detection_refused(&ramp, w, h, "low-texture ramp");
}

/// The sagittal head frame: eleven pinna landmarks placed in a known head frame (pitched,
/// yawed and rolled in the world) must recover that frame — lateral axis from the pinna
/// plane, superior axis from the pinna long axis, anterior axis right-handed — with the
/// tragus as origin. The fixture's long axis is tilted 12.9 deg posterior of the head's
/// FH vertical on purpose: the frame must reproduce that anatomical tilt (the pinna cannot
/// observe the orbitale), and the test measures it rather than asserting it away.
///
/// Sabotage: using the world +x axis as the lateral axis instead of the fitted plane normal
/// turns the frame by the fixture's ~38 deg composite rotation and fails the alignment bound.
#[test]
fn sagittal_head_frame_recovers_the_canonical_head_axes() {
    let r_head = so3_exp([0.21, 0.61, 0.14]);
    let t_head = [0.35_f64, -0.02, 0.45];
    // Head coordinates in metres: x lateral, y superior, z anterior. Out-of-plane
    // (lateral) offsets of 0-4 mm make the pinna plane fit non-trivial.
    let head_pts = [
        [0.002_f64, 0.031, -0.008], // superaurale
        [0.001, -0.030, 0.006],     // subaurale
        [0.003, 0.004, 0.021],      // preaurale
        [0.001, 0.002, -0.019],     // postaurale
        [0.000, 0.024, 0.004],      // otobasion superius
        [0.000, -0.011, 0.012],     // otobasion inferius
        [0.004, -0.004, 0.015],     // tragus
        [0.002, -0.014, 0.008],     // antitragus
        [0.003, -0.009, 0.012],     // intertragic incisure
        [0.004, -0.001, 0.004],     // concha cavum
        [0.002, 0.020, -0.012],     // scapha midpoint
    ];
    let world: Vec<[f64; 3]> = head_pts
        .iter()
        .map(|&p| v3_add(mat3_vec(&r_head, p), t_head))
        .collect();
    let mut cloud = EarLandmarkCloud {
        points: [None; 11],
        scores: [f64::NEG_INFINITY; 11],
    };
    for (i, &p) in world.iter().enumerate() {
        cloud.points[i] = Some(p);
        cloud.scores[i] = 0.99;
    }
    let lateral_hint = mat3_vec(&r_head, [1.0, 0.0, 0.0]);
    let frame = sagittal_head_frame(&cloud, lateral_hint).expect("frame must fit");
    let norm = |v: [f64; 3]| v3_scale(v, 1.0 / v3_norm(v));
    let lateral = norm(lateral_hint);
    let long_axis = norm(v3_sub(world[0], world[1]));
    let fh_vertical = mat3_vec(&r_head, [0.0, 1.0, 0.0]);
    let align_x = v3_dot(frame.rot[0], lateral);
    let align_y = v3_dot(frame.rot[1], long_axis);
    let handed = v3_dot(v3_cross(frame.rot[0], frame.rot[1]), frame.rot[2]);
    let tilt_deg = v3_dot(frame.rot[1], fh_vertical)
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    // The fixture's pinna tilt, from head coordinates: atan2(lateral, superior) of the
    // subaurale -> superaurale axis.
    let expected_tilt =
        ((head_pts[0][2] - head_pts[1][2]).atan2(head_pts[0][1] - head_pts[1][1])).to_degrees();
    println!(
        "head frame: x.lateral {align_x:.6}, y.long {align_y:.6}, hand {handed:.9}, FH tilt \
             {tilt_deg:.2} deg (fixture {expected_tilt:.2}), origin-tragus {:.3e} m",
        v3_norm(v3_sub(frame.origin, world[EAR_LANDMARK_TRAGUS]))
    );
    assert!(
        align_x > 0.99,
        "lateral axis must follow the pinna plane normal, dot {align_x:.4}"
    );
    assert!(
        align_y > 0.999,
        "superior axis must follow the pinna long axis, dot {align_y:.4}"
    );
    assert!(
        (handed - 1.0).abs() < 1e-12,
        "head axes must be right-handed, triple product {handed:.12}"
    );
    assert!(
        v3_norm(v3_sub(frame.origin, world[EAR_LANDMARK_TRAGUS])) < 1e-12,
        "origin must be the tragus"
    );
    let tragus_head = frame.to_head(world[EAR_LANDMARK_TRAGUS]);
    assert!(
        v3_norm(tragus_head) < 1e-12,
        "the tragus must map to the head origin, got {tragus_head:?}"
    );
    for (i, &p) in world.iter().enumerate() {
        let lateral_mm = frame.to_head(p)[0].abs() * 1000.0;
        assert!(
            lateral_mm < 5.0,
            "landmark {i} ({}) must stay within 5 mm of the sagittal plane, got \
                 {lateral_mm:.2} mm",
            EAR_LANDMARK_NAMES[i]
        );
    }
    assert!(
        (tilt_deg - expected_tilt.abs()).abs() < 1.0,
        "the frame must reproduce the fixture's {:.2} deg pinna tilt, measured {tilt_deg:.2}",
        expected_tilt.abs()
    );
}

/// The sagittal frame's origin is the tragus when it triangulated and the landmark centroid
/// otherwise; the fallback is reachable because the ear-graft CLI requires only the concha.
/// With the tragus missing and ten landmarks present the frame must still fit, with its origin
/// at the centroid of the present points, and three points must be refused.
///
/// Sabotage: `ABRAS_SABOTAGE_SAGITTAL_ORIGIN=1` replaces the centroid fallback with the world
/// origin, so the origin assertion fails.
#[test]
fn sagittal_head_frame_falls_back_to_the_landmark_centroid_without_a_tragus() {
    let r_head = so3_exp([0.21, 0.61, 0.14]);
    let t_head = [0.35_f64, -0.02, 0.45];
    let head_pts = [
        [0.002_f64, 0.031, -0.008], // superaurale
        [0.001, -0.030, 0.006],     // subaurale
        [0.003, 0.004, 0.021],      // preaurale
        [0.001, 0.002, -0.019],     // postaurale
        [0.000, 0.024, 0.004],      // otobasion superius
        [0.000, -0.011, 0.012],     // otobasion inferius
        [0.004, -0.004, 0.015],     // tragus (dropped below)
        [0.002, -0.014, 0.008],     // antitragus
        [0.003, -0.009, 0.012],     // intertragic incisure
        [0.004, -0.001, 0.004],     // concha cavum
        [0.002, 0.020, -0.012],     // scapha midpoint
    ];
    let world: Vec<[f64; 3]> = head_pts
        .iter()
        .map(|&p| v3_add(mat3_vec(&r_head, p), t_head))
        .collect();
    let mut points = [None; 11];
    let mut scores = [f64::NEG_INFINITY; 11];
    let mut centroid = [0.0_f64; 3];
    let mut n = 0usize;
    for (i, &p) in world.iter().enumerate() {
        if i == EAR_LANDMARK_TRAGUS {
            continue;
        }
        points[i] = Some(p);
        scores[i] = 0.99;
        centroid = v3_add(centroid, p);
        n += 1;
    }
    let centroid = v3_scale(centroid, 1.0 / n as f64);
    let cloud = EarLandmarkCloud { points, scores };
    let lateral_hint = mat3_vec(&r_head, [1.0, 0.0, 0.0]);
    let frame = sagittal_head_frame(&cloud, lateral_hint)
        .expect("ten landmarks without the tragus must still fit a frame");
    let origin_err = v3_norm(v3_sub(frame.origin, centroid));
    assert!(
        origin_err < 1e-12,
        "without a tragus the origin must be the landmark centroid, got {origin_err:.3e} m"
    );
    // Fewer than four triangulated landmarks: no pinna plane can be fitted.
    let mut sparse = EarLandmarkCloud {
        points: [None; 11],
        scores: [f64::NEG_INFINITY; 11],
    };
    for (i, &p) in world.iter().take(3).enumerate() {
        sparse.points[i] = Some(p);
    }
    assert!(
        sagittal_head_frame(&sparse, lateral_hint).is_none(),
        "three landmarks cannot define a pinna plane"
    );
    println!("centroid-origin fallback: {origin_err:.3e} m from the centroid");
}

#[test]
fn dense_micro_depth_hint_improves_sphere_reconstruction() {
    let w = 160usize;
    let h = 120usize;
    let (fx, fy, cx, cy) = (160.0_f64, 160.0_f64, 80.0_f64, 60.0_f64);
    // Same metric-anchor card layout as the real-image end-to-end test, so frame 0 has a
    // valid GOST ID-1 anchor while the scene itself is a textured sphere.
    let px_per_mm = 0.5_f64;
    let card_w = ID1_WIDTH_MM * px_per_mm;
    let card_h = ID1_HEIGHT_MM * px_per_mm;
    let card_r = ID1_CORNER_RADIUS_MM * px_per_mm;
    let (card_x0, card_y0) = (18.0_f64, 16.0_f64);
    let sphere_c = [0.03_f64, 0.015, 0.36];
    let sphere_r = 0.085_f64;
    let mut landmarks = Vec::new();
    for iy in 0..5 {
        for ix in 0..6 {
            let az = -0.85 + (ix as f64) * 0.34;
            let el = -0.55 + (iy as f64) * 0.275;
            let p = [
                sphere_c[0] + sphere_r * el.cos() * az.sin(),
                sphere_c[1] + sphere_r * el.sin(),
                sphere_c[2] - sphere_r * el.cos() * az.cos(),
            ];
            landmarks.push((p, landmark_patch(iy * 6 + ix)));
        }
    }
    let cam_poses = [
        (MAT3_ID, [0.0, 0.0, 0.0]),
        (so3_exp([0.01, 0.09, 0.0]), [-0.032, 0.002, 0.004]),
        (so3_exp([-0.01, -0.08, 0.005]), [0.030, -0.003, 0.003]),
    ];
    let mut frames_rgb = Vec::new();
    let mut frames_luma = Vec::new();
    let mut proj: Vec<Vec<[f64; 2]>> = Vec::new();
    for (vi, &(rot, trans)) in cam_poses.iter().enumerate() {
        let mut luma = vec![0.08_f64; w * h];
        if vi == 0 {
            for y in 0..h {
                for x in 0..w {
                    let lx = (x as f64) - card_x0;
                    let ly = (y as f64) - card_y0;
                    if lx >= 0.0 && lx <= card_w && ly >= 0.0 && ly <= card_h {
                        let dx = (card_r - lx).max(0.0).max(lx - (card_w - card_r));
                        let dy = (card_r - ly).max(0.0).max(ly - (card_h - card_r));
                        if dx * dx + dy * dy <= card_r * card_r {
                            luma[y * w + x] = 0.85;
                        }
                    }
                }
            }
        }
        let mut view_proj = Vec::with_capacity(landmarks.len());
        for &(pt, ref patch) in &landmarks {
            let pc = v3_add(mat3_vec(&rot, pt), trans);
            let u = fx * (pc[0] / pc[2]) + cx;
            let v = fy * (pc[1] / pc[2]) + cy;
            view_proj.push([u, v]);
            for dy in -4isize..=4 {
                for dx in -4isize..=4 {
                    let px = (u.round() as isize + dx).clamp(0, (w - 1) as isize);
                    let py = (v.round() as isize + dy).clamp(0, (h - 1) as isize);
                    // The patch is drawn axis-aligned and nearest-neighbour in every view,
                    // so a keypoint keeps the same integer offset from the landmark centre;
                    // that makes the fixture's correspondence check below exact.
                    luma[py as usize * w + px as usize] =
                        patch[(dy + 4) as usize][(dx + 4) as usize];
                }
            }
        }
        proj.push(view_proj);
        // The sphere landmark patches are the tracked object surface; tint the mask RGB so
        // the P1-5 wall cut does not treat the bright patches as a neutral wall.
        let rgb: Vec<[f64; 3]> = luma.iter().map(|&g| fixture_skin_rgb(g)).collect();
        frames_rgb.push(rgb);
        frames_luma.push(luma);
    }

    // Fixture sanity: the rendered landmarks must be unambiguously matched across views,
    // otherwise the reconstruction test would be measuring matcher aliasing instead.
    let kp0 = extract_harris_keypoints(&frames_luma[0], w, h, 120);
    for vi in 1..3 {
        let kpv = extract_harris_keypoints(&frames_luma[vi], w, h, 120);
        let matches =
            match_keypoints_zncc(&frames_luma[0], &frames_luma[vi], w, h, &kp0, &kpv, 4, 0.55);
        let mut good = vec![false; landmarks.len()];
        for &(ia, ib, _) in &matches {
            let mut best = usize::MAX;
            let mut best_d = f64::INFINITY;
            for (k, p) in proj[0].iter().enumerate() {
                let d = (kp0[ia][0] - p[0]).hypot(kp0[ia][1] - p[1]);
                if d < best_d {
                    best_d = d;
                    best = k;
                }
            }
            if best == usize::MAX || best_d > 6.0 {
                continue;
            }
            let off = [kp0[ia][0] - proj[0][best][0], kp0[ia][1] - proj[0][best][1]];
            let pred = [proj[vi][best][0] + off[0], proj[vi][best][1] + off[1]];
            if (kpv[ib][0] - pred[0]).hypot(kpv[ib][1] - pred[1]) <= 2.0 {
                good[best] = true;
            }
        }
        let n_good = good.iter().filter(|&&g| g).count();
        println!(
            "fixture: view {vi} kp={} matches={} landmarks matched={n_good}/{}",
            kpv.len(),
            matches.len(),
            landmarks.len()
        );
        assert!(
            n_good >= 24,
            "fixture must track >= 24 of {} landmarks in view {vi}, got {n_good}",
            landmarks.len()
        );
    }

    // Analytic dense depth of the sphere from camera 0 (the world origin), metres.
    let mut depth = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let d = [(x as f64 - cx) / fx, (y as f64 - cy) / fy, 1.0];
            let dc = d[0] * sphere_c[0] + d[1] * sphere_c[1] + d[2] * sphere_c[2];
            let dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let cc =
                sphere_c[0] * sphere_c[0] + sphere_c[1] * sphere_c[1] + sphere_c[2] * sphere_c[2];
            let disc = dc * dc - dd * (cc - sphere_r * sphere_r);
            if disc > 0.0 {
                let t = (dc - disc.sqrt()) / dd;
                if t > 0.0 {
                    depth[y * w + x] = t;
                }
            }
        }
    }

    let cfg = MultiViewScanConfig {
        anchor_kind: MetricAnchorKind::PaymentCardId1 {
            region: CardRegion::Russia,
            vertical_layout: false,
        },
        fx,
        fy,
        cx,
        cy,
        tsdf_res: 24,
        winding_res: 16,
        max_edge_m: 0.06,
        max_remesh_faces: DEFAULT_MAX_REMESH_FACES,
        speed_of_sound_m_s: 344.85,
        use_cuda: false,
        cuda_tensor_precision: CudaTensorPrecision::Auto,
        depth_hint_stride: 1,
    };
    let sparse =
        reconstruct_from_multiview_images(&frames_rgb, &frames_luma, w, h, &cfg, None, None)
            .expect("sparse sphere reconstruction");
    let dense = reconstruct_from_multiview_images(
        &frames_rgb,
        &frames_luma,
        w,
        h,
        &cfg,
        None,
        Some(&depth),
    )
    .expect("depth-hinted sphere reconstruction");
    let cv_sparse = mesh_radial_cv(&sparse.mesh);
    let cv_dense = mesh_radial_cv(&dense.mesh);
    let (fit_sparse, rad_sparse) = mesh_sphere_fit(&sparse.mesh);
    let (fit_dense, rad_dense) = mesh_sphere_fit(&dense.mesh);
    println!(
        "sphere radial CV: sparse={cv_sparse:.4} dense={cv_dense:.4} ({} vs {} vertices); \
             sphere-fit RMS: sparse={fit_sparse:.4} (R={rad_sparse:.4}) dense={fit_dense:.4} (R={rad_dense:.4})",
        sparse.mesh.vertices.len(),
        dense.mesh.vertices.len()
    );
    assert!(
        cv_dense < 0.9 * cv_sparse,
        "dense depth hint must improve sphere sphericity: sparse CV {cv_sparse:.4} vs dense CV {cv_dense:.4}"
    );
    assert!(
        fit_dense < 0.9 * fit_sparse,
        "dense depth hint must improve sphere-fit RMS: sparse {fit_sparse:.4} vs dense {fit_dense:.4}"
    );
}

fn hint_test_camera(
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    width: usize,
    height: usize,
) -> RollingShutterCamera {
    RollingShutterCamera {
        rot: MAT3_ID,
        trans: [0.0; 3],
        omega_rad_s: [0.0; 3],
        vel_m_s: [0.0; 3],
        fx,
        fy,
        cx,
        cy,
        width: width as f64,
        height: height as f64,
        vcm_focal_scale: 1.0,
        rolling_shutter_skew_s: 0.0,
        ois_shift_px: [0.0; 2],
    }
}

/// Regression: when the dense hint yields no usable points (`hint_scale == 0.0`) the
/// consistency retain must not run. The pre-fix code ran it anyway and
/// `|pc[2] - 0 * zh| <= 5 mm` rejected every valid sparse point, so `cloud` emptied and
/// the scan aborted in Stage 3 instead of falling back to the sparse SfM cloud.
#[test]
fn hint_consistency_gate_preserves_sparse_cloud_without_usable_hint() {
    let (w, h) = (8usize, 8usize);
    let cam = hint_test_camera(100.0, 100.0, 3.5, 3.5, w, h);
    // Every pixel has a valid 1 m hint depth, so the pre-fix retain had everything it
    // needed to reject the cloud.
    let depth_map = vec![1.0_f64; w * h];
    let mut cloud = vec![[0.0, 0.0, 1.0], [0.02, -0.03, 1.2], [-0.02, 0.01, 0.8]];
    // The empty-hint call site: `hint_med == 0.0`, so `tol` collapses to 5 mm.
    let tol = (0.03_f64 * 0.0).max(0.005);
    retain_cloud_consistent_with_hint(&mut cloud, &cam, &depth_map, w, h, 0.0, tol);
    assert_eq!(
        cloud.len(),
        3,
        "unusable hint must leave the sparse cloud untouched; the pre-fix retain \
             rejected every point with |pc[2]| <= {tol}"
    );
    assert!(
        !hint_filter_enabled(0.0),
        "an unusable hint (hint_scale == 0.0) must disable the consistency gate"
    );
    assert!(
        hint_filter_enabled(0.25),
        "a usable hint scale must enable the consistency gate"
    );
}

/// Per-point gate semantics: a valid hint pixel rejects only a point that disagrees by
/// more than `tol`; unchecked points (behind the camera, outside the image, invalid hint
/// pixel) survive, and the hint depth is compared in the anchor-scaled frame.
#[test]
fn hint_consistency_gate_rejects_only_disagreeing_points() {
    let (w, h) = (8usize, 8usize);
    let intrinsics = (100.0_f64, 100.0_f64, 3.5_f64, 3.5_f64);
    let tol = 0.03_f64;
    let mut depth_map = vec![1.0_f64; w * h];
    {
        let consistent = |pc: [f64; 3], scale: f64| {
            hint_depth_consistent(pc, intrinsics, &depth_map, w, h, scale, tol)
        };
        assert!(consistent([0.0, 0.0, 1.0], 1.0));
        assert!(!consistent([0.0, 0.0, 1.2], 1.0));
        // Behind the camera / on the principal plane / outside the image: not checkable.
        assert!(consistent([0.0, 0.0, -1.0], 1.0));
        assert!(consistent([0.0, 0.0, 0.0], 1.0));
        assert!(consistent([10.0, 0.0, 1.0], 1.0));
        // The hint depth enters in the anchor-scaled frame, not raw metres.
        assert!(consistent([0.0, 0.0, 0.8], 0.8));
        assert!(!consistent([0.0, 0.0, 0.8], 1.0));
    }
    // The projection of the points above is (u, v) = (3.5, 3.5), rounded pixel (4, 4); an
    // invalid hint pixel there must keep the point rather than reject it.
    depth_map[4 * w + 4] = f64::NAN;
    assert!(hint_depth_consistent(
        [0.0, 0.0, 1.0],
        intrinsics,
        &depth_map,
        w,
        h,
        1.0,
        tol
    ));
}

/// The wrapper must actually gate the cloud once the hint is usable, keeping only the
/// points the per-point rule accepts.
#[test]
fn hint_consistency_gate_applies_with_usable_hint() {
    let (w, h) = (8usize, 8usize);
    let cam = hint_test_camera(100.0, 100.0, 3.5, 3.5, w, h);
    let depth_map = vec![1.0_f64; w * h];
    let mut cloud = vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.2]];
    retain_cloud_consistent_with_hint(&mut cloud, &cam, &depth_map, w, h, 1.0, 0.03);
    assert_eq!(
        cloud,
        vec![[0.0, 0.0, 1.0]],
        "a usable hint must reject only the point that disagrees with its depth"
    );
}

/// Regression: the consistency band is applied to anchor-scaled depths
/// (`hint_scale * depth_map[...]`), so 3% must be taken on the scaled median. The pre-fix
/// code used the raw hint median, which divided the band by `hint_scale`: at 0.5 a 20 mm
/// disagreement passed a 15 mm band and fused a double shell; at 2.0 the band halved and
/// rejected valid sparse points. Sabotage `ABRAS_SABOTAGE_SCAN_HINT_TOL_RAW=1` restores
/// the raw-frame formula and turns this test red.
#[test]
fn hint_consistency_tolerance_is_taken_in_the_anchor_scaled_frame() {
    let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
    assert!(
        close(hint_consistency_tolerance_m(0.5, 1.0), 0.015),
        "3% of the scaled 0.5 m median is 15 mm, not 30 mm"
    );
    assert!(
        close(hint_consistency_tolerance_m(2.0, 1.0), 0.06),
        "3% of the scaled 2.0 m median is 60 mm"
    );
    assert!(
        close(hint_consistency_tolerance_m(0.5, 0.05), 0.005),
        "the 5 mm floor still applies in the scaled frame"
    );
    // End to end through the retain: the scaled hint depth is 0.5 m, so 0.52 m disagrees
    // by 20 mm (inside the raw-frame 30 mm band, outside the scaled 15 mm band) while
    // 0.51 m is inside both.
    let (w, h) = (8usize, 8usize);
    let cam = hint_test_camera(100.0, 100.0, 3.5, 3.5, w, h);
    let depth_map = vec![1.0_f64; w * h];
    let tol = hint_consistency_tolerance_m(0.5, 1.0);
    let mut cloud = vec![[0.0, 0.0, 0.52], [0.0, 0.0, 0.51]];
    retain_cloud_consistent_with_hint(&mut cloud, &cam, &depth_map, w, h, 0.5, tol);
    assert_eq!(
        cloud,
        vec![[0.0, 0.0, 0.51]],
        "only the point inside the scaled 3% band may survive"
    );
}

/// Regression: one NaN surfel normal used to make its voxels NaN; the extractor reads NaN
/// as "outside" and interpolates the crossing at the edge midpoint, so the fusion silently
/// emitted a spurious surface and returned `Ok`. The guard refuses the input instead.
/// Sabotage `ABRAS_SABOTAGE_SCAN_TSDF_NONFINITE=1` restores the unchecked path (Ok) and
/// turns this test red.
#[test]
fn tsdf_refuses_a_non_finite_surfel_instead_of_fusing_a_corrupted_field() {
    let mut surfels = pit_plate_surfels(0.002);
    let bad = surfels.len() / 2;
    surfels[bad].normal = [f64::NAN, 0.0, 1.0];
    let err = fuse_surfels_tsdf_to_mesh(&surfels, 32, 0.002)
        .expect_err("a NaN surfel normal must be refused, not fused");
    let msg = format!("{err}");
    assert!(
        msg.contains("non-finite") && msg.contains(&bad.to_string()),
        "the error must name the offending surfel, got: {msg}"
    );
    // The same scene without the bad surfel still fuses.
    surfels[bad].normal = [0.0, 0.0, 1.0];
    assert!(
        fuse_surfels_tsdf_to_mesh(&surfels, 32, 0.002).is_ok(),
        "a finite surfel scene must still fuse"
    );
}

/// Regression: `grid_res < 4` used to be silently clamped to 4 while the docs promised the
/// resolution was honoured exactly. It is now an explicit error.
/// Sabotage `ABRAS_SABOTAGE_SCAN_TSDF_MIN_RES=1` restores the clamp (Ok) and turns this
/// test red.
#[test]
fn tsdf_refuses_a_lattice_below_four_voxels_instead_of_silently_clamping() {
    let surfels = pit_plate_surfels(0.004);
    let err = fuse_surfels_tsdf_to_mesh(&surfels, 2, 0.01)
        .expect_err("a 2^3 lattice must be refused, not clamped to 4^3");
    let msg = format!("{err}");
    assert!(
        msg.contains("at least 4"),
        "the error must state the lattice minimum, got: {msg}"
    );
    assert!(
        fuse_surfels_tsdf_to_mesh(&surfels, 4, 0.01).is_ok(),
        "the minimum lattice must still fuse"
    );
}

/// Regression: with zero-disparity correspondences (the same pixel in both views) no
/// candidate pose triangulates a point in front of both cameras, so the decomposition fell
/// back to `(I, u3)` and the pre-fix estimator still returned `Ok` with a full Sampson
/// consensus. The guard refuses a pose with fewer than 8 supported correspondences.
/// Sabotage `ABRAS_SABOTAGE_SCAN_ESSENTIAL_SUPPORT=1` restores the unchecked `Ok` and
/// turns this test red.
#[test]
fn essential_estimate_refuses_a_pose_without_cheirality_support() {
    let (fx, fy, cx, cy) = (120.0_f64, 120.0_f64, 100.0_f64, 80.0_f64);
    // Twelve points on a circle about the principal point, identical in both views.
    let pts: Vec<[f64; 2]> = (0..12)
        .map(|i| {
            let th = std::f64::consts::TAU * (i as f64) / 12.0;
            [cx + 30.0 * th.cos(), cy + 30.0 * th.sin()]
        })
        .collect();
    let err = estimate_essential_ransac_and_pose(&pts, &pts, fx, fy, cx, cy)
        .expect_err("zero-disparity correspondences must not yield an Ok relative pose");
    let msg = format!("{err}");
    assert!(
        msg.contains("supported correspondences"),
        "the error must name the support requirement, got: {msg}"
    );
}
