//! Contract: Masked MagLS (Berebi, Brinkmann, Weinzierl & Rafaely, ICASSP 2025,
//! arXiv:2501.18224).
//!
//! A synthetic order-3 HRTF set carries one high-frequency notch at a
//! median-plane direction. Plain MagLS fills that notch (a low-order SH fit
//! cannot represent a single-direction dip), while the masked decoder weights
//! the magnitude error inside the detected notch and keeps it measurably
//! deeper. `ABRAS_SABOTAGE_MASK_UNITY=1` clips the mask to unity, which must
//! turn the margin assertion red: the shipped default is still plain MagLS.

use abras_core::fft::Complex;
use abras_core::hoa::{HOA_CH, SphereNode, eval_sh_order7, sphere_quadrature_order7};
use abras_core::magls::{
    DfeConfig, MagLsAlgorithm, MagLsConfig, NotchMaskConfig, PhaseContinuation,
    anchor_bins_with_cap, build_decoder, sh_grid,
};
use abras_core::scattering::{SnowmanGeom, snowman_hrtf};

const FS: f64 = 48_000.0;
const NFFT: usize = 512;
/// Low order: the point of the paper is that low-order MagLS loses notches.
const ORDER: usize = 3;
const NOTCH_HZ: f64 = 8_000.0;
const NOTCH_WIDTH_OCT: f64 = 0.15;
/// Measured notch magnitude relative to the smooth head response (-34 dB).
const NOTCH_GAIN: f64 = 0.02;
/// Required depth advantage of the masked decoder over plain MagLS. The
/// converged masked solve measures 19.6 dB on this fixture; the pre-fix
/// two-pass decoder measured 10.5 dB, so this gate also discriminates a
/// regression that stops the fixed point after two passes.
const MARGIN_DB: f64 = 15.0;

/// Sabotage switches accept only an explicit affirmative: exactly `1` or `true`
/// enables a leg. `0`, `false`, empty, or any other value is disabled, so a gate
/// or profiling matrix that exports every flag as `0` cannot perturb the
/// contract.
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Read one sabotage switch from the environment with the affirmative-only
/// predicate.
fn sabotage_flag(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

fn freqs() -> Vec<f64> {
    (0..=NFFT / 2)
        .map(|k| k as f64 * FS / NFFT as f64)
        .collect()
}

fn notch_factor(f_hz: f64) -> f64 {
    if f_hz <= 0.0 {
        return 1.0;
    }
    let x = (f_hz / NOTCH_HZ).log2() / NOTCH_WIDTH_OCT;
    1.0 - (1.0 - NOTCH_GAIN) * (-0.5 * x * x).exp()
}

/// Median-plane node (azimuth 0) closest to 35 degrees elevation.
fn notch_node(nodes: &[SphereNode]) -> usize {
    nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.az_rad.abs() < 1e-9)
        .min_by(|(_, a), (_, b)| {
            (a.el_rad - 35.0_f64.to_radians())
                .abs()
                .total_cmp(&(b.el_rad - 35.0_f64.to_radians()).abs())
        })
        .map(|(i, _)| i)
        .expect("azimuth-0 quadrature node")
}

/// Snowman HRTFs on the quadrature nodes, with the synthetic notch applied to
/// both ears at `q0`.
fn hrtf_set(
    freqs: &[f64],
    anchors: &[usize],
    nodes: &[SphereNode],
    q0: usize,
) -> (Vec<Vec<Complex>>, Vec<Vec<Complex>>) {
    let geom = SnowmanGeom::default();
    let mut hl = Vec::with_capacity(anchors.len());
    let mut hr = Vec::with_capacity(anchors.len());
    for &bin in anchors {
        let f = freqs[bin];
        let gain = notch_factor(f);
        let mut row_l = Vec::with_capacity(nodes.len());
        let mut row_r = Vec::with_capacity(nodes.len());
        for (q, nd) in nodes.iter().enumerate() {
            let az = nd.az_rad.to_degrees();
            let el = nd.el_rad.to_degrees();
            let mut l = snowman_hrtf(f, geom, az, el, 2.0, 1.0, 343.0, true);
            let mut r = snowman_hrtf(f, geom, az, el, 2.0, -1.0, 343.0, true);
            if q == q0 {
                l = l.scale(gain);
                r = r.scale(gain);
            }
            row_l.push(l);
            row_r.push(r);
        }
        hl.push(row_l);
        hr.push(row_r);
    }
    (hl, hr)
}

#[test]
fn masked_magls_preserves_the_synthetic_notch_by_a_measured_margin() {
    let nodes = sphere_quadrature_order7();
    let freqs = freqs();
    let anchors = anchor_bins_with_cap(&freqs, Some(600.0));
    let q0 = notch_node(&nodes);
    let (hl, hr) = hrtf_set(&freqs, &anchors, &nodes, q0);
    let sh = sh_grid(&nodes);

    let base = MagLsConfig {
        order: ORDER,
        dfe: DfeConfig::OFF,
        ..MagLsConfig::production(0.0)
    };
    // Sabotage leg: a unity clip exercises the same mask code with every weight
    // forced to 1, so the notch margin must collapse.
    let mask_cfg = if sabotage_flag("ABRAS_SABOTAGE_MASK_UNITY") {
        NotchMaskConfig::UNITY
    } else {
        NotchMaskConfig::PAPER
    };
    let masked_cfg = MagLsConfig {
        notch_mask: Some(mask_cfg),
        ..base
    };
    let (plain_l, _) = build_decoder(&freqs, &anchors, &hl, &hr, &nodes, &sh, &base);
    let (masked_l, _) = build_decoder(&freqs, &anchors, &hl, &hr, &nodes, &sh, &masked_cfg);

    // Evaluate the decoder at the anchor nearest the notch centre.
    let bin = *anchors
        .iter()
        .min_by(|&&a, &&b| {
            (freqs[a] - NOTCH_HZ)
                .abs()
                .total_cmp(&(freqs[b] - NOTCH_HZ).abs())
        })
        .expect("anchors");
    let az = nodes[q0].az_rad;
    let el = nodes[q0].el_rad;
    let y = eval_sh_order7(az, el);
    let recon = |dec: &[[Complex; HOA_CH]]| {
        let mut z = Complex::ZERO;
        for (c, &yc) in y.iter().enumerate().take((ORDER + 1).pow(2)) {
            z = z.add(dec[bin][c].scale(yc));
        }
        z.norm()
    };
    let plain = recon(&plain_l);
    let masked = recon(&masked_l);
    let reference = snowman_hrtf(
        freqs[bin],
        SnowmanGeom::default(),
        az.to_degrees(),
        el.to_degrees(),
        2.0,
        1.0,
        343.0,
        true,
    )
    .norm();
    let to_db = |m: f64| 20.0 * (m / reference.max(1e-30)).log10();
    let ideal_db = 20.0 * notch_factor(freqs[bin]).log10();
    let plain_db = to_db(plain);
    let masked_db = to_db(masked);
    let margin_db = plain_db - masked_db;
    eprintln!(
        "masked magls: f={:.0} Hz, synthetic notch {:.1} dB, plain MagLS {:.1} dB, \
         masked {:.1} dB, margin {:.1} dB (gate {:.1} dB)",
        freqs[bin], ideal_db, plain_db, masked_db, margin_db, MARGIN_DB
    );

    assert!(
        plain_db > ideal_db + 15.0,
        "the fixture does not defeat plain MagLS: notch {ideal_db:.1} dB, plain {plain_db:.1} dB"
    );
    assert!(
        margin_db > MARGIN_DB,
        "masked MagLS did not preserve the notch: plain {plain_db:.1} dB, masked {masked_db:.1} dB, \
         margin {margin_db:.1} dB <= {MARGIN_DB:.1} dB"
    );
}

/// Audit 1.5(b): the masked objective must be optimised to convergence, not
/// stopped after the two generic passes. `max_iterations = 2` reproduces the
/// old two-pass decoder; the shipped 64-pass fixed point must preserve the
/// notch by a measured margin over it. If the convergence loop is removed, the
/// two margins collapse onto each other and this assertion turns red.
#[test]
fn masked_solver_converges_past_the_two_pass_round() {
    let nodes = sphere_quadrature_order7();
    let freqs = freqs();
    let anchors = anchor_bins_with_cap(&freqs, Some(600.0));
    let q0 = notch_node(&nodes);
    let (hl, hr) = hrtf_set(&freqs, &anchors, &nodes, q0);
    let sh = sh_grid(&nodes);
    let base = MagLsConfig {
        order: ORDER,
        dfe: DfeConfig::OFF,
        ..MagLsConfig::production(0.0)
    };
    let mask_cfg = if sabotage_flag("ABRAS_SABOTAGE_MASK_UNITY") {
        NotchMaskConfig::UNITY
    } else {
        NotchMaskConfig::PAPER
    };
    let two_pass = MagLsConfig {
        notch_mask: Some(NotchMaskConfig {
            max_iterations: 2,
            ..mask_cfg
        }),
        ..base
    };
    let converged = MagLsConfig {
        notch_mask: Some(mask_cfg),
        ..base
    };
    let (plain_l, _) = build_decoder(&freqs, &anchors, &hl, &hr, &nodes, &sh, &base);
    let (two_l, _) = build_decoder(&freqs, &anchors, &hl, &hr, &nodes, &sh, &two_pass);
    let (conv_l, _) = build_decoder(&freqs, &anchors, &hl, &hr, &nodes, &sh, &converged);

    let bin = *anchors
        .iter()
        .min_by(|&&a, &&b| {
            (freqs[a] - NOTCH_HZ)
                .abs()
                .total_cmp(&(freqs[b] - NOTCH_HZ).abs())
        })
        .expect("anchors");
    let y = eval_sh_order7(nodes[q0].az_rad, nodes[q0].el_rad);
    let db = |dec: &[[Complex; HOA_CH]]| {
        let mut z = Complex::ZERO;
        for (c, &yc) in y.iter().enumerate().take((ORDER + 1).pow(2)) {
            z = z.add(dec[bin][c].scale(yc));
        }
        let reference = snowman_hrtf(
            freqs[bin],
            SnowmanGeom::default(),
            nodes[q0].az_rad.to_degrees(),
            nodes[q0].el_rad.to_degrees(),
            2.0,
            1.0,
            343.0,
            true,
        )
        .norm();
        20.0 * (z.norm() / reference.max(1e-30)).log10()
    };
    let plain_db = db(&plain_l);
    let margin_two = plain_db - db(&two_l);
    let margin_conv = plain_db - db(&conv_l);
    eprintln!(
        "masked convergence: two passes {margin_two:.1} dB, converged {margin_conv:.1} dB \
         (gain {:.1} dB)",
        margin_conv - margin_two
    );
    assert!(
        margin_conv - margin_two > 5.0,
        "converged masked solve gained only {:.1} dB over two passes ({margin_two:.1} -> \
         {margin_conv:.1} dB)",
        margin_conv - margin_two
    );
}

/// Audit 1.5(c): the "from solver" continuation must weight its Eq. (4)
/// objective with the same notch mask as every other masked path. The sabotage
/// leg clips the mask to unity, which collapses this decoder onto the unmasked
/// solver and turns the margin assertion red.
#[test]
fn from_solver_honours_the_notch_mask() {
    let nodes = sphere_quadrature_order7();
    let freqs = freqs();
    let anchors = anchor_bins_with_cap(&freqs, Some(600.0));
    let q0 = notch_node(&nodes);
    let (hl, hr) = hrtf_set(&freqs, &anchors, &nodes, q0);
    let sh = sh_grid(&nodes);
    let base = MagLsConfig {
        order: ORDER,
        dfe: DfeConfig::OFF,
        algorithm: MagLsAlgorithm::PhaseContinuation(PhaseContinuation::FromSolver),
        ..MagLsConfig::production(0.0)
    };
    let mask_cfg = if sabotage_flag("ABRAS_SABOTAGE_MASK_UNITY") {
        NotchMaskConfig::UNITY
    } else {
        NotchMaskConfig::PAPER
    };
    let masked_cfg = MagLsConfig {
        notch_mask: Some(mask_cfg),
        ..base
    };
    let (plain_l, _) = build_decoder(&freqs, &anchors, &hl, &hr, &nodes, &sh, &base);
    let (masked_l, _) = build_decoder(&freqs, &anchors, &hl, &hr, &nodes, &sh, &masked_cfg);

    let bin = *anchors
        .iter()
        .min_by(|&&a, &&b| {
            (freqs[a] - NOTCH_HZ)
                .abs()
                .total_cmp(&(freqs[b] - NOTCH_HZ).abs())
        })
        .expect("anchors");
    let y = eval_sh_order7(nodes[q0].az_rad, nodes[q0].el_rad);
    let recon = |dec: &[[Complex; HOA_CH]]| {
        let mut z = Complex::ZERO;
        for (c, &yc) in y.iter().enumerate().take((ORDER + 1).pow(2)) {
            z = z.add(dec[bin][c].scale(yc));
        }
        z.norm()
    };
    let reference = snowman_hrtf(
        freqs[bin],
        SnowmanGeom::default(),
        nodes[q0].az_rad.to_degrees(),
        nodes[q0].el_rad.to_degrees(),
        2.0,
        1.0,
        343.0,
        true,
    )
    .norm();
    let db = |m: f64| 20.0 * (m / reference.max(1e-30)).log10();
    let plain_db = db(recon(&plain_l));
    let masked_db = db(recon(&masked_l));
    let margin_db = plain_db - masked_db;
    eprintln!(
        "from-solver masked magls: f={:.0} Hz, plain {:.1} dB, masked {:.1} dB, margin {:.1} dB",
        freqs[bin], plain_db, masked_db, margin_db
    );
    assert!(
        margin_db > 1.0,
        "from-solver path ignored the notch mask: plain {plain_db:.1} dB, masked {masked_db:.1} dB, \
         margin {margin_db:.1} dB <= 1.0 dB"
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
    // Exercise the environment path under a name no production switch uses.
    let name = "ABRAS_SABOTAGE_TEST_MASK_UNITY_SEMANTICS";
    // SAFETY: single-threaded test setup, no concurrent env access.
    unsafe { std::env::remove_var(name) };
    assert!(!sabotage_flag(name), "unset must be disabled");
    for off in ["0", "false", ""] {
        // SAFETY: single-threaded test setup, no concurrent env access.
        unsafe { std::env::set_var(name, off) };
        assert!(!sabotage_flag(name), "{off:?} must be disabled");
    }
    for on in ["1", "true"] {
        // SAFETY: single-threaded test setup, no concurrent env access.
        unsafe { std::env::set_var(name, on) };
        assert!(sabotage_flag(name), "{on:?} must be enabled");
    }
    // SAFETY: single-threaded test setup, no concurrent env access.
    unsafe { std::env::remove_var(name) };
    assert!(!sabotage_flag(name), "removed must be disabled");
}
