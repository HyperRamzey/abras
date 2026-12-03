//! Contract: the SOFA -> MagLS bridge ([`abras_core::magls::sofa_decoder`]).
//!
//! Builds the order-7 decoder from the HUTUBS pp1 measured SOFA (440
//! directions @ 44.1 kHz) and measures the decoded binaural response against
//! direct convolution with the measured HRIR at a fixed direction set, plus the
//! decoded ITD against the measured ITD at four lateral directions.
//!
//! Magnitude is gated twice: the median per-bin error (the broadband shape) and
//! the third-octave band error (the perceptually relevant level). The raw-bin
//! maximum is reported but not gated: a single bin inside a 60 dB null is not a
//! reconstruction failure for an order-7 decoder.
//!
//! ITD is compared in 300-1000 Hz, where the decoder is the exact complex LS
//! projection; above the 1.2-2.2 kHz MagLS cross-fade the phase is deliberately
//! magnitude-optimised, so a broadband envelope estimator would measure the
//! MagLS phase relaxation, not the bridge.
//!
//! `ABRAS_SABOTAGE_SOFA_NODE_ORDER=1` reverses the measured direction labels, so
//! every HRIR lands on the wrong quadrature node (a bypassed direction match).
//! The reconstruction gates must then fail.
//!
//! The fixture is the CC BY 4.0 HUTUBS pp1 set (1.8 MB), which is not vendored:
//! `~/.cache/abras-papers/validation/hutubs/pp1_HRIRs_measured_uncompressed.sofa`
//! (override with `ABRAS_SOFA_HRIR` or `ABRAS_SOFA_FIXTURE_ROOT`). The contract is
//! therefore `#[ignore]`d with that requirement as its name, so `cargo test`
//! without the external dataset stays green; run it explicitly with
//! `cargo test -p abras-core --test sofa_magls_contract -- --ignored`. Once
//! opted in, a missing fixture is a hard failure, never a skip.

use std::path::PathBuf;

use abras_core::fft::{Complex, FftPlan, irfft};
use abras_core::localization::{BinauralHrirSet, estimate_itd_seconds};
use abras_core::magls::{MagLsConfig, anchor_bins_with_cap, sofa_decoder};
use abras_core::sofa::read_sofa_file;
use abras_core::upmix::HoaBinauralRenderer;

const SAMPLE_RATE: u32 = 44_100;
/// Every 14th measured direction: 32 directions over the full sphere.
const DIRECTION_STRIDE: usize = 14;
const BAND_LO_HZ: f64 = 100.0;
const BAND_HI_HZ: f64 = 16_000.0;
/// Bins more than 60 dB below the direction's in-band peak are excluded: a
/// relative error inside a null is not a reconstruction failure.
const FLOOR_DB: f64 = -60.0;
/// Gate on the median per-(direction, ear) median absolute per-bin error.
const MEDIAN_GATE_DB: f64 = 3.0;
/// Gate on the median third-octave band level error.
const BAND_MEDIAN_GATE_DB: f64 = 1.0;
/// Gate on the worst third-octave band level error.
const BAND_MAX_GATE_DB: f64 = 16.0;
/// Gate on the decoded-vs-measured ITD in the phase-preserving band.
const ITD_GATE_US: f64 = 50.0;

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

fn pp1_measured_path() -> PathBuf {
    if let Some(path) = std::env::var_os("ABRAS_SOFA_HRIR") {
        return PathBuf::from(path);
    }
    let root = std::env::var_os("ABRAS_SOFA_FIXTURE_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME is set"))
                .join(".cache/abras-papers")
        });
    let path = root.join("validation/hutubs/pp1_HRIRs_measured_uncompressed.sofa");
    assert!(
        path.is_file(),
        "missing HUTUBS pp1 measured SOFA at {}: set ABRAS_SOFA_HRIR to the file or \
         ABRAS_SOFA_FIXTURE_ROOT to the fixture root",
        path.display()
    );
    path
}

fn az_el_deg(dir: [f64; 3]) -> (f64, f64) {
    let el = dir[2].clamp(-1.0, 1.0).asin().to_degrees();
    let az = dir[1].atan2(dir[0]).to_degrees();
    (az, el)
}

fn spectrum(ir: &[f64], plan: &FftPlan) -> Vec<Complex> {
    let n = plan.len();
    let mut padded = vec![0.0_f64; n];
    padded[..ir.len()].copy_from_slice(ir);
    let mut scratch = vec![Complex::ZERO; n];
    let mut bins = vec![Complex::ZERO; n / 2 + 1];
    plan.rfft(&padded, &mut scratch, &mut bins);
    bins
}

/// Third-octave band level errors `(error_db, centre_hz)` between the decoded
/// and measured spectra.
fn third_octave_errors(meas: &[Complex], dec: &[Complex], freqs: &[f64]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    let mut fc = 100.0_f64;
    while fc <= BAND_HI_HZ {
        let lo = fc * 2.0_f64.powf(-1.0 / 6.0);
        let hi = fc * 2.0_f64.powf(1.0 / 6.0);
        let mut p_meas = 0.0_f64;
        let mut p_dec = 0.0_f64;
        for (k, &f) in freqs.iter().enumerate() {
            if f >= lo && f < hi {
                p_meas += meas[k].norm_sq();
                p_dec += dec[k].norm_sq();
            }
        }
        if p_meas > 0.0 {
            out.push(((10.0 * (p_dec.max(1e-30) / p_meas).log10()).abs(), fc));
        }
        fc *= 2.0_f64.powf(1.0 / 3.0);
    }
    out
}

/// ITD in microseconds from the least-squares slope of the interaural phase
/// difference over `[lo_hz, hi_hz]`.
fn phase_slope_itd_us(
    hl: &[Complex],
    hr: &[Complex],
    freqs: &[f64],
    lo_hz: f64,
    hi_hz: f64,
) -> f64 {
    let mut fs = Vec::new();
    let mut ps = Vec::new();
    let mut prev = 0.0_f64;
    let mut first = true;
    for (k, &f) in freqs.iter().enumerate() {
        if f < lo_hz || f > hi_hz {
            continue;
        }
        let mut p = hl[k].mul(hr[k].conj()).arg();
        if first {
            first = false;
        } else {
            while p - prev > std::f64::consts::PI {
                p -= 2.0 * std::f64::consts::PI;
            }
            while p - prev < -std::f64::consts::PI {
                p += 2.0 * std::f64::consts::PI;
            }
        }
        prev = p;
        fs.push(f);
        ps.push(p);
    }
    let n = fs.len() as f64;
    if n < 3.0 {
        return 0.0;
    }
    let mf = fs.iter().sum::<f64>() / n;
    let mp = ps.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (&f, &p) in fs.iter().zip(&ps) {
        num += (f - mf) * (p - mp);
        den += (f - mf) * (f - mf);
    }
    -(num / den.max(1e-30)) / (2.0 * std::f64::consts::PI) * 1e6
}

fn nearest_direction(set: &BinauralHrirSet, az_deg: f64, el_deg: f64) -> usize {
    let (az, el) = (az_deg.to_radians(), el_deg.to_radians());
    let target = [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()];
    (0..set.len())
        .max_by(|&a, &b| {
            let da = set.directions[a][0] * target[0]
                + set.directions[a][1] * target[1]
                + set.directions[a][2] * target[2];
            let db = set.directions[b][0] * target[0]
                + set.directions[b][1] * target[1]
                + set.directions[b][2] * target[2];
            da.total_cmp(&db)
        })
        .expect("non-empty set")
}

#[test]
#[ignore = "requires HUTUBS pp1 measured SOFA"]
fn sofa_decoder_reconstructs_the_measured_hrtf_field() {
    let path = pp1_measured_path();
    let sofa = read_sofa_file(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(sofa.m, 440, "HUTUBS pp1 measured directions");
    assert_eq!(sofa.n, 256, "HUTUBS pp1 measured taps");
    assert!(
        (sofa.sampling_rate_hz - SAMPLE_RATE as f64).abs() < 1e-9,
        "HUTUBS pp1 sampling rate is {} Hz",
        sofa.sampling_rate_hz
    );
    let set = BinauralHrirSet::from_sofa(&sofa).expect("pp1 binaural HRIR set");

    let mut build_sofa = sofa.clone();
    if sabotage_flag("ABRAS_SABOTAGE_SOFA_NODE_ORDER") {
        // Wrong node ordering: the taps stay put but every direction label is
        // wrong, so each measured HRIR is mapped to the wrong nodes.
        build_sofa.source_position.reverse();
    }
    let cfg = MagLsConfig::production(0.35);
    let freqs = HoaBinauralRenderer::bin_frequencies(SAMPLE_RATE);
    let n_fft = 2 * (freqs.len() - 1);
    let decoder = sofa_decoder(&build_sofa, &freqs, &cfg).expect("build the SOFA MagLS decoder");
    assert_eq!(decoder.dec_l.len(), freqs.len(), "decoder bin count");
    assert_eq!(decoder.freqs.len(), freqs.len());

    let plan = FftPlan::new(n_fft);
    let floor = 10.0_f64.powf(FLOOR_DB / 20.0);
    let mut per_dir_median = Vec::new();
    let mut bin_errors: Vec<f64> = Vec::new();
    let mut band_errors: Vec<f64> = Vec::new();
    let mut worst_band = (0.0_f64, 0.0_f64, String::new());
    let mut max_err = 0.0_f64;
    let mut max_at = String::new();
    let mut n_pairs = 0usize;

    for i in (0..set.len()).step_by(DIRECTION_STRIDE) {
        let (az_deg, el_deg) = az_el_deg(set.directions[i]);
        let (hl, hr) = decoder.decode_direction(az_deg, el_deg);
        for (ear, ir, dec) in [("L", &set.left[i], &hl), ("R", &set.right[i], &hr)] {
            let meas = spectrum(ir, &plan);
            let band: Vec<usize> = (0..freqs.len())
                .filter(|&k| freqs[k] >= BAND_LO_HZ && freqs[k] <= BAND_HI_HZ)
                .collect();
            let peak = band
                .iter()
                .map(|&k| meas[k].norm())
                .fold(0.0_f64, f64::max)
                .max(1e-30);
            let mut errors: Vec<(f64, f64)> = Vec::with_capacity(band.len());
            for &k in &band {
                let m = meas[k].norm();
                if m <= peak * floor {
                    continue;
                }
                let d = dec[k].norm().max(1e-30);
                errors.push(((20.0 * (d / m).log10()).abs(), freqs[k]));
            }
            if errors.is_empty() {
                continue;
            }
            errors.sort_by(|a, b| a.0.total_cmp(&b.0));
            per_dir_median.push(errors[errors.len() / 2].0);
            bin_errors.extend(errors.iter().map(|&(e, _)| e));
            for &(e, f) in &errors {
                if e > max_err {
                    max_err = e;
                    max_at =
                        format!("az {az_deg:.0} deg, el {el_deg:.0} deg, ear {ear}, f = {f:.0} Hz");
                }
            }
            for (e, fc) in third_octave_errors(&meas, dec, &freqs) {
                band_errors.push(e);
                if e > worst_band.0 {
                    worst_band = (
                        e,
                        fc,
                        format!("az {az_deg:.0} deg, el {el_deg:.0} deg, ear {ear}"),
                    );
                }
            }
            n_pairs += 1;
        }
    }
    assert!(
        n_pairs >= 60,
        "expected 32 directions x 2 ears, got {n_pairs}"
    );
    per_dir_median.sort_by(f64::total_cmp);
    let median_db = per_dir_median[per_dir_median.len() / 2];
    bin_errors.sort_by(f64::total_cmp);
    band_errors.sort_by(f64::total_cmp);
    let pct = |v: &[f64], q: f64| v[((v.len() - 1) as f64 * q) as usize];
    let band_median_db = pct(&band_errors, 0.5);
    let band_max_db = *band_errors.last().expect("band errors");

    // ITD: decoded vs measured at four lateral directions at ear height, in the
    // band where the decoder is the exact complex LS projection.
    let mut max_itd_us = 0.0_f64;
    let mut itd_lines = Vec::new();
    for (az, el) in [(90.0, 0.0), (270.0, 0.0), (60.0, 0.0), (300.0, 0.0)] {
        let i = nearest_direction(&set, az, el);
        let (az_deg, el_deg) = az_el_deg(set.directions[i]);
        let (hl, hr) = decoder.decode_direction(az_deg, el_deg);
        let ml = spectrum(&set.left[i], &plan);
        let mr = spectrum(&set.right[i], &plan);
        let meas_ps = phase_slope_itd_us(&ml, &mr, &freqs, 300.0, 1_000.0);
        let dec_ps = phase_slope_itd_us(&hl, &hr, &freqs, 300.0, 1_000.0);
        let diff_us = (dec_ps - meas_ps).abs();
        max_itd_us = max_itd_us.max(diff_us);
        let meas_env = estimate_itd_seconds(&set.left[i], &set.right[i], set.sample_rate_hz)
            .expect("measured envelope ITD");
        let dec_env = estimate_itd_seconds(&irfft(&hl), &irfft(&hr), set.sample_rate_hz)
            .expect("decoded envelope ITD");
        itd_lines.push(format!(
            "az {az_deg:.0} deg: phase-slope measured {meas_ps:.0} us, decoded {dec_ps:.0} us; \
             broadband envelope {:.0} us / {:.0} us",
            meas_env * 1e6,
            dec_env * 1e6
        ));
    }
    for line in &itd_lines {
        eprintln!("sofa magls ITD {line}");
    }
    eprintln!(
        "sofa magls: 440 dirs @ {SAMPLE_RATE} Hz, order 7, {} bins, {} anchors, \
         {n_pairs} direction/ear pairs, {BAND_LO_HZ:.0}-{BAND_HI_HZ:.0} Hz (floor {FLOOR_DB:.0} dB)",
        decoder.dec_l.len(),
        anchor_bins_with_cap(&freqs, cfg.anchor_spacing_cap_hz).len(),
    );
    eprintln!(
        "sofa magls per-bin: median {median_db:.2} dB (gate {MEDIAN_GATE_DB:.1}), \
         p90 {:.2}, p99 {:.2}, max {max_err:.2} dB at {max_at} (not gated: single-bin null)",
        pct(&bin_errors, 0.90),
        pct(&bin_errors, 0.99),
    );
    eprintln!(
        "sofa magls third-octave: median {band_median_db:.2} dB (gate {BAND_MEDIAN_GATE_DB:.1}), \
         max {band_max_db:.2} dB (gate {BAND_MAX_GATE_DB:.1}) at {:.0} Hz, {}",
        worst_band.1, worst_band.2
    );
    eprintln!(
        "sofa magls ITD (300-1000 Hz phase slope): max |d| {max_itd_us:.0} us \
         (gate {ITD_GATE_US:.0})"
    );

    assert!(
        median_db < MEDIAN_GATE_DB,
        "median per-bin reconstruction error {median_db:.2} dB >= {MEDIAN_GATE_DB:.1} dB"
    );
    assert!(
        band_median_db < BAND_MEDIAN_GATE_DB,
        "median third-octave error {band_median_db:.2} dB >= {BAND_MEDIAN_GATE_DB:.1} dB"
    );
    assert!(
        band_max_db < BAND_MAX_GATE_DB,
        "max third-octave error {band_max_db:.2} dB >= {BAND_MAX_GATE_DB:.1} dB at {:.0} Hz, {}",
        worst_band.1,
        worst_band.2
    );
    assert!(
        max_itd_us < ITD_GATE_US,
        "decoded ITD deviates by {max_itd_us:.0} us >= {ITD_GATE_US:.0} us"
    );
}

/// Sabotage switches are affirmative-only: a gate matrix that exports every
/// flag as `0`, `false`, or empty must not perturb the contract. Runs without
/// the external SOFA fixture, unlike the measurement test above.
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
    let name = "ABRAS_SABOTAGE_TEST_SOFA_NODE_ORDER_SEMANTICS";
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
