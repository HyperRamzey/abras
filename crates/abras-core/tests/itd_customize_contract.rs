//! Contract for `customize_sofa_itd` / `scale_hrir_itd`.
//!
//! The fixture puts one compact 1 kHz burst in both ears of three directions;
//! the two lateral directions delay one ear by an exact integer 33 samples
//! (687.5 us at 48 kHz), so the production estimator measures exactly 33
//! samples and an effective-radius ratio of 1.2 (87.5 mm -> 105 mm) must
//! reconstruct a 39.6-sample (825.0 us) ITD.
//!
//! The burst is a Gaussian centred 20 samples into a 48-tap window
//! (sigma = 4 samples), so both window ends are effectively zero: the
//! repository's envelope estimator returns the exact integer lag, and the
//! spectrum at Nyquist is 1.9e-8 of the peak, so the separate Nyquist-bin
//! treatment of a real fractional delay cannot contaminate the magnitude
//! assertion.
//!
//! The invariant has two halves: the ITD scales by the ratio (checked with the
//! production integer-lag estimator and with an independent low-frequency
//! phase-slope oracle, which is sub-sample accurate on this shared-filter
//! fixture), and the pinna magnitude spectrum is untouched. Both consumers,
//! `MeasuredSubject::from_sofa` and `BinauralHrirSet::from_sofa`, must keep
//! working on the customized set, and the SOFA write/read round-trip must stay
//! bit-exact.
//!
//! The production path applies the signed ITD as a symmetric causal pre-delay:
//! both ears carry `t0 = max(32, ratio*|itd|/2 + 8)` samples and the scaled ITD
//! is split evenly around it, so the leading ear is no longer pinned at sample 0
//! and the fractional-delay interpolation wrap stays out of the IR tail.
//!
//! Sabotage (each must turn this file red; unset, empty, `0`, or `false` is green — a gate
//! matrix exporting every sabotage switch as a disabled spelling must not perturb the run),
//! stating exactly what each mode perturbs:
//!   ABRAS_SABOTAGE_ITD=spectrum  perturbs MAGNITUDE only: scales the pinna spectrum and
//!                               leaves the delays alone
//!   ABRAS_SABOTAGE_ITD=round     perturbs DELAY QUANTIZATION only: rounds the fractional
//!                               scaled delay to whole samples
//!   ABRAS_SABOTAGE_ITD=sign      perturbs CHANNEL ORDER only: delays the leading ear instead
//!                               of the lagging one
//!   ABRAS_SABOTAGE_ITD=raw       perturbs ITD AND PHASE: adds the scaled delay to the
//!                               lagging ear's raw IR on top of its existing onset gap, so
//!                               the measured ITD becomes itd + ratio*itd (33 -> 73 samples
//!                               on the fixture) and the minimum-phase step is skipped
//!   ABRAS_SABOTAGE_ITD=raw_preserve  perturbs PHASE only: delays both raw IRs causally,
//!                               adding just |itd|*(ratio - 1) to the lagging ear, so the
//!                               scaled ITD is preserved and only the minimum-phase
//!                               decomposition is skipped
//!   ABRAS_SABOTAGE_ITD_ONE_SIDED=1  restore the pre-fix one-sided anchor (read by
//!                                  the library in `scale_hrir_itd`)

use abras_core::fft::{self, Complex, FftPlan};
use abras_core::hrtf_dataset::MeasuredSubject;
use abras_core::localization::{BinauralHrirSet, estimate_itd_seconds};
use abras_core::sofa::{
    PositionMetadata, SimpleFreeFieldHrir, SofaMetadata, customize_sofa_itd, read_sofa_bytes,
    scale_hrir_itd, write_sofa_bytes,
};

const SR: f64 = 48_000.0;
const N: usize = 256;
const FFT_LEN: usize = 512;
const BASE_LEN: usize = 48;
const DELAY_SAMPLES: usize = 33;
const R_EFF_SOURCE_M: f64 = 0.0875;
const R_EFF_TARGET_M: f64 = 0.105;
const RATIO: f64 = R_EFF_TARGET_M / R_EFF_SOURCE_M;
const EXPECTED_ITD_SAMPLES: f64 = 39.6;
/// The phase-slope oracle must resolve better than the integer estimator so a
/// rounded fractional delay (39.6 -> 40, a 1.01% error) is caught.
const ITD_TOLERANCE_FRACTION: f64 = 0.005;
/// Upper bound on the normalized distance between a customized IR and the best delayed copy
/// of its own minimum-phase reconstruction. The production path is minimum phase + a pure
/// delay by construction, so its only residual is the `N`-sample truncation of the delayed
/// min-phase response — the same leakage the magnitude contract bounds at 1e-6 per spectral
/// bin, measured at 1.2e-6 in this time-domain norm (the extra decade covers the bins below
/// the 1e-3 magnitude gate that the spectral bound skips). Delaying the raw burst instead
/// scores 6.2e-2, four orders above this bound.
const MIN_PHASE_RESIDUAL_BOUND: f64 = 1e-5;

fn base_burst() -> Vec<f64> {
    (0..BASE_LEN)
        .map(|i| {
            let t = i as f64;
            let envelope = (-0.5 * ((t - 20.0) / 4.0).powi(2)).exp();
            envelope * (std::f64::consts::TAU * 1_000.0 * t / SR).sin()
        })
        .collect()
}

/// Place the burst at an integer delay inside the `N`-tap window.
fn placed(burst: &[f64], delay: usize) -> Vec<f64> {
    let mut out = vec![0.0; N];
    out[delay..delay + burst.len()].copy_from_slice(burst);
    out
}

fn fixture() -> SimpleFreeFieldHrir {
    let burst = base_burst();
    let mut ir = Vec::with_capacity(3 * 2 * N);
    // Direction 0: left ear lags by 33 samples (positive ITD).
    ir.extend_from_slice(&placed(&burst, DELAY_SAMPLES));
    ir.extend_from_slice(&placed(&burst, 0));
    // Direction 1: frontal, no ITD.
    ir.extend_from_slice(&placed(&burst, 0));
    ir.extend_from_slice(&placed(&burst, 0));
    // Direction 2: right ear lags by 33 samples (negative ITD).
    ir.extend_from_slice(&placed(&burst, 0));
    ir.extend_from_slice(&placed(&burst, DELAY_SAMPLES));
    SimpleFreeFieldHrir {
        metadata: SofaMetadata {
            title: "itd-customize-contract".to_string(),
            listener_short_name: "synthetic".to_string(),
            ..SofaMetadata::default()
        },
        m: 3,
        r: 2,
        n: N,
        sampling_rate_hz: SR,
        ir,
        delay_samples: vec![0.0; 6],
        source_position: vec![[-60.0, 0.0, 1.0], [0.0, 0.0, 1.0], [60.0, 0.0, 1.0]],
        receiver_position: vec![[0.0, 0.0875, 0.0], [0.0, -0.0875, 0.0]],
        listener_position: vec![[0.0, 0.0, 0.0]],
        listener_view: vec![[1.0, 0.0, 0.0]],
        listener_up: vec![[0.0, 0.0, 1.0]],
        source_view: None,
        source_up: None,
        emitter_position: None,
        position_metadata: PositionMetadata::default(),
        normalization: None,
    }
}

fn measured_itds(sofa: &SimpleFreeFieldHrir) -> Vec<f64> {
    (0..sofa.m)
        .map(|m| {
            let left = sofa.response(m, 0).expect("left receiver");
            let right = sofa.response(m, 1).expect("right receiver");
            estimate_itd_seconds(left, right, sofa.sampling_rate_hz).expect("ITD estimate")
                * sofa.sampling_rate_hz
        })
        .collect()
}

fn padded_bins(ear: &[f64]) -> Vec<Complex> {
    let mut padded = vec![0.0; FFT_LEN];
    padded[..ear.len()].copy_from_slice(ear);
    fft::rfft(&padded)
}

fn min_phase_bins(ear: &[f64]) -> Vec<Complex> {
    let plan = FftPlan::new(FFT_LEN);
    let magnitude: Vec<f64> = padded_bins(ear).iter().map(|bin| bin.norm()).collect();
    fft::minimum_phase_spectrum(&magnitude, &plan)
}

fn synthesize(bins: &[Complex]) -> Vec<f64> {
    let plan = FftPlan::new(FFT_LEN);
    let mut scratch = vec![Complex::ZERO; FFT_LEN];
    let mut out = vec![0.0; FFT_LEN];
    plan.irfft(bins, &mut scratch, &mut out);
    out.truncate(N);
    out
}

fn delayed_bins(bins: &[Complex], delay_samples: f64) -> Vec<Complex> {
    delayed_bins_at(bins, delay_samples, FFT_LEN)
}

fn delayed_bins_at(bins: &[Complex], delay_samples: f64, fft_len: usize) -> Vec<Complex> {
    let step = -std::f64::consts::TAU * delay_samples / fft_len as f64;
    bins.iter()
        .enumerate()
        .map(|(k, bin)| {
            let phase = step * k as f64;
            bin.mul(Complex::new(phase.cos(), phase.sin()))
        })
        .collect()
}

fn min_phase_bins_at(ear: &[f64], fft_len: usize) -> Vec<Complex> {
    let plan = FftPlan::new(fft_len);
    let mut padded = vec![0.0_f64; fft_len];
    padded[..ear.len()].copy_from_slice(ear);
    let mut scratch = vec![Complex::ZERO; fft_len];
    let mut bins = vec![Complex::ZERO; fft_len / 2 + 1];
    plan.rfft(&padded, &mut scratch, &mut bins);
    let magnitude: Vec<f64> = bins.iter().map(|bin| bin.norm()).collect();
    fft::minimum_phase_spectrum(&magnitude, &plan)
}

fn synthesize_at(bins: &[Complex], fft_len: usize, out_len: usize) -> Vec<f64> {
    let plan = FftPlan::new(fft_len);
    let mut scratch = vec![Complex::ZERO; fft_len];
    let mut out = vec![0.0_f64; fft_len];
    plan.irfft(bins, &mut scratch, &mut out);
    out.truncate(out_len);
    out
}

/// Pre-fix `scale_hrir_itd` (one-sided anchor): the leading ear is pinned at
/// sample 0 and only the lagging ear is delayed. Reproduced here so the tail
/// metric can name the value the symmetric pre-delay replaced.
fn old_one_sided_scale(left: &[f64], right: &[f64], ratio: f64) -> (Vec<f64>, Vec<f64>) {
    let n = left.len();
    let itd = estimate_itd_seconds(left, right, SR).expect("ITD estimate") * SR;
    let delay = ratio * itd.abs();
    let fft_len = (n + delay.ceil() as usize + 1).next_power_of_two().max(2);
    let mut left_spec = min_phase_bins_at(left, fft_len);
    let mut right_spec = min_phase_bins_at(right, fft_len);
    if itd > 0.0 {
        left_spec = delayed_bins_at(&left_spec, delay, fft_len);
    } else if itd < 0.0 {
        right_spec = delayed_bins_at(&right_spec, delay, fft_len);
    }
    (
        synthesize_at(&left_spec, fft_len, n),
        synthesize_at(&right_spec, fft_len, n),
    )
}

/// Near-zero-azimuth pair with a 1-sample measured ITD (`ratio = 1.2` then
/// gives a 1.2-sample fractional scaled ITD). The `n = 250` window is chosen so
/// the pre-fix fft_len is exactly 256 samples, only six longer than the IR: the
/// periodic wrap of the fractional-delay interpolation lands in the retained
/// tail. The symmetric pre-delay forces the next power of two (512).
fn near_zero_itd_pair(n: usize) -> (Vec<f64>, Vec<f64>) {
    let burst = base_burst();
    let mut left = vec![0.0; n];
    left[1..1 + burst.len()].copy_from_slice(&burst);
    let mut right = vec![0.0; n];
    right[..burst.len()].copy_from_slice(&burst);
    (left, right)
}

fn tail_energy(ir: &[f64]) -> f64 {
    ir[ir.len() - 8..]
        .iter()
        .map(|sample| sample * sample)
        .sum()
}

fn sabotage_mode() -> Option<String> {
    match std::env::var("ABRAS_SABOTAGE_ITD") {
        // `0`, `false`, and empty are the disabled spellings a gate or
        // profiling matrix exports; they must be inert, not an unknown mode.
        Ok(value) if !value.is_empty() && value != "0" && value != "false" => Some(value),
        _ => None,
    }
}

/// Wrong path 1: scale the pinna magnitude and leave the delays alone.
fn spectrum_only_pair(left: &[f64], right: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let scaled: Vec<Complex> = padded_bins(left)
        .iter()
        .map(|bin| bin.scale(RATIO))
        .collect();
    (synthesize(&scaled), right.to_vec())
}

/// Wrong path 2: quantize the fractional delay to whole samples.
fn rounded_pair(left: &[f64], right: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let itd = estimate_itd_seconds(left, right, SR).expect("ITD estimate") * SR;
    let delay = (RATIO * itd.abs()).round();
    min_phase_pair(left, right, itd, delay)
}

/// Wrong path 3b: delay the raw IRs, skipping the minimum-phase decomposition, while
/// keeping the scaled ITD. Each raw IR already carries its measured onset gap, so only the
/// *difference* `|itd| * (RATIO - 1)` is added to the lagging ear; both ears are shifted
/// causally by `t0 >= 32`. The measured ITD is therefore the same as the production path's
/// and only the response shape (minimum phase vs raw) differs — this isolates the
/// minimum-phase step from the ITD scaling.
fn raw_preserve_pair(left: &[f64], right: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let itd = estimate_itd_seconds(left, right, SR).expect("ITD estimate") * SR;
    let extra = itd.abs() * (RATIO - 1.0);
    let t0 = 32.0_f64.max(extra.ceil() + 8.0);
    let (extra_left, extra_right) = if itd > 0.0 {
        (extra, 0.0)
    } else if itd < 0.0 {
        (0.0, extra)
    } else {
        (0.0, 0.0)
    };
    (
        synthesize(&delayed_bins(&padded_bins(left), t0 + extra_left)),
        synthesize(&delayed_bins(&padded_bins(right), t0 + extra_right)),
    )
}

/// Wrong path 3: delay the raw IRs, skipping the minimum-phase decomposition.
fn raw_delay_pair(left: &[f64], right: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let itd = estimate_itd_seconds(left, right, SR).expect("ITD estimate") * SR;
    let delay = RATIO * itd.abs();
    if itd > 0.0 {
        (
            synthesize(&delayed_bins(&padded_bins(left), delay)),
            right.to_vec(),
        )
    } else if itd < 0.0 {
        (
            left.to_vec(),
            synthesize(&delayed_bins(&padded_bins(right), delay)),
        )
    } else {
        (left.to_vec(), right.to_vec())
    }
}

fn min_phase_pair(
    left: &[f64],
    right: &[f64],
    itd_samples: f64,
    delay_samples: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut left_spec = min_phase_bins(left);
    let mut right_spec = min_phase_bins(right);
    if itd_samples > 0.0 {
        left_spec = delayed_bins(&left_spec, delay_samples);
    } else if itd_samples < 0.0 {
        right_spec = delayed_bins(&right_spec, delay_samples);
    }
    (synthesize(&left_spec), synthesize(&right_spec))
}

fn apply_customization_or_sabotage(sofa: &mut SimpleFreeFieldHrir) {
    match sabotage_mode().as_deref() {
        None => customize_sofa_itd(sofa, R_EFF_TARGET_M, R_EFF_SOURCE_M).expect("customize"),
        Some(mode) => {
            for chunk in sofa.ir.chunks_mut(2 * N) {
                let (left, right) = chunk.split_at_mut(N);
                let (left_out, right_out) = match mode {
                    "spectrum" => spectrum_only_pair(left, right),
                    "round" => rounded_pair(left, right),
                    "sign" => {
                        let (l, r) = scale_hrir_itd(left, right, SR, RATIO).expect("scale");
                        (r, l)
                    }
                    "raw" => raw_delay_pair(left, right),
                    "raw_preserve" => raw_preserve_pair(left, right),
                    other => panic!("unknown ABRAS_SABOTAGE_ITD={other}"),
                };
                left.copy_from_slice(&left_out);
                right.copy_from_slice(&right_out);
            }
        }
    }
}

/// Sub-sample ITD from the slope of the cross-spectrum phase below 1.5 kHz.
/// Valid because both ears of the synthetic fixture share one filter, so the
/// cross-spectrum phase is the pure delay's phase ramp.
fn phase_slope_itd_samples(left: &[f64], right: &[f64]) -> f64 {
    let left_bins = fft::rfft(left);
    let right_bins = fft::rfft(right);
    let k_max = ((1_500.0 * left.len() as f64 / SR).floor() as usize).min(left.len() / 2);
    let mut frequencies = Vec::with_capacity(k_max);
    let mut phases = Vec::with_capacity(k_max);
    let mut accumulated = 0.0;
    let mut previous: Option<f64> = None;
    for (k, (left_bin, right_bin)) in left_bins
        .iter()
        .zip(&right_bins)
        .enumerate()
        .take(k_max + 1)
    {
        if k == 0 {
            continue;
        }
        let raw = left_bin.mul(right_bin.conj()).arg();
        let delta = match previous {
            Some(prev) => {
                let mut delta = raw - prev;
                while delta > std::f64::consts::PI {
                    delta -= std::f64::consts::TAU;
                }
                while delta < -std::f64::consts::PI {
                    delta += std::f64::consts::TAU;
                }
                delta
            }
            None => raw,
        };
        accumulated += delta;
        previous = Some(raw);
        frequencies.push(std::f64::consts::TAU * k as f64 / left.len() as f64);
        phases.push(accumulated);
    }
    let count = frequencies.len() as f64;
    let frequency_mean = frequencies.iter().sum::<f64>() / count;
    let phase_mean = phases.iter().sum::<f64>() / count;
    let numerator: f64 = frequencies
        .iter()
        .zip(&phases)
        .map(|(frequency, phase)| (frequency - frequency_mean) * (phase - phase_mean))
        .sum();
    let denominator: f64 = frequencies
        .iter()
        .map(|frequency| (frequency - frequency_mean) * (frequency - frequency_mean))
        .sum();
    -(numerator / denominator)
}

/// Normalized distance between an IR and the best delayed copy of its own minimum-phase
/// reconstruction: `||ir - delay(minphase(|IR|), d)|| / ||ir||`, with the sub-sample delay
/// `d` from the phase-slope oracle (valid here because the two share their magnitude). A
/// response produced by minimum-phase + pure delay scores ~0; a delayed raw symmetric burst
/// does not, because its phase is not the Hilbert phase of its log-magnitude.
fn min_phase_residual(ir: &[f64]) -> f64 {
    let min_phase = synthesize(&min_phase_bins(ir));
    let shift = -phase_slope_itd_samples(&min_phase, ir);
    let aligned = synthesize(&delayed_bins(&padded_bins(&min_phase), shift));
    let error: f64 = ir
        .iter()
        .zip(&aligned)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let norm: f64 = ir.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm <= 0.0 {
        return 1.0;
    }
    error / norm
}

fn max_relative_magnitude_delta(original: &[f64], customized: &[f64]) -> f64 {
    let original_bins = padded_bins(original);
    let customized_bins = padded_bins(customized);
    let peak = original_bins
        .iter()
        .map(|bin| bin.norm())
        .fold(0.0_f64, f64::max);
    let mut worst = 0.0_f64;
    for (before, after) in original_bins.iter().zip(&customized_bins) {
        let magnitude = before.norm();
        if magnitude <= peak * 1e-3 {
            continue;
        }
        worst = worst.max((magnitude - after.norm()).abs() / magnitude);
    }
    worst
}

#[test]
fn itd_scales_by_the_effective_radius_ratio() {
    assert!((RATIO - 1.2).abs() < 1e-12, "radius ratio {RATIO}");

    let mut sofa = fixture();
    let before = measured_itds(&sofa);
    assert!(
        (before[0] - DELAY_SAMPLES as f64).abs() < 1e-9,
        "fixture positive ITD must be {DELAY_SAMPLES} samples, got {}",
        before[0]
    );
    assert!(
        before[1].abs() < 1e-9,
        "fixture frontal ITD must be zero, got {}",
        before[1]
    );
    assert!(
        (before[2] + DELAY_SAMPLES as f64).abs() < 1e-9,
        "fixture negative ITD must be -{DELAY_SAMPLES} samples, got {}",
        before[2]
    );

    apply_customization_or_sabotage(&mut sofa);

    if sabotage_mode().is_none() {
        assert!(
            sofa.metadata.history.contains("customize_sofa_itd"),
            "History tag missing: {:?}",
            sofa.metadata.history
        );
    }

    let after = measured_itds(&sofa);
    for (m, (before_m, after_m)) in before.iter().zip(&after).enumerate() {
        let expected = RATIO * before_m;
        assert!(
            (after_m - expected).abs() <= 1.0,
            "direction {m}: estimator ITD {after_m} samples, expected {expected}"
        );
    }

    let slope_positive =
        phase_slope_itd_samples(sofa.response(0, 0).unwrap(), sofa.response(0, 1).unwrap());
    let slope_negative =
        phase_slope_itd_samples(sofa.response(2, 0).unwrap(), sofa.response(2, 1).unwrap());
    eprintln!("estimator ITD samples: before {before:?}, after {after:?}");
    eprintln!(
        "phase-slope ITD: +{slope_positive:.6} / {slope_negative:.6} samples, expected ±{EXPECTED_ITD_SAMPLES}"
    );
    let tolerance = EXPECTED_ITD_SAMPLES * ITD_TOLERANCE_FRACTION;
    assert!(
        (slope_positive - EXPECTED_ITD_SAMPLES).abs() <= tolerance,
        "positive phase-slope ITD {slope_positive} samples, expected {EXPECTED_ITD_SAMPLES} ±{tolerance}"
    );
    assert!(
        (slope_negative + EXPECTED_ITD_SAMPLES).abs() <= tolerance,
        "negative phase-slope ITD {slope_negative} samples, expected -{EXPECTED_ITD_SAMPLES} ±{tolerance}"
    );

    assert_eq!((sofa.m, sofa.r, sofa.n), (3, 2, N), "dimensions changed");
    assert!(
        sofa.delay_samples.iter().all(|delay| *delay == 0.0),
        "Data.Delay must stay zero: {:?}",
        sofa.delay_samples
    );
    sofa.validate().expect("validate after customization");
}

/// The pinna magnitude is a phase-operation invariant: the ITD customization may
/// delay and phase-shift, never rescale the spectrum. Sabotage:
/// `ABRAS_SABOTAGE_ITD=spectrum` scales the pinna spectrum by `RATIO`, so the
/// measured delta jumps to ~0.2 and this assertion must fail.
#[test]
fn pinna_magnitude_and_dimensions_are_preserved() {
    let original = fixture();
    let mut customized = original.clone();
    apply_customization_or_sabotage(&mut customized);

    assert_eq!(
        (customized.m, customized.r, customized.n),
        (original.m, original.r, original.n),
        "dimensions must not change"
    );
    assert!(customized.delay_samples.iter().all(|delay| *delay == 0.0));
    customized.validate().expect("validate");

    let mut worst = 0.0_f64;
    for m in 0..original.m {
        for r in 0..original.r {
            let before = original.response(m, r).expect("original response");
            let after = customized.response(m, r).expect("customized response");
            worst = worst.max(max_relative_magnitude_delta(before, after));
        }
    }
    eprintln!("max relative magnitude delta: {worst:.3e}");
    assert!(
        worst < 1e-6,
        "pinna magnitude changed by {worst:.3e}; the truncation residual bound is 1e-6"
    );
}

/// The minimum-phase step is a phase operation, and that is how it must be asserted: on this
/// narrowband fixture the energy-shape metrics do not separate the paths (measured pre-onset
/// fraction 1.19e-2 minimum-phase vs 1.86e-2 raw, pre-peak 0.48 vs 0.52 — the minimum-phase
/// IR is compact, not a front spike). The definitional observable does separate them: a
/// response produced as minimum phase + pure delay equals the best delayed copy of its own
/// minimum-phase reconstruction, while a delayed raw burst does not.
///
/// This test honours only `ABRAS_SABOTAGE_ITD=raw_preserve`; the other modes fall through to
/// the production path here, so `raw`'s separate ITD failure is not conflated with this
/// assertion. Under `raw_preserve` it must go red on the residual (with the measured value),
/// while the magnitude delta stays within the existing 1e-6 residual bound: a pure delay
/// changes phase only.
#[test]
fn minimum_phase_step_leaves_a_minimum_phase_response() {
    let original = fixture();
    let mut customized = original.clone();
    if sabotage_mode().as_deref() == Some("raw_preserve") {
        for chunk in customized.ir.chunks_mut(2 * N) {
            let (left, right) = chunk.split_at_mut(N);
            let (left_out, right_out) = raw_preserve_pair(left, right);
            left.copy_from_slice(&left_out);
            right.copy_from_slice(&right_out);
        }
    } else {
        customize_sofa_itd(&mut customized, R_EFF_TARGET_M, R_EFF_SOURCE_M).expect("customize");
    }

    let mut worst = (0.0_f64, 0usize, 0usize);
    for m in 0..customized.m {
        for r in 0..customized.r {
            let before = original.response(m, r).expect("original response");
            let after = customized.response(m, r).expect("customized response");

            let delta = max_relative_magnitude_delta(before, after);
            assert!(
                delta < 1e-6,
                "m={m} r={r}: a pure delay must not change the pinna magnitude, delta {delta:.3e}"
            );

            let residual = min_phase_residual(after);
            eprintln!("m={m} r={r}: minimum-phase residual fraction {residual:.6e}");
            if residual > worst.0 {
                worst = (residual, m, r);
            }
        }
    }

    assert!(
        worst.0 < MIN_PHASE_RESIDUAL_BOUND,
        "m={} r={}: minimum-phase residual fraction {:.6e} exceeds {:.0e}; the response is a \
         delayed raw IR, not minimum-phase processing",
        worst.1,
        worst.2,
        worst.0,
        MIN_PHASE_RESIDUAL_BOUND
    );
}

#[test]
fn consumers_accept_the_customized_set() {
    let mut sofa = fixture();
    customize_sofa_itd(&mut sofa, R_EFF_TARGET_M, R_EFF_SOURCE_M).expect("customize");

    let subject = MeasuredSubject::from_sofa(&sofa, 0, 1).expect("MeasuredSubject::from_sofa");
    assert_eq!(subject.sample_rate, SR as u32);
    assert_eq!(subject.left_hrirs.len(), sofa.m);
    assert_eq!(
        subject.left_hrirs[0].len(),
        N,
        "Data.Delay must add no shift"
    );

    let set = BinauralHrirSet::from_sofa(&sofa).expect("BinauralHrirSet::from_sofa");
    assert_eq!(set.len(), sofa.m);
    let itd =
        estimate_itd_seconds(&set.left[0], &set.right[0], set.sample_rate_hz).expect("ITD") * SR;
    assert!(
        (itd - EXPECTED_ITD_SAMPLES).abs() <= 1.0,
        "consumer ITD {itd} samples, expected {EXPECTED_ITD_SAMPLES}"
    );
}

#[test]
fn write_read_roundtrip_is_bit_exact() {
    let mut sofa = fixture();
    customize_sofa_itd(&mut sofa, R_EFF_TARGET_M, R_EFF_SOURCE_M).expect("customize");
    let bytes = write_sofa_bytes(&sofa).expect("write SOFA");
    let got = read_sofa_bytes(&bytes).expect("read SOFA");
    assert_eq!((got.m, got.r, got.n), (sofa.m, sofa.r, sofa.n));
    assert_eq!(got.ir.len(), sofa.ir.len());
    for (index, (before, after)) in got.ir.iter().zip(&sofa.ir).enumerate() {
        assert_eq!(before.to_bits(), after.to_bits(), "Data.IR[{index}]");
    }
    assert!(got.delay_samples.iter().all(|delay| *delay == 0.0));
    assert_eq!(got.metadata.history, sofa.metadata.history);
    assert_eq!(got.metadata.title, sofa.metadata.title);
}

#[test]
fn refusals_name_the_problem() {
    let mut mono = fixture();
    let mut ir = Vec::new();
    for m in 0..mono.m {
        ir.extend_from_slice(mono.response(m, 0).expect("left receiver"));
    }
    mono.r = 1;
    mono.ir = ir;
    mono.delay_samples = vec![0.0; mono.m];
    mono.receiver_position.truncate(1);
    let error = customize_sofa_itd(&mut mono, R_EFF_TARGET_M, R_EFF_SOURCE_M).unwrap_err();
    assert!(error.to_string().contains("two receivers"), "{error}");

    let mut delayed = fixture();
    delayed.delay_samples[0] = 0.5;
    let error = customize_sofa_itd(&mut delayed, R_EFF_TARGET_M, R_EFF_SOURCE_M).unwrap_err();
    assert!(error.to_string().contains("Data.Delay"), "{error}");

    let error = customize_sofa_itd(&mut fixture(), 0.0, R_EFF_SOURCE_M).unwrap_err();
    assert!(error.to_string().contains("target"), "{error}");

    let error = customize_sofa_itd(&mut fixture(), R_EFF_TARGET_M, 0.0).unwrap_err();
    assert!(error.to_string().contains("source"), "{error}");

    let error = customize_sofa_itd(&mut fixture(), 0.2, R_EFF_SOURCE_M).unwrap_err();
    assert!(error.to_string().contains("ratio"), "{error}");

    let error = scale_hrir_itd(&[1.0; 8], &[1.0; 7], SR, 1.0).unwrap_err();
    assert!(
        error.to_string().contains("equal non-zero lengths"),
        "{error}"
    );

    let error = scale_hrir_itd(&[1.0; 8], &[1.0; 8], SR, 3.0).unwrap_err();
    assert!(error.to_string().contains("ratio"), "{error}");

    let mut not_finite = vec![0.0; 8];
    not_finite[3] = f64::NAN;
    let error = scale_hrir_itd(&not_finite, &[0.0; 8], SR, 1.0).unwrap_err();
    assert!(error.to_string().contains("not finite"), "{error}");
}

fn peak_index(ir: &[f64]) -> usize {
    ir.iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(index, _)| index)
        .expect("non-empty IR")
}

fn peak_abs(ir: &[f64]) -> f64 {
    ir.iter().map(|sample| sample.abs()).fold(0.0, f64::max)
}

/// The leading ear (right at +60 deg, where the left ear lags by 33 samples)
/// must no longer be pinned to sample 0: the symmetric pre-delay moves it to
/// `t0 - ratio*|itd|/2 = 12.2` samples, while the pre-fix one-sided anchor left
/// it at the start of the IR.
#[test]
fn leading_ear_is_not_pinned_to_sample_zero() {
    let ratio = RATIO;
    let original = fixture();
    let mut sofa = original.clone();
    customize_sofa_itd(&mut sofa, R_EFF_TARGET_M, R_EFF_SOURCE_M).expect("customize");
    let leading = sofa.response(0, 1).expect("right ear");

    let expected_delay = 32.0 - 0.5 * ratio * DELAY_SAMPLES as f64;
    assert!(
        (expected_delay - 12.2).abs() < 1e-12,
        "fixture expectation moved: {expected_delay}"
    );
    let guard = 8.0;
    let peak = peak_index(leading);
    assert!(
        peak as f64 >= guard,
        "leading-ear peak {peak} violates the 8-sample pre-delay headroom"
    );
    assert!(
        peak as f64 <= expected_delay + BASE_LEN as f64,
        "leading-ear peak {peak} outside the pre-delay window at {expected_delay:.2}"
    );
    assert!(
        leading[0].abs() < 0.25 * peak_abs(leading),
        "leading ear is still anchored at sample 0: {} vs peak {}",
        leading[0].abs(),
        peak_abs(leading)
    );

    let (_, old_right) = old_one_sided_scale(
        original.response(0, 0).expect("left ear"),
        original.response(0, 1).expect("right ear"),
        ratio,
    );
    let old_peak = peak_index(&old_right);
    assert!(
        peak > old_peak + 4,
        "symmetric leading-ear peak {peak} did not move past the pre-fix peak {old_peak}"
    );
}

/// A fractional near-zero-azimuth ITD must not leave the phase-ramp wrap in the
/// last samples of the retained IR. On `n = 250` the pre-fix one-sided path
/// picks a 256-sample FFT, so the periodic wrap lands in the tail; the symmetric
/// pre-delay lengthens the FFT to 512 and the tail drops by orders of magnitude.
/// `ratio = 2.0` scales the integer estimator ITD to an integer delay (no
/// fractional wrap in either anchor), so it is reported as a control.
#[test]
fn symmetric_pre_delay_keeps_fractional_wrap_out_of_the_ir_tail() {
    let (left, right) = near_zero_itd_pair(250);
    let itd = estimate_itd_seconds(&left, &right, SR).expect("ITD") * SR;
    assert!(
        (itd - 1.0).abs() < 1e-9,
        "near-zero fixture ITD must be exactly 1 sample, got {itd}"
    );

    for ratio in [1.2_f64, 2.0] {
        let (new_left, new_right) = scale_hrir_itd(&left, &right, SR, ratio).expect("scale");
        let (old_left, old_right) = old_one_sided_scale(&left, &right, ratio);
        let new_tail = tail_energy(&new_left) + tail_energy(&new_right);
        let old_tail = tail_energy(&old_left) + tail_energy(&old_right);
        eprintln!(
            "ratio {ratio:.1}: pre-fix tail energy {old_tail:.3e}, symmetric tail energy {new_tail:.3e}"
        );
        if ratio < 2.0 {
            assert!(
                new_tail < 0.01 * old_tail,
                "ratio {ratio}: symmetric tail {new_tail:.3e} is not decisively below the pre-fix {old_tail:.3e}"
            );
        }
    }
}
