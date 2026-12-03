//! GPU whole-block STN parity contract.
//!
//! `abras_cuda::stn::StnGpu::decompose` must reproduce
//! `StnDecomposer::new(sample_rate).process(input)` for one whole block:
//!
//! * bit-exact — windowed frames, DIT FFT, magnitudes, exact medians, OLA
//!   addition order, residual/alignment arithmetic (verified directly against
//!   `FftPlan`, `sqrt_hann_cola_window` and `stn::median_into`);
//! * within [`STN_PARITY_TOL`] — the three output streams, where the only
//!   divergence permitted is the host-fitted `sin^2` fuzzy-membership
//!   polynomial (libdevice `sin` is contracted DFMA and cannot pass the zero-FMA
//!   audit; the polynomial's measured error on `[0, pi/2]` is 1.1e-15).
//!
//! The sabotage test proves each assertion discriminates: a perturbed kernel
//! (window, median, mask, overlap-add) must push the same streams past the
//! tolerance before the green run counts.
//!
//! Run under the GPU lock:
//! `scripts/cuda-parity-lock.sh cargo test -p abras-core --features cuda --test stn_gpu_contract`

#![cfg(feature = "cuda")]

use std::sync::Arc;

use abras_core::fft::{Complex, FftPlan};
use abras_core::stn::{StnDecomposer, median_into, sqrt_hann_cola_window};
use abras_cuda::stn::{StnGpu, StnSabotage, stn_stage_params};

/// Maximum absolute per-sample difference allowed between the CPU decomposer
/// and the GPU batch path. The measured difference comes only from the fuzzy
/// `sin^2` polynomial (max mask error 1.1e-15), so this bound is ~4 orders of
/// magnitude above the observed noise floor, not a fitted number.
const STN_PARITY_TOL: f64 = 1e-11;

/// Deterministic audio-like block: two steady tones, a broadband dither floor
/// and one transient burst (so both stages see tonal and transient content).
fn test_signal(n: usize, sample_rate: u32) -> Vec<f64> {
    let fs = sample_rate as f64;
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
        let t = i as f64 / fs;
        let mut v = 0.30 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
            + 0.20 * (2.0 * std::f64::consts::PI * 1370.0 * t).sin()
            + 0.05 * r;
        if (0.40..0.42).contains(&t) {
            v += 0.50 * (2.0 * std::f64::consts::PI * 3000.0 * t).sin();
        }
        out.push(v);
    }
    out
}

fn gpu_or_skip(test: &str) -> Option<Arc<StnGpu>> {
    match StnGpu::shared() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            let required = std::env::var("ABRAS_REQUIRE_CUDA_TESTS")
                .map(|v| !v.is_empty() && v != "0")
                .unwrap_or(false);
            if required {
                panic!(
                    "{test}: ABRAS_REQUIRE_CUDA_TESTS is set but the STN GPU module is \
                     unavailable: {e}"
                );
            }
            eprintln!("{test}: skipped — {e} (set ABRAS_REQUIRE_CUDA_TESTS=1 to require)");
            None
        }
    }
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

#[test]
fn stn_gpu_matches_cpu_decomposer_within_documented_tolerance() {
    let Some(gpu) = gpu_or_skip("stn_gpu_matches_cpu_decomposer_within_documented_tolerance")
    else {
        return;
    };
    for sample_rate in [48_000u32, 44_100, 96_000] {
        let n = 48_000usize;
        let input = test_signal(n, sample_rate);
        let mut cpu = StnDecomposer::new(sample_rate);
        let want = cpu.process(&input);
        let got = gpu
            .decompose(sample_rate, &input)
            .expect("gpu stn decompose");
        assert_eq!(got.sines.len(), n);
        assert_eq!(got.transients.len(), n);
        assert_eq!(got.noise.len(), n);

        let legs = [
            ("sines", &want.sines, &got.sines),
            ("transients", &want.transients, &got.transients),
            ("noise", &want.noise, &got.noise),
        ];
        for (name, w, g) in legs {
            let max = max_abs_diff(w, g);
            println!("sr {sample_rate} {name}: max|cpu-gpu| = {max:.3e}");
            assert!(
                max <= STN_PARITY_TOL,
                "sr {sample_rate} {name}: max|cpu-gpu| = {max:.3e} exceeds {STN_PARITY_TOL:.0e}"
            );
        }

        // The decomposition identity must hold on the GPU streams themselves:
        // sines + transients + noise == input delayed by the total latency.
        let p1 = stn_stage_params(sample_rate, 0);
        let p2 = stn_stage_params(sample_rate, 1);
        let latency = p1.latency + p2.latency;
        let mut identity = 0.0_f64;
        for s in latency..n {
            let sum = got.sines[s] + got.transients[s] + got.noise[s];
            identity = identity.max((sum - input[s - latency]).abs());
        }
        println!("sr {sample_rate} identity: max|s+t+n - x_delayed| = {identity:.3e}");
        assert!(
            identity <= STN_PARITY_TOL,
            "sr {sample_rate}: decomposition identity error {identity:.3e} exceeds {STN_PARITY_TOL:.0e}"
        );
    }
}

#[test]
fn stn_gpu_analysis_chain_is_bit_exact() {
    let Some(gpu) = gpu_or_skip("stn_gpu_analysis_chain_is_bit_exact") else {
        return;
    };
    let sample_rate = 48_000u32;
    let input = test_signal(48_000, sample_rate);
    let p = stn_stage_params(sample_rate, 0);
    let witness = gpu
        .stage1_witness(sample_rate, &input)
        .expect("gpu stn stage1 witness");
    let n_frames = input.len() / p.hop;
    assert_eq!(witness.n_frames, n_frames);
    assert_eq!(witness.frames.len(), n_frames * p.n);
    assert_eq!(witness.mag.len(), n_frames * p.nb);

    let win = sqrt_hann_cola_window(p.n);
    let plan = FftPlan::new(p.n);
    let mut frame = vec![0.0_f64; p.n];
    let mut scratch = vec![Complex::ZERO; p.n];
    let mut bins = vec![Complex::ZERO; p.nb];
    let mut med_vals: Vec<f64> = Vec::with_capacity(2 * p.v_half + 1);
    let mut med_scratch: Vec<f64> = Vec::with_capacity(2 * p.v_half + 1);

    let mut frame_bit_exact = 0usize;
    let mut mag_bit_exact = 0usize;
    let mut mh_bit_exact = 0usize;
    let mut mv_bit_exact = 0usize;

    for f in 0..n_frames {
        // Expected frame: frame f holds input samples starting at (f+1)*hop - n.
        for i in 0..p.n {
            let s = i as i64 + (f as i64 + 1) * p.hop as i64 - p.n as i64;
            frame[i] = if s >= 0 {
                input[s as usize] * win[i]
            } else {
                0.0
            };
        }
        for i in 0..p.n {
            assert_eq!(
                witness.frames[f * p.n + i].to_bits(),
                frame[i].to_bits(),
                "witness frame {f} sample {i} is not bit-exact"
            );
            frame_bit_exact += 1;
        }
        plan.rfft(&frame, &mut scratch, &mut bins);
        for k in 0..p.nb {
            let want = bins[k].norm();
            assert_eq!(
                witness.mag[f * p.nb + k].to_bits(),
                want.to_bits(),
                "witness magnitude frame {f} bin {k} is not bit-exact"
            );
            mag_bit_exact += 1;
        }
        // Medians: check every 8th frame (all bin indices, including the
        // even-length truncated windows at both spectrum edges).
        if f % 8 == 0 || f + 1 == n_frames {
            // The ring is pre-seeded with `h_half` zero frames: window entries
            // before frame 0 contribute a zero magnitude.
            for k in 0..p.nb {
                med_vals.clear();
                med_vals.extend((0..p.win()).map(|m| {
                    let src = f as i64 - p.win() as i64 + 1 + m as i64;
                    if src >= 0 {
                        witness.mag[src as usize * p.nb + k]
                    } else {
                        0.0
                    }
                }));
                let want = median_into(&med_vals, &mut med_scratch);
                assert_eq!(
                    witness.mh[f * p.nb + k].to_bits(),
                    want.to_bits(),
                    "witness horizontal median {f} bin {k} is not bit-exact"
                );
                mh_bit_exact += 1;
            }
            // The CPU's vertical median is measured on the ring's centre frame
            // (`f - h_half`), not on the newest frame; emissions before the
            // centre exists are never read by the mask and stay zero.
            if f >= p.h_half {
                let row = f - p.h_half;
                for k in 0..p.nb {
                    let lo = k.saturating_sub(p.v_half);
                    let hi = (k + p.v_half).min(p.nb - 1);
                    med_vals.clear();
                    med_vals.extend((lo..=hi).map(|kk| witness.mag[row * p.nb + kk]));
                    let want = median_into(&med_vals, &mut med_scratch);
                    assert_eq!(
                        witness.mv[f * p.nb + k].to_bits(),
                        want.to_bits(),
                        "witness vertical median {f} bin {k} is not bit-exact"
                    );
                    mv_bit_exact += 1;
                }
            } else {
                for k in 0..p.nb {
                    assert_eq!(
                        witness.mv[f * p.nb + k].to_bits(),
                        0.0_f64.to_bits(),
                        "witness vertical median {f} bin {k} must be zero before the centre exists"
                    );
                }
            }
        }
    }
    println!(
        "stn analysis bit-exact: frames {frame_bit_exact}, magnitudes {mag_bit_exact}, \
         horizontal medians {mh_bit_exact}, vertical medians {mv_bit_exact}"
    );
}

#[test]
fn stn_gpu_sabotage_legs_turn_the_parity_red() {
    let Some(gpu) = gpu_or_skip("stn_gpu_sabotage_legs_turn_the_parity_red") else {
        return;
    };
    let sample_rate = 48_000u32;
    let input = test_signal(24_000, sample_rate);
    let mut cpu = StnDecomposer::new(sample_rate);
    let want = cpu.process(&input);
    for mode in [
        StnSabotage::SkipWindow,
        StnSabotage::VmedianUpperPair,
        StnSabotage::MaskZero,
        StnSabotage::DropOlaTerm,
    ] {
        let got = gpu
            .decompose_with_sabotage(sample_rate, &input, mode)
            .unwrap_or_else(|e| panic!("sabotaged decompose {mode:?}: {e}"));
        let max = max_abs_diff(&want.sines, &got.sines)
            .max(max_abs_diff(&want.transients, &got.transients))
            .max(max_abs_diff(&want.noise, &got.noise));
        println!("sabotage {mode:?}: max|cpu-gpu| = {max:.3e}");
        assert!(
            max > STN_PARITY_TOL,
            "sabotage {mode:?} did not turn the parity red: max|cpu-gpu| = {max:.3e} \
             is still within {STN_PARITY_TOL:.0e}"
        );
    }
}

/// Production dispatch measurement: whole-block CPU `StnDecomposer::process`
/// against the GPU batch path, best of five, end-to-end (the GPU time includes
/// the input H2D, every kernel launch and the three D2H reads).
#[test]
#[ignore = "live GPU benchmark; run with --ignored --nocapture"]
fn bench_stn_gpu_vs_cpu_best_of_five() {
    let Some(gpu) = gpu_or_skip("bench_stn_gpu_vs_cpu_best_of_five") else {
        return;
    };
    let sample_rate = 48_000u32;
    let seconds = 10usize;
    let n = sample_rate as usize * seconds;
    let input = test_signal(n, sample_rate);

    // Warm-up: compile, upload tables, touch every allocation.
    {
        let mut cpu = StnDecomposer::new(sample_rate);
        let _ = cpu.process(&input);
        let _ = gpu.decompose(sample_rate, &input).expect("warm-up");
    }

    let mut cpu_best = f64::INFINITY;
    let mut gpu_best = f64::INFINITY;
    let mut cpu_block = None;
    let mut gpu_block = None;
    for _ in 0..5 {
        let mut cpu = StnDecomposer::new(sample_rate);
        let t = std::time::Instant::now();
        let c = cpu.process(&input);
        cpu_best = cpu_best.min(t.elapsed().as_secs_f64() * 1e3);

        let t = std::time::Instant::now();
        let g = gpu.decompose(sample_rate, &input).expect("gpu decompose");
        gpu_best = gpu_best.min(t.elapsed().as_secs_f64() * 1e3);
        cpu_block = Some(c);
        gpu_block = Some(g);
    }
    let c = cpu_block.expect("cpu block");
    let g = gpu_block.expect("gpu block");
    let max = max_abs_diff(&c.sines, &g.sines)
        .max(max_abs_diff(&c.transients, &g.transients))
        .max(max_abs_diff(&c.noise, &g.noise));
    println!(
        "stn dispatch pair ({seconds} s @ {sample_rate} Hz): cpu_best = {cpu_best:.2} ms, \
         gpu_best (H2D+kernels+D2H) = {gpu_best:.2} ms, speedup = {:.2}x, max|diff| = {max:.3e}",
        cpu_best / gpu_best
    );
    assert!(
        max <= STN_PARITY_TOL,
        "benchmark block diverged: max|cpu-gpu| = {max:.3e}"
    );
}
