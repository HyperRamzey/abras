//! Measurement-only probe for the HOA GPU stages (no gates, `#[ignore]`d).
//!
//! The in-crate `rotation_gpu_parity`, `diffuse_gpu_parity` and `gpu_hoa`
//! benchmarks carry the same tables, but they live behind `cfg(test)`; this
//! integration target links the shipped library instead, so it can be run while
//! another lane's test-only edits are in flight. Every stage pair is best-of-5,
//! end-to-end: CPU production loop versus the GPU dispatch including its
//! host-side packing, H2D upload and D2H readback.
//!
//! Run with:
//! `ABRAS_REQUIRE_CUDA_TESTS=1 cargo test --release -p abras-core --features cuda \
//!  --test hoa_gpu_stage_bench -- --ignored --nocapture`

// Every probe in this target measures a CUDA dispatch path, so the whole
// target is feature-gated: without `cuda` it compiles to an empty test binary
// instead of naming gated modules.
#![cfg(feature = "cuda")]

use abras_core::fft::Complex;
use abras_core::hoa::{HOA_CH, HoARotation, SphereNode, eval_sh_order7, sphere_quadrature_order7};
use abras_core::magls::{decoder_diffuse_power, sh_grid};
use abras_core::upmix::{hoa_encode_bin_with_seeds, hoa_seeds};
use std::time::Instant;

fn next_bits(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn next_f64(state: &mut u64) -> f64 {
    let bits = next_bits(state);
    let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
    let exp = ((bits >> 1) % 81) as i32 - 40;
    let mant = 1.0 + ((bits >> 12) & ((1u64 << 52) - 1)) as f64 / (1u64 << 52) as f64;
    sign * mant * 2.0_f64.powi(exp)
}

fn next_complex(state: &mut u64) -> Complex {
    Complex::new(next_f64(state), next_f64(state))
}

/// Best of `samples` full dispatches, in microseconds.
fn best_us(samples: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..samples {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_secs_f64() * 1e6);
    }
    best
}

fn require_gpu() -> bool {
    let ok = abras_core::blackwell::shared_cuda_runtime().is_some();
    if !ok && std::env::var("ABRAS_REQUIRE_CUDA_TESTS").is_ok_and(|v| v == "1" || v == "true") {
        panic!("ABRAS_REQUIRE_CUDA_TESTS is set but no CUDA runtime is available");
    }
    ok
}

/// `HoARotation::apply_hop` versus the shipped per-frame `apply` loop.
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn bench_hoa_rotate_hop_cpu_vs_gpu() {
    if !require_gpu() {
        eprintln!("no CUDA device: rotation bench skipped (loud)");
        return;
    }
    let rot = HoARotation::from_yaw_pitch_roll(0.71, -0.33, 0.19);
    let mut state = 0x0DDB_1A5E_5BAD_5EEDu64;
    println!("hoa_rotate_hop (best of 5, end-to-end)");
    println!("| frames | cpu_us | gpu_us | speedup | bit_exact |");
    for &frames in &[1usize, 8, 16, 64, 128, 256, 384, 512, 768, 1024, 2048] {
        let input: Vec<[f64; HOA_CH]> = (0..frames)
            .map(|_| std::array::from_fn(|_| next_f64(&mut state)))
            .collect();
        let cpu_us = best_us(5, || {
            let mut hop = input.clone();
            for frame in hop.iter_mut() {
                let rotated = rot.apply(frame);
                *frame = rotated;
            }
            std::hint::black_box(&hop);
        });
        let gpu_us = best_us(5, || {
            let mut hop = input.clone();
            rot.apply_hop(&mut hop);
            std::hint::black_box(&hop);
        });
        let mut got = input.clone();
        rot.apply_hop(&mut got);
        let bit_exact = got.iter().zip(input.iter()).all(|(row, src)| {
            let cpu = rot.apply(src);
            row.iter()
                .zip(cpu.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        });
        assert!(bit_exact, "{frames}-frame rotation not bit-exact");
        println!(
            "| {frames} | {cpu_us:.2} | {gpu_us:.2} | {:.3}x | yes |",
            cpu_us / gpu_us
        );
    }
}

/// Batched MagLS diffuse power (production dispatch) versus the per-anchor CPU
/// loop, at the 144 order-7 quadrature nodes.
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn bench_magls_diffuse_cpu_vs_gpu() {
    if !require_gpu() {
        eprintln!("no CUDA device: MagLS diffuse bench skipped (loud)");
        return;
    }
    let rt = abras_core::blackwell::shared_cuda_runtime().expect("runtime checked above");
    let nodes = sphere_quadrature_order7();
    let grid = sh_grid(&nodes);
    let q_len = nodes.len();
    let n_ch = HOA_CH;
    let mut state = 0x5EED_0FD1_FF00_u64;
    println!("magls diffuse (q_len={q_len}, n_ch={n_ch}; best of 5, end-to-end)");
    println!("| anchors | cpu_us | gpu_us | speedup | bit_exact |");
    for &n in &[4usize, 16, 37, 70, 96, 110, 128, 160, 192, 224, 256] {
        let anc_l: Vec<[Complex; HOA_CH]> = (0..n)
            .map(|_| std::array::from_fn(|_| next_complex(&mut state)))
            .collect();
        let anc_r: Vec<[Complex; HOA_CH]> = (0..n)
            .map(|_| std::array::from_fn(|_| next_complex(&mut state)))
            .collect();

        let cpu_us = best_us(5, || {
            let mut l = Vec::with_capacity(n);
            let mut r = Vec::with_capacity(n);
            for a in 0..n {
                l.push(decoder_diffuse_power(&anc_l[a], n_ch, &nodes, &grid));
                r.push(decoder_diffuse_power(&anc_r[a], n_ch, &nodes, &grid));
            }
            std::hint::black_box((&l, &r));
        });

        // The same packing the production dispatch does.
        let mut dec_re = Vec::with_capacity(2 * n * n_ch);
        let mut dec_im = Vec::with_capacity(2 * n * n_ch);
        for row in anc_l.iter().chain(anc_r.iter()) {
            for value in row.iter().take(n_ch) {
                dec_re.push(value.re);
                dec_im.push(value.im);
            }
        }
        let mut flat_grid = Vec::with_capacity(q_len * n_ch);
        let mut weights = Vec::with_capacity(q_len);
        for (q, node) in nodes.iter().enumerate() {
            flat_grid.extend_from_slice(&grid[q][..n_ch]);
            weights.push(node.weight);
        }
        let gpu_us = best_us(5, || {
            let out = rt
                .run_magls_diffuse_powers(
                    &dec_re,
                    &dec_im,
                    &flat_grid,
                    &weights,
                    2 * n,
                    q_len,
                    n_ch,
                )
                .expect("magls diffuse device call");
            std::hint::black_box(&out);
        });
        let out = rt
            .run_magls_diffuse_powers(&dec_re, &dec_im, &flat_grid, &weights, 2 * n, q_len, n_ch)
            .expect("magls diffuse device call");
        let (gpu_l, gpu_r) = out.split_at(n);
        let bit_exact = (0..n).all(|a| {
            gpu_l[a].to_bits() == decoder_diffuse_power(&anc_l[a], n_ch, &nodes, &grid).to_bits()
                && gpu_r[a].to_bits()
                    == decoder_diffuse_power(&anc_r[a], n_ch, &nodes, &grid).to_bits()
        });
        assert!(bit_exact, "{n} anchors not bit-exact");
        println!(
            "| {n} | {cpu_us:.1} | {gpu_us:.1} | {:.3}x | yes |",
            cpu_us / gpu_us
        );
    }
}

/// Order-7 SH grid (`magls::sh_grid`) versus the `gpu_hoa` GPU entry.
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn bench_sh_grid_cpu_vs_gpu() {
    if !require_gpu() {
        eprintln!("no CUDA device: SH grid bench skipped (loud)");
        return;
    }
    println!("sh_grid (best of 5, end-to-end)");
    println!("| nodes | cpu_us | gpu_us | speedup | bit_exact |");
    for &n_nodes in &[144usize, 1024, 16_384] {
        let nodes: Vec<SphereNode> = (0..n_nodes)
            .map(|k| {
                let el = (k as f64 * 0.414_213_562_373_095_1).sin() * std::f64::consts::FRAC_PI_2;
                SphereNode {
                    az_rad: k as f64 * 0.618_033_988_749_894_9 + 0.013,
                    el_rad: el,
                    sin_el: el.sin(),
                    weight: 1.0,
                }
            })
            .collect();
        let cpu_us = best_us(5, || {
            let out: Vec<[f64; HOA_CH]> = nodes
                .iter()
                .map(|nd| eval_sh_order7(nd.az_rad, nd.el_rad))
                .collect();
            std::hint::black_box(&out);
        });
        let gpu_us = best_us(5, || {
            let out = abras_core::gpu_hoa::try_sh_grid_gpu(&nodes).expect("GPU SH grid");
            std::hint::black_box(&out);
        });
        let rows = abras_core::gpu_hoa::try_sh_grid_gpu(&nodes).expect("GPU SH grid parity");
        let bit_exact = nodes.iter().enumerate().all(|(q, nd)| {
            let cpu = eval_sh_order7(nd.az_rad, nd.el_rad);
            (0..HOA_CH).all(|c| rows[q][c].to_bits() == cpu[c].to_bits())
        });
        assert!(bit_exact, "{n_nodes}-node grid not bit-exact");
        println!(
            "| {n_nodes} | {cpu_us:.1} | {gpu_us:.1} | {:.3}x | yes |",
            cpu_us / gpu_us
        );
    }
}

/// Production anchor counts for the MagLS decoder builds (cap 600 Hz, the
/// shipped `MagLsConfig::production`). The GPU diffuse gate must be chosen at a
/// count the production builds actually reach.
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn probe_magls_anchor_counts() {
    println!("| n_fft | nb | anchors |");
    for &n_fft in &[2048usize, 8192, 16384, 32768, 65536] {
        let nb = n_fft / 2 + 1;
        let df = 48_000.0 / n_fft as f64;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * df).collect();
        let anchors = abras_core::magls::anchor_bins_with_cap(&freqs, Some(600.0));
        println!("| {n_fft} | {nb} | {} |", anchors.len());
    }
}

/// Batched order-7 HOA encode: the production CPU loop
/// (`hoa_encode_bin_with_seeds` per bin) versus the GPU batch, end-to-end
/// (host trig/scalar tables + H2D + device + D2H). Best of 5.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn bench_hoa_encode_cpu_vs_gpu() {
    if !require_gpu() {
        eprintln!("no CUDA device: HOA encode bench skipped (loud)");
        return;
    }
    let seeds = hoa_seeds();
    let gpu = abras_cuda::hoa_encode::HoaEncodeGpu::shared().expect("GPU encode module");
    let mut state = 0x0E0C_0DE0_5EED_0001u64;
    println!("hoa encode (best of 5, end-to-end)");
    println!("| bins | cpu_us | gpu_us | speedup | bit_exact |");
    for &bins in &[256usize, 513, 1025, 2049, 4097] {
        let args: Vec<abras_core::gpu_hoa_encode::HoaEncodeBinArgs> = (0..bins)
            .map(|k| abras_core::gpu_hoa_encode::HoaEncodeBinArgs {
                p_l: next_complex(&mut state),
                p_r: next_complex(&mut state),
                a_l: next_complex(&mut state).scale(0.1),
                a_r: next_complex(&mut state).scale(0.1),
                kappa: 0.8 * ((k % 11) as f64 / 11.0),
                transient: if k % 5 == 0 { 0.25 } else { 0.0 },
            })
            .collect();
        let cpu_us = best_us(5, || {
            let out = abras_core::gpu_hoa_encode::hoa_encode_bins_cpu(&args);
            std::hint::black_box(&out);
        });
        let gpu_us = best_us(5, || {
            let host = abras_core::gpu_hoa_encode::hoa_encode_host_tables(&args, seeds);
            let out = gpu.encode(&host, bins, 7, false).expect("encode");
            let bins_out = abras_core::gpu_hoa_encode::hoa_encode_bins_from_device(&out, bins);
            std::hint::black_box(&bins_out);
        });
        let host = abras_core::gpu_hoa_encode::hoa_encode_host_tables(&args, seeds);
        let out = gpu.encode(&host, bins, 7, false).expect("encode parity");
        let gpu_bins = abras_core::gpu_hoa_encode::hoa_encode_bins_from_device(&out, bins);
        let cpu_bins = abras_core::gpu_hoa_encode::hoa_encode_bins_cpu(&args);
        let bit_exact = gpu_bins.sh.iter().zip(cpu_bins.sh.iter()).all(|(g, c)| {
            (0..HOA_CH).all(|ch| {
                g[ch].re.to_bits() == c[ch].re.to_bits() && g[ch].im.to_bits() == c[ch].im.to_bits()
            })
        }) && gpu_bins
            .e_sh
            .iter()
            .zip(cpu_bins.e_sh.iter())
            .all(|(g, c)| g.to_bits() == c.to_bits());
        assert!(bit_exact, "{bins}-bin encode not bit-exact");
        println!(
            "| {bins} | {cpu_us:.1} | {gpu_us:.1} | {:.3}x | yes |",
            cpu_us / gpu_us
        );
    }
}

/// Cost profile of the CPU per-bin HOA encoder at production bin counts
/// (`n_fft = 2048`, so `nb = 1025`). This decides whether a batched GPU encode
/// is worth writing; it is not a CPU-vs-GPU pair.
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn bench_hoa_encode_bin_cpu_profile() {
    let seeds = hoa_seeds();
    let mut state = 0xE0C0_DE00_0000_0001u64;
    println!("hoa_encode_bin_with_seeds (CPU production loop, best of 5)");
    println!("| bins | us | us/bin |");
    for &bins in &[513usize, 1025, 4097] {
        let input: Vec<(Complex, Complex, Complex, Complex, f64, f64)> = (0..bins)
            .map(|k| {
                (
                    next_complex(&mut state),
                    next_complex(&mut state),
                    next_complex(&mut state),
                    next_complex(&mut state),
                    0.5 * ((k % 7) as f64 / 7.0),
                    if k % 5 == 0 { 0.25 } else { 0.0 },
                )
            })
            .collect();
        let us = best_us(5, || {
            let mut acc = Complex::ZERO;
            for &(p_l, p_r, a_l, a_r, kappa, transient) in &input {
                let bin = hoa_encode_bin_with_seeds(p_l, p_r, a_l, a_r, kappa, transient, seeds);
                acc = acc.add(bin.sh[0]);
            }
            std::hint::black_box(acc);
        });
        println!("| {bins} | {us:.1} | {:.4} |", us / bins as f64,);
    }
}
