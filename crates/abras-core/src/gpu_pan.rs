//! GPU dispatch for the per-bin PAE routing matrix — the 7.1.4 / 9.1.6
//! "panning" stage of the 2.0 upmixer.
//!
//! The CPU reference is [`crate::upmix::route_bin_exact`] (7.1.4) and
//! [`crate::upmix::route_bin_exact_916`] (9.1.6). [`try_route_bins_gpu`]
//! hands the same primary/ambient split, center-extraction weights and ambient
//! partition weights to `abras_cuda::AbrasCudaRuntime::run_pae_upmix_bins`
//! (`crates/abras-cuda/kernels/pae_upmix.cu`), which replays the CPU expression
//! tree in the same IEEE accumulation order, so the routed beds match the CPU
//! bit for bit.
//!
//! Returns `None` when the `cuda` feature is off (this module is compiled only
//! with it), no runtime is available, the request has no speaker bed (HOA), or
//! the input shapes disagree. The caller keeps its CPU result in every `None`
//! case; device failures and shape errors are recorded as CPU fallbacks in
//! [`crate::cuda_report`] under stage `"upmix-pae-route"`.

use crate::fft::Complex;
use crate::upmix::{BEDS_714, BEDS_916, PaeBin, UpmixLayout};
use abras_cuda::pae_upmix::PaeUpmixLayout;

/// `ABRAS_SABOTAGE_PAE_UPMIX_DROP_TERM=1`: zero the left ambient plane before
/// it reaches the device, so the GPU route no longer matches the CPU reference
/// and `pae_upmix_gpu_matches_cpu_route_bit_exact_*` goes red. Test-only: the
/// shipped library compiles the predicate out entirely.
#[cfg(test)]
fn pae_upmix_drop_term_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PAE_UPMIX_DROP_TERM")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Interleave one complex plane into `[re, im, ...]` order.
fn interleave_plane(values: impl Iterator<Item = Complex>) -> Vec<f64> {
    let mut out = Vec::new();
    for value in values {
        out.push(value.re);
        out.push(value.im);
    }
    out
}

/// Left ambient plane, with the test-only dropped-term ablation applied.
fn ambient_left_plane(pae: &[PaeBin]) -> Vec<f64> {
    let out = interleave_plane(pae.iter().map(|bin| bin.a_l));
    #[cfg(test)]
    {
        let mut out = out;
        if pae_upmix_drop_term_sabotage() {
            for pair in out.as_chunks_mut::<2>().0 {
                pair[0] = 0.0;
                pair[1] = 0.0;
            }
        }
        out
    }
    #[cfg(not(test))]
    out
}

/// Flatten per-bin ambient partition weights into `[w0, w1, w2, w3, ...]`.
fn flatten_weights(weights: &[[f64; 4]]) -> Vec<f64> {
    let mut out = Vec::with_capacity(weights.len() * 4);
    for w in weights {
        out.extend_from_slice(w);
    }
    out
}

/// Route one hop's PAE bins onto the configured speaker bed on the GPU.
///
/// `pae[k]` is bin `k`'s primary/ambient split, `kappa[k]` its clamped
/// center-extraction weight, and `w_left[k]` / `w_right[k]` its ambient
/// partition weights in `[SL BL TFL TBL]` / `[SR BR TFR TBR]` order. `wide` is
/// the clamped wide-pan send.
///
/// The returned vector is bed-major: `out[bed * pae.len() + k]` is bin `k` of
/// bed `bed`, in the layout's native bed order (see [`UpmixLayout`]).
pub fn try_route_bins_gpu(
    pae: &[PaeBin],
    kappa: &[f64],
    w_left: &[[f64; 4]],
    w_right: &[[f64; 4]],
    layout: UpmixLayout,
    wide: f64,
) -> Option<Vec<Complex>> {
    let beds = match layout {
        UpmixLayout::Surround714 => BEDS_714,
        UpmixLayout::Surround916 => BEDS_916,
        // HOA is rendered by the binaural decoder, not a speaker bed. This is
        // not a failure, so it is not recorded as a CPU fallback.
        UpmixLayout::Hoa7 => return None,
    };
    let nb = pae.len();
    if nb == 0 || kappa.len() != nb || w_left.len() != nb || w_right.len() != nb {
        crate::cuda_report::record_cpu_fallback(
            "upmix-pae-route",
            format!(
                "shape mismatch: nb={nb}, kappa={}, w_left={}, w_right={}",
                kappa.len(),
                w_left.len(),
                w_right.len()
            ),
        );
        return None;
    }

    let rt = crate::blackwell::shared_cuda_runtime()?;
    let p_l = interleave_plane(pae.iter().map(|bin| bin.p_l));
    let p_r = interleave_plane(pae.iter().map(|bin| bin.p_r));
    let a_l = ambient_left_plane(pae);
    let a_r = interleave_plane(pae.iter().map(|bin| bin.a_r));
    let wl = flatten_weights(w_left);
    let wr = flatten_weights(w_right);
    let cuda_layout = match layout {
        UpmixLayout::Surround714 => PaeUpmixLayout::Surround714,
        UpmixLayout::Surround916 => PaeUpmixLayout::Surround916,
        UpmixLayout::Hoa7 => unreachable!("hoa7 returned above"),
    };

    match rt.run_pae_upmix_bins(
        &p_l,
        &p_r,
        &a_l,
        &a_r,
        kappa,
        &wl,
        &wr,
        nb,
        wide,
        cuda_layout,
    ) {
        Ok(flat) if flat.len() == beds * nb * 2 => {
            crate::cuda_report::record_gpu(
                "upmix-pae-route",
                format!(
                    "kernel=abras_pae_upmix_bins, nbins={nb}, layout={}",
                    layout.label()
                ),
            );
            Some(
                flat.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| Complex::new(pair[0], pair[1]))
                    .collect(),
            )
        }
        Ok(flat) => {
            crate::cuda_report::record_cpu_fallback(
                "upmix-pae-route",
                format!(
                    "device returned {} values, expected {} for {nb} bins x {beds} beds",
                    flat.len(),
                    beds * nb * 2
                ),
            );
            None
        }
        Err(e) => {
            crate::cuda_report::record_cpu_fallback("upmix-pae-route", e);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_test_policy::shared_cuda_runtime_or_skip;
    use crate::upmix::{MAX_BEDS, route_bin_exact, route_bin_exact_916};

    /// Deterministic test matrix: one fixed input, no RNG crate.
    struct Fixture {
        pae: Vec<PaeBin>,
        kappa: Vec<f64>,
        w_left: Vec<[f64; 4]>,
        w_right: Vec<[f64; 4]>,
    }

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = (*seed >> 11) as f64 / (1u64 << 53) as f64;
        unit * 2.0 - 1.0
    }

    fn fixture(nbins: usize) -> Fixture {
        let mut seed = 0xC0FF_EE00_1234_5678u64;
        let mut pae = Vec::with_capacity(nbins);
        for _ in 0..nbins {
            pae.push(PaeBin {
                p_l: Complex::new(lcg(&mut seed), lcg(&mut seed)),
                p_r: Complex::new(lcg(&mut seed), lcg(&mut seed)),
                a_l: Complex::new(lcg(&mut seed), lcg(&mut seed)),
                a_r: Complex::new(lcg(&mut seed), lcg(&mut seed)),
                centerness: 0.5 * (lcg(&mut seed) + 1.0),
            });
        }
        let mut kappa = Vec::with_capacity(nbins);
        let mut w_left = Vec::with_capacity(nbins);
        let mut w_right = Vec::with_capacity(nbins);
        for _ in 0..nbins {
            kappa.push(0.5 * (lcg(&mut seed) + 1.0));
            let mut wl = [0.0; 4];
            let mut wr = [0.0; 4];
            for (l, r) in wl.iter_mut().zip(wr.iter_mut()) {
                *l = 0.5 * (lcg(&mut seed) + 1.0);
                *r = 0.5 * (lcg(&mut seed) + 1.0);
            }
            w_left.push(wl);
            w_right.push(wr);
        }
        // Bin 0 silent; bin 1 carries signed zeros so their bit patterns are
        // part of the comparison.
        if nbins >= 1 {
            pae[0].p_l = Complex::new(0.0, 0.0);
            pae[0].p_r = Complex::new(0.0, 0.0);
            pae[0].a_l = Complex::new(0.0, 0.0);
            pae[0].a_r = Complex::new(0.0, 0.0);
            kappa[0] = 0.0;
            w_left[0] = [0.0; 4];
            w_right[0] = [0.0; 4];
        }
        if nbins >= 2 {
            pae[1].p_l = Complex::new(-0.0, 0.0);
            pae[1].a_r = Complex::new(0.0, -0.0);
        }
        Fixture {
            pae,
            kappa,
            w_left,
            w_right,
        }
    }

    /// The CPU reference, in the same bed-major order the device returns.
    fn cpu_route(f: &Fixture, layout: UpmixLayout, wide: f64) -> Vec<Complex> {
        let beds = match layout {
            UpmixLayout::Surround714 => BEDS_714,
            UpmixLayout::Surround916 => BEDS_916,
            UpmixLayout::Hoa7 => unreachable!("hoa7 has no bed"),
        };
        let nb = f.pae.len();
        // Device order: bed-major, `out[bed * nb + k]`. `route_bin_exact*`
        // fills one bin at a time, so transpose while collecting.
        let mut out = vec![Complex::ZERO; nb * beds];
        let mut routed = [Complex::ZERO; MAX_BEDS];
        for k in 0..nb {
            match layout {
                UpmixLayout::Surround714 => route_bin_exact(
                    &f.pae[k],
                    f.kappa[k],
                    wide,
                    &f.w_left[k],
                    &f.w_right[k],
                    &mut routed,
                ),
                UpmixLayout::Surround916 => route_bin_exact_916(
                    &f.pae[k],
                    f.kappa[k],
                    wide,
                    &f.w_left[k],
                    &f.w_right[k],
                    &mut routed,
                ),
                UpmixLayout::Hoa7 => unreachable!("hoa7 has no bed"),
            }
            for (bed, value) in routed[..beds].iter().enumerate() {
                out[bed * nb + k] = *value;
            }
        }
        out
    }

    fn assert_bit_exact(label: &str, gpu: &[Complex], cpu: &[Complex], nbins: usize) {
        assert_eq!(gpu.len(), cpu.len(), "{label}: length");
        for (i, (g, c)) in gpu.iter().zip(cpu.iter()).enumerate() {
            let bed = i / nbins;
            let bin = i % nbins;
            assert_eq!(
                g.re.to_bits(),
                c.re.to_bits(),
                "{label}: bin {bin} bed {bed} re: gpu {} vs cpu {}",
                g.re,
                c.re
            );
            assert_eq!(
                g.im.to_bits(),
                c.im.to_bits(),
                "{label}: bin {bin} bed {bed} im: gpu {} vs cpu {}",
                g.im,
                c.im
            );
        }
    }

    fn parity_for(layout: UpmixLayout, test_name: &str) {
        if shared_cuda_runtime_or_skip(test_name).is_none() {
            return;
        }
        let f = fixture(33);
        for wide in [0.0, 0.37, 1.0] {
            let cpu = cpu_route(&f, layout, wide);
            let gpu = try_route_bins_gpu(&f.pae, &f.kappa, &f.w_left, &f.w_right, layout, wide)
                .expect("gpu pae route dispatch");
            assert_bit_exact(&format!("{} wide={wide}", layout.label()), &gpu, &cpu, 33);
        }
    }

    #[test]
    fn pae_upmix_gpu_matches_cpu_route_bit_exact_714() {
        parity_for(
            UpmixLayout::Surround714,
            "pae_upmix_gpu_matches_cpu_route_bit_exact_714",
        );
    }

    #[test]
    fn pae_upmix_gpu_matches_cpu_route_bit_exact_916() {
        parity_for(
            UpmixLayout::Surround916,
            "pae_upmix_gpu_matches_cpu_route_bit_exact_916",
        );
    }

    #[test]
    fn pae_upmix_gpu_is_repeatable_bit_for_bit() {
        let Some(_rt) = shared_cuda_runtime_or_skip("pae_upmix_gpu_is_repeatable_bit_for_bit")
        else {
            return;
        };
        let f = fixture(129);
        let layout = UpmixLayout::Surround916;
        let first = try_route_bins_gpu(&f.pae, &f.kappa, &f.w_left, &f.w_right, layout, 0.62)
            .expect("first gpu pae route");
        let second = try_route_bins_gpu(&f.pae, &f.kappa, &f.w_left, &f.w_right, layout, 0.62)
            .expect("second gpu pae route");
        assert_eq!(first.len(), 129 * BEDS_916);
        for (i, (a, b)) in first.iter().zip(second.iter()).enumerate() {
            assert_eq!(a.re.to_bits(), b.re.to_bits(), "re differs at {i}");
            assert_eq!(a.im.to_bits(), b.im.to_bits(), "im differs at {i}");
        }
    }

    #[test]
    fn pae_upmix_gpu_returns_none_for_hoa_layout() {
        // HOA has no speaker bed; no device call is made and no fallback is
        // recorded, so this test needs no GPU.
        assert!(try_route_bins_gpu(&[], &[], &[], &[], UpmixLayout::Hoa7, 0.0).is_none());
    }

    /// CPU-vs-GPU benchmark table. Numbers are delivered-stage costs: the CPU
    /// column is the scalar routing matrix alone, the GPU column includes host
    /// interleaving, H2D, the kernel launch, and D2H (the same boundary the
    /// crate's `cuda-tuning-resources` sweep documents). Run:
    ///
    /// `cargo test --release -p abras-core --features cuda --lib \
    ///  pae_upmix_benchmark_table -- --ignored --nocapture`
    #[test]
    #[ignore = "CPU-vs-GPU benchmark table: run with --release --ignored --nocapture"]
    fn pae_upmix_benchmark_table() {
        if shared_cuda_runtime_or_skip("pae_upmix_benchmark_table").is_none() {
            return;
        }
        println!(
            "{:<7} {:>7} {:>5} {:>12} {:>12} {:>9} {:>14}",
            "layout", "bins", "beds", "cpu_us/op", "gpu_us/op", "speedup", "parity"
        );
        for layout in [UpmixLayout::Surround714, UpmixLayout::Surround916] {
            for &nb in &[129usize, 513, 1_025, 4_097, 16_385, 65_537] {
                let f = fixture(nb);
                let wide = 0.37;
                let cpu_ref = cpu_route(&f, layout, wide);
                let gpu_ref =
                    try_route_bins_gpu(&f.pae, &f.kappa, &f.w_left, &f.w_right, layout, wide)
                        .expect("gpu pae route");
                assert_bit_exact(
                    &format!("bench {} {nb}", layout.label()),
                    &gpu_ref,
                    &cpu_ref,
                    nb,
                );

                let iters = ((2_000_000.0 / (nb as f64 * 8.0)) as usize).clamp(3, 500);

                // Warm both paths (module load / page mapping).
                let warm_cpu = cpu_route(&f, layout, wide);
                std::hint::black_box(&warm_cpu);
                let warm_gpu =
                    try_route_bins_gpu(&f.pae, &f.kappa, &f.w_left, &f.w_right, layout, wide)
                        .expect("gpu warmup");
                std::hint::black_box(&warm_gpu);

                let start = std::time::Instant::now();
                for _ in 0..iters {
                    let out = cpu_route(&f, layout, wide);
                    std::hint::black_box(&out);
                }
                let cpu_us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;

                let start = std::time::Instant::now();
                for _ in 0..iters {
                    let out =
                        try_route_bins_gpu(&f.pae, &f.kappa, &f.w_left, &f.w_right, layout, wide)
                            .expect("gpu bench dispatch");
                    std::hint::black_box(&out);
                }
                let gpu_us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;

                println!(
                    "{:<7} {:>7} {:>5} {:>12.3} {:>12.3} {:>8.2}x {:>14}",
                    layout.label(),
                    nb,
                    match layout {
                        UpmixLayout::Surround714 => BEDS_714,
                        _ => BEDS_916,
                    },
                    cpu_us,
                    gpu_us,
                    cpu_us / gpu_us,
                    "bit-exact"
                );
            }
        }
    }
}
