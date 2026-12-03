//! Batched GPU order-7 HOA per-bin encode: the device copy of
//! [`crate::upmix::hoa_encode_bin_with_seeds`].
//!
//! The kernel (`abras_hoa_encode`, `crates/abras-cuda/kernels/hoa_encode.cu`,
//! owned by [`abras_cuda::hoa_encode`]) maps one thread to one STFT bin and
//! replays the CPU encoder's per-bin sequence: the direction SH vector, the
//! ambient seed and its orthogonalisation against the primary, the energy
//! normalisation, and the primary + ambient assembly. Every transcendental is
//! host-precomputed ([`hoa_encode_host_tables`]) because CUDA `sin`/`cos` are
//! not correctly rounded, and every device reduction runs in the CPU's
//! channel-ascending order, so the output is bit-identical (`to_bits`) to the
//! CPU reference rather than merely close.
//!
//! This module owns the host packing, the CPU batch reference, the dispatch and
//! the parity/sabotage tests. It is separate from [`crate::gpu_hoa`] (owned by
//! the cuda-pan lane) so the two GPU lanes never share a file.

use crate::fft::Complex;
use crate::hoa::HOA_CH;
pub use crate::upmix::HoaEncodeBinArgs;

/// Per-bin result of [`hoa_encode_bins_cpu`] and the GPU batch dispatch.
#[derive(Clone, Debug)]
pub struct HoaEncodeBins {
    /// `[bins][64]` encoded SH frames (the `sh` field of each `HoaBin`).
    pub sh: Vec<[Complex; HOA_CH]>,
    /// `[bins]` per-bin `sum_c |sh[c]|^2` in ascending ACN order.
    pub e_sh: Vec<f64>,
}

/// Measured crossover for the batched GPU encode.
///
/// `bench_hoa_encode_cpu_vs_gpu` (release, best of 5, single-threaded,
/// end-to-end dispatch including the host trig/scalar tables, H2D upload and
/// D2H readback), RTX 5070 / sm_120a:
///
/// | bins | cpu_us | gpu_us | speedup |
/// |---|---|---|---|
/// | 256 | 359.7 | 248.4 | 1.448x |
/// | 513 | 718.1 | 312.0 | 2.302x |
/// | 1025 | 1446.7 | 444.7 | 3.253x |
/// | 2049 | 2888.3 | 1199.6 | 2.408x |
/// | 4097 | 5858.6 | 1912.5 | 3.063x |
///
/// Every measured shape is bit-exact. The smallest measured win is 256 bins
/// (1.448x), and the production 2.0 -> HOA upmixer runs `n_fft = 2048`
/// (`nb = 1025` at 48 kHz, 2049/4097 at higher rates), where the win is
/// 3.25x, so 256 is the gate: production hops always dispatch, and the
/// below-gate path is only the small-N CPU body.
pub const HOA_ENCODE_GPU_MIN_BINS: usize = 256;

/// Test-only: close the GPU encode gate so every caller stays on the CPU body.
/// Red leg for [`tests::encode_gate_keeps_short_batches_on_the_cpu`]: its
/// at-gate call returns `None` and the test fails.
#[cfg(test)]
fn hoa_encode_cpu_only_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_HOA_ENCODE_CPU_ONLY")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn hoa_encode_cpu_only_sabotage() -> bool {
    false
}

/// Test-only: open the GPU encode gate so the below-crossover losing shape is
/// forced through the device path. Red leg for
/// [`tests::encode_gate_keeps_sub_crossover_batches_on_the_cpu`]: the
/// sub-crossover batch dispatches (`Some`) and the test fails.
#[cfg(test)]
fn hoa_encode_ignore_gate_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_HOA_ENCODE_IGNORE_GATE")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn hoa_encode_ignore_gate_sabotage() -> bool {
    false
}

/// The host tables the encode kernel consumes, built with the reference
/// expressions of [`crate::upmix::hoa_encode_bin_with_seeds`]:
///
/// - `trig[b] = [sin(el).clamp(-1,1), cos(m*az) x7, sin(m*az) x7]` with
///   `el = 0` and the CPU's stereo-pan `az` (including the `kappa` pull);
/// - `in8[b] = [p_l, p_r, a_l, a_r]` re/im;
/// - `scalars[b] = [e_in, e_ambient, a_energy, cos(phase), sin(phase)]`;
/// - `seeds = [left, right, fallback]` rows.
///
/// Every transcendental is evaluated here, on the host, with the same libm
/// calls as the CPU reference; that is what makes the device output
/// bit-identical rather than merely close.
pub fn hoa_encode_host_tables(
    args: &[HoaEncodeBinArgs],
    seeds: &crate::upmix::HoaSeeds,
) -> abras_cuda::hoa_encode::HoaEncodeHost {
    use abras_cuda::hoa_encode::{
        HOA_ENCODE_CH, HOA_ENCODE_IN, HOA_ENCODE_SCALARS, HOA_ENCODE_SEED_ROWS, HOA_ENCODE_TRIG,
    };
    let bins = args.len();
    let mut trig = vec![0.0_f64; bins * HOA_ENCODE_TRIG];
    let mut in8 = vec![0.0_f64; bins * HOA_ENCODE_IN];
    let mut scalars = vec![0.0_f64; bins * HOA_ENCODE_SCALARS];
    for (b, a) in args.iter().enumerate() {
        let p_l = a.p_l;
        let p_r = a.p_r;
        let g_l = p_l.norm();
        let g_r = p_r.norm();
        let g_sum = g_l + g_r;
        let mut az = if g_sum > 1e-30 {
            std::f64::consts::FRAC_PI_6 * (g_l - g_r) / g_sum
        } else {
            0.0
        };
        az *= 1.0 - a.kappa.clamp(0.0, 1.0);
        let t = &mut trig[b * HOA_ENCODE_TRIG..(b + 1) * HOA_ENCODE_TRIG];
        // el = 0: `sin(el).clamp(-1.0, 1.0)` is exactly 0.0.
        t[0] = 0.0;
        for m in 1..=7 {
            let ang = (m as f64) * az;
            t[m] = ang.cos();
            t[7 + m] = ang.sin();
        }
        in8[b * HOA_ENCODE_IN..(b + 1) * HOA_ENCODE_IN].copy_from_slice(&[
            p_l.re, p_l.im, p_r.re, p_r.im, a.a_l.re, a.a_l.im, a.a_r.re, a.a_r.im,
        ]);
        let e_in = p_l.add(a.a_l).norm_sq() + p_r.add(a.a_r).norm_sq();
        let e_primary = p_l.norm_sq() + p_r.norm_sq();
        let e_ambient_target = (e_in - e_primary).max(0.0);
        let e_ambient = e_ambient_target * (1.0 - a.transient.clamp(0.0, 1.0));
        let a_energy = a.a_l.norm_sq() + a.a_r.norm_sq();
        let phase_ref = p_l.add(p_r);
        let phase = if phase_ref.norm_sq() > 1e-30 {
            phase_ref.arg()
        } else if p_l.norm_sq() > 1e-30 {
            p_l.arg()
        } else if p_r.norm_sq() > 1e-30 {
            p_r.arg()
        } else {
            0.0
        };
        scalars[b * HOA_ENCODE_SCALARS..(b + 1) * HOA_ENCODE_SCALARS].copy_from_slice(&[
            e_in,
            e_ambient,
            a_energy,
            phase.cos(),
            phase.sin(),
        ]);
    }
    let mut seed_rows = [0.0_f64; HOA_ENCODE_SEED_ROWS * HOA_ENCODE_CH];
    let (rows, _) = seed_rows.as_chunks_mut::<HOA_ENCODE_CH>();
    for (dst, src) in rows.iter_mut().zip(seeds.rows()) {
        dst.copy_from_slice(src);
    }
    abras_cuda::hoa_encode::HoaEncodeHost {
        trig,
        in8,
        scalars,
        seeds: seed_rows,
    }
}

/// CPU reference for a batch of bins: one [`crate::upmix::hoa_encode_bin_with_seeds`]
/// call per bin with the production seeds.
pub fn hoa_encode_bins_cpu(args: &[HoaEncodeBinArgs]) -> HoaEncodeBins {
    let seeds = crate::upmix::hoa_seeds();
    let mut sh = Vec::with_capacity(args.len());
    let mut e_sh = Vec::with_capacity(args.len());
    for a in args {
        let bin = crate::upmix::hoa_encode_bin_with_seeds(
            a.p_l,
            a.p_r,
            a.a_l,
            a.a_r,
            a.kappa,
            a.transient,
            seeds,
        );
        e_sh.push(bin.sh.iter().map(|v| v.norm_sq()).sum::<f64>());
        sh.push(bin.sh);
    }
    HoaEncodeBins { sh, e_sh }
}

/// Reshape device output into per-bin frames.
pub fn hoa_encode_bins_from_device(
    out: &abras_cuda::hoa_encode::HoaEncodeOut,
    bins: usize,
) -> HoaEncodeBins {
    assert_eq!(out.sh_re.len(), bins * HOA_CH, "GPU sh_re shape");
    assert_eq!(out.sh_im.len(), bins * HOA_CH, "GPU sh_im shape");
    assert_eq!(out.e_sh.len(), bins, "GPU e_sh shape");
    let (re_rows, _) = out.sh_re.as_chunks::<HOA_CH>();
    let (im_rows, _) = out.sh_im.as_chunks::<HOA_CH>();
    let sh = re_rows
        .iter()
        .zip(im_rows.iter())
        .map(|(re, im)| std::array::from_fn(|c| Complex::new(re[c], im[c])))
        .collect();
    HoaEncodeBins {
        sh,
        e_sh: out.e_sh.clone(),
    }
}

/// Encode a batch of bins on the GPU.
///
/// Returns `None` when the batch is below [`HOA_ENCODE_GPU_MIN_BINS`], no CUDA
/// runtime is available, or the device call fails; the CPU choice and the
/// failure are recorded in [`crate::cuda_report`] under stage `"hoa-encode"`.
pub fn try_hoa_encode_bins_gpu(args: &[HoaEncodeBinArgs]) -> Option<HoaEncodeBins> {
    if hoa_encode_cpu_only_sabotage() {
        crate::cuda_report::record_cpu_fallback("hoa-encode", "sabotage: CPU-only leg");
        return None;
    }
    if args.len() < HOA_ENCODE_GPU_MIN_BINS && !hoa_encode_ignore_gate_sabotage() {
        crate::cuda_report::record_cpu_fallback(
            "hoa-encode",
            format!(
                "below the measured GPU crossover: bins={} < {HOA_ENCODE_GPU_MIN_BINS}",
                args.len()
            ),
        );
        return None;
    }
    let gpu = match abras_cuda::hoa_encode::HoaEncodeGpu::shared() {
        Ok(gpu) => gpu,
        Err(e) => {
            crate::cuda_report::record_cpu_fallback("hoa-encode", e);
            return None;
        }
    };
    let host = hoa_encode_host_tables(args, crate::upmix::hoa_seeds());
    match gpu.encode(&host, args.len(), 7, false) {
        Ok(out) => {
            crate::cuda_report::record_gpu(
                "hoa-encode",
                format!(
                    "kernel=abras_hoa_encode, {} bins x {HOA_CH} channels",
                    args.len()
                ),
            );
            Some(hoa_encode_bins_from_device(&out, args.len()))
        }
        Err(e) => {
            crate::cuda_report::record_cpu_fallback("hoa-encode", e);
            None
        }
    }
}

/// Dispatch: the GPU batch when a device is available and the batch is at or
/// above the measured crossover, else the CPU reference. The two paths are
/// bit-identical, so callers cannot observe which one ran (`cuda_report`
/// records it out of band).
pub fn hoa_encode_bins(args: &[HoaEncodeBinArgs]) -> HoaEncodeBins {
    if let Some(out) = try_hoa_encode_bins_gpu(args) {
        return out;
    }
    hoa_encode_bins_cpu(args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// Policy-routed encode handle: a missing GPU skips loudly, and
    /// `ABRAS_REQUIRE_CUDA_TESTS` turns that skip into a hard failure.
    fn encode_gpu_or_skip(test_name: &str) -> Option<Arc<abras_cuda::hoa_encode::HoaEncodeGpu>> {
        use crate::cuda_test_policy as policy;
        let got = if policy::cuda_unavailable_forced() {
            Err("forced unavailable by ABRAS_SABOTAGE_CUDA_UNAVAILABLE".to_string())
        } else {
            abras_cuda::hoa_encode::HoaEncodeGpu::shared()
        };
        let reason = match &got {
            Ok(_) => String::new(),
            Err(e) => e.clone(),
        };
        if !policy::require_cuda(
            got.is_ok(),
            policy::require_cuda_tests(),
            test_name,
            &reason,
        ) {
            return None;
        }
        Some(got.expect("an available runtime was accepted by require_cuda"))
    }

    fn next_bits(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Mantissas with 52 significant bits and exponents spanning `2^-40 .. 2^40`.
    fn next_f64(state: &mut u64) -> f64 {
        let bits = next_bits(state);
        let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
        let exp = ((bits >> 1) % 81) as i32 - 40;
        let mant = 1.0 + ((bits >> 12) & ((1u64 << 52) - 1)) as f64 / (1u64 << 52) as f64;
        sign * mant * 2.0_f64.powi(exp)
    }

    /// Deterministic production-shaped bins. The ambient residual is a
    /// realistic fraction of the primary; every fifth bin is a transient
    /// (`transient > 0`) and one bin in eleven has a `kappa` extreme, so the
    /// azimuth pull and the ambient fold are both exercised.
    fn encode_args(n: usize, seed: u64) -> Vec<HoaEncodeBinArgs> {
        let mut state = seed;
        (0..n)
            .map(|k| HoaEncodeBinArgs {
                p_l: Complex::new(next_f64(&mut state), next_f64(&mut state)),
                p_r: Complex::new(next_f64(&mut state), next_f64(&mut state)),
                a_l: Complex::new(next_f64(&mut state), next_f64(&mut state)).scale(0.3),
                a_r: Complex::new(next_f64(&mut state), next_f64(&mut state)).scale(0.3),
                kappa: if k % 11 == 0 {
                    (k % 2) as f64
                } else {
                    0.8 * ((k % 7) as f64 / 7.0)
                },
                transient: if k % 5 == 0 { 0.25 } else { 0.0 },
            })
            .collect()
    }

    fn zero(x: f64) -> Complex {
        Complex::new(x, 0.0)
    }

    /// Bins that hit the CPU encoder's boundary branches instead of the dense
    /// random interior: exact silence (every input zero), ambient zero with a
    /// nonzero primary (`a = 0, p != 0`), and a zero primary with nonzero
    /// ambient (`p = 0, a != 0`, where the ambient branch runs and the primary
    /// radius is zero). Signed zeros and a transient/`kappa` extreme are
    /// included because the CPU's `from_polar` propagates the sign of zero.
    fn special_encode_args() -> Vec<HoaEncodeBinArgs> {
        let p = Complex::new(1.25, -0.75);
        let p2 = Complex::new(-2.5, 0.5);
        let a = Complex::new(0.5, -1.5);
        let a2 = Complex::new(-0.25, 2.0);
        vec![
            // Exact silence, two kappa/transient extremes.
            HoaEncodeBinArgs {
                p_l: zero(0.0),
                p_r: zero(0.0),
                a_l: zero(0.0),
                a_r: zero(0.0),
                kappa: 0.0,
                transient: 0.0,
            },
            HoaEncodeBinArgs {
                p_l: zero(-0.0),
                p_r: zero(0.0),
                a_l: zero(-0.0),
                a_r: zero(0.0),
                kappa: 1.0,
                transient: 0.75,
            },
            // a = 0, p != 0: the ambient branch is skipped, e_ambient == 0.
            HoaEncodeBinArgs {
                p_l: p,
                p_r: p2,
                a_l: zero(0.0),
                a_r: zero(0.0),
                kappa: 0.0,
                transient: 0.0,
            },
            HoaEncodeBinArgs {
                p_l: p,
                p_r: p2,
                a_l: zero(0.0),
                a_r: zero(0.0),
                kappa: 0.8,
                transient: 0.5,
            },
            // a = 0 with a single-sided primary.
            HoaEncodeBinArgs {
                p_l: p,
                p_r: zero(0.0),
                a_l: zero(0.0),
                a_r: zero(0.0),
                kappa: 0.0,
                transient: 0.0,
            },
            // p = 0, a != 0: the ambient branch runs, the primary is zero.
            HoaEncodeBinArgs {
                p_l: zero(0.0),
                p_r: zero(0.0),
                a_l: a,
                a_r: a2,
                kappa: 0.0,
                transient: 0.0,
            },
            HoaEncodeBinArgs {
                p_l: zero(0.0),
                p_r: zero(0.0),
                a_l: a,
                a_r: a2,
                kappa: 1.0,
                transient: 0.5,
            },
            // p = 0 with a single-sided ambient.
            HoaEncodeBinArgs {
                p_l: zero(0.0),
                p_r: zero(0.0),
                a_l: a,
                a_r: zero(0.0),
                kappa: 0.3,
                transient: 0.0,
            },
        ]
    }

    /// Test-only red leg: `ABRAS_SABOTAGE_HOA_ENCODE_ZERO_INIT=1` runs the
    /// special bins through a kernel whose ambient zero-init is replaced by a
    /// poison value, so the exact-silence and zero-ambient bins must disagree
    /// with the CPU reference and this test fails. Unset, the production
    /// kernel is used and the test is green.
    fn zero_init_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_HOA_ENCODE_ZERO_INIT")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }

    /// The batched GPU encode must reproduce
    /// [`crate::upmix::hoa_encode_bin_with_seeds`] bit for bit on every field:
    /// the encoded frame, the channel-ascending energy ledger, and the full
    /// primary/ambient/`dir_sh` decomposition.
    ///
    /// `1` and `129` cover the 128-thread block tail and the exact block edge.
    #[test]
    fn hoa_encode_bins_gpu_is_bit_identical_to_the_cpu_reference() {
        let Some(gpu) =
            encode_gpu_or_skip("hoa_encode_bins_gpu_is_bit_identical_to_the_cpu_reference")
        else {
            return;
        };
        let seeds = crate::upmix::hoa_seeds();
        for &n in &[1usize, 37, 129] {
            let args = encode_args(n, 0xE0C0_DE00_0000_0001 ^ n as u64);
            let host = hoa_encode_host_tables(&args, seeds);
            let out = gpu.encode(&host, n, 7, true).expect("GPU HOA encode");
            let full = out.full.as_ref().expect("write_all requested");
            let cpu = hoa_encode_bins_cpu(&args);
            let mut comparisons = 0usize;
            for (b, a) in args.iter().enumerate() {
                let bin = crate::upmix::hoa_encode_bin_with_seeds(
                    a.p_l,
                    a.p_r,
                    a.a_l,
                    a.a_r,
                    a.kappa,
                    a.transient,
                    seeds,
                );
                assert_eq!(
                    out.e_sh[b].to_bits(),
                    cpu.e_sh[b].to_bits(),
                    "bin {b}: energy differs, gpu {:e} vs cpu {:e}",
                    out.e_sh[b],
                    cpu.e_sh[b]
                );
                for c in 0..HOA_CH {
                    let idx = b * HOA_CH + c;
                    let pairs = [
                        ("sh.re", out.sh_re[idx], bin.sh[c].re),
                        ("sh.im", out.sh_im[idx], bin.sh[c].im),
                        ("primary.re", full.prim_re[idx], bin.primary[c].re),
                        ("primary.im", full.prim_im[idx], bin.primary[c].im),
                        ("ambient.re", full.amb_re[idx], bin.ambient[c].re),
                        ("ambient.im", full.amb_im[idx], bin.ambient[c].im),
                        ("dir_sh", full.dir_sh[idx], bin.dir_sh[c]),
                    ];
                    for (name, gpu_v, cpu_v) in pairs {
                        assert_eq!(
                            gpu_v.to_bits(),
                            cpu_v.to_bits(),
                            "bin {b} channel {c} {name}: gpu {gpu_v:e} vs cpu {cpu_v:e}"
                        );
                        comparisons += 1;
                    }
                }
            }
            eprintln!("hoa encode GPU parity: n={n}, {comparisons} bit-exact field comparisons");
        }
    }

    /// Boundary bins: exact silence, `a = 0 / p != 0`, and `p = 0 / a != 0`
    /// must be bit-identical to the CPU encoder on every field, including the
    /// signed zeros `from_polar(0.0, phase)` produces.
    ///
    /// Red leg: `ABRAS_SABOTAGE_HOA_ENCODE_ZERO_INIT=1` runs the same bins
    /// through a kernel whose ambient zero-init is poisoned; the silence and
    /// zero-ambient bins then carry ambient energy the CPU does not have and
    /// the bit comparison fails. The `p = 0 / a != 0` bins keep the ambient
    /// branch live, so the harness also proves the branch is not skipped.
    #[test]
    fn hoa_encode_special_bins_are_bit_identical_to_the_cpu_reference() {
        let Some(gpu) =
            encode_gpu_or_skip("hoa_encode_special_bins_are_bit_identical_to_the_cpu_reference")
        else {
            return;
        };
        use abras_cuda::hoa_encode::HoaEncodeSabotage;
        let seeds = crate::upmix::hoa_seeds();
        let args = special_encode_args();
        let n = args.len();
        let host = hoa_encode_host_tables(&args, seeds);
        let sabotaged = zero_init_sabotage();
        let out = if sabotaged {
            gpu.encode_with_sabotage(&host, n, 7, true, HoaEncodeSabotage::SkipAmbientZeroInit)
                .expect("sabotaged GPU HOA encode")
        } else {
            gpu.encode(&host, n, 7, true).expect("GPU HOA encode")
        };
        let full = out.full.as_ref().expect("write_all requested");
        let cpu = hoa_encode_bins_cpu(&args);
        let mut comparisons = 0usize;
        for (b, a) in args.iter().enumerate() {
            let bin = crate::upmix::hoa_encode_bin_with_seeds(
                a.p_l,
                a.p_r,
                a.a_l,
                a.a_r,
                a.kappa,
                a.transient,
                seeds,
            );
            assert_eq!(
                out.e_sh[b].to_bits(),
                cpu.e_sh[b].to_bits(),
                "special bin {b}: energy differs, gpu {:e} vs cpu {:e}",
                out.e_sh[b],
                cpu.e_sh[b]
            );
            for c in 0..HOA_CH {
                let idx = b * HOA_CH + c;
                let pairs = [
                    ("sh.re", out.sh_re[idx], bin.sh[c].re),
                    ("sh.im", out.sh_im[idx], bin.sh[c].im),
                    ("primary.re", full.prim_re[idx], bin.primary[c].re),
                    ("primary.im", full.prim_im[idx], bin.primary[c].im),
                    ("ambient.re", full.amb_re[idx], bin.ambient[c].re),
                    ("ambient.im", full.amb_im[idx], bin.ambient[c].im),
                    ("dir_sh", full.dir_sh[idx], bin.dir_sh[c]),
                ];
                for (name, gpu_v, cpu_v) in pairs {
                    assert_eq!(
                        gpu_v.to_bits(),
                        cpu_v.to_bits(),
                        "special bin {b} channel {c} {name}: gpu {gpu_v:e} vs cpu {cpu_v:e}"
                    );
                    comparisons += 1;
                }
            }
        }
        // The silence bins must be exactly zero (either sign), and the
        // zero-ambient bins must carry no ambient energy at all.
        for b in 0..2 {
            for c in 0..HOA_CH {
                assert_eq!(
                    out.sh_re[b * HOA_CH + c].to_bits() & !(1u64 << 63),
                    0,
                    "silence bin {b} channel {c} sh.re is not zero"
                );
                assert_eq!(
                    out.sh_im[b * HOA_CH + c].to_bits() & !(1u64 << 63),
                    0,
                    "silence bin {b} channel {c} sh.im is not zero"
                );
                assert_eq!(
                    full.amb_re[b * HOA_CH + c].to_bits(),
                    0.0f64.to_bits(),
                    "silence bin {b} channel {c} ambient.re is not +0.0"
                );
            }
        }
        eprintln!(
            "hoa encode special bins: n={n}, {comparisons} bit-exact field comparisons, \
             sabotage={sabotaged}"
        );
    }

    /// Sabotage Rule: the parity harness must discriminate device arithmetic.
    /// Re-running the same kernel with `max_order = 6` drops the order-7 SH
    /// block (and, through `y_sq`, perturbs every normalised channel), so the
    /// dropped run must differ from both the clean device run and the CPU
    /// reference; only the `dir_sh` channels of order 7 are guaranteed zero.
    #[test]
    fn hoa_encode_sabotage_drops_order7_and_breaks_parity() {
        let Some(gpu) = encode_gpu_or_skip("hoa_encode_sabotage_drops_order7_and_breaks_parity")
        else {
            return;
        };
        let seeds = crate::upmix::hoa_seeds();
        let n = 37usize;
        let args = encode_args(n, 0x5AB0_7A6E_0000_0007);
        let host = hoa_encode_host_tables(&args, seeds);
        let clean = gpu.encode(&host, n, 7, true).expect("clean encode");
        let dropped = gpu.encode(&host, n, 6, true).expect("drop-order7 encode");
        let cpu = hoa_encode_bins_cpu(&args);
        assert_eq!(cpu.sh.len(), n, "CPU reference bin count");
        let mut moved_vs_clean = 0usize;
        let mut moved_vs_cpu = 0usize;
        for (b, cpu_row) in cpu.sh.iter().enumerate() {
            for (c, cpu_bin) in cpu_row.iter().enumerate() {
                let idx = b * HOA_CH + c;
                if clean.sh_re[idx].to_bits() != dropped.sh_re[idx].to_bits()
                    || clean.sh_im[idx].to_bits() != dropped.sh_im[idx].to_bits()
                {
                    moved_vs_clean += 1;
                }
                if dropped.sh_re[idx].to_bits() != cpu_bin.re.to_bits()
                    || dropped.sh_im[idx].to_bits() != cpu_bin.im.to_bits()
                {
                    moved_vs_cpu += 1;
                }
            }
        }
        assert!(
            moved_vs_clean > 0,
            "SABOTAGE FAILED: dropping order 7 left every device output bit-identical"
        );
        assert!(
            moved_vs_cpu > 0,
            "SABOTAGE FAILED: the dropped-order run still matched the CPU reference"
        );
        let full = dropped.full.as_ref().expect("write_all requested");
        for b in 0..n {
            for c in 49..HOA_CH {
                assert_eq!(
                    full.dir_sh[b * HOA_CH + c],
                    0.0,
                    "bin {b}: order-7 dir_sh channel {c} was not dropped"
                );
            }
        }
        eprintln!(
            "hoa encode sabotage: drop-order7 moved {moved_vs_clean} outputs vs clean and \
             {moved_vs_cpu} vs the CPU reference"
        );
    }

    /// The measured gate must keep sub-crossover batches on the CPU body and
    /// send at-gate batches to the device, with the same bits either way.
    ///
    /// Red leg: `ABRAS_SABOTAGE_HOA_ENCODE_CPU_ONLY=1` closes the gate, so the
    /// at-gate call returns `None` and this test fails.
    #[test]
    fn encode_gate_keeps_short_batches_on_the_cpu() {
        let Some(_gpu) = encode_gpu_or_skip("encode_gate_keeps_short_batches_on_the_cpu") else {
            return;
        };
        let short = encode_args(HOA_ENCODE_GPU_MIN_BINS - 1, 0x600D_0000_0000_0001);
        assert!(
            try_hoa_encode_bins_gpu(&short).is_none(),
            "a {}-bin batch is below the measured {HOA_ENCODE_GPU_MIN_BINS}-bin gate but \
             dispatched the GPU",
            short.len()
        );
        let at = encode_args(HOA_ENCODE_GPU_MIN_BINS, 0x600D_0000_0000_0002);
        let gpu = try_hoa_encode_bins_gpu(&at).expect("at the gate the GPU must dispatch");
        let cpu = hoa_encode_bins_cpu(&at);
        for b in 0..at.len() {
            for c in 0..HOA_CH {
                assert_eq!(
                    gpu.sh[b][c].re.to_bits(),
                    cpu.sh[b][c].re.to_bits(),
                    "bin {b} channel {c} sh.re"
                );
                assert_eq!(
                    gpu.sh[b][c].im.to_bits(),
                    cpu.sh[b][c].im.to_bits(),
                    "bin {b} channel {c} sh.im"
                );
            }
            assert_eq!(
                gpu.e_sh[b].to_bits(),
                cpu.e_sh[b].to_bits(),
                "bin {b} energy"
            );
        }
    }

    /// The open-gate lever must force the below-crossover losing shape through
    /// the device path and the fallback it replaces must be the CPU reference,
    /// so a wrong gate comparison or constant cannot pass every test.
    ///
    /// Red leg: `ABRAS_SABOTAGE_HOA_ENCODE_IGNORE_GATE=1` opens the gate, the
    /// sub-crossover batch dispatches, and this test fails.
    #[test]
    fn encode_gate_keeps_sub_crossover_batches_on_the_cpu() {
        let Some(_gpu) = encode_gpu_or_skip("encode_gate_keeps_sub_crossover_batches_on_the_cpu")
        else {
            return;
        };
        let short = encode_args(HOA_ENCODE_GPU_MIN_BINS - 1, 0x600D_0000_0000_0003);
        assert!(
            try_hoa_encode_bins_gpu(&short).is_none(),
            "the GPU encode gate let {} bins through (gate {HOA_ENCODE_GPU_MIN_BINS})",
            short.len()
        );
        let dispatched = hoa_encode_bins(&short);
        let cpu = hoa_encode_bins_cpu(&short);
        for b in 0..short.len() {
            for c in 0..HOA_CH {
                assert_eq!(
                    dispatched.sh[b][c].re.to_bits(),
                    cpu.sh[b][c].re.to_bits(),
                    "bin {b} channel {c} sh.re"
                );
                assert_eq!(
                    dispatched.sh[b][c].im.to_bits(),
                    cpu.sh[b][c].im.to_bits(),
                    "bin {b} channel {c} sh.im"
                );
            }
            assert_eq!(
                dispatched.e_sh[b].to_bits(),
                cpu.e_sh[b].to_bits(),
                "bin {b} energy"
            );
        }
    }
}
