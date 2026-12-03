//! GPU counterpart of the order-7 spherical-harmonic evaluation in [`crate::hoa`].
//!
//! [`crate::hoa::eval_sh_order7`] is a pure elementwise function of `(az, el)`:
//! 64 ACN/N3D channels with no cross-channel reduction. The GPU copy
//! (`abras_hoa_sh_order7`, `crates/abras-cuda/kernels/hoa_sh.cu`, owned by
//! [`abras_cuda::hoa_sh`]) maps one thread to each `(direction, channel)` and
//! reproduces the CPU value bit for bit:
//!
//! - the device performs only ordered IEEE multiply / subtract / divide /
//!   square root, in the CPU's operation order;
//! - every transcendental (`sin(el)`, `cos(m·az)`, `sin(m·az)`) and the 64 N3D
//!   normalization factors are evaluated on the host with the reference
//!   expressions, because CUDA `sin`/`cos` are not correctly rounded;
//! - `__dsqrt_rn` / `__ddiv_rn` are correctly rounded, identical to Rust
//!   `f64::sqrt` and `/`.
//!
//! [`try_eval_sh_order7_gpu`] is the GPU entry; [`eval_sh_order7_grid`] is the
//! dispatch that falls back to the CPU when no device/runtime is available.
//! Device results are recorded in [`crate::cuda_report`] under stage `"hoa-sh"`.
//!
//! # Verification
//!
//! The parity test asserts `f64::to_bits` equality over the 144-node
//! order-7 quadrature grid plus a deterministic 257-point az/el sweep and
//! explicit edge directions, under `ABRAS_REQUIRE_CUDA_TESTS` semantics
//! (a missing GPU is a loud skip by default and a hard failure when the
//! variable is set). The sabotage test recompiles the kernel with a dropped
//! order-7 block and with reordered Legendre subtraction operands and requires
//! both perturbations to break bit equality in exactly the channels the
//! perturbation can affect. The CPU-vs-GPU benchmark is `#[ignore]`d.
//!
//! # HOA bed encode
//!
//! [`hoa_bed_encode_cpu`] is the CPU reference for the bed-encode mirror of
//! [`crate::hoa::HoaBedDecoder::decode_interleaved`]: the transpose of the same
//! `[feed][acn]` MAC, with the decoder's exact-zero weight skip preserved.
//! [`try_hoa_bed_encode_gpu`] is its GPU entry (`abras_hoa_bed_encode`,
//! `crates/abras-cuda/kernels/hoa_bed_encode.cu`) and [`hoa_bed_encode`] is the
//! dispatch. Its parity test and red-first dropped-feed sabotage leg are below.
//! `hoa_bed_encode_seam_dispatches_the_gpu_at_a_block_shape` proves the seam
//! really takes the device branch (the `hoa-bed-encode` counter moves) and is
//! red under `ABRAS_SABOTAGE_HOA_BED_ENCODE_CPU_ONLY=1`; the device-free tests
//! `hoa_bed_encode_seam_matches_the_cpu_reference_without_a_device`,
//! `hoa_bed_encode_cpu_is_the_transpose_of_the_bed_decode` and
//! `hoa_bed_encode_cpu_skips_zero_weights_and_empty_blocks` pin the shipped
//! CPU-fallback wiring and the decoder transpose on a host with no GPU.

use crate::hoa::{HOA_CH, SphereNode, eval_sh_order7};

/// Measured crossover for the GPU SH grid: below this many directions the
/// host-to-device trig tables and the launch/readback cost dominate.
///
/// `bench_hoa_sh_cpu_vs_gpu` (release, RTX 5070 / sm_120a, end-to-end
/// dispatch including the host trig/norm tables and H2D/D2H), median of 7:
///
/// | dirs | cpu_ms | gpu_ms | speedup |
/// |---|---|---|---|
/// | 144 | 0.153 | 0.056 | 2.75x |
/// | 1024 | 1.131 | 0.220 | 5.14x |
/// | 16384 | 18.694 | 3.269 | 5.72x |
/// | 65536 | 74.054 | 14.612 | 5.07x |
///
/// 144 is the order-7 quadrature grid `magls::sh_grid` is built on and the
/// smallest measured win, so it is the gate. A first run measured 0.87x at
/// 1024 dirs; that cell was not reproduced under load (the rerun above
/// measured 5.14x), so it is an unreproduced outlier, not a crossover. The
/// gate therefore sits at the 144-node production shape, the only shape the
/// production path dispatches below 1024 dirs and the smallest measured win.
pub const HOA_SH_GPU_MIN_DIRS: usize = 144;

/// Test-only: close the GPU SH gate so every caller stays on the CPU body.
/// Red leg for [`tests::magls_sh_grid_dispatches_the_gpu_grid`], proving that
/// test really observes the production dispatch. Shipped builds answer a
/// constant, never `getenv`.
#[cfg(test)]
fn hoa_sh_cpu_only_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_HOA_SH_CPU_ONLY")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn hoa_sh_cpu_only_sabotage() -> bool {
    false
}

/// Test-only: open the GPU SH gate so a sub-crossover grid dispatches anyway.
/// Red leg for [`tests::sh_gate_keeps_sub_crossover_grids_on_the_cpu`], the
/// gate-open counterpart of [`hoa_sh_cpu_only_sabotage`]: without this leg a
/// wrong `>=`/`>` in the gate, or a dropped gate, would still pass every test,
/// because the at-gate test only observes the winning side.
///
/// [`hoa_sh_cpu_only_sabotage`] takes precedence when both are set. Shipped
/// builds answer a constant, never `getenv`.
#[cfg(test)]
fn hoa_sh_ignore_gate_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_HOA_SH_IGNORE_GATE")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn hoa_sh_ignore_gate_sabotage() -> bool {
    false
}

/// Evaluate 64 order-7 ACN/N3D harmonics per direction on the GPU.
///
/// `dirs` are `[az_rad, el_rad]` pairs; the result is row-major
/// `dirs.len() × 64`, bit-identical to `eval_sh_order7(az, el)` per row.
/// Returns `None` when the shape is below [`HOA_SH_GPU_MIN_DIRS`], no CUDA
/// runtime is available, or the device call fails; the CPU choice and the
/// failures are recorded in [`crate::cuda_report`] as a CPU fallback.
pub fn try_eval_sh_order7_gpu(dirs: &[[f64; 2]]) -> Option<Vec<[f64; HOA_CH]>> {
    if hoa_sh_cpu_only_sabotage() {
        crate::cuda_report::record_cpu_fallback("hoa-sh", "sabotage: CPU-only leg");
        return None;
    }
    if dirs.len() < HOA_SH_GPU_MIN_DIRS && !hoa_sh_ignore_gate_sabotage() {
        crate::cuda_report::record_cpu_fallback(
            "hoa-sh",
            format!(
                "below the measured GPU crossover: dirs={} < {HOA_SH_GPU_MIN_DIRS}",
                dirs.len()
            ),
        );
        return None;
    }
    let gpu = match abras_cuda::hoa_sh::HoaShGpu::shared() {
        Ok(gpu) => gpu,
        Err(e) => {
            crate::cuda_report::record_cpu_fallback("hoa-sh", e);
            return None;
        }
    };
    let tuples: Vec<(f64, f64)> = dirs.iter().map(|d| (d[0], d[1])).collect();
    match gpu.eval_order7(&tuples) {
        Ok(flat) => {
            crate::cuda_report::record_gpu(
                "hoa-sh",
                format!(
                    "kernel=abras_hoa_sh_order7, {} directions x {HOA_CH} channels",
                    dirs.len()
                ),
            );
            Some(reshape(flat))
        }
        Err(e) => {
            crate::cuda_report::record_cpu_fallback("hoa-sh", e);
            None
        }
    }
}

/// Dispatch: the GPU basis when a device is available, else the CPU reference.
///
/// The two paths are bit-identical, so callers cannot observe which one ran
/// (`cuda_report` records it out of band).
pub fn eval_sh_order7_grid(dirs: &[[f64; 2]]) -> Vec<[f64; HOA_CH]> {
    if let Some(grid) = try_eval_sh_order7_gpu(dirs) {
        return grid;
    }
    dirs.iter().map(|d| eval_sh_order7(d[0], d[1])).collect()
}

/// GPU rows for a quadrature node set, the shape of `magls::sh_grid`.
///
/// Returns `None` when the device path is unavailable; callers keep the CPU
/// `sh_grid` fallback.
pub fn try_sh_grid_gpu(nodes: &[SphereNode]) -> Option<Vec<[f64; HOA_CH]>> {
    let dirs: Vec<[f64; 2]> = nodes.iter().map(|n| [n.az_rad, n.el_rad]).collect();
    try_eval_sh_order7_gpu(&dirs)
}

fn reshape(flat: Vec<f64>) -> Vec<[f64; HOA_CH]> {
    let (rows, rest) = flat.as_chunks::<HOA_CH>();
    assert!(
        rest.is_empty(),
        "GPU output is a whole number of rows: {} trailing samples",
        rest.len()
    );
    rows.to_vec()
}

/// CPU reference for the order-7 HOA bed encode: the exact transpose of
/// [`crate::hoa::HoaBedDecoder::decode_interleaved`].
///
/// `weights` is `[feed][acn]`; `feeds` is `[feed][frame]` row-major; `out` is
/// `[frame][acn]` row-major. Every output sample accumulates the feeds in
/// ascending order from `0.0`, and exact-zero weights are skipped exactly as
/// the decoder skips them, so `0.0 * NaN` never enters an accumulator.
pub fn hoa_bed_encode_cpu(
    weights: &[[f64; HOA_CH]],
    feeds: &[f64],
    frames: usize,
    out: &mut [f64],
) {
    let n_feeds = weights.len();
    assert_eq!(
        feeds.len(),
        n_feeds * frames,
        "the bed block must be feeds * frames samples"
    );
    assert_eq!(
        out.len(),
        frames * HOA_CH,
        "the bus block must be frames * 64 samples"
    );
    out.fill(0.0);
    for (s, w) in weights.iter().enumerate() {
        let src = &feeds[s * frames..(s + 1) * frames];
        for (t, &x) in src.iter().enumerate() {
            let row = &mut out[t * HOA_CH..(t + 1) * HOA_CH];
            for (c, o) in row.iter_mut().enumerate() {
                if w[c] != 0.0 {
                    *o += w[c] * x;
                }
            }
        }
    }
}

/// Test-only: close the bed-encode device branch so [`hoa_bed_encode`] runs the
/// CPU body at every shape.
///
/// Red leg for [`tests::hoa_bed_encode_seam_dispatches_the_gpu_at_a_block_shape`]:
/// with the branch guarded off, `try_hoa_bed_encode_gpu` returns `None`, the
/// seam records a CPU fallback instead of a GPU call, and the dispatch
/// assertion fails. The same lever forces the shipped fallback on a GPU host,
/// which is how
/// [`tests::hoa_bed_encode_seam_matches_the_cpu_reference_without_a_device`]
/// exercises that branch on every machine. Shipped builds answer a constant,
/// never `getenv`.
#[cfg(test)]
fn hoa_bed_encode_cpu_only_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_HOA_BED_ENCODE_CPU_ONLY")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn hoa_bed_encode_cpu_only_sabotage() -> bool {
    false
}

/// Encode bed feeds into interleaved order-7 ACN/N3D frames on the GPU.
///
/// `terms` is the kernel's accumulation depth: the number of leading feeds
/// summed into every output cell. Production passes `weights.len()`; a parity
/// test's sabotage leg passes one fewer, so device-side arithmetic (not the
/// staged inputs) is what turns the comparison red.
///
/// Returns `None` when no CUDA runtime is available, the shapes are empty, or
/// the device call fails; the failure is recorded as a CPU fallback.
///
/// Dispatch: this entry point has no eligibility gate of its own — it attempts
/// the device whenever a runtime exists. The production caller
/// (`abras_spatial::encode_hoa_block`) decides CPU vs GPU before calling, via
/// `hoa_encode_gpu_eligible`'s measured object-count / object-sample crossover
/// (`crates/abras-spatial/src/lib.rs:952`) and records the losing shape as a
/// CPU fallback; [`hoa_bed_encode`] is the ungated wrapper for direct calls.
pub fn try_hoa_bed_encode_gpu(
    weights: &[[f64; HOA_CH]],
    feeds: &[f64],
    frames: usize,
    terms: usize,
) -> Option<Vec<f64>> {
    if hoa_bed_encode_cpu_only_sabotage() {
        crate::cuda_report::record_cpu_fallback("hoa-bed-encode", "sabotage: CPU-only leg");
        return None;
    }
    if frames == 0 || weights.is_empty() {
        return None;
    }
    let gpu = match abras_cuda::hoa_bed_encode::HoaBedEncodeGpu::shared() {
        Ok(gpu) => gpu,
        Err(e) => {
            crate::cuda_report::record_cpu_fallback("hoa-bed-encode", e);
            return None;
        }
    };
    let n_feeds = weights.len();
    let flat_w: Vec<f64> = weights.iter().flatten().copied().collect();
    match gpu.encode(&flat_w, feeds, frames, n_feeds, terms) {
        Ok(bus) => {
            crate::cuda_report::record_gpu(
                "hoa-bed-encode",
                format!(
                    "kernel=abras_hoa_bed_encode, feeds={n_feeds}, terms={terms}, frames={frames}"
                ),
            );
            Some(bus)
        }
        Err(e) => {
            crate::cuda_report::record_cpu_fallback("hoa-bed-encode", e);
            None
        }
    }
}

/// Dispatch: the GPU bed encode when a device is available, else the CPU
/// reference. The two paths are bit-identical, so callers cannot observe which
/// one ran (`cuda_report` records it out of band).
///
/// `terms` is documented on [`try_hoa_bed_encode_gpu`]; production passes
/// `weights.len()`.
///
/// There is no gate here: a direct call always attempts the device. The
/// production path is gated at the caller (`abras_spatial::encode_hoa_block`
/// via `hoa_encode_gpu_eligible`), so a shape below the measured crossover
/// never reaches this wrapper in the product.
pub fn hoa_bed_encode(
    weights: &[[f64; HOA_CH]],
    feeds: &[f64],
    frames: usize,
    terms: usize,
) -> Vec<f64> {
    if let Some(bus) = try_hoa_bed_encode_gpu(weights, feeds, frames, terms) {
        return bus;
    }
    let mut out = vec![0.0; frames * HOA_CH];
    hoa_bed_encode_cpu(weights, feeds, frames, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hoa::HoaBedDecoder;
    use abras_cuda::hoa_bed_encode::HoaBedEncodeGpu;
    use abras_cuda::hoa_sh::{HoaShGpu, HoaShSabotage};
    use std::sync::Arc;

    /// Policy-routed device handle: a missing GPU skips loudly, and
    /// `ABRAS_REQUIRE_CUDA_TESTS` turns that skip into a hard failure.
    fn gpu_or_skip(test_name: &str) -> Option<Arc<HoaShGpu>> {
        use crate::cuda_test_policy as policy;
        let got = if policy::cuda_unavailable_forced() {
            Err("forced unavailable by ABRAS_SABOTAGE_CUDA_UNAVAILABLE".to_string())
        } else {
            HoaShGpu::shared()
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

    /// A deterministic direction grid: the exact 144-node order-7 quadrature
    /// grid, a 257-point az/el sweep, and explicit edge directions (poles,
    /// azimuth wrap, the `sin(el).clamp(-1,1)` boundary).
    fn deterministic_dirs() -> Vec<[f64; 2]> {
        let mut dirs: Vec<[f64; 2]> = crate::hoa::sphere_quadrature_order7()
            .into_iter()
            .map(|n| [n.az_rad, n.el_rad])
            .collect();
        for k in 0..257usize {
            let az = k as f64 * 0.137 + 0.011;
            let el = -1.45 + k as f64 * 0.011_328_125;
            dirs.push([az, el]);
        }
        let half_pi = std::f64::consts::FRAC_PI_2;
        dirs.push([0.0, 0.0]);
        dirs.push([half_pi, half_pi]);
        dirs.push([-3.0, -half_pi]);
        dirs.push([7.5, 2.5]);
        dirs.push([0.0, -0.7]);
        dirs.push([1.234, half_pi]);
        dirs.push([2.345, -half_pi]);
        dirs
    }

    /// ACN decode used to predict which channels a perturbation can touch:
    /// order `n` owns channels `[n*n, n*n + 2n]`, channel offset `n + m`.
    fn acn_decode(ch: usize) -> (usize, usize) {
        let mut n = 0usize;
        while ch > n * n + 2 * n {
            n += 1;
        }
        let m = ch as isize - (n * n + n) as isize;
        (n, m.unsigned_abs())
    }

    /// Strict bit parity: every one of `dirs × 64` outputs must match the CPU
    /// `f64::to_bits` for bit.
    #[test]
    fn eval_sh_order7_gpu_matches_cpu_bit_exactly() {
        let Some(gpu) = gpu_or_skip("eval_sh_order7_gpu_matches_cpu_bit_exactly") else {
            return;
        };
        let dirs = deterministic_dirs();
        let tuples: Vec<(f64, f64)> = dirs.iter().map(|d| (d[0], d[1])).collect();
        let flat = gpu.eval_order7(&tuples).expect("GPU order-7 SH evaluation");
        assert_eq!(flat.len(), dirs.len() * HOA_CH);

        let mut mismatches = 0usize;
        for (d, dir) in dirs.iter().enumerate() {
            let cpu = eval_sh_order7(dir[0], dir[1]);
            for c in 0..HOA_CH {
                let got = flat[d * HOA_CH + c];
                if got.to_bits() != cpu[c].to_bits() {
                    if mismatches < 8 {
                        eprintln!(
                            "mismatch dir {d} az={} el={} ch={c}: cpu={:#018x} gpu={:#018x} \
                             (cpu={} gpu={})",
                            dir[0],
                            dir[1],
                            cpu[c].to_bits(),
                            got.to_bits(),
                            cpu[c],
                            got
                        );
                    }
                    mismatches += 1;
                }
            }
        }
        assert_eq!(
            mismatches,
            0,
            "{} of {} (dir, channel) outputs differ in bits on {} (compiled {})",
            mismatches,
            dirs.len() * HOA_CH,
            gpu.device().name,
            gpu.arch()
        );
        eprintln!(
            "hoa_sh parity: {} directions x {HOA_CH} channels = {} comparisons, 0 bit \
             mismatches ({} / {}, compiled {})",
            dirs.len(),
            dirs.len() * HOA_CH,
            gpu.device().name,
            gpu.device().sm_arch(),
            gpu.arch()
        );
    }

    /// The production `magls::sh_grid` must reach this module's GPU path: at
    /// the 144-node quadrature grid the `hoa-sh` stage counter moves and every
    /// coefficient matches the CPU reference bit for bit.
    ///
    /// Red leg: `ABRAS_SABOTAGE_HOA_SH_CPU_ONLY=1` closes the gate, so no call
    /// in the process dispatches and the counter assertion fails.
    #[test]
    fn magls_sh_grid_dispatches_the_gpu_grid() {
        let Some(_gpu) = gpu_or_skip("magls_sh_grid_dispatches_the_gpu_grid") else {
            return;
        };
        let nodes = crate::hoa::sphere_quadrature_order7();
        assert_eq!(nodes.len(), HOA_SH_GPU_MIN_DIRS);
        let before = crate::cuda_report::stage_counts("hoa-sh");
        let grid = crate::magls::sh_grid(&nodes);
        let after = crate::cuda_report::stage_counts("hoa-sh");
        assert!(
            after.0 > before.0,
            "magls::sh_grid did not dispatch the GPU grid at {} nodes (gate \
             {HOA_SH_GPU_MIN_DIRS})",
            nodes.len()
        );
        let mut comparisons = 0usize;
        for (node, row) in nodes.iter().zip(grid.iter()) {
            let cpu = eval_sh_order7(node.az_rad, node.el_rad);
            for c in 0..HOA_CH {
                assert_eq!(
                    row[c].to_bits(),
                    cpu[c].to_bits(),
                    "magls::sh_grid node channel {c} differs: gpu {:e} vs cpu {:e}",
                    row[c],
                    cpu[c]
                );
                comparisons += 1;
            }
        }
        eprintln!("magls::sh_grid GPU dispatch: {comparisons} bit-exact comparisons");
    }

    /// The gate must keep sub-crossover grids on the CPU: at
    /// [`HOA_SH_GPU_MIN_DIRS`] - 1 directions the production dispatch
    /// ([`try_sh_grid_gpu`], the call `magls::sh_grid` makes) must decline the
    /// device, and the rows `magls::sh_grid` returns must still be the CPU
    /// reference basis.
    ///
    /// Red leg: `ABRAS_SABOTAGE_HOA_SH_IGNORE_GATE=1` opens the gate, the same
    /// sub-crossover call dispatches, and the "gate holds" assertion fails.
    #[test]
    fn sh_gate_keeps_sub_crossover_grids_on_the_cpu() {
        let Some(_gpu) = gpu_or_skip("sh_gate_keeps_sub_crossover_grids_on_the_cpu") else {
            return;
        };
        let nodes: Vec<SphereNode> = crate::hoa::sphere_quadrature_order7()
            .into_iter()
            .take(HOA_SH_GPU_MIN_DIRS - 1)
            .collect();
        assert_eq!(nodes.len(), HOA_SH_GPU_MIN_DIRS - 1);
        let gpu_rows = try_sh_grid_gpu(&nodes);
        assert!(
            gpu_rows.is_none(),
            "the GPU SH gate let {} directions through (gate {HOA_SH_GPU_MIN_DIRS})",
            nodes.len()
        );
        let grid = crate::magls::sh_grid(&nodes);
        let mut comparisons = 0usize;
        for (node, row) in nodes.iter().zip(grid.iter()) {
            let cpu = eval_sh_order7(node.az_rad, node.el_rad);
            for c in 0..HOA_CH {
                assert_eq!(
                    row[c].to_bits(),
                    cpu[c].to_bits(),
                    "sh_grid node channel {c} differs below the gate: {:e} vs cpu {:e}",
                    row[c],
                    cpu[c]
                );
                comparisons += 1;
            }
        }
        eprintln!(
            "hoa_sh gate: {} dirs stayed on the CPU, {comparisons} bit-exact comparisons",
            nodes.len()
        );
    }

    /// Sabotage Rule: the parity test must be shown to discriminate. Both
    /// perturbations must produce mismatches, and no channel outside the
    /// perturbation's reach may differ.
    #[test]
    fn sabotage_legs_break_bit_exact_parity() {
        let Some(gpu) = gpu_or_skip("sabotage_legs_break_bit_exact_parity") else {
            return;
        };
        let dirs = deterministic_dirs();
        let tuples: Vec<(f64, f64)> = dirs.iter().map(|d| (d[0], d[1])).collect();
        let cpu: Vec<[f64; HOA_CH]> = dirs.iter().map(|d| eval_sh_order7(d[0], d[1])).collect();

        // Drop the highest order block: only channels 49..64 (n = 7) may move.
        let dropped = gpu
            .eval_order7_with_sabotage(&tuples, HoaShSabotage::DropOrder7)
            .expect("sabotaged drop-order7 evaluation");
        let mut dropped_bad = 0usize;
        for (d, row) in cpu.iter().enumerate() {
            for c in 0..HOA_CH {
                if dropped[d * HOA_CH + c].to_bits() != row[c].to_bits() {
                    dropped_bad += 1;
                    assert!(
                        c >= 49,
                        "drop-order7 changed a lower-order channel {c} (dir {d})"
                    );
                }
            }
        }
        assert!(
            dropped_bad > 0,
            "SABOTAGE FAILED: dropping order 7 left every output bit-identical"
        );

        // Reorder the Legendre subtraction operands: only channels whose
        // recurrence runs (`n >= |m| + 2`) may move; every early return
        // (`n == |m|` or `n == |m| + 1`) must stay bit-identical.
        let reordered = gpu
            .eval_order7_with_sabotage(&tuples, HoaShSabotage::ReorderTerms)
            .expect("sabotaged reorder-terms evaluation");
        let mut reorder_bad = 0usize;
        let mut predicted = 0usize;
        for (d, row) in cpu.iter().enumerate() {
            for c in 0..HOA_CH {
                let (n, am) = acn_decode(c);
                let can_move = n >= am + 2;
                if can_move {
                    predicted += 1;
                }
                if reordered[d * HOA_CH + c].to_bits() != row[c].to_bits() {
                    reorder_bad += 1;
                    assert!(
                        can_move,
                        "reorder-terms changed channel {c} (n={n}, |m|={am}), whose \
                         recurrence has no subtraction (dir {d})"
                    );
                }
            }
        }
        assert!(
            reorder_bad > 0,
            "SABOTAGE FAILED: reordered Legendre terms left every output bit-identical"
        );
        eprintln!(
            "hoa_sh sabotage: drop-order7 moved {dropped_bad} outputs; reorder-terms moved \
             {reorder_bad} of {predicted} recurrence outputs and nothing else"
        );
    }

    /// CPU vs GPU over the same deterministic grid. GPU time includes the
    /// host-to-device trig/norm upload and the device-to-host readback, so this
    /// is the end-to-end dispatch cost, not the kernel alone.
    #[test]
    #[ignore = "benchmark: run with --ignored --nocapture"]
    fn bench_hoa_sh_cpu_vs_gpu() {
        let Some(gpu) = gpu_or_skip("bench_hoa_sh_cpu_vs_gpu") else {
            return;
        };
        fn median_us(warmup: usize, timed: usize, mut f: impl FnMut()) -> f64 {
            for _ in 0..warmup {
                f();
            }
            let mut samples = Vec::with_capacity(timed);
            for _ in 0..timed {
                let start = std::time::Instant::now();
                f();
                samples.push(start.elapsed().as_secs_f64() * 1e6);
            }
            samples.sort_by(|a, b| a.partial_cmp(b).expect("finite timings"));
            samples[samples.len() / 2]
        }

        println!(
            "hoa_sh CPU vs GPU: {} / {} (compiled {}), dirs x {HOA_CH} ACN channels",
            gpu.device().name,
            gpu.device().sm_arch(),
            gpu.arch()
        );
        println!("| dirs | outputs | cpu_ms | gpu_ms | speedup | transfer_MiB | bit_exact |");
        for &n_dirs in &[144usize, 1024, 16_384, 65_536] {
            let dirs: Vec<[f64; 2]> = (0..n_dirs)
                .map(|k| {
                    let az = k as f64 * 0.618_033_988_749_894_9 + 0.013;
                    let el =
                        (k as f64 * 0.414_213_562_373_095_1).sin() * std::f64::consts::FRAC_PI_2;
                    [az, el]
                })
                .collect();
            let tuples: Vec<(f64, f64)> = dirs.iter().map(|d| (d[0], d[1])).collect();

            let cpu_us = median_us(2, 7, || {
                let out: Vec<[f64; HOA_CH]> =
                    dirs.iter().map(|d| eval_sh_order7(d[0], d[1])).collect();
                std::hint::black_box(&out);
            });
            let gpu_us = median_us(2, 7, || {
                let out = gpu.eval_order7(&tuples).expect("GPU order-7 SH evaluation");
                std::hint::black_box(&out);
            });

            let flat = gpu.eval_order7(&tuples).expect("GPU evaluation for parity");
            let bit_exact = dirs.iter().enumerate().all(|(d, dir)| {
                let cpu = eval_sh_order7(dir[0], dir[1]);
                (0..HOA_CH).all(|c| flat[d * HOA_CH + c].to_bits() == cpu[c].to_bits())
            });
            assert!(
                bit_exact,
                "benchmark grid at {n_dirs} dirs is not bit-exact"
            );

            let transfer_mib = (n_dirs * abras_cuda::hoa_sh::HOA_SH_TRIG * 8
                + abras_cuda::hoa_sh::HOA_SH_CH * 8
                + n_dirs * HOA_CH * 8) as f64
                / (1024.0 * 1024.0);
            println!(
                "| {n_dirs} | {} | {:.3} | {:.3} | {:.2}x | {:.2} | {} |",
                n_dirs * HOA_CH,
                cpu_us / 1000.0,
                gpu_us / 1000.0,
                cpu_us / gpu_us,
                transfer_mib,
                if bit_exact { "yes" } else { "NO" }
            );
        }
    }

    /// Policy-routed bed-encode handle (same semantics as [`gpu_or_skip`]).
    fn bed_encode_gpu_or_skip(test_name: &str) -> Option<Arc<HoaBedEncodeGpu>> {
        use crate::cuda_test_policy as policy;
        let got = if policy::cuda_unavailable_forced() {
            Err("forced unavailable by ABRAS_SABOTAGE_CUDA_UNAVAILABLE".to_string())
        } else {
            HoaBedEncodeGpu::shared()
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

    /// Serializes the tests that sample the process-global `hoa-bed-encode`
    /// stage counters: both the dispatch test and the fallback test call the
    /// seam, which records a GPU call or a CPU fallback on the same stage, so
    /// one test must not sample the counter across another's dispatch.
    /// Poison-tolerant: a failed test must not cascade a lock panic.
    fn bed_encode_stage_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// [`reshape`] must reject a device block that is not a whole number of
    /// rows. The check is `assert!`, not `debug_assert!`, so a release build
    /// cannot silently drop the trailing samples of a short device result.
    #[test]
    fn reshape_rejects_a_partial_row_and_accepts_whole_rows() {
        let whole: Vec<f64> = (0..3 * HOA_CH).map(|i| i as f64).collect();
        let rows = reshape(whole);
        assert_eq!(rows.len(), 3, "whole rows");
        assert_eq!(rows[2][HOA_CH - 1], (3 * HOA_CH - 1) as f64, "last sample");

        let partial = std::panic::catch_unwind(|| reshape(vec![0.0; 2 * HOA_CH + 1]));
        assert!(
            partial.is_err(),
            "a partial trailing row must be a hard failure"
        );
        let sub_row = std::panic::catch_unwind(|| reshape(vec![0.0; HOA_CH - 1]));
        assert!(
            sub_row.is_err(),
            "a block shorter than one row must be a hard failure"
        );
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

    /// The 7.1.4 ring as the Plus renderer places it (`hoa.rs` tests).
    fn bed_dirs_714() -> Vec<(f64, f64)> {
        vec![
            (30.0, 0.0),
            (-30.0, 0.0),
            (0.0, 0.0),
            (142.5, 0.0),
            (-142.5, 0.0),
            (100.0, 0.0),
            (-100.0, 0.0),
            (45.0, 45.0),
            (-45.0, 45.0),
            (135.0, 45.0),
            (-135.0, 45.0),
            (0.0, 45.0),
        ]
    }

    /// BS.2051 9.1.6 directions (`hoa.rs` test transcription of LAYOUT_916).
    fn bed_dirs_916() -> Vec<(f64, f64)> {
        vec![
            (45.0, 0.0),
            (-45.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (63.434_948_822_922_01, 0.0),
            (-63.434_948_822_922_01, 0.0),
            (90.0, 0.0),
            (-90.0, 0.0),
            (135.0, 0.0),
            (-135.0, 0.0),
            (45.0, 35.264_389_682_754_654),
            (-45.0, 35.264_389_682_754_654),
            (90.0, 45.0),
            (-90.0, 45.0),
            (135.0, 35.264_389_682_754_654),
            (-135.0, 35.264_389_682_754_654),
        ]
    }

    /// Bit parity of the bed encode against its CPU reference, plus the
    /// load-bearing zero-weight skip: a zero weight row must not let a NaN feed
    /// poison any channel, and a single zero entry must protect its channel only.
    #[test]
    fn hoa_bed_encode_gpu_is_bit_identical_to_the_cpu_reference() {
        let Some(gpu) =
            bed_encode_gpu_or_skip("hoa_bed_encode_gpu_is_bit_identical_to_the_cpu_reference")
        else {
            return;
        };
        let mut state = 0xBEDE_0EC0_7E57_0001u64;
        let mut comparisons = 0usize;
        let mut skip_comparisons = 0usize;

        for (name, dirs) in [("7.1.4", bed_dirs_714()), ("9.1.6", bed_dirs_916())] {
            let dec = HoaBedDecoder::mode_matching(&dirs, 0.35).expect("max-rE bed decoder");
            let weights = dec.weights().to_vec();
            let n_feeds = weights.len();
            let flat_w: Vec<f64> = weights.iter().flatten().copied().collect();

            // frames = 0: an empty bus on both paths.
            let empty = hoa_bed_encode(&weights, &[], 0, n_feeds);
            assert!(empty.is_empty(), "{name}: frames=0 must stay empty");

            for frames in [1usize, 257] {
                let input: Vec<f64> = (0..n_feeds * frames)
                    .map(|_| next_f64(&mut state))
                    .collect();
                let mut cpu = vec![0.0_f64; frames * HOA_CH];
                hoa_bed_encode_cpu(&weights, &input, frames, &mut cpu);
                let got = gpu
                    .encode(&flat_w, &input, frames, n_feeds, n_feeds)
                    .expect("GPU bed encode");
                assert_eq!(got.len(), cpu.len(), "{name} frames={frames}: length");
                for (i, (g, c)) in got.iter().zip(cpu.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        c.to_bits(),
                        "{name} frames={frames} out[{i}]: gpu {g:e} != cpu {c:e}"
                    );
                    comparisons += 1;
                }
            }

            // Zero-weight skip: feed 0's weight row is all zeros while its input
            // row is all NaN. The CPU never multiplies them, so every output must
            // stay finite and bit-equal; a kernel without the skip yields NaN.
            let mut skip_w = weights.clone();
            skip_w[0] = [0.0; HOA_CH];
            let frames = 9usize;
            let mut input: Vec<f64> = (0..n_feeds * frames)
                .map(|_| next_f64(&mut state))
                .collect();
            input[..frames].fill(f64::NAN); // feed 0, all frames
            let mut cpu = vec![0.0_f64; frames * HOA_CH];
            hoa_bed_encode_cpu(&skip_w, &input, frames, &mut cpu);
            let skip_flat: Vec<f64> = skip_w.iter().flatten().copied().collect();
            let got = gpu
                .encode(&skip_flat, &input, frames, n_feeds, n_feeds)
                .expect("GPU bed encode zero-weight skip");
            for (i, (g, c)) in got.iter().zip(cpu.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    c.to_bits(),
                    "{name} zero-weight skip out[{i}]: gpu {g:e} != cpu {c:e}"
                );
                assert!(
                    g.is_finite(),
                    "{name} zero-weight skip out[{i}] is not finite"
                );
                skip_comparisons += 1;
            }

            // One zero entry protects exactly its channel: ACN 5 skips the NaN
            // feed and stays finite; ACN 4 still receives it.
            let mut part_w = weights.clone();
            part_w[0][5] = 0.0;
            let mut cpu = vec![0.0_f64; frames * HOA_CH];
            hoa_bed_encode_cpu(&part_w, &input, frames, &mut cpu);
            let part_flat: Vec<f64> = part_w.iter().flatten().copied().collect();
            let got = gpu
                .encode(&part_flat, &input, frames, n_feeds, n_feeds)
                .expect("GPU bed encode partial zero weight");
            for t in 0..frames {
                let c5 = got[t * HOA_CH + 5];
                assert!(
                    c5.is_finite(),
                    "{name} partial skip ACN 5 frame {t} is not finite"
                );
                assert_eq!(
                    c5.to_bits(),
                    cpu[t * HOA_CH + 5].to_bits(),
                    "{name} partial skip ACN 5 frame {t}"
                );
                assert!(
                    got[t * HOA_CH + 4].is_nan(),
                    "{name} ACN 4 must still see the NaN feed"
                );
            }
        }
        eprintln!(
            "hoa_bed_encode parity: {comparisons} bit-exact comparisons + \
             {skip_comparisons} zero-weight-skip comparisons, 0 mismatches ({} / {}, compiled {})",
            gpu.device().name,
            gpu.device().sm_arch(),
            gpu.arch()
        );
    }

    /// Sabotage Rule, red first: dropping the last feed's term must change bits,
    /// and only then is the clean run accepted.
    #[test]
    fn hoa_bed_encode_sabotage_drops_the_last_feed() {
        let Some(gpu) = bed_encode_gpu_or_skip("hoa_bed_encode_sabotage_drops_the_last_feed")
        else {
            return;
        };
        let dirs = bed_dirs_916();
        let dec = HoaBedDecoder::mode_matching(&dirs, 0.35).expect("max-rE bed decoder");
        let weights = dec.weights().to_vec();
        let n_feeds = weights.len();
        let flat_w: Vec<f64> = weights.iter().flatten().copied().collect();
        let frames = 64usize;
        let mut state = 0xBEDE_0EC0_7E57_0002u64;
        let input: Vec<f64> = (0..n_feeds * frames)
            .map(|_| next_f64(&mut state))
            .collect();
        let mut cpu = vec![0.0_f64; frames * HOA_CH];
        hoa_bed_encode_cpu(&weights, &input, frames, &mut cpu);

        let dropped = gpu
            .encode(&flat_w, &input, frames, n_feeds, n_feeds - 1)
            .expect("sabotaged GPU bed encode");
        let mismatched = dropped
            .iter()
            .zip(cpu.iter())
            .filter(|(g, c)| g.to_bits() != c.to_bits())
            .count();
        assert!(
            mismatched > 0,
            "SABOTAGE FAILED: dropping feed {} left every output bit-identical",
            n_feeds - 1
        );

        let clean = gpu
            .encode(&flat_w, &input, frames, n_feeds, n_feeds)
            .expect("clean GPU bed encode");
        let clean_mismatch = clean
            .iter()
            .zip(cpu.iter())
            .filter(|(g, c)| g.to_bits() != c.to_bits())
            .count();
        assert_eq!(
            clean_mismatch,
            0,
            "clean bed encode differs in {clean_mismatch} of {} outputs",
            clean.len()
        );
        eprintln!(
            "hoa_bed_encode sabotage: dropping feed {} moved {mismatched} of {} outputs; \
             clean run 0 mismatches",
            n_feeds - 1,
            dropped.len()
        );
    }

    /// The dispatch seam must take the device branch for a block shape:
    /// [`hoa_bed_encode`] moves the `hoa-bed-encode` GPU counter and returns
    /// the same bits as the CPU reference. The parity test above calls
    /// `HoaBedEncodeGpu::encode` directly, so without this test a seam that
    /// silently dropped the device branch would pass every test in this file.
    ///
    /// Red leg: `ABRAS_SABOTAGE_HOA_BED_ENCODE_CPU_ONLY=1` closes the device
    /// branch, `try_hoa_bed_encode_gpu` returns `None`, and this test fails.
    #[test]
    fn hoa_bed_encode_seam_dispatches_the_gpu_at_a_block_shape() {
        let Some(_gpu) =
            bed_encode_gpu_or_skip("hoa_bed_encode_seam_dispatches_the_gpu_at_a_block_shape")
        else {
            return;
        };
        let _stage = bed_encode_stage_test_lock();
        let dec = HoaBedDecoder::mode_matching(&bed_dirs_916(), 0.35).expect("max-rE bed decoder");
        let weights = dec.weights().to_vec();
        let n_feeds = weights.len();
        let frames = 257usize;
        let mut state = 0xBEDE_0EC0_7E57_0004u64;
        let input: Vec<f64> = (0..n_feeds * frames)
            .map(|_| next_f64(&mut state))
            .collect();

        let direct = try_hoa_bed_encode_gpu(&weights, &input, frames, n_feeds)
            .expect("a block shape must dispatch the bed encode on the device");
        let before = crate::cuda_report::stage_counts("hoa-bed-encode");
        let bus = hoa_bed_encode(&weights, &input, frames, n_feeds);
        let after = crate::cuda_report::stage_counts("hoa-bed-encode");
        assert!(
            after.0 > before.0,
            "hoa_bed_encode kept a {n_feeds}-feed x {frames}-frame block on the CPU \
             (hoa-bed-encode GPU calls {} -> {})",
            before.0,
            after.0
        );

        let mut cpu = vec![0.0_f64; frames * HOA_CH];
        hoa_bed_encode_cpu(&weights, &input, frames, &mut cpu);
        assert_eq!(bus.len(), cpu.len(), "seam output length");
        for (i, (g, c)) in direct.iter().zip(cpu.iter()).enumerate() {
            assert_eq!(g.to_bits(), c.to_bits(), "direct device path out[{i}]");
        }
        for (i, (g, c)) in bus.iter().zip(cpu.iter()).enumerate() {
            assert_eq!(g.to_bits(), c.to_bits(), "seam out[{i}]");
        }
        eprintln!(
            "hoa-bed-encode seam: {} outputs bit-exact, GPU counter {} -> {}",
            bus.len(),
            before.0,
            after.0
        );
    }

    /// The shipped CPU fallback with nonzero frames: [`hoa_bed_encode`] must
    /// return exactly [`hoa_bed_encode_cpu`] (including the decoder's exact-zero
    /// weight skip) on a `--features cuda` host with no device. This test never
    /// skips, so that branch runs on every machine; running it with
    /// `ABRAS_SABOTAGE_HOA_BED_ENCODE_CPU_ONLY=1` forces the same branch on a
    /// GPU host (and is the leg that reds the dispatch test above).
    #[test]
    fn hoa_bed_encode_seam_matches_the_cpu_reference_without_a_device() {
        let _stage = bed_encode_stage_test_lock();
        let mut state = 0xBEDE_0EC0_7E57_0005u64;
        for (name, dirs) in [("7.1.4", bed_dirs_714()), ("9.1.6", bed_dirs_916())] {
            let dec = HoaBedDecoder::mode_matching(&dirs, 0.35).expect("max-rE bed decoder");
            let weights = dec.weights().to_vec();
            let n_feeds = weights.len();
            let frames = 37usize;
            let input: Vec<f64> = (0..n_feeds * frames)
                .map(|_| next_f64(&mut state))
                .collect();
            let mut cpu = vec![0.0_f64; frames * HOA_CH];
            hoa_bed_encode_cpu(&weights, &input, frames, &mut cpu);
            let bus = hoa_bed_encode(&weights, &input, frames, n_feeds);
            assert_eq!(bus.len(), cpu.len(), "{name}: block length");
            for (i, (g, c)) in bus.iter().zip(cpu.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    c.to_bits(),
                    "{name} out[{i}]: seam {g:e} != cpu {c:e}"
                );
            }

            // Zero-weight skip through the seam: feed 0 contributes nothing, so
            // a NaN feed must not move any output bit or make one non-finite.
            let mut skip_w = weights.clone();
            skip_w[0] = [0.0; HOA_CH];
            let mut skip_in = input.clone();
            skip_in[..frames].fill(f64::NAN);
            let mut skip_cpu = vec![0.0_f64; frames * HOA_CH];
            hoa_bed_encode_cpu(&skip_w, &skip_in, frames, &mut skip_cpu);
            let skip_bus = hoa_bed_encode(&skip_w, &skip_in, frames, n_feeds);
            for (i, (g, c)) in skip_bus.iter().zip(skip_cpu.iter()).enumerate() {
                assert_eq!(g.to_bits(), c.to_bits(), "{name} zero-weight out[{i}]");
                assert!(g.is_finite(), "{name} zero-weight out[{i}] is not finite");
            }
        }

        // Empty shapes stay empty through the seam (frames == 0 takes the CPU
        // branch by construction, so this holds with or without a device).
        assert!(hoa_bed_encode(&[], &[], 0, 0).is_empty());
        let dec = HoaBedDecoder::mode_matching(&bed_dirs_714(), 0.35).expect("max-rE bed decoder");
        let weights = dec.weights().to_vec();
        assert!(hoa_bed_encode(&weights, &[], 0, weights.len()).is_empty());
    }

    /// Device-free CPU-reference check: [`hoa_bed_encode_cpu`] is documented as
    /// the exact transpose of [`HoaBedDecoder::decode_interleaved`], so the
    /// encoder and decoder MACs must satisfy the adjoint identity
    /// `sum(encode(x) . b) == sum(x . decode(b))` for every signal `b`.
    /// Integer feeds and a small integer bus keep both summation orders within
    /// rounding, which pins the `[feed][frame]` vs `[frame][acn]` indexing on a
    /// host where the device parity test cannot run.
    #[test]
    fn hoa_bed_encode_cpu_is_the_transpose_of_the_bed_decode() {
        let dec = HoaBedDecoder::mode_matching(&bed_dirs_714(), 0.35).expect("max-rE bed decoder");
        let weights = dec.weights().to_vec();
        let n_feeds = weights.len();
        let frames = 13usize;
        let feeds: Vec<f64> = (0..n_feeds * frames)
            .map(|i| f64::from(((i * 13) % 9) as i32 - 4))
            .collect();
        let bus: Vec<f64> = (0..frames * HOA_CH)
            .map(|i| f64::from(((i * 11) % 7) as i32 - 3))
            .collect();

        let mut enc = vec![0.0_f64; frames * HOA_CH];
        hoa_bed_encode_cpu(&weights, &feeds, frames, &mut enc);
        let mut dec_out = vec![Vec::new(); n_feeds];
        dec.decode_interleaved(&bus, frames, &mut dec_out);

        let lhs: f64 = enc.iter().zip(bus.iter()).map(|(e, b)| e * b).sum();
        let rhs: f64 = (0..n_feeds)
            .map(|s| {
                feeds[s * frames..(s + 1) * frames]
                    .iter()
                    .zip(dec_out[s].iter())
                    .map(|(x, d)| x * d)
                    .sum::<f64>()
            })
            .sum();
        let scale = lhs.abs().max(rhs.abs()).max(1.0);
        assert!(
            (lhs - rhs).abs() <= 1e-12 * scale,
            "encoder is not the decoder transpose: adjoint {lhs:e} vs {rhs:e}"
        );
        eprintln!("hoa_bed_encode transpose: adjoint {lhs:e} == {rhs:e} (|diff| <= 1e-12)");
    }

    /// Device-free CPU-reference check of the decoder's exact-zero weight skip
    /// on a nonzero block: a zero weight row must contain its NaN feed, one
    /// zero entry must protect only its channel, and empty shapes stay empty.
    /// These are the branches the shipped fallback runs when no device exists.
    #[test]
    fn hoa_bed_encode_cpu_skips_zero_weights_and_empty_blocks() {
        let dec = HoaBedDecoder::mode_matching(&bed_dirs_714(), 0.35).expect("max-rE bed decoder");
        let weights = dec.weights().to_vec();
        let n_feeds = weights.len();
        let frames = 9usize;
        let mut state = 0xBEDE_0EC0_7E57_0006u64;
        let input: Vec<f64> = (0..n_feeds * frames)
            .map(|_| next_f64(&mut state))
            .collect();

        // Feed 0's row is all zeros: its NaN feed must not reach any output,
        // and the block must equal the same encode with a finite feed 0.
        let mut skip_w = weights.clone();
        skip_w[0] = [0.0; HOA_CH];
        let mut nan_in = input.clone();
        nan_in[..frames].fill(f64::NAN);
        let mut finite_in = input;
        finite_in[..frames].fill(0.0);
        let mut got = vec![0.0_f64; frames * HOA_CH];
        let mut want = vec![0.0_f64; frames * HOA_CH];
        hoa_bed_encode_cpu(&skip_w, &nan_in, frames, &mut got);
        hoa_bed_encode_cpu(&skip_w, &finite_in, frames, &mut want);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(g.is_finite(), "out[{i}] is not finite");
            assert_eq!(g.to_bits(), w.to_bits(), "zero weight row moved out[{i}]");
        }

        // One zero entry protects exactly its channel: ACN 5 stays finite while
        // ACN 4 still sees the NaN feed.
        let mut part_w = weights.clone();
        part_w[0][5] = 0.0;
        let mut got = vec![0.0_f64; frames * HOA_CH];
        hoa_bed_encode_cpu(&part_w, &nan_in, frames, &mut got);
        for t in 0..frames {
            assert!(
                got[t * HOA_CH + 5].is_finite(),
                "partial skip ACN 5 frame {t} is not finite"
            );
            assert!(
                got[t * HOA_CH + 4].is_nan(),
                "ACN 4 must still see the NaN feed at frame {t}"
            );
        }

        // Empty shapes are legal on both paths.
        let mut empty: [f64; 0] = [];
        hoa_bed_encode_cpu(&[], &[], 0, &mut empty);
        let mut zero_frames: Vec<f64> = Vec::new();
        hoa_bed_encode_cpu(&weights, &[], 0, &mut zero_frames);
        assert!(hoa_bed_encode(&weights, &[], 0, n_feeds).is_empty());
    }

    /// Best-of-5 end-to-end dispatch pairs for the order-7 SH grid used by the
    /// MagLS decoder build. The CPU side is the un-dispatched kernel that
    /// [`crate::magls::sh_grid`] falls back to (the shipped builder path itself
    /// now dispatches the GPU above [`HOA_SH_GPU_MIN_DIRS`], so it cannot serve
    /// as the CPU column); the GPU side is [`try_sh_grid_gpu`], including its
    /// host trig/norm precompute, H2D upload and D2H readback.
    #[test]
    #[ignore = "benchmark: run with --ignored --nocapture"]
    fn bench_sh_grid_cpu_vs_gpu() {
        let Some(gpu) = gpu_or_skip("bench_sh_grid_cpu_vs_gpu") else {
            return;
        };
        fn best_us(samples: usize, mut f: impl FnMut()) -> f64 {
            let mut best = f64::INFINITY;
            for _ in 0..samples {
                let start = std::time::Instant::now();
                f();
                best = best.min(start.elapsed().as_secs_f64() * 1e6);
            }
            best
        }

        println!(
            "sh_grid CPU vs GPU: {} / {} (compiled {}), best of 5 end-to-end",
            gpu.device().name,
            gpu.device().sm_arch(),
            gpu.arch()
        );
        println!("| nodes | cpu_us | gpu_us | speedup | bit_exact |");
        for &n_nodes in &[144usize, 1024, 16_384] {
            let nodes: Vec<SphereNode> = (0..n_nodes)
                .map(|k| {
                    let el =
                        (k as f64 * 0.414_213_562_373_095_1).sin() * std::f64::consts::FRAC_PI_2;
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
                    .map(|nd| crate::hoa::eval_sh_order7(nd.az_rad, nd.el_rad))
                    .collect();
                std::hint::black_box(&out);
            });
            let gpu_us = best_us(5, || {
                let out = try_sh_grid_gpu(&nodes).expect("GPU SH grid");
                std::hint::black_box(&out);
            });

            let gpu_rows = try_sh_grid_gpu(&nodes).expect("GPU SH grid parity");
            let bit_exact = nodes.iter().enumerate().all(|(q, nd)| {
                let cpu = crate::hoa::eval_sh_order7(nd.az_rad, nd.el_rad);
                (0..HOA_CH).all(|c| gpu_rows[q][c].to_bits() == cpu[c].to_bits())
            });
            assert!(bit_exact, "{n_nodes}-node SH grid is not bit-exact");
            println!(
                "| {n_nodes} | {cpu_us:.1} | {gpu_us:.1} | {:.3}x | yes |",
                cpu_us / gpu_us
            );
        }
    }

    /// CPU vs GPU bed encode at small and large block sizes. GPU time includes
    /// the pageable H2D weights/input upload and the D2H readback, i.e. the
    /// end-to-end dispatch cost.
    #[test]
    #[ignore = "benchmark: run with --ignored --nocapture"]
    fn bench_hoa_bed_encode_cpu_vs_gpu() {
        let Some(gpu) = bed_encode_gpu_or_skip("bench_hoa_bed_encode_cpu_vs_gpu") else {
            return;
        };
        fn median_us(warmup: usize, timed: usize, mut f: impl FnMut()) -> f64 {
            for _ in 0..warmup {
                f();
            }
            let mut samples = Vec::with_capacity(timed);
            for _ in 0..timed {
                let start = std::time::Instant::now();
                f();
                samples.push(start.elapsed().as_secs_f64() * 1e6);
            }
            samples.sort_by(|a, b| a.partial_cmp(b).expect("finite timings"));
            samples[samples.len() / 2]
        }

        println!(
            "hoa_bed_encode CPU vs GPU: {} / {} (compiled {}), feeds x frames -> frames*64 ACN",
            gpu.device().name,
            gpu.device().sm_arch(),
            gpu.arch()
        );
        println!(
            "| layout | feeds | frames | outputs | cpu_us | gpu_us | speedup | transfer_MiB | bit_exact |"
        );
        let mut state = 0xBEDE_0EC0_7E57_0003u64;
        for (name, dirs, frames) in [
            ("7.1.4", bed_dirs_714(), 480usize),
            ("7.1.4", bed_dirs_714(), 4800),
            ("9.1.6", bed_dirs_916(), 480),
            ("9.1.6", bed_dirs_916(), 65536),
        ] {
            let dec = HoaBedDecoder::mode_matching(&dirs, 0.35).expect("max-rE bed decoder");
            let weights = dec.weights().to_vec();
            let n_feeds = weights.len();
            let flat_w: Vec<f64> = weights.iter().flatten().copied().collect();
            let input: Vec<f64> = (0..n_feeds * frames)
                .map(|_| next_f64(&mut state))
                .collect();
            let out_len = frames * HOA_CH;

            let cpu_us = median_us(2, 7, || {
                let mut out = vec![0.0_f64; out_len];
                hoa_bed_encode_cpu(&weights, &input, frames, &mut out);
                std::hint::black_box(&out);
            });
            let gpu_us = median_us(2, 7, || {
                let out = gpu
                    .encode(&flat_w, &input, frames, n_feeds, n_feeds)
                    .expect("GPU bed encode");
                std::hint::black_box(&out);
            });

            let mut cpu = vec![0.0_f64; out_len];
            hoa_bed_encode_cpu(&weights, &input, frames, &mut cpu);
            let clean = gpu
                .encode(&flat_w, &input, frames, n_feeds, n_feeds)
                .expect("GPU bed encode parity");
            let bit_exact = clean
                .iter()
                .zip(cpu.iter())
                .all(|(g, c)| g.to_bits() == c.to_bits());
            assert!(bit_exact, "{name} {frames} frames is not bit-exact");

            let transfer_mib = (n_feeds * HOA_CH * 8 + n_feeds * frames * 8 + out_len * 8) as f64
                / (1024.0 * 1024.0);
            println!(
                "| {name} | {n_feeds} | {frames} | {out_len} | {:.1} | {:.1} | {:.2}x | {:.2} | {} |",
                cpu_us,
                gpu_us,
                cpu_us / gpu_us,
                transfer_mib,
                if bit_exact { "yes" } else { "NO" }
            );
        }
    }
}
